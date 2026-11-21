"""Depth models on today's continuous camera recordings (the 11 feed-*.mp4 files in ~/.r1ai/sessions/20261103-*/).

Frames are taken at 2 fps (at most MAX_FRAMES per video, evenly spread) and matched by time to the session's poses
(poses.jsonl: body pitch, odometry height, moving or not; the file name is the recording's local start time). Each model
runs on the live layer's rectified view with the calibrated camera and the live floor scaling, gated like the map bench
(floor inliers >= 0.5, else the last good scale in that video).

Scores per model (out/videos/results.json):
- floor_ok: share of frames whose own floor fit passed the gate;
- flicker_still: median |log(d_t / d_t-1)| over pixels, for consecutive frames while the robot stood still (the world
  didn't change, so this is pure depth noise; percent);
- near_cv_still: the forward corridor's nearest-obstacle distance (10th percentile of depth in the central band above
  the floor, < 3 m), its frame-to-frame relative change while still: what the walking reflex would see jitter by;
- ms per frame.

usage: video_bench.py extract | run [models...] | table
"""
import datetime as dt, json, math, os, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ARGV = sys.argv[1:]
import gt_wall_eval as gw  # noqa: E402  (model factories; src/ on sys.path)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from r1ai.recon.geometry import Pinhole, Rectifier, R1_CAM_HEIGHT_M, R1_CAM_PITCH_DEG, r1_fisheye  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

SESS = Path.home() / ".r1ai/sessions"
OUT = Path(__file__).parent / "out" / "videos"
OUT.mkdir(parents=True, exist_ok=True)
MAX_FRAMES = 120
FPS = 2.0
W, H = 518, 336
MODELS = ["yolo26n_512", "moge300", "da2_metric", "da3s_504", "unik3d_s_rect"]
GATE = 0.5


def videos():
    return sorted(SESS.glob("20261103-*/feed-*.mp4"))


def extract():
    for v in videos():
        d = OUT / f"{v.parent.name}__{v.stem}"
        d.mkdir(exist_ok=True)
        if any(d.glob("f_*.jpg")):
            continue
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(v)],
                                   capture_output=True, text=True).stdout.strip() or 0)
        fps = min(FPS, MAX_FRAMES / dur) if dur > 0 else FPS
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(v), "-vf", f"fps={fps:.4f}", "-q:v", "3", str(d / "f_%04d.jpg")], check=False)
        (d / "meta.json").write_text(json.dumps({"video": str(v), "duration_s": dur, "fps": fps}))
        print(d.name, "%.0f s" % dur, len(list(d.glob("f_*.jpg"))), "frames", flush=True)


def frame_info(d):
    """(path, unix time, body pitch, body z, moving) per extracted frame, poses matched by time."""
    meta = json.loads((d / "meta.json").read_text())
    sess, stem = d.name.split("__")
    hh, mm, ss = stem.split("-")[1][:2], stem.split("-")[1][2:4], stem.split("-")[1][4:6]
    t0 = dt.datetime(2026, 11, 3, int(hh), int(mm), int(ss)).timestamp()  # local time, as the recorder named it
    poses = [json.loads(l) for l in open(SESS / sess / "poses.jsonl")]
    pt = np.array([p["t"] for p in poses])
    out = []
    for i, f in enumerate(sorted(d.glob("f_*.jpg"))):
        t = t0 + (i + 0.5) / meta["fps"]
        j = int(np.argmin(np.abs(pt - t))) if len(pt) else -1
        p = poses[j] if j >= 0 and abs(pt[j] - t) < 3.0 else {}
        out.append({"path": f, "t": t, "pitch": p.get("pitch") or 0.0, "z": p.get("z") or gw.Z_TAPED,
                    "moving": bool(p.get("moving")) if p else None})
    return out


def run(names):
    res = json.loads((OUT / "results.json").read_text()) if (OUT / "results.json").exists() else {}
    dirs = sorted(d for d in OUT.iterdir() if d.is_dir() and (d / "meta.json").exists())
    src = r1_fisheye(1280, 720)
    rect = Rectifier(src, W, H, 110.0)
    for name in names:
        m, kind, power = gw.make(name)
        per = {}
        for d in dirs:
            fr = frame_info(d)
            if hasattr(m, "reset"):  # streaming models: one stream per video
                m.reset()
            last_scale, prev, prev_still = None, None, None
            n_ok = n = 0
            flick, near_ch, ms = [], [], []
            prev_near = None
            for k in fr:
                raw = np.asarray(Image.open(k["path"]).convert("RGB"))
                if raw.shape[:2] != (720, 1280):
                    raw = np.asarray(Image.fromarray(raw).resize((1280, 720)))
                rgb, ok = rect(raw)
                pin = Pinhole(W, H, rect.pinhole.f, R1_CAM_PITCH_DEG + math.degrees(k["pitch"]), R1_CAM_HEIGHT_M + (k["z"] - gw.Z_TAPED))
                t1 = time.perf_counter()
                pred = np.asarray(m({"rect": rgb, "raw": raw, "maps": None, "f": rect.pinhole.f}), np.float32)
                torch.mps.synchronize()
                ms.append(1000 * (time.perf_counter() - t1))
                d_, info = floor_scale(pred, ok & np.isfinite(pred), pin, kind, power=power)
                n += 1
                if d_ is not None and (info.get("floor_inliers") or 0) >= GATE:
                    n_ok += 1
                    last_scale = (info.get("scale"), info.get("exp"))
                elif last_scale is not None and kind != "relative":
                    s, a = last_scale
                    d_ = s * np.power(np.maximum(pred, 1e-6), a) if (power and a is not None) else pred * s
                else:
                    d_ = None
                near = None
                if d_ is not None:
                    band = ok.copy()
                    band[:, : int(W * 0.35)] = False
                    band[:, int(W * 0.65):] = False
                    band[int(H * 0.75):, :] = False  # the lowest rows are floor (and, with the arms forward, fists)
                    v = d_[band & np.isfinite(d_) & (d_ > 0.2) & (d_ < 3.0)]
                    near = float(np.percentile(v, 10)) if len(v) > 200 else None
                still = k["moving"] is False
                if d_ is not None and prev is not None and still and prev_still:
                    mm_ = ok & np.isfinite(d_) & np.isfinite(prev) & (d_ > 0.2) & (prev > 0.2) & (d_ < 6) & (prev < 6)
                    if mm_.sum() > 500:
                        flick.append(float(np.median(np.abs(np.log(d_[mm_] / prev[mm_])))))
                    if near is not None and prev_near is not None:
                        near_ch.append(abs(near / prev_near - 1))
                prev, prev_still, prev_near = d_, still, near
            per[d.name] = {"frames": n, "floor_ok": round(n_ok / max(n, 1), 3),
                           "flicker_still_pct": round(100 * float(np.median(flick)), 2) if flick else None, "still_pairs": len(flick),
                           "near_change_still_pct": round(100 * float(np.median(near_ch)), 2) if near_ch else None,
                           "ms": round(float(np.median(ms)), 1)}
            print(name, d.name, per[d.name], flush=True)
        res[name] = per
        (OUT / "results.json").write_text(json.dumps(res, indent=1))
        del m
        torch.mps.empty_cache()
    table(res)


def table(res):
    print("\n%-14s %8s %9s %11s %10s %6s" % ("model", "frames", "floor_ok", "flicker%", "near_chg%", "ms"))
    for name, per in res.items():
        fr = sum(v["frames"] for v in per.values())
        fok = sum(v["floor_ok"] * v["frames"] for v in per.values()) / max(fr, 1)
        fl = [v["flicker_still_pct"] for v in per.values() if v["flicker_still_pct"] is not None]
        nc = [v["near_change_still_pct"] for v in per.values() if v["near_change_still_pct"] is not None]
        ms = [v["ms"] for v in per.values()]
        print("%-14s %8d %9.2f %11.2f %10.2f %6.0f" % (name, fr, fok, np.median(fl) if fl else float("nan"),
              np.median(nc) if nc else float("nan"), np.median(ms)))


if __name__ == "__main__":
    cmd = ARGV[0] if ARGV else "table"
    if cmd == "extract":
        extract()
    elif cmd == "run":
        run(ARGV[1:] or MODELS)
    else:
        table(json.loads((OUT / "results.json").read_text()))
