"""The live 3D map rebuilt offline from today's real-robot sessions, per depth model, with the calibrated camera.

Each run copies a session's metadata (poses.jsonl, session.json; frames are symlinked) to out/maps/<session>__<variant>/
and runs the live worker's own code on it (r1ai.recon.live.run, not following, fresh), so the originals stay as they
were recorded. The camera comes from the session (Session.camera -> r1_fisheye: the measured 1.115 m / 17.16 deg).

Variants: yolo (the live default, YOLO26n-depth 512 + power law), moge (MoGe-2 ViT-S 300), metric (DA2 metric indoor S),
da3s (Depth Anything 3 Small 504, bench only: patched into live.Depth here), and <model>+gate: the floor scale is only
taken when at least GATE of the floor pixels agree with it (gt_wall_eval: 0.25-0.45 when a close wall fills the view,
0.60-0.85 with real floor), else the last good keyframe's scale is reused.

Scores (out/maps/results.json):
- gravity: how far each sampled frame's floor tilts from the down its pose says (the live check), with wall-for-floor
  fits (> 30 deg) counted apart instead of averaged in;
- floor: fused points below 0.12 m: median height and spread (a flat, level floor is ~0 and small);
- doubled walls: pairs of wall segments in the top-down that run parallel (< 8 deg) 0.12-0.6 m apart over > 0.3 m:
  the same wall drawn twice, the signature of pose or scale error;
- obstacle cells, keyframes fused, ms per keyframe.

usage: map_bench.py [sessions...] [--variants yolo,moge,...]   |   map_bench.py table
"""
import json, math, os, shutil, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ARGV = sys.argv[1:]
import new_models as nm  # noqa: E402  (src/ on sys.path, DA3 wrapper)
import numpy as np  # noqa: E402
from r1ai.recon import live  # noqa: E402
from r1ai.recon.geometry import unpack_points  # noqa: E402

SESS = Path.home() / ".r1ai/sessions"
OUT = Path(__file__).parent / "out" / "maps"
OUT.mkdir(parents=True, exist_ok=True)
DEFAULT_SESSIONS = ["20261103-135042", "20261103-140555", "20261103-140943", "20261103-141402", "20261103-145545"]
DEFAULT_VARIANTS = ["yolo", "moge", "metric", "da3s", "yolo+gate", "da3s+gate"]
GATE = 0.5

# -- DA3 Small as a live kind (bench only) ----------------------------------------------------------------------------
_OrigDepth = live.Depth
live.MODELS["da3s"] = "depth-anything/DA3-SMALL"
live.LICENCES["da3s"] = "Apache-2.0"
live.SCALED = tuple(live.SCALED) + ("da3s",)


class _BenchDepth:
    def __new__(cls, kind, device=None, imgsz=live.YOLO_IMGSZ):
        if kind != "da3s":
            return _OrigDepth(kind, device, imgsz)
        o = object.__new__(cls)
        o.kind, o.device, o.m = "da3s", device or "mps", nm.DA3(device or "mps", 504)
        return o

    def __call__(self, rgb):
        return self.m({"rect": rgb, "f": None})


live.Depth = _BenchDepth

# -- the floor-inlier gate (bench only) -------------------------------------------------------------------------------
_orig_floor_scale = live.floor_scale
_gate = {"on": False, "last": None, "used": 0, "kept": 0}


def _gated_floor_scale(pred, valid, pin, kind, c2w=None, power=False):
    d, info = _orig_floor_scale(pred, valid, pin, kind, c2w, power)
    if not _gate["on"]:
        return d, info
    good = d is not None and (info.get("floor_inliers") or 0) >= GATE
    if good:
        _gate["last"] = (info.get("scale"), info.get("exp"))
        _gate["used"] += 1
        return d, info
    if _gate["last"] is None or kind not in live.SCALED:
        return None, dict(info, gated=True)
    s, a = _gate["last"]
    _gate["kept"] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = s * np.power(np.maximum(pred, 1e-6), a) if (power and a is not None) else pred * s
    return d2, dict(info, gated=True, reused_scale=s)


live.floor_scale = _gated_floor_scale


def prepare(session, variant):
    dst = OUT / f"{session}__{variant}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    src = SESS / session
    (dst / "frames").symlink_to(src / "frames")
    for f in ("poses.jsonl", "session.json", "landmarks.json"):
        if (src / f).exists():
            shutil.copy(src / f, dst / f)
    return dst


def doubled_walls(walls):
    n = 0
    segs = [np.array(w, float) for w in walls or []]
    for i in range(len(segs)):
        a = segs[i]
        da = a[2:] - a[:2]
        la = np.linalg.norm(da)
        if la < 0.3:
            continue
        ua = da / la
        for j in range(i + 1, len(segs)):
            b = segs[j]
            db = b[2:] - b[:2]
            lb = np.linalg.norm(db)
            if lb < 0.3:
                continue
            ub = db / lb
            if abs(ua @ ub) < math.cos(math.radians(8)):
                continue
            nrm = np.array([-ua[1], ua[0]])
            off = abs((b[:2] + b[2:]) / 2 @ nrm - (a[:2] + a[2:]) / 2 @ nrm)
            if not 0.12 <= off <= 0.6:
                continue
            ta = sorted([0.0, la])
            tb = sorted([(b[:2] - a[:2]) @ ua, (b[2:] - a[:2]) @ ua])
            if min(ta[1], tb[1]) - max(ta[0], tb[0]) > 0.3:
                n += 1
    return n


def score(dst, seconds):
    st = json.loads((dst / "live" / "status.json").read_text())
    td = json.loads((dst / "live" / "topdown.json").read_text()) if (dst / "live" / "topdown.json").exists() else {}
    ser = [v for _, v in ((st.get("gravity") or {}).get("series") or [])]
    good = [v for v in ser if v <= 30]
    out = {"keyframes_fused": st.get("fused_frames"), "ms_per_kf": (st.get("ms_per_frame") or {}).get("total_ms"),
           "seconds": round(seconds), "gravity_n": len(ser), "gravity_wall_fits": len(ser) - len(good),
           "gravity_median": round(float(np.median(good)), 2) if good else None,
           "gravity_p90": round(float(np.percentile(good, 90)), 2) if good else None,
           "obstacle_cells": td.get("obstacle_cells"), "walls": len(td.get("walls") or []),
           "doubled_walls": doubled_walls(td.get("walls"))}
    fb = dst / "live" / "fused.bin"
    if fb.exists():
        pts, _ = unpack_points(fb.read_bytes())
        out["points"] = int(len(pts))
        fl = pts[pts[:, 2] < 0.12, 2] if len(pts) else np.array([])
        if len(fl) > 100:
            out["floor_z_median_cm"] = round(100 * float(np.median(fl)), 1)
            out["floor_z_spread_cm"] = round(100 * float(np.percentile(fl, 90) - np.percentile(fl, 10)), 1)
    return out


def main():
    sessions = [a for a in ARGV if not a.startswith("--") and "," not in a] or DEFAULT_SESSIONS
    variants = DEFAULT_VARIANTS
    if "--variants" in ARGV:
        variants = ARGV[ARGV.index("--variants") + 1].split(",")
        sessions = [s for s in sessions if s != ARGV[ARGV.index("--variants") + 1]]
    res = json.loads((OUT / "results.json").read_text()) if (OUT / "results.json").exists() else {}
    for v in variants:
        model, gate = v.split("+")[0], v.endswith("+gate")
        for s in sessions:
            dst = prepare(s, v)
            _gate.update(on=gate, last=None, used=0, kept=0)
            t0 = time.time()
            try:
                live.run(dst, follow=False, kind=model, fresh=True, chunks=False, writer=False, overlap=False)
                r = score(dst, time.time() - t0)
                if gate:
                    r.update(gate_used=_gate["used"], gate_reused=_gate["kept"])
            except Exception as e:
                r = {"error": "%s: %s" % (type(e).__name__, e)}
            res.setdefault(s, {})[v] = r
            (OUT / "results.json").write_text(json.dumps(res, indent=1))
            print(s, v, r, flush=True)
    table(res)


def table(res):
    print("\n%-16s %-10s %6s %6s %5s %5s %6s %6s %7s %6s %6s" % ("session", "variant", "kf", "ms/kf", "grav", "p90", "wall-f",
          "dbl", "obst", "flz", "flspr"))
    for s, vs in res.items():
        for v, r in vs.items():
            if "error" in r:
                print("%-16s %-10s %s" % (s, v, r["error"][:80]))
                continue
            print("%-16s %-10s %6s %6s %5s %5s %6s %6s %7s %6s %6s" % (s, v, r.get("keyframes_fused"), r.get("ms_per_kf"),
                  r.get("gravity_median"), r.get("gravity_p90"), r.get("gravity_wall_fits"), r.get("doubled_walls"),
                  r.get("obstacle_cells"), r.get("floor_z_median_cm"), r.get("floor_z_spread_cm")))


if __name__ == "__main__":
    if ARGV[:1] == ["table"]:
        table(json.loads((OUT / "results.json").read_text()))
    else:
        main()
