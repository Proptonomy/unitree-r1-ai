"""Every depth model against tape-measured truth on the real robot, with the calibrated head camera (2026-11-03).

Data: ~/.r1ai/robot-checks/depth-gt-20261103/0N_wall_<d>m/ (robot standing in 830, a flat wall square in front at the
tape distance d from the camera, horizontally; frame + bridge state with the IMU pitch and the odometry body height).
Camera: geometry.r1_fisheye (1.115 m, 17.16 deg at body pitch 0, docs/robot.md), plus the frame's body pitch, plus
the body height change (odometry z against 0.713 m when the 1.115 m was taped).

Truth per pixel of the live layer's rectified view (518 x 336, 110 deg): each ray meets either the floor (1.115 m
down) or the wall (d ahead) first; the z-depth is the nearer one. Scored only in a central band of columns (-15..+10 deg)
where only the wall and the floor are in view (the doorway / desks lie outside it in every capture), and only pixels
whose truth is under 4 m.

Scores per model and capture:
- raw: median(pred / truth) - 1 on the wall (for metric models: how wrong the metres are with no help);
- live: after the live layer's own floor scaling (recon.live.floor_scale with this camera; YOLO with its power law as in
  the live worker): wall distance error (median |d - truth| / truth and the signed bias) and the floor error. This is
  what the map and obstacle avoidance see;
- shape: one scale on wall + floor together (median), then AbsRel: the geometry alone.

usage: gt_wall_eval.py [names...]   (default: all)   -> out/gt_wall/results.json + a table on stdout
"""
import json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ARGV = sys.argv[1:]
import new_models as nm  # noqa: E402  (puts src/ on sys.path; the model wrappers)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from r1ai.recon.geometry import Pinhole, Rectifier, R1_CAM_HEIGHT_M, R1_CAM_PITCH_DEG, r1_fisheye, rectify_maps  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

GT = Path.home() / ".r1ai/robot-checks/depth-gt-20261103"
OUT = Path(__file__).parent / "out" / "gt_wall"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 518, 336
Z_TAPED = 0.713  # odometry body height when the camera height was taped
BAND_DEG = (-15.0, 10.0)
DEV = "mps"


class Moge2:
    """MoGe-2 at another size (the live S runs through new_models.Moge300), 300 tokens, FOV 110 given."""

    def __init__(self, dev, size="b"):
        from moge.model.v2 import MoGeModel
        self.m = MoGeModel.from_pretrained(f"Ruicheng/moge-2-vit{size}-normal").to(dev).eval()
        self.dev = dev

    def __call__(self, v):
        t = torch.from_numpy(v["rect"]).to(self.dev).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            d = self.m.infer(t, num_tokens=300, fov_x=110.0, use_fp16=False)["depth"].float().cpu().numpy()
        d[~np.isfinite(d)] = np.nan
        return d


class Live:
    """The live layer's own Depth(kind): DA2 metric / relative."""

    def __init__(self, dev, kind="metric"):
        from r1ai.recon.live import Depth
        self.m = Depth(kind, device=dev)

    def __call__(self, v):
        return self.m(v["rect"])


class DepthPro:
    def __init__(self, dev):
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
        self.p = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
        self.m = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf").to(dev).eval()
        self.dev = dev

    def __call__(self, v):
        img = Image.fromarray(v["rect"])
        x = self.p(images=img, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            o = self.m(**x)
        post = self.p.post_process_depth_estimation(o, target_sizes=[(H, W)])
        return post[0]["predicted_depth"].float().cpu().numpy()


# name -> (factory, kind for floor_scale, power law?)
EXTRA = {"moge2_b": (lambda d: Moge2(d, "b"), "moge", False), "moge2_l": (lambda d: Moge2(d, "l"), "moge", False),
         "da2_metric": (lambda d: Live(d, "metric"), "metric", False), "da2_relative": (lambda d: Live(d, "relative"), "relative", False),
         "depthpro": (DepthPro, "metric", False)}
FROM_NM = {"moge300": "moge", "yolo26n_512": "yolo", "yolo26n_768": "yolo", "yolo26s_768": "yolo", "unik3d_s_rect": "metric",
           "da3s_504": "metric", "da3s_336": "metric", "da3b_504": "metric", "da3l_504": "metric", "da3mono_l_504": "metric", "da3metric_l_504": "metric",
           **{n: "metric" for n in nm.MODELS if n.startswith("dp2_")}}
ALL = ["moge300", "moge2_b", "moge2_l", "yolo26n_512", "yolo26n_768", "yolo26s_768", "da2_metric", "da2_relative",
       "da3s_504", "da3b_504", "da3l_504", "da3mono_l_504", "da3metric_l_504", "unik3d_s_rect", "depthpro"]
LIVE_NOTE = {"yolo26n_512": "live default", "moge300": "live option"}


def make(name):
    if name in EXTRA:
        f, kind, power = EXTRA[name]
        return f(DEV), kind, power
    return nm.make(name, DEV), FROM_NM[name], FROM_NM[name] == "yolo"


def captures():
    out = []
    for d in sorted(GT.glob("0*_wall_*m")):
        g = json.loads((d / "gt.json").read_text())
        frame = sorted(d.glob("frame_*.jpg"))[len(list(d.glob("frame_*.jpg"))) // 2]
        st = json.loads((d / frame.name.replace("frame_", "state_").replace(".jpg", ".json")).read_text())["robot"]
        out.append({"name": d.name, "dist": float(g["distance_m"]), "frame": frame, "body_pitch": float(st["rpy"][1]),
                    "z": float((st.get("odom") or {}).get("z", Z_TAPED))})
    return out


def view(c):
    raw = np.asarray(Image.open(c["frame"]).convert("RGB"))
    src = r1_fisheye(raw.shape[1], raw.shape[0])
    rect = Rectifier(src, W, H, 110.0)
    rgb, ok = rect(raw)
    f = rect.pinhole.f
    pin = Pinhole(W, H, f, R1_CAM_PITCH_DEG + math.degrees(c["body_pitch"]), R1_CAM_HEIGHT_M + (c["z"] - Z_TAPED))
    return {"rect": rgb, "raw": raw, "maps": rectify_maps(src, rect.pinhole), "f": f, "ok": ok, "pin": pin}


def truth(c, v):
    pin = v["pin"]
    u, w_ = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x, y = (u - pin.cx) / pin.f, (w_ - pin.cy) / pin.f  # camera ray (x right, y down, z forward = 1)
    th = math.radians(pin.pitch_deg)
    fwd = math.cos(th) - y * math.sin(th)
    down = math.sin(th) + y * math.cos(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_wall = np.where(fwd > 1e-6, c["dist"] / fwd, np.inf)
        t_floor = np.where(down > 1e-6, pin.height_m / down, np.inf)
    z = np.minimum(t_wall, t_floor)
    ang = np.degrees(np.arctan(x))
    band = (ang >= BAND_DEG[0]) & (ang <= BAND_DEG[1]) & v["ok"] & (z < 4.0)
    return z, band & (t_wall < t_floor), band & (t_floor <= t_wall)


def stats(pred, gt, m):
    m = m & np.isfinite(pred) & (pred > 0)
    if m.sum() < 50:
        return None
    r = pred[m] / gt[m]
    return {"err_pct": round(100 * float(np.median(np.abs(r - 1))), 1), "bias_pct": round(100 * float(np.median(r) - 1), 1), "px": int(m.sum())}


def main():
    names = ARGV or ALL
    caps = captures()
    views = [view(c) for c in caps]
    gts = [truth(c, v) for c, v in zip(caps, views)]
    res = json.loads((OUT / "results.json").read_text()) if (OUT / "results.json").exists() else {}
    for name in names:
        try:
            m, kind, power = make(name)
        except Exception as e:  # a model that won't load is reported, the rest still run
            res[name] = {"error": "%s: %s" % (type(e).__name__, e)}
            print(name, "failed to load:", e, flush=True)
            continue
        m(views[0])  # warm-up
        per = {}
        for c, v, (gt, wall, floor) in zip(caps, views, gts):
            t0 = time.perf_counter()
            pred = np.asarray(m(v), np.float32)
            if DEV == "mps":
                torch.mps.synchronize()
            ms = 1000 * (time.perf_counter() - t0)
            np.save(OUT / f"{name}__{c['name']}.npy", pred)
            row = {"ms": round(ms), "raw_wall": stats(pred, gt, wall)}
            d, info = floor_scale(pred, v["ok"] & np.isfinite(pred), v["pin"], kind, power=power)
            row["floor_fit"] = {k: info.get(k) for k in ("scale", "exp", "floor_inliers", "floor_px")}
            if d is not None:
                row["live_wall"], row["live_floor"] = stats(d, gt, wall), stats(d, gt, floor)
            both = (wall | floor) & np.isfinite(pred) & (pred > 0)
            if kind == "relative":  # inverse depth: compare shape on 1 / pred
                p2 = np.where(pred > 0, 1.0 / np.maximum(pred, 1e-6), np.nan)
            else:
                p2 = pred
            if both.sum() > 50:
                s = float(np.nanmedian(gt[both] / p2[both]))
                row["shape"] = stats(p2 * s, gt, wall | floor)
            per[c["name"]] = row
        res[name] = {"kind": kind, "power": power, "note": LIVE_NOTE.get(name, ""), "captures": per}
        (OUT / "results.json").write_text(json.dumps(res, indent=1))
        print(name, "done", flush=True)
        del m
        torch.mps.empty_cache()
    table(res)


def table(res):
    caps = [c["name"] for c in captures()]
    print("\nwall distance error after the live floor scaling (median |err| %, signed bias %) | shape AbsRel % | ms")
    print("%-16s" % "model" + "".join("%15s" % c.split("_", 2)[-1] for c in caps) + "   mean   shape     ms")
    for name, r in res.items():
        if "captures" not in r:
            print("%-16s %s" % (name, r.get("error", "")[:90]))
            continue
        cells, errs, shapes, mss = [], [], [], []
        for c in caps:
            row = r["captures"].get(c, {})
            lw = row.get("live_wall")
            cells.append("%7s/%-6s" % (lw["err_pct"], "%+.0f" % lw["bias_pct"]) if lw else "%15s" % "no floor")
            if lw:
                errs.append(lw["err_pct"])
            if row.get("shape"):
                shapes.append(row["shape"]["err_pct"])
            if row.get("ms"):
                mss.append(row["ms"])
        print("%-16s" % name + "".join(cells) + "  %5.1f  %6.1f  %5.0f" % (np.mean(errs) if errs else float("nan"),
              np.mean(shapes) if shapes else float("nan"), np.median(mss) if mss else float("nan")))


if __name__ == "__main__":
    if ARGV[:1] == ["table"]:
        table(json.loads((OUT / "results.json").read_text()))
    else:
        main()
