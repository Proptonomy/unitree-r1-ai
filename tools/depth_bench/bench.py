"""Compare single-image depth models on the R1 lobby walk.

Truth 1 (geometry): the floor is a plane 1.05 m below the camera, tilted by the 20 deg pitch. Fit a plane (RANSAC) to
each model's own metric points in the lower image and report the implied camera height and tilt error.
Truth 2 (shape): MapAnything's multi-view depth for the same rectified frames. AbsRel after per-frame median scaling.
"""
import json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from r1ai.recon.geometry import Rectifier, r1_fisheye, backproject, body_from_camera, floor_depth  # noqa: E402

SESSION = Path(os.environ.get("R1_SESSION", Path.home() / ".r1ai/sessions/autowalk-20261024-171834"))
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
DEV = "mps"
W, H = 518, 336


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def load_frames():
    raw = np.load(SESSION / "recon/raw/raw.npz")
    rect = Rectifier(r1_fisheye(800, 450), W, H)
    pin = rect.pinhole
    frames = []
    for i, name in enumerate(raw["files"]):
        rgb = np.asarray(Image.open(SESSION / "frames" / str(name)).convert("RGB"))
        r, ok = rect(rgb)
        frames.append(dict(name=str(name), rgb=r, valid=ok, ref=raw["depth"][i].astype(np.float32), ref_ok=raw["conf_keep"][i]))
    return frames, pin


def floor_fit(depth, valid, pin, rng):
    """RANSAC plane on the model's own points where flat floor is expected; returns (height_m, tilt_deg, rms_cm, inliers)."""
    fd = floor_depth(pin)
    rows = np.arange(pin.height)[:, None] >= pin.height * 0.6
    m = valid & rows & np.isfinite(fd) & (fd < 4.0) & np.isfinite(depth) & (depth > 0.05)
    P = backproject(np.where(m, depth, 0), pin)[m]
    if len(P) < 300:
        return None
    n_true = body_from_camera(pin.pitch_deg).T @ np.array([0.0, 0.0, -1.0])  # camera-frame "down"
    best = None
    for _ in range(300):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n @ n_true < 0:
            n = -n
        d = n @ a
        inl = np.abs(P @ n - d) < 0.03 * max(d, 0.1)
        if best is None or inl.sum() > best[0]:
            best = (inl.sum(), inl)
    inl = best[1]
    Q = P[inl]
    c = Q.mean(0)
    n = np.linalg.eigh(np.cov((Q - c).T))[1][:, 0]  # smallest-variance axis
    if n @ n_true < 0:
        n = -n
    h = float(n @ c)
    tilt = math.degrees(math.acos(min(1.0, float(n @ n_true))))
    rms = float(np.sqrt(np.mean((Q @ n - h) ** 2))) * 100
    return h, tilt, rms, float(inl.mean())


def shape_err(depth, f):
    m = f["ref_ok"] & f["valid"] & np.isfinite(depth) & (depth > 0.05) & (f["ref"] > 0.2) & (f["ref"] < 8)
    p, r = depth[m], f["ref"][m]
    raw_abs = float(np.mean(np.abs(p - r) / r))
    s = np.median(r / p)
    q = p * s
    absrel = float(np.mean(np.abs(q - r) / r))
    d1 = float(np.mean(np.maximum(q / r, r / q) < 1.25))
    return raw_abs, absrel, d1, float(s)


# -- models ----------------------------------------------------------------------------------------------------------
class DA2:
    def __init__(self, kind):
        from r1ai.recon.live import Depth
        self.m = Depth(kind, device=DEV)

    def __call__(self, rgb, pin):
        return self.m(rgb)


class MoGe:
    def __init__(self, repo, known_fov=True):
        from moge.model.v2 import MoGeModel
        self.m = MoGeModel.from_pretrained(repo).to(DEV).eval()
        self.known_fov = known_fov

    def __call__(self, rgb, pin):
        x = torch.from_numpy(rgb).to(DEV).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            out = self.m.infer(x, fov_x=pin.hfov_deg if self.known_fov else None, use_fp16=False)
        d = out["depth"].float().cpu().numpy()
        d[~np.isfinite(d)] = np.nan
        return d


class DepthPro:
    def __init__(self):
        from transformers import DepthProImageProcessorFast, DepthProForDepthEstimation
        self.p = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
        self.m = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf").to(DEV).eval()

    def __call__(self, rgb, pin):
        inp = self.p(images=Image.fromarray(rgb), return_tensors="pt").to(DEV)
        with torch.no_grad():
            out = self.m(**inp)
        post = self.p.post_process_depth_estimation(out, target_sizes=[(rgb.shape[0], rgb.shape[1])])[0]
        d = post["predicted_depth"].float().cpu().numpy()
        fov = post.get("field_of_view")
        if fov is not None:  # rescale from the model's own focal guess to our known focal
            f_pred = (rgb.shape[1] / 2) / math.tan(math.radians(float(fov) / 2))
            d = d * pin.f / f_pred
        return d


MODELS = {
    "da2_metric_raw": lambda: DA2("metric"),
    "moge2_vits_fov": lambda: MoGe("Ruicheng/moge-2-vits-normal", True),
    "moge2_vits_nofov": lambda: MoGe("Ruicheng/moge-2-vits-normal", False),
    "moge2_vitb_fov": lambda: MoGe("Ruicheng/moge-2-vitb-normal", True),
    "moge2_vitl_fov": lambda: MoGe("Ruicheng/moge-2-vitl-normal", True),
    "depthpro": DepthPro,
}


def summarize(floors, shapes, times, load_s):
    fl = [x for x in floors if x]
    r = {"floor_frames": f"{len(fl)}/{len(floors)}"}
    if fl:
        h = np.array([x[0] for x in fl])
        r.update(cam_height_med=round(float(np.median(h)), 3), cam_height_spread=round(float(h.std()), 3),
                 tilt_err_deg_med=round(float(np.median([x[1] for x in fl])), 1),
                 floor_rms_cm_med=round(float(np.median([x[2] for x in fl])), 1),
                 floor_inliers_med=round(float(np.median([x[3] for x in fl])), 2))
    if shapes:
        s = np.array(shapes)
        r.update(absrel_raw=round(float(np.median(s[:, 0])), 3), absrel_scaled=round(float(np.median(s[:, 1])), 3),
                 delta1=round(float(np.median(s[:, 2])), 3), scale_to_ref=round(float(np.median(s[:, 3])), 3))
    if times:
        r.update(ms_per_frame=round(1000 * float(np.median(times))), load_s=round(load_s, 1))
    return r


def save(results):
    p = OUT / "results.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(results)
    p.write_text(json.dumps(old, indent=1))


def main(names):
    frames, pin = load_frames()
    rng = np.random.default_rng(0)
    if "mapanything" in names:
        rows = [floor_fit(f["ref"], f["valid"] & f["ref_ok"], pin, rng) for f in frames]
        r = summarize(rows, [], [], None)
        save({"mapanything_ref": r})
        print("mapanything_ref", json.dumps(r), flush=True)
    for name in names:
        if name not in MODELS:
            continue
        try:
            t0 = time.time()
            model = MODELS[name]()
            load_s = time.time() - t0
            model(frames[0]["rgb"], pin)  # warm-up
            sync()
            times, floors, shapes = [], [], []
            for f in frames:
                t = time.time()
                d = model(f["rgb"], pin)
                sync()
                times.append(time.time() - t)
                np.save(OUT / f"{name}_{f['name']}.npy", d.astype(np.float16))
                floors.append(floor_fit(d, f["valid"], pin, rng))
                shapes.append(shape_err(d, f))
            r = summarize(floors, shapes, times, load_s)
        except Exception as e:  # keep going with the other models
            r = {"error": repr(e)[:300]}
        save({name: r})
        print(name, json.dumps(r), flush=True)
        model = None
        if DEV == "mps":
            torch.mps.empty_cache()



class MogeOnnx:
    """The robot pipeline (moge_host.py) through onnxruntime on the CPU."""

    def __init__(self, path="rknn/moge2_vits_600.onnx"):
        from moge_host import MogeHost, onnx_runner
        self.run = onnx_runner(str(Path(__file__).parent / path))
        self.h = None

    def __call__(self, rgb, pin):
        if self.h is None:
            from moge_host import MogeHost
            self.h = MogeHost(self.run, pin.f, rgb.shape[1], rgb.shape[0])
        return self.h(rgb)


MODELS["moge2_vits600_onnx_host"] = MogeOnnx


if __name__ == "__main__":
    main(sys.argv[1:] or ["mapanything", *MODELS])
