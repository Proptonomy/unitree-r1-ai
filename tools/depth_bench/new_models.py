"""New single-camera depth models against the live one (MoGe-2 ViT-S, 300 tokens), 2026-10-31.

Candidates: UniK3D ViT-S (rectified frame, and the raw fisheye frame with and without our lens model), YOLO26-depth
n, s, m, l and x (512 and 768 px), Depth Anything 3 Small (one view, and causal windows of 4 and 8 keyframes), Base, Large 1.1, Mono Large and Metric Large. Same data and scores as the
earlier bench (docs/depth-models.md):
- lobby walk (11 keyframes): floor truth (camera 1.05 m up) and shape vs MapAnything, via bench.py;
- the robot frame vs Njal's iPhone LiDAR: AbsRel after one scale on floor + walls (as token_sweep.py / real_metrics.py)
  and the distance error in cm after the live layer's floor scaling (as distance_eval.py; camera 1.29 m up);
- cross-frame consistency on the lobby walk (scale spread, and depth warped between keyframes with MapAnything's poses);
- latency on the Mac, every model timed interleaved with MoGe-2 300 in one process (the laptop is busy, so the ratio
  to MoGe in the same round matters more than the milliseconds); peak memory in a fresh process per model.

Setup: README.md, plus `uv pip install --no-deps git+https://github.com/lpiccinelli-eth/UniK3D.git
git+https://github.com/ByteDance-Seed/Depth-Anything-3.git`, `uv pip install ultralytics wandb h5py omegaconf e3nn evo
plyfile typer pillow-heif tables tabulate termcolor`.

usage: new_models.py predict [names] | score | consistency | timing mps|cpu [names] | memory <name> | export <name>
"""
import json, math, os, resource, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # DA3's dependencies load a second libomp next to torch's
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
from PIL import Image

ARGS, sys.argv = sys.argv[1:], ["x"]
import bench  # noqa: E402  (also puts the repo's src/ on sys.path)
from r1ai.recon.geometry import Rectifier, make_pinhole, r1_fisheye, rectify_maps  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "out" / "new"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 518, 336


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


def sample(img, maps):
    """Bilinear sample of a float (h, w, c) map at the rectifier's (u, v) (geometry.remap's pixel convention)."""
    import cv2
    u, v, ok = maps
    out = cv2.remap(np.ascontiguousarray(img, np.float32), (u - 0.5).astype(np.float32), (v - 0.5).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    out = out.reshape(H, W, -1)
    out[~ok] = np.nan
    return out


# -- models: each takes a view dict {rect, raw, maps, f} (or a list of them for multi-view) -> z-depth (336, 518) ----------
class Moge300:
    """The live layer's own Depth('moge'): MoGe-2 ViT-S, 300 tokens, FOV 110 given."""

    def __init__(self, dev):
        from r1ai.recon.live import Depth
        self.m = Depth("moge", device=dev)

    def __call__(self, v):
        return self.m(v["rect"])


class UniK3D:
    """mode: 'rect' (pinhole camera given), 'raw' (fisheye frame, our equidistant lens given as Fisheye624 with zero
    distortion), 'raw_nocam' (fisheye frame, camera left to the model). The raw outputs are camera-frame points; source
    and rectified camera share the 20 deg pitch, so z in the fisheye frame is z in the rectified frame: sample it."""

    def __init__(self, dev, mode="rect", level=0, size="s", pixels=None):
        from unik3d.models import UniK3D as M
        self.m = M.from_pretrained(f"lpiccinelli/unik3d-vit{size}").to(dev).eval()
        self.m.resolution_level = level  # 0 = its lowest trained resolution: 200-240k pixels into the network
        if pixels:  # below the trained range (200k-600k), for a speed point near MoGe-2 300 tokens' ~60k
            self.m.shape_constraints = {**self.m.shape_constraints, "pixels_min": pixels, "pixels_max": pixels * 1.1}
        self.mode, self.dev = mode, dev

    def __call__(self, v):
        from unik3d.utils.camera import Fisheye624, Pinhole
        if self.mode == "rect":
            f = v["f"]
            cam = Pinhole(params=torch.tensor([f, f, W / 2, H / 2], dtype=torch.float32))
            with torch.no_grad():
                o = self.m.infer(torch.from_numpy(v["rect"]).permute(2, 0, 1), cam)
            d = o["depth"][0, 0].float().cpu().numpy()
            return d
        raw = v["raw"]
        h, w = raw.shape[:2]
        cam = None
        if self.mode == "raw":
            fm = r1_fisheye(w, h)
            cam = Fisheye624(params=torch.tensor([fm.f, fm.f, fm.cx, fm.cy] + [0.0] * 12, dtype=torch.float32))
        with torch.no_grad():
            o = self.m.infer(torch.from_numpy(raw).permute(2, 0, 1), cam)
        pts = o["points"][0].permute(1, 2, 0).float().cpu().numpy()
        z = sample(pts[..., 2:3], v["maps"])[..., 0]
        return z


class Yolo:
    """YOLO26-depth: the predictor stretches the frame to imgsz x imgsz (as trained) and resizes the output back."""

    def __init__(self, dev, size="n", imgsz=768, pad=False):
        from ultralytics import YOLO
        self.m = YOLO(str(ROOT / f"yolo26{size}-depth.pt"))
        self.imgsz, self.dev, self.pad = imgsz, dev, pad

    def __call__(self, v):
        img = np.ascontiguousarray(v["rect"][..., ::-1])
        if self.pad:  # keep the aspect ratio: pad the frame to a square (edge rows repeated), crop the depth back
            h, w = img.shape[:2]
            top = (w - h) // 2
            img = np.pad(img, ((top, w - h - top), (0, 0), (0, 0)), mode="edge")
        r = self.m.predict(img, imgsz=self.imgsz, device=self.dev, verbose=False)[0]
        d = r.depth.data.float().cpu().numpy()
        if self.pad:
            import cv2
            d = cv2.resize(d, (w, w), interpolation=cv2.INTER_LINEAR)[top:top + h]
        return d


class DA3:
    """Depth Anything 3 Small. One view, or a causal window: the newest keyframe plus the previous ones; only the
    newest frame's depth is kept (what the live worker would do). No poses are given (the robot has no odometry),
    and DA3 only uses intrinsics together with poses, so it estimates its own camera. Its depth is relative."""

    def __init__(self, dev, res=504, repo="DA3-SMALL", metric=False):
        from depth_anything_3.api import DepthAnything3
        self.m = DepthAnything3.from_pretrained(f"depth-anything/{repo}").to(dev).eval()
        self.res, self.metric = res, metric

    def __call__(self, v):
        views = v if isinstance(v, list) else [v]
        p = self.m.inference([x["rect"] for x in views], process_res=self.res)
        d = np.asarray(p.depth[-1], np.float32)
        if self.metric:  # DA3METRIC: metres = output * focal (px, at the processed size) / 300
            d = d * (views[-1]["f"] * d.shape[1] / W) / 300.0
        d = torch.from_numpy(d)[None, None]
        return torch.nn.functional.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()

    def all(self, views):
        p = self.m.inference([x["rect"] for x in views], process_res=self.res)
        d = torch.from_numpy(np.asarray(p.depth, np.float32))[:, None]
        return torch.nn.functional.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)[:, 0].numpy()


class DP2:
    """Depth Pro 2 (Apple, 2026-11-19; arXiv 2611.26603), metric z-depth with our focal given (its FOV estimator skipped).

    scale=1: on the live layer's 518 x 336 rectified view. scale=2: re-rectified from the raw fisheye frame at 1036 x 672
    (same 110 deg, focal x2; the README warns small inputs lose detail and can shift the scale), depth averaged back
    down 2 x 2. stream=True: unbuffered streaming (each frame attends the `window - 1` frames before it through a
    KV cache), the README's mode for a live camera; call reset() between videos. Setup: vendor/ml-depth-pro-2,
    `uv pip install --no-deps -e vendor/ml-depth-pro-2` plus av, pillow-heif, matplotlib. Weights: Apple research-only
    licence (non-commercial)."""

    def __init__(self, dev, size="s", scale=1, precision=None, stream=False, window=16):
        from depth_pro_2 import create_model_and_transforms
        self.m, self.tf = create_model_and_transforms(f"depthpro2-{size}", device=dev, precision=precision)
        self.scale, self.stream_on, self.window, self.s = scale, stream, window, None
        self._rect = {}

    def reset(self):
        self.s = None

    def _input(self, v):
        if self.scale == 1:
            return v["rect"], v["f"]
        raw = v["raw"]
        h, w = raw.shape[:2]
        if (w, h) not in self._rect:
            self._rect[(w, h)] = Rectifier(r1_fisheye(w, h), W * self.scale, H * self.scale, 110.0)
        r = self._rect[(w, h)]
        img, _ = r(raw)
        return img, r.pinhole.f

    def __call__(self, v):
        img, f = self._input(v)
        x = self.tf(img)
        if self.stream_on:
            if self.s is None:
                self.s = self.m.stream(window=self.window, f_px=f, mode="unbuffered")
            out = self.s.step(x)
            d = out[-1]["depth"]
        else:
            d = self.m.infer(x, f_px=f)["depth"]
        d = d.float()
        if self.scale > 1:
            d = torch.nn.functional.avg_pool2d(d[None, None], self.scale)[0, 0]
        d = d.cpu().numpy()
        d[~np.isfinite(d)] = np.nan
        return d


class DP2CoreML:
    """Depth Pro 2 through Core ML (Apple's own export, vendor/ml-depth-pro-2/demo/export: float16, the residual stream
    and attention logits scaled to stay in fp16 range). Packages in out/coreml/depthpro2-<size>_<H>x<W>_w<window>
    .mlpackage, made by `python -m demo.export stream -m depthpro2-<size> -w <window> -s 352x544 -o out/coreml`
    (sizes must be multiples of 32: the 518 x 336 view is edge-padded to 544 x 352, as PyTorch pads it internally,
    and the output cropped back). window > 1 keeps the earlier frames in Core ML state (one state per video: reset()).
    units: 'gpu' (CPU_AND_GPU, the demo's default), 'ane' (CPU_AND_NE), 'all'. Metres = f / (518 * inverse depth), the
    unpadded width, as DepthPro2.infer does."""

    def __init__(self, dev, size="s", window=1, units="gpu", hw=(352, 544)):
        import coremltools as ct
        cu = {"gpu": ct.ComputeUnit.CPU_AND_GPU, "ane": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL}[units]
        pkg = ROOT / "out" / "coreml" / f"depthpro2-{size}_{hw[0]}x{hw[1]}_w{window}.mlpackage"
        self.m = ct.models.MLModel(str(pkg), compute_units=cu)
        self.hw, self.window, self.state = hw, window, None

    def reset(self):
        self.state = None

    def __call__(self, v):
        img = v["rect"]
        h, w = img.shape[:2]
        x = np.pad(img, ((0, self.hw[0] - h), (0, self.hw[1] - w), (0, 0)), mode="edge")
        x = (x.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).astype(np.float16)
        if self.window > 1:
            if self.state is None:
                self.state = self.m.make_state()
            o = self.m.predict({"frame": x}, state=self.state)
        else:
            o = self.m.predict({"frame": x})
        inv = np.asarray(o["inverse_depth"], np.float32).reshape(self.hw)[:h, :w]
        with np.errstate(divide="ignore"):
            d = v["f"] / (w * inv)
        d[~np.isfinite(d) | (inv <= 0)] = np.nan
        return d


MODELS = {
    **{f"dp2cml_{z}_w{k}_{u}": (DP2CoreML, {"size": z, "window": k, "units": u}) for z in "sb" for k in (1, 4)
       for u in ("gpu", "ane")},
    "dp2_s_stream4": (DP2, {"size": "s", "stream": True, "window": 4}),
    "dp2_b_stream4": (DP2, {"size": "b", "stream": True, "window": 4}),
    **{f"dp2_{z}": (DP2, {"size": z}) for z in "sblh"},
    **{f"dp2_{z}_2x": (DP2, {"size": z, "scale": 2}) for z in "sblh"},
    "dp2_s_fp32": (DP2, {"size": "s", "precision": torch.float32}),
    "dp2_h_fp32": (DP2, {"size": "h", "precision": torch.float32}),
    "dp2_s_stream": (DP2, {"size": "s", "stream": True}),
    "dp2_b_stream": (DP2, {"size": "b", "stream": True}),
    "moge300": (Moge300, {}),
    "unik3d_s_rect": (UniK3D, {"mode": "rect"}),
    "unik3d_s_rect_100k": (UniK3D, {"mode": "rect", "pixels": 100_000}),
    "unik3d_s_raw": (UniK3D, {"mode": "raw"}),
    "unik3d_s_raw_nocam": (UniK3D, {"mode": "raw_nocam"}),
    "yolo26n_384": (Yolo, {"size": "n", "imgsz": 384}),
    "yolo26n_640": (Yolo, {"size": "n", "imgsz": 640}),
    "yolo26n_768": (Yolo, {"size": "n", "imgsz": 768}),
    "yolo26n_512_pad": (Yolo, {"size": "n", "imgsz": 512, "pad": True}),
    "yolo26n_640_pad": (Yolo, {"size": "n", "imgsz": 640, "pad": True}),
    "yolo26n_512": (Yolo, {"size": "n", "imgsz": 512}),
    "yolo26s_768": (Yolo, {"size": "s", "imgsz": 768}),
    **{f"yolo26{z}_{i}": (Yolo, {"size": z, "imgsz": i}) for z in "smlx" for i in (512, 768) if (z, i) != ("s", 768)},
    "da3s_504": (DA3, {"res": 504}),
    "da3s_336": (DA3, {"res": 336}),
    "da3b_504": (DA3, {"res": 504, "repo": "DA3-BASE"}),
    "da3l_504": (DA3, {"res": 504, "repo": "DA3-LARGE-1.1"}),
    "da3mono_l_504": (DA3, {"res": 504, "repo": "DA3MONO-LARGE"}),
    "da3metric_l_504": (DA3, {"res": 504, "repo": "DA3METRIC-LARGE", "metric": True}),
    "da3metric_l_336": (DA3, {"res": 336, "repo": "DA3METRIC-LARGE", "metric": True}),
}
WINDOWS = {"da3s_mv4": 4, "da3s_mv8": 8}  # causal multi-view windows on DA3 Small 504 (lobby walk only)
LABELS = {"moge300": "MoGe-2 ViT-S 300 tokens (live)", "unik3d_s_rect": "UniK3D ViT-S, rectified + pinhole",
          "unik3d_s_rect_100k": "UniK3D ViT-S, rectified, 100k px",
          "unik3d_s_raw": "UniK3D ViT-S, raw fisheye + our lens", "unik3d_s_raw_nocam": "UniK3D ViT-S, raw fisheye, no camera",
          "yolo26n_768": "YOLO26n-depth 768", "yolo26n_384": "YOLO26n-depth 384", "yolo26n_640": "YOLO26n-depth 640", "yolo26n_512_pad": "YOLO26n-depth 512, padded square",
          "yolo26n_640_pad": "YOLO26n-depth 640, padded square", "yolo26n_512": "YOLO26n-depth 512", "yolo26s_768": "YOLO26s-depth 768",
          **{f"yolo26{z}_{i}": f"YOLO26{z}-depth {i}" for z in "smlx" for i in (512, 768)},
          "da3s_504": "DA3 Small, 1 view, 504", "da3s_336": "DA3 Small, 1 view, 336",
          "da3b_504": "DA3 Base, 1 view, 504", "da3l_504": "DA3 Large 1.1, 1 view, 504",
          "da3mono_l_504": "DA3 Mono Large, 504", "da3metric_l_504": "DA3 Metric Large, 504", "da3metric_l_336": "DA3 Metric Large, 336",
          "da3s_mv4": "DA3 Small, 4-keyframe window", "da3s_mv8": "DA3 Small, 8-keyframe window",
          **{f"dp2_{z}": f"Depth Pro 2 {Z}, 518 x 336" for z, Z in zip("sblh", ["S", "B", "L", "H+"])},
          **{f"dp2_{z}_2x": f"Depth Pro 2 {Z}, 1036 x 672" for z, Z in zip("sblh", ["S", "B", "L", "H+"])},
          "dp2_s_fp32": "Depth Pro 2 S, fp32", "dp2_h_fp32": "Depth Pro 2 H+, fp32",
          "dp2_s_stream": "Depth Pro 2 S, streaming 16", "dp2_b_stream": "Depth Pro 2 B, streaming 16"}


def make(name, dev):
    cls, kw = MODELS[name]
    return cls(dev, **kw)


# -- data ------------------------------------------------------------------------------------------------------------
def lobby_views():
    frames, pin = bench.load_frames()
    maps = rectify_maps(r1_fisheye(800, 450), pin)
    for f in frames:
        f["raw"] = np.asarray(Image.open(bench.SESSION / "frames" / f["name"]).convert("RGB"))
        f["maps"], f["f"], f["rect"] = maps, pin.f, f["rgb"]
    return frames, pin


def lidar_view():
    raw = np.asarray(Image.open(ROOT / "robot/run2/frame.jpg").convert("RGB"))
    rect = Rectifier(r1_fisheye(1280, 720), W, H)
    r, ok = rect(raw)
    stored = np.asarray(Image.open(ROOT / "lidar/real_rect.jpg").convert("RGB"))  # what the earlier models saw
    pin = make_pinhole(W, H, 110.0, r1_fisheye(1280, 720))
    return {"name": "lidar", "rect": stored, "rect_check": r, "valid": stored.sum(-1) > 0, "raw": raw,
            "maps": rectify_maps(r1_fisheye(1280, 720), pin), "f": pin.f}


def path(name, frame):
    return OUT / name / f"{frame}.npy"


# -- predict ---------------------------------------------------------------------------------------------------------
def predict(names):
    frames, _ = lobby_views()
    lv = lidar_view()
    print("stored lidar rect vs fresh rectification, mean abs px diff:", float(np.abs(lv["rect"].astype(int) - lv["rect_check"]).mean()))
    dev = "mps"
    for name in names:
        (OUT / name).mkdir(exist_ok=True)
        if name in WINDOWS:
            m = DA3(dev, 504)
            k = WINDOWS[name]
            for j, f in enumerate(frames):
                np.save(path(name, f["name"]), m(frames[max(0, j - k + 1): j + 1]).astype(np.float32))
            # joint windows too: every frame's depth from the same call (for consistency within one window)
            joint = {}
            for s in range(0, len(frames), k):
                win = list(range(s, min(len(frames), s + k)))
                if len(win) < 2:
                    win = list(range(len(frames) - k, len(frames)))
                for i, d in zip(win, m.all([frames[i] for i in win])):
                    joint.setdefault(i, d)
            np.savez_compressed(OUT / name / "joint.npz", **{frames[i]["name"]: joint[i].astype(np.float32) for i in joint})
            print(name, "done", flush=True)
            continue
        m = make(name, dev)
        np.save(path(name, "lidar"), m(lv).astype(np.float32))
        for f in frames:
            np.save(path(name, f["name"]), m(f).astype(np.float32))
        print(name, "done", flush=True)
        del m
        torch.mps.empty_cache()


# -- score -----------------------------------------------------------------------------------------------------------
def lidar_score(d, lid, m):
    """real_metrics.score: AbsRel after one scale (median ratio), delta<1.25, raw ratio to the LiDAR."""
    p, r = d[m], lid[m]
    ratio = float(np.median(p / r))
    q = p / ratio
    return {"absrel_shape": round(float(np.mean(np.abs(q - r) / r)), 4), "delta1": round(float(np.mean(np.maximum(q / r, r / q) < 1.25)), 4),
            "scale_ratio": round(ratio, 3), "pixels": int(m.sum())}


def score():
    frames, pin = lobby_views()
    lv = lidar_view()
    lid = np.load(ROOT / "lidar/real/lidar_depth.npy").astype(np.float64)
    reg = np.asarray(Image.open(ROOT / "lidar/real/regions.png").convert("RGB")).astype(int)
    floor = np.abs(reg - [80, 130, 220]).sum(-1) < 30
    wall = np.abs(reg - [90, 190, 110]).sum(-1) < 30
    ok_lid = np.isfinite(lid) & (lid > 0.2) & (lid < 8)
    dpin = make_pinhole(W, H, 110.0, r1_fisheye(1280, 720)); dpin.height_m = 1.29
    seen = np.isfinite(lid) & (lid > 0.3) & (lid < 5) & lv["valid"]
    res = {}
    for name in [*MODELS, *WINDOWS]:
        if not path(name, frames[0]["name"]).exists():  # not predicted in this run
            continue
        r = {"label": LABELS[name]}
        if path(name, "lidar").exists():
            d = np.load(path(name, "lidar")).astype(np.float64)
            fin = np.isfinite(d) & (d > 0)
            # same pixel set for every model: the earlier bench's floor + walls (raw-fisheye runs cover all of them)
            r["lidar"] = {k: lidar_score(d, lid, m & fin & ok_lid) for k, m in
                          (("floor+walls", floor | wall), ("floor", floor), ("walls", wall))}
            r["lidar"]["coverage"] = round(float((fin & (floor | wall) & ok_lid).sum() / ((floor | wall) & ok_lid).sum()), 3)
            ds, info = floor_scale(d, lv["valid"] & fin, dpin, "moge")
            if ds is not None:
                out = {"floor_scale": info.get("scale"), "floor_inliers": info.get("floor_inliers")}
                mm = seen & ~floor & (lid < 3) & np.isfinite(ds)
                e = np.abs(ds[mm] - lid[mm])
                out["obstacles_3m"] = {"median_cm": round(100 * float(np.median(e)), 1), "p90_cm": round(100 * float(np.percentile(e, 90)), 1),
                                       "bias_pct": round(100 * float(np.median(ds[mm] / lid[mm]) - 1), 1)}
                for lo, hi in ((0.3, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)):
                    mm = seen & np.isfinite(ds) & (lid >= lo) & (lid < hi)
                    if mm.sum() > 200:
                        out[f"{lo}-{hi} m median_cm"] = round(100 * float(np.median(np.abs(ds[mm] - lid[mm]))), 1)
                r["distance"] = out
        rng = np.random.default_rng(0)
        fl, sh = [], []
        for f in frames:
            d = np.load(path(name, f["name"])).astype(np.float32)
            fl.append(bench.floor_fit(d, f["valid"], pin, rng))
            sh.append(bench.shape_err(d, f))
        r["lobby"] = bench.summarize(fl, sh, [], 0)
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "label"}), flush=True)
    (OUT / "scores.json").write_text(json.dumps(res, indent=1))


# -- consistency -----------------------------------------------------------------------------------------------------
def warp_err(Di, Dj, Ki, Kj, Ti, Tj, vi, vj):
    """Points of view i (z-depth Di, intrinsics Ki, cam-to-world Ti) seen from view j: median |z_warp - Dj| / Dj and the
    share within 5 %, over pixels that land inside view j (nearest pixel). Medians, so occlusions don't dominate."""
    v, u = np.nonzero(vi & np.isfinite(Di) & (Di > 0.2) & (Di < 8))
    z = Di[v, u]
    P = np.stack([(u + 0.5 - Ki[0, 2]) / Ki[0, 0] * z, (v + 0.5 - Ki[1, 2]) / Ki[1, 1] * z, z], 1)
    T = np.linalg.inv(Tj) @ Ti
    Q = P @ T[:3, :3].T + T[:3, 3]
    ok = Q[:, 2] > 0.1
    uj = np.floor(Kj[0, 0] * Q[:, 0] / Q[:, 2] + Kj[0, 2]).astype(int)
    vj_ = np.floor(Kj[1, 1] * Q[:, 1] / Q[:, 2] + Kj[1, 2]).astype(int)
    ok &= (uj >= 0) & (uj < W) & (vj_ >= 0) & (vj_ < H)
    uj, vj_, zq = uj[ok], vj_[ok], Q[ok, 2]
    dj = Dj[vj_, uj]
    k = vj[vj_, uj] & np.isfinite(dj) & (dj > 0.2)
    rel = np.abs(zq[k] - dj[k]) / dj[k]
    return float(np.median(rel)), float(np.mean(rel < 0.05)), int(k.sum())


def consistency():
    frames, pin = lobby_views()
    raw = np.load(bench.SESSION / "recon/raw/raw.npz")
    K, T = raw["K"].astype(np.float64), raw["cams2world"].astype(np.float64)
    pairs = [(i, i + 1) for i in range(len(frames) - 1)] + [(i, i + 2) for i in range(len(frames) - 2)]

    def run(D, valid):
        errs = [warp_err(D[i], D[j], K[i], K[j], T[i], T[j], valid[i], valid[j]) for i, j in pairs]
        errs += [warp_err(D[j], D[i], K[j], K[i], T[j], T[i], valid[j], valid[i]) for i, j in pairs]
        return {"warp_median_rel": round(float(np.median([e[0] for e in errs])), 4), "warp_within_5pct": round(float(np.median([e[1] for e in errs])), 3)}

    refv = [f["valid"] & f["ref_ok"] for f in frames]
    res = {"mapanything_self": run([f["ref"].astype(np.float64) for f in frames], refv)}
    print("mapanything_self", res["mapanything_self"], flush=True)
    dpin = make_pinhole(W, H, 110.0, r1_fisheye(800, 450))
    valid = [f["valid"] for f in frames]
    for name in [*MODELS, *WINDOWS]:
        if not path(name, frames[0]["name"]).exists():
            continue
        D = [np.load(path(name, f["name"])).astype(np.float64) for f in frames]
        s = np.array([bench.shape_err(d, f)[3] for d, f in zip(D, frames)])  # per-frame median(ref / pred)
        r = {"label": LABELS[name], "scale_cv": round(float(s.std() / s.mean()), 4)}
        g = float(np.median(s))
        r["global_scale"] = run([d * g for d in D], valid)
        # what the map sees: the live layer's per-frame floor scaling, then one factor into MapAnything's units
        Df = []
        for d, f in zip(D, frames):
            ds, _ = floor_scale(d, f["valid"] & np.isfinite(d), dpin, "moge")
            Df.append(ds if ds is not None else np.full_like(d, np.nan))
        sf = np.array([bench.shape_err(d, f)[3] for d, f in zip(Df, frames)])
        r["floor_scale_cv"] = round(float(np.nanstd(sf) / np.nanmean(sf)), 4)
        r["floor_scaled"] = run([d * float(np.nanmedian(sf)) for d in Df], valid)
        if name in WINDOWS:
            J = np.load(OUT / name / "joint.npz")
            Dj = [J[f["name"]].astype(np.float64) for f in frames]
            sj = np.array([bench.shape_err(d, f)[3] for d, f in zip(Dj, frames)])
            k = WINDOWS[name]
            win = [i // k for i in range(len(frames))]
            # scale spread inside each joint window (one call shares one scale), averaged over windows
            cvs = [sj[[i for i in range(len(frames)) if win[i] == w]] for w in set(win)]
            r["joint_window_scale_cv"] = round(float(np.mean([c.std() / c.mean() for c in cvs if len(c) > 1])), 4)
            r["joint_global_scale"] = run([d * float(np.median(sj)) for d in Dj], valid)
        res[name] = r
        print(name, json.dumps(r), flush=True)
    (OUT / "consistency.json").write_text(json.dumps(res, indent=1))


# -- timing / memory -------------------------------------------------------------------------------------------------
def timing(dev, names):
    frames, _ = lobby_views()
    if dev == "cpu":
        torch.set_num_threads(4)
    names = names or [*MODELS, *WINDOWS]
    ms = {}
    for n in names:
        if n == "moge300" or n in WINDOWS:
            continue
        ms[n] = make(n, dev)
    ms["moge300"] = make("moge300", dev)
    da3 = ms.get("da3s_504") or (DA3(dev, 504) if any(n in WINDOWS for n in names) else None)
    calls = {n: (lambda i, m=m: m(frames[i % len(frames)])) for n, m in ms.items()}
    for n in names:
        if n in WINDOWS:
            calls[n] = lambda i, k=WINDOWS[n]: da3([frames[(i + q) % len(frames)] for q in range(k)])
    if dev == "cpu":
        torch.set_num_threads(4)
    rounds, warm = (23, 3) if dev == "mps" else (22, 2)
    t = {n: [] for n in calls}
    for r in range(rounds):
        for n, c in calls.items():
            t0 = time.perf_counter()
            c(r)
            sync(dev)
            if r >= warm:
                t[n].append(time.perf_counter() - t0)
        print("round", r, {n: round(1000 * v[-1]) for n, v in t.items() if v}, flush=True)
    base = np.array(t["moge300"])
    res = {n: {"ms_median": round(1000 * float(np.median(v)), 1), "ms_p90": round(1000 * float(np.percentile(v, 90)), 1),
               "ratio_to_moge300": round(float(np.median(np.array(v) / base)), 2), "n": len(v)} for n, v in t.items()}
    res["_load"] = os.getloadavg()
    print(json.dumps(res, indent=1))
    (OUT / f"timing_{dev}.json").write_text(json.dumps(res, indent=1))


def memory(name):
    frames, _ = lobby_views()
    dev = "mps"
    peak = 0
    if name in WINDOWS:
        m = DA3(dev, 504)
        call = lambda i: m([frames[(i + q) % len(frames)] for q in range(WINDOWS[name])])
    else:
        m = make(name, dev)
        call = lambda i: m(frames[i % len(frames)])
    for i in range(5):
        call(i)
        sync(dev)
        peak = max(peak, torch.mps.driver_allocated_memory())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    params = None
    mod = getattr(m, "m", None)
    for cand in (mod, getattr(mod, "m", None), getattr(mod, "model", None), getattr(getattr(mod, "m", None), "model", None)):
        if isinstance(cand, torch.nn.Module):
            params = sum(p.numel() for p in cand.parameters())
            break
    r = {"peak_rss_mb": round(rss / 2**20), "peak_mps_driver_mb": round(peak / 2**20), "params_m": round(params / 1e6, 1) if params else None}
    print(json.dumps({name: r}))
    p = OUT / "memory.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old[name] = r
    p.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    cmd = ARGS[0]
    if cmd == "predict":
        predict(ARGS[1:] or [*MODELS, *WINDOWS])
    elif cmd == "score":
        score()
    elif cmd == "consistency":
        consistency()
    elif cmd == "timing":
        timing(ARGS[1], ARGS[2:])
    elif cmd == "memory":
        memory(ARGS[1])
