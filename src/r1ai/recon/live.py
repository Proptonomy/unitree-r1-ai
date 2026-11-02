"""Rough live 3D on the laptop: monocular depth per keyframe, placed with the keyframe's dead-reckoned pose.

    uv run --extra depth python -m r1ai.recon.live ~/.r1ai/sessions/<session> [--follow] [--voxel 0.05]

For every keyframe in poses.jsonl (and, with --follow, every new one as it is written):
1. decode the keyframe at half size (1280 x 720 JPEG -> 640 x 360, load_frame) and rectify the fisheye frame to a
   518 x 336 pinhole, 110 degrees wide (geometry.Rectifier; same view as the MapAnything step);
2. depth with Depth Anything V2 Small, metric indoor variant (depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf;
   the upstream checkpoint Depth-Anything-V2-Metric-Hypersim-Small is Apache-2.0 like every V2 *Small*; the Base and
   Large weights are CC-BY-NC and are not used). --model relative uses depth-anything/Depth-Anything-V2-Small-hf
   (Apache-2.0, affine-invariant disparity) instead;
3. floor-anchored scale: upright, the camera is 1.05 m above a flat floor and pitched 20 degrees down; a keyframe that
   carries the robot's roll, pitch and body height is tilted and lowered by how far they differ from the session's
   upright frames (geometry.keyframe_c2w), so a crouch or a lean is placed as one. Then every floor pixel's true
   depth is known; the median ratio over rays at least 30 degrees below the horizontal that meet the floor within 4 m
   rescales the prediction (metric model) or fits disparity = a / depth + b (relative model);
4. drop flying pixels at depth edges and anything beyond --max-range, back-project, move into the map frame with the
   keyframe pose, and keep only points that land in a voxel nobody has filled yet (global voxel downsampling);
5. append those points as live/chunks/<i>.bin (geometry.pack_points), save the scaled depth map as live/depth/<i>.png
   (Turbo on log depth, 0.4-8 m; /map3d shows it under the keyframe photo) and update live/status.json;
6. also fuse the depth into log-odds voxels with free-space carving (FusedMap) and rewrite live/fused.bin: the clean,
   bounded map the viewer's 3rd-person view shows. Each fused frame's floor plane is compared with the down of its
   pose (the gravity check, status.json "gravity", shown on /map3d): a bent map shows up there before it looks bad. Keyframes from (almost) the same spot are skipped (moved_enough):
   standing still adds no new view, only noise.

It is rough: one view per point, dead-reckoned poses that drift 10-30 %, a network that guesses scale from
appearance (glass and mirrors come out as surfaces or holes). It runs as its own process at low priority
(os.nice), so it never competes with the bridge's control loop for the GIL; on Apple Silicon it uses MPS.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from .geometry import (Pinhole, Rectifier, below_horizon, camera_to_map, floor_depth, keyframe_c2w, keyframe_tilt, pack_points,
                       transform, unpack_points, voxel_keys)
from .session import Session

MODELS = {
    "hybrid": "yolo26n-depth.pt + Ruicheng/moge-2-vits-normal",
    "yolo": "yolo26n-depth.pt",
    "metric": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "relative": "depth-anything/Depth-Anything-V2-Small-hf",
    "moge": "Ruicheng/moge-2-vits-normal",
}
LICENCES = {"hybrid": "AGPL-3.0 + Apache-2.0", "yolo": "AGPL-3.0", "metric": "Apache-2.0", "relative": "Apache-2.0", "moge": "Apache-2.0"}
# The live map scales YOLO26-depth with a power law on the floor (floor_scale power=True): in the simulator its floors bend
# (fitted exponent 0.72; the gravity check's median floor tilt 10.3 -> 2.1 degrees on a 288-keyframe walk), on the real
# LiDAR frame the fit stays near 1 (1.05; obstacle error within 3 m 15.5 -> 14.7 cm), so it costs nothing where YOLO is
# straight. The obstacle path (obstacle.py) keeps the single scale.
POWER_KINDS = ("yolo",)
POWER_EXP = (0.7, 1.4)
SCALED = ("metric", "moge", "yolo")  # depth up to one scale (fitted on the floor); "relative" is inverse depth
# YOLO26n-depth at 512 (the live default, docs/depth-models.md 2026-10-31): 14 ms on the Mac GPU against MoGe-2's 44, 89 ms
# on the CPU against 413, 21 cm median distance error to obstacles within 3 m after floor scaling (MoGe 18 cm); its scene
# shape is about twice as rough (bent floors), so MoGe stays the choice for a tidy offline map. Stretched to a square, as
# it was trained: padding to keep the aspect ratio is clearly worse.
YOLO_IMGSZ = 512
# hybrid: YOLO26n on every keyframe (the 3D view, obstacles, the depth thumbnail) and MoGe-2 on every PLAN_EVERY-th one
# into a second grid that only draws the floor plan, whose straight walls need MoGe's truer shape
PLAN_EVERY = 3
MODEL_DIR = Path.home() / ".cache" / "r1ai" / "models"
W, H = 518, 336
# MoGe-2 ViT-S token count. 300 is the measured sweet spot (tools/depth_bench, docs/depth-models.md): 55 ms on an M1 Max
# against 73 ms at 600, with the best scores against MapAnything (3.0 %) and the iPhone LiDAR (3.7 %) and 15-18 cm
# median distance error to obstacles within 3 m after floor scaling. 150 tokens falls apart (6.4 % against the LiDAR).
MOGE_TOKENS = 300
FLOOR_MAX_M = 4.0
TILT_REF_FRAMES = 10  # keyframes before the session's upright reference (keyframe_tilt) is settled
# the fused map, top-down and status are rewritten at most this often (seconds) while keyframes arrive
OUT_EVERY_S = 1.0


def _line(x: np.ndarray, y: np.ndarray, flat_slope: float = 0.0) -> Tuple[float, float]:
    """Least-squares y = slope * x + b; flat_slope when x doesn't vary (all the floor at one distance)."""
    xm, ym = float(x.mean()), float(y.mean())
    dx = x - xm
    vx = float(np.dot(dx, dx))
    if vx < 1e-9 * len(x):
        return flat_slope, ym - flat_slope * xm
    slope = float(np.dot(dx, y - ym)) / vx
    return slope, ym - slope * xm


def floor_scale(pred: np.ndarray, valid: np.ndarray, pin: Pinhole, kind: str,
                c2w: Optional[np.ndarray] = None, power: bool = False) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Metric depth from the prediction using the floor: rays at least 30 degrees below the horizontal, for the upright
    camera or the keyframe's own pose (c2w, keyframe_c2w).

    Returns (depth or None when the floor isn't visible enough, info). For the metric model: depth = s * pred with
    s = median(true / pred) over floor pixels, then the inlier share (within 15 %) says whether that was really floor.
    For the relative model: least squares of disparity = a / depth + b on the floor pixels, trimmed once. power: depth =
    s * pred ** a instead (both fitted in log space on the floor, trimmed once, a within POWER_EXP)."""
    fd = floor_depth(pin, c2w)
    region = valid & below_horizon(pin, c2w) & np.isfinite(fd) & (fd < FLOOR_MAX_M) & np.isfinite(pred) & (pred > 0)
    n = int(region.sum())
    if n < 200:
        return None, {"floor_px": n}
    truth, p = fd[region], pred[region]
    if power and kind in SCALED:
        # log(depth) = a * log(pred) + log(s): YOLO26-depth's raw output isn't proportional to depth (its floors bend), so
        # a power law, fitted on the floor and trimmed once, with the exponent kept in a sane range
        lx, ly = np.log(p.astype(np.float64)), np.log(truth.astype(np.float64))
        a, b = _line(lx, ly, 1.0)
        res = np.abs(a * lx + b - ly)
        keep = res <= np.percentile(res, 70)
        a, _ = _line(lx[keep], ly[keep], 1.0)
        a = float(np.clip(a, *POWER_EXP))
        b = float(np.median(ly - a * lx))
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.exp(b) * np.power(np.maximum(pred, 1e-6), a)
        inl = float(np.mean(np.abs(depth[region] / truth - 1) < 0.15))
        return depth, {"scale": round(float(np.exp(b)), 3), "exp": round(a, 3), "floor_inliers": round(inl, 2), "floor_px": n}
    if kind in SCALED:
        s = float(np.median(truth / p))
        inl = float(np.mean(np.abs(p * s / truth - 1) < 0.15))
        return pred * s, {"scale": round(s, 3), "floor_inliers": round(inl, 2), "floor_px": n}
    x, y = (1.0 / truth).astype(np.float64), p.astype(np.float64)

    def _fit_line(xv: np.ndarray, yv: np.ndarray) -> Tuple[float, float]:
        xm, ym = float(xv.mean()), float(yv.mean())
        dx = xv - xm
        vx = float(np.dot(dx, dx))
        if vx < 1e-12:
            return 0.0, ym
        slope = float(np.dot(dx, yv - ym)) / vx
        return slope, ym - slope * xm

    a, b = _fit_line(x, y)
    res = np.abs(a * x + b - y)
    keep = res <= np.percentile(res, 70)
    a, b = _fit_line(x[keep], y[keep])
    if a <= 0:
        return None, {"floor_px": n, "fit": "failed"}
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(pred - b > 1e-6, a / (pred - b), np.inf)
    inl = float(np.mean(np.abs(depth[region] / truth - 1) < 0.15))
    return depth, {"a": round(float(a), 4), "b": round(float(b), 4), "floor_inliers": round(inl, 2), "floor_px": n}


def edge_mask(depth: np.ndarray, rel: float = 0.08) -> np.ndarray:
    """True where depth is smooth; flying pixels sit on jumps between neighbours."""
    d = np.where(np.isfinite(depth), depth, 1e6)
    jump = np.zeros_like(d, dtype=bool)
    for axis in (0, 1):
        g = np.abs(np.diff(d, axis=axis)) / np.maximum(d.take(range(d.shape[axis] - 1), axis=axis), 1e-3)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (0, 1)
        g1 = np.pad(g, pad)
        pad[axis] = (1, 0)
        g2 = np.pad(g, pad)
        jump |= (g1 > rel) | (g2 > rel)
    return ~jump


def edge_mask_sub(depth: np.ndarray, stride: int, rel: float = 0.08) -> np.ndarray:
    """edge_mask(depth, rel)[::stride, ::stride] without testing the pixels in between: each kept pixel against its
    full-size neighbours above, below, left and right."""
    d = np.where(np.isfinite(depth), depth, 1e6)
    c = d[::stride, ::stride]
    jump = np.zeros(c.shape, bool)
    for axis in (0, 1):
        n = d.shape[axis]
        idx = np.arange(0, n, stride)
        nxt = np.take(d, np.minimum(idx + 1, n - 1), axis=axis)  # the last pixel compares with itself: no jump
        prv = np.take(d, np.maximum(idx - 1, 0), axis=axis)
        sl = (slice(None), slice(None, None, stride)) if axis == 0 else (slice(None, None, stride), slice(None))
        nxt, prv = nxt[sl], prv[sl]
        jump |= (np.abs(nxt - c) / np.maximum(c, 1e-3) > rel) | (np.abs(c - prv) / np.maximum(prv, 1e-3) > rel)
    return ~jump


def frame_points(rgb: np.ndarray, valid: np.ndarray, pred: np.ndarray, pin: Pinhole, kind: str, pose: Dict[str, float],
                 max_range: float = 6.0, stride: int = 2, out: Optional[Dict[str, Any]] = None,
                 c2w: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Points of one keyframe in the map frame. Pass `out` (a dict) to also get the metric depth map back as out["depth"].
    c2w: the keyframe's camera pose (keyframe_c2w, with its tilt and height); default upright at pose x, y, yaw."""
    if c2w is None:
        c2w = camera_to_map(pose["x"], pose["y"], pose["yaw"], pin.pitch_deg, pin.height_m)
    depth, info = floor_scale(pred, valid, pin, kind, c2w, power=kind in POWER_KINDS)
    if depth is None:
        if kind not in SCALED:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), info
        depth, info["scale"] = pred, 1.0  # metric model as-is when the floor isn't in view
    if out is not None:
        out["depth"] = depth
    # every stride-th pixel only, picked before any per-pixel work (the edge test still looks at full-size neighbours)
    d = depth[::stride, ::stride]
    keep = valid[::stride, ::stride] & np.isfinite(d) & (d > 0.2) & (d < max_range) & edge_mask_sub(depth, stride)
    pts_c = pin.rays()[::stride, ::stride][keep] * d[keep][:, None]
    pts = transform(c2w, pts_c).astype(np.float32)
    cols = rgb[::stride, ::stride][keep]
    above = pts[:, 2] < 3.0  # nothing above 3 m: ceilings and the sky through glass are mostly wrong
    return pts[above], cols[above], info


class Depth:
    """YOLO26n-depth, Depth Anything V2 Small (metric or relative) or MoGe-2 ViT-S at a fixed 518 x 336."""

    def __init__(self, kind: str = "metric", device: Optional[str] = None, imgsz: int = YOLO_IMGSZ) -> None:
        import torch

        self.torch = torch
        self.kind = kind
        self.imgsz = imgsz  # YOLO's square input
        self.model_id = MODELS[kind]
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        if device == "cpu":
            torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))
        if kind == "yolo":
            from ultralytics import YOLO
            from ultralytics.utils.downloads import attempt_download_asset

            MODEL_DIR.mkdir(parents=True, exist_ok=True)  # first use downloads the weights (12 MB) from Ultralytics' releases
            self.model = YOLO(attempt_download_asset(str(MODEL_DIR / self.model_id)))
            self.ort = _coreml_session(self.model, imgsz) if device == "mps" and os.environ.get("R1AI_YOLO_TORCH") != "1" else None
            self.ort_in = self.ort.get_inputs()[0].name if self.ort is not None else None
            self._up: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        elif kind == "moge":
            from moge.model.v2 import MoGeModel

            self.model = MoGeModel.from_pretrained(self.model_id).to(device).eval()
            # We only use depth. The normal and mask heads cost a quarter of the time (7 ms each of ~56 ms on an M1 Max)
            # and MoGe skips a head that isn't there; this checkpoint's mask is all-valid anyway, so depth is unchanged
            # (tools/depth_bench/profile_moge.py, docs/depth-models.md).
            for head in ("normal_head", "mask_head"):
                if hasattr(self.model, head):
                    delattr(self.model, head)
        else:
            from transformers import AutoModelForDepthEstimation

            self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id).to(device).eval()
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        torch = self.torch
        if self.kind == "yolo" and self.ort is not None:
            import cv2

            n = self.imgsz
            x = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_LINEAR)  # stretched, as predict() does
            x = (x.astype(np.float32) * np.float32(1 / 255)).transpose(2, 0, 1)[None]
            out = np.asarray(self.ort.run(None, {self.ort_in: np.ascontiguousarray(x)})[0], np.float32).reshape(n, n)
            h, w = rgb.shape[:2]
            if (h, w) not in self._up:  # bilinear with align_corners=True, as Ultralytics' postprocess
                gx = np.arange(w, dtype=np.float32) * np.float32((n - 1) / max(w - 1, 1))
                gy = np.arange(h, dtype=np.float32) * np.float32((n - 1) / max(h - 1, 1))
                self._up[(h, w)] = (np.broadcast_to(gx, (h, w)).copy(), np.broadcast_to(gy[:, None], (h, w)).copy())
            mx, my = self._up[(h, w)]
            d = cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            d[~np.isfinite(d) | (d <= 0)] = np.nan
            return d
        if self.kind == "yolo":
            r = self.model.predict(np.ascontiguousarray(rgb[..., ::-1]), imgsz=self.imgsz, device=self.device, verbose=False)[0]
            d = r.depth.data.float().cpu().numpy()
            if d.shape != rgb.shape[:2]:
                import cv2

                d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            d[~np.isfinite(d) | (d <= 0)] = np.nan
            return d
        if self.kind == "moge":
            x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255.0
            with torch.no_grad():
                out = self.model.infer(x, num_tokens=MOGE_TOKENS, fov_x=110.0, use_fp16=(self.device == "cuda"))
            d = out["depth"].float().cpu().numpy()
            d[~np.isfinite(d)] = np.nan
            return d
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = (x - self.mean) / self.std
        with torch.no_grad():
            out = self.model(pixel_values=x).predicted_depth
        if out.shape[-2:] != (rgb.shape[0], rgb.shape[1]):
            out = torch.nn.functional.interpolate(out[:, None], size=rgb.shape[:2], mode="bilinear", align_corners=False)[:, 0]
        return out[0].float().cpu().numpy()


def _coreml_session(model, imgsz: int = YOLO_IMGSZ):
    """YOLO26n-depth as ONNX on Core ML (the Mac's GPU through Apple's own stack): ~8 ms a frame against ~15 ms in PyTorch
    on MPS, same output. Exported once next to the weights (MODEL_DIR/yolo26n-depth-512.onnx). None when ONNX Runtime
    or its Core ML provider is missing, or the export fails: PyTorch then runs it as before."""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if "CoreMLExecutionProvider" not in ort.get_available_providers():
        return None
    onnx_path = MODEL_DIR / ("yolo26n-depth-%d.onnx" % imgsz)
    try:
        if not onnx_path.exists():
            out = Path(model.export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False, verbose=False))
            shutil.move(str(out), onnx_path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(onnx_path), so, providers=[
            ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}), "CPUExecutionProvider"])
    except Exception:  # noqa: BLE001 - any export/runtime trouble: stay on PyTorch
        return None
    return sess


DEPTH_NEAR_M, DEPTH_FAR_M = 0.4, 8.0
_TURBO = np.array([[0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
                   [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
                   [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973]])


# the Turbo polynomial evaluated once for 256 levels: a frame then costs one table lookup instead of six powers and a matmul
_TURBO_LUT = (np.clip(np.stack([np.linspace(0, 1, 256) ** i for i in range(6)], -1) @ _TURBO.T, 0, 1) * 255).astype(np.uint8)


def depth_image(depth: np.ndarray, valid: np.ndarray) -> Image.Image:
    """Metric depth -> Turbo colours on log depth (red 0.4 m, green ~2 m, blue ~4 m, dark 8 m); dark grey where there
    is none. Log keeps a room's 1-5 m apart, which inverse depth squeezes into the dark end."""
    ok = valid & np.isfinite(depth) & (depth > 0)
    d = np.clip(np.where(ok, depth, DEPTH_FAR_M), DEPTH_NEAR_M, DEPTH_FAR_M).astype(np.float32)
    x = 1 - np.log(d * (1 / DEPTH_NEAR_M)) * np.float32(1 / np.log(DEPTH_FAR_M / DEPTH_NEAR_M))
    rgb = _TURBO_LUT[np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)]
    rgb[~ok] = (40, 40, 46)
    return Image.fromarray(rgb)


def load_frame(path: Path, half: bool = True) -> np.ndarray:
    """A keyframe as RGB. half: a 1280 x 720 JPEG is decoded straight to 640 x 360 (DCT scaling, about 4x less work). That
    loses nothing the 518 x 336 rectified view keeps: at its centre it needs 181 px per radian, the half-size fisheye
    still has 251, and towards its edges both sizes are upsampled (docs/depth-models.md, speed)."""
    im = Image.open(path)
    if half and im.format == "JPEG" and im.size[0] >= 1280:
        im.draft("RGB", (im.size[0] // 2, im.size[1] // 2))
    return np.asarray(im.convert("RGB"))


class FusedMap:
    """The live map as log-odds voxels (obstacle.DenseVoxelGrid: 5 cm, free-space carving, heights above the fitted
    floor) plus the last colour seen in each voxel. Every ray lowers the voxels it passes through and raises the one it
    ends in, so depth noise from one frame is carved away by the next instead of piling up. snapshot() writes the
    occupied voxels as live/fused.bin (geometry.pack_points), which the viewer's 3rd-person view replaces wholesale.
    Its size is bounded by the grid (24 x 24 x 3.5 m around the start) and max_points."""

    def __init__(self, session: Session, vox: float = 0.05, lo=(-12.0, -12.0, -0.5), size=(24.0, 24.0, 3.5)) -> None:
        from ..obstacle import DenseVoxelGrid

        self.dir = session.path / "live"
        self.g = DenseVoxelGrid(vox, lo, size)
        self.col = np.zeros(self.g.shape + (3,), np.uint8)
        self.frames = 0
        self.last_floor_deg: Optional[float] = None  # the last frame's floor normal against the pose's down (gravity_summary)
        self.box: Optional[list] = None  # [x0, x1, y0, y1] grid indices any view has touched: snapshots only look there

    def integrate(self, depth: np.ndarray, valid: np.ndarray, rgb: np.ndarray, pin: Pinhole, c2w: np.ndarray,
                  stride: int = 4, max_range: float = 5.0, thin_near: bool = True) -> int:
        """Fuse one frame: hits and free space from every `stride`-th pixel. thin_near: near the camera the rays lie closer
        together than a voxel, so there only every 2nd (every 4th) of them in both directions carves; the others start
        carving where their neighbours would leave gaps (0.75 voxel between rays). Every voxel is still crossed, at a third
        fewer grid updates."""
        g = self.g
        v, u = np.mgrid[0:pin.height:stride, 0:pin.width:stride]
        rays = np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones_like(u, float)], -1)
        d = depth[::stride, ::stride]
        ok = valid[::stride, ::stride] & np.isfinite(d) & (d > 0.3) & (d < max_range)
        if ok.sum() < 50:
            return 0
        Pc = rays[ok] * d[ok][:, None]
        cols = rgb[::stride, ::stride][ok]
        dist = np.linalg.norm(Pc, axis=1)
        # heights above this frame's own floor (scale and tilt errors then don't lift the floor into obstacles)
        fd = floor_depth(pin, c2w)[::stride, ::stride]
        m = ok & below_horizon(pin, c2w)[::stride, ::stride] & np.isfinite(fd) & (fd < 4.0)
        to_map = lambda X: X @ c2w[:3, :3].T + c2w[:3, 3]  # noqa: E731
        self.last_floor_deg = None
        if m.sum() >= 60:
            P = (rays[m] * d[m][:, None])[::4]
            n_true = c2w[:3, :3].T @ np.array([0.0, 0.0, -1.0])
            c = P.mean(0)
            nrm = np.linalg.eigh(np.cov((P - c).T))[1][:, 0]
            nrm = nrm if nrm @ n_true > 0 else -nrm
            self.last_floor_deg = floor_tilt_deg(P, n_true)
            if nrm @ n_true > 0.9:  # a floor, not a wall the camera faces
                h = float(nrm @ c)
                to_map = lambda X: np.c_[(X @ c2w[:3, :3].T + c2w[:3, 3])[:, :2], h - X @ nrm]  # noqa: E731
        hm = to_map(Pc)
        o = to_map(np.zeros((1, 3)))[0]
        hits = np.floor(hm / g.vox).astype(np.int64)
        # free space: every voxel step along each ray up to 1.5 voxels short of its hit. to_map is affine, so the steps
        # are spaced straight in map space from the camera (o); built flat (one row per step), in float32
        n = np.maximum(np.ceil((dist - 1.5 * g.vox) / g.vox), 0).astype(np.int64)
        s0 = np.zeros(len(n), np.int64)
        if thin_near:
            # rays k px apart are k / f rad apart (less towards the edges), so 0.75 voxel apart at 0.75 * vox * f / k: the
            # every-4th rays (4 * stride px apart) alone cover up to near4, the every-2nd up to twice that
            near4 = 0.75 * g.vox * pin.f / (4 * stride)
            iv, iu = np.nonzero(ok)
            every2 = (iv % 2 == 0) & (iu % 2 == 0)
            every4 = (iv % 4 == 0) & (iu % 4 == 0)
            s0[~every2] = int(2 * near4 / g.vox)
            s0[every2 & ~every4] = int(near4 / g.vox)
        dirv = ((hm - o) / dist[:, None]).astype(np.float32)  # map-space step per voxel of ray length, in voxels
        g.carve((o / g.vox).astype(np.float32), dirv, s0, np.maximum(n, s0), hits, -0.40, 0.85)
        # the free steps lie between the camera and the hits, so those bound them (no pass over the long free list)
        both = np.concatenate([hits[:, :2], np.floor(o[None, :2] / g.vox).astype(np.int64)]) - g.lo[:2]
        lo2, hi2 = np.clip(both.min(0), 0, None), np.minimum(both.max(0) + 1, g.shape[:2])
        b = [int(lo2[0]), int(hi2[0]), int(lo2[1]), int(hi2[1])]
        self.box = b if self.box is None else [min(self.box[0], b[0]), max(self.box[1], b[1]), min(self.box[2], b[2]), max(self.box[3], b[3])]
        k = hits - g.lo
        inb = np.all((k >= 0) & (k < g.shape), axis=1)
        self.col[tuple(k[inb].T)] = cols[inb]
        self.frames += 1
        return int(len(Pc))

    def frozen(self) -> "FusedMap":
        """A copy of the part of the map any view touched, for writing the files on another thread while this map takes
        the next frames (a few ms of copying instead of the whole snapshot + top-down on the frame loop)."""
        import copy

        f = FusedMap.__new__(FusedMap)
        f.dir, f.frames = self.dir, self.frames
        if self.box is None:
            f.g, f.col, f.box = self.g, self.col, None
            return f
        x0, x1, y0, y1 = self.box
        g = copy.copy(self.g)
        g.grid = self.g.grid[x0:x1, y0:y1].copy()
        g.lo = self.g.lo + np.array([x0, y0, 0])
        g.shape = g.grid.shape
        g._stamp = None
        f.g, f.col, f.box = g, self.col[x0:x1, y0:y1].copy(), [0, x1 - x0, 0, y1 - y0]
        return f

    def snapshot(self, threshold: float = 0.5, max_points: int = 400_000, topdown: bool = True) -> int:
        """Write the occupied voxels (log-odds above threshold) to live/fused.bin, and the top-down unless another
        map draws it (the hybrid's plan); returns how many."""
        g = self.g
        if self.box is None:
            return 0
        x0, x1, y0, y1 = self.box
        sub = g.grid[x0:x1, y0:y1]
        idx = np.nonzero(sub > threshold)
        if len(idx[0]) > max_points:  # keep the most certain ones
            keep = np.argsort(sub[idx])[-max_points:]
            idx = tuple(a[keep] for a in idx)
        idx = (idx[0] + x0, idx[1] + y0, idx[2])
        pts = ((np.stack(idx, 1) + g.lo + 0.5) * g.vox).astype(np.float32)
        tmp = self.dir / "fused.tmp"
        tmp.write_bytes(pack_points(pts, self.col[idx]))
        tmp.replace(self.dir / "fused.bin")
        if topdown:
            self.topdown(threshold)
        return len(pts)

    def topdown(self, threshold: float = 0.5, band: Tuple[float, float] = (0.10, 1.60), pool: int = 2,
                wall_votes: int = 5) -> Optional[Dict[str, Any]]:
        """The fused map seen from above, for the viewer's 2D memory map: live/topdown.png + live/topdown.json.

        Drawn in cells of `pool` x `pool` voxels (10 cm), with the walls as straight segments (floorplan.walls) in the JSON
        ("walls": [[x1, y1, x2, y2], ...] map metres); the image keeps the floor and the obstacles that are on no wall. Obstacles: a cell whose occupied voxels 0.10-1.60 m above the floor
        (what the robot would walk into) number at least `wall_votes` (one frame's hits spread over neighbouring voxels, so
        evidence is pooled, not asked of single voxels), and that touches another obstacle cell (a lone cell is a speck of
        depth noise). Seen floor: floor or free space observed twice (one far ray alone makes a spike), with one-cell
        holes closed. Unknown stays transparent. The image is already in the memory map's screen orientation (map -y to
        the right, map +x up) and cropped to what was seen; the JSON says where its top-left corner is in map metres and
        how big a pixel is."""
        g = self.g
        if self.box is None:
            return None
        bx0, bx1, by0, by1 = self.box
        bx1, by1 = bx0 + (bx1 - bx0) // pool * pool, by0 + (by1 - by0) // pool * pool
        if bx1 <= bx0 or by1 <= by0:
            return None
        z = (np.arange(g.shape[2]) + g.lo[2] + 0.5) * g.vox
        zb0, zb1 = int(np.searchsorted(z, band[0])), int(np.searchsorted(z, band[1], side="right"))
        sub = g.grid[bx0:bx1, by0:by1]  # views and slices only: no copies of the big grid
        nx, ny = (bx1 - bx0) // pool, (by1 - by0) // pool
        votes = (sub[:, :, zb0:zb1] > threshold).sum(axis=2).reshape(nx, pool, ny, pool).sum(axis=(1, 3))
        occ = votes >= wall_votes
        occ &= _neighbours(occ) > 0
        seen = ((sub[:, :, :zb0] > 1.5).any(axis=2) | (sub[:, :, :zb1] < -0.7).any(axis=2)).reshape(nx, pool, ny, pool).any(axis=(1, 3))
        seen = ~_grow(~_grow(seen))  # close: fill one-cell holes and notches
        seen &= ~occ
        known = occ | seen
        if not known.any():
            return None
        ix, iy = np.nonzero(known)
        x0, x1, y0, y1 = ix.min(), ix.max() + 1, iy.min(), iy.max() + 1
        res = g.vox * pool
        # straight walls (vectors, in the JSON); what lies on no wall is clutter (furniture, people), drawn as cells
        from .floorplan import walls
        segs, clutter, main_deg = walls(occ, res, ((bx0 + g.lo[0]) * g.vox, (by0 + g.lo[1]) * g.vox))
        rgba = np.zeros((x1 - x0, y1 - y0, 4), np.uint8)
        rgba[seen[x0:x1, y0:y1]] = (110, 170, 150, 70)    # seen floor: faint
        rgba[clutter[x0:x1, y0:y1]] = (240, 210, 150, 120)    # obstacles on no wall (furniture, people): dim sand, under the walls
        img = rgba[::-1, ::-1]  # rows: x descending (up), columns: y descending (screen right = map -y)
        meta = {"top_x": round(float(x1 * res + (bx0 + g.lo[0]) * g.vox), 3), "left_y": round(float(y1 * res + (by0 + g.lo[1]) * g.vox), 3),
                "res": res, "w": int(img.shape[1]), "h": int(img.shape[0]), "frames": self.frames,
                "obstacle_cells": int(occ.sum()), "band_m": list(band), "walls": segs, "main_deg": main_deg}
        tmp = self.dir / "topdown.tmp.png"
        Image.fromarray(img, "RGBA").save(tmp)
        tmp.replace(self.dir / "topdown.png")
        tj = self.dir / "topdown.tmp"
        tj.write_text(json.dumps(meta))
        tj.replace(self.dir / "topdown.json")
        return meta


def _neighbours(m: np.ndarray) -> np.ndarray:
    """How many of each cell's 8 neighbours are set."""
    p = np.pad(m, 1).astype(np.uint8)
    h, w = m.shape
    return sum(p[1 + dx:1 + dx + h, 1 + dy:1 + dy + w] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)


def _grow(m: np.ndarray) -> np.ndarray:
    """m with every cell next to a set cell set too (3 x 3 dilation)."""
    p = np.pad(m, 1)
    h, w = m.shape
    out = m.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            out |= p[1 + dx:1 + dx + h, 1 + dy:1 + dy + w]
    return out


# the gravity check's gates, from the Codex walkthrough work (2026-11): a map whose frames disagree with their own floor
# by more than this is bent (a wrong tilt, height or lens, or a bent depth prediction), however clean it looks
GRAVITY_GATE_DEG = (3.0, 6.0)  # median, 90th percentile
GRAVITY_JUMP_DEG = 4.0  # a frame this far off the median of the 5 before it starts a new "section"


def floor_tilt_deg(P: np.ndarray, down: np.ndarray, rms_max: float = 0.03) -> Optional[float]:
    """Angle (degrees) between the floor plane fitted to points P (camera frame, below-horizon floor candidates) and
    the down its pose says, for the gravity check. A trimmed fit (points within 2 rms of a first plane, refitted); None
    when what is left isn't a clean plane (rms_max off it: furniture, a wall, a bent prediction) or is too few points."""
    for _ in range(2):
        if len(P) < 30:
            return None
        c = P.mean(0)
        w, v = np.linalg.eigh(np.cov((P - c).T))
        nrm = v[:, 0] if v[:, 0] @ down > 0 else -v[:, 0]
        off = np.abs((P - c) @ nrm)
        rms = float(np.sqrt(max(w[0], 0.0)))
        P = P[off <= max(2 * rms, 0.01)]
    if rms > rms_max:
        return None
    return float(np.degrees(np.arccos(np.clip(nrm @ down, -1.0, 1.0))))


def gravity_summary(series: list) -> Optional[Dict[str, Any]]:
    """The gravity check over [keyframe i, degrees] pairs (FusedMap.last_floor_deg per fused frame): how far each frame's
    floor, as its depth map shows it, tilts away from the down its pose says. Small everywhere: poses and depth agree.
    Small within stretches but jumping between them: the map is bent there (`jumps` lists those keyframes)."""
    if not series:
        return None
    d = np.array([v for _, v in series], float)
    off = [j >= 5 and abs(d[j] - np.median(d[j - 5:j])) > GRAVITY_JUMP_DEG for j in range(len(d))]
    jumps = [int(series[j][0]) for j in range(len(d)) if off[j] and not off[j - 1]]  # where each new stretch starts
    med, p90 = float(np.median(d)), float(np.percentile(d, 90))
    return {"n": len(d), "median_deg": round(med, 2), "p90_deg": round(p90, 2),
            "ok": bool(med < GRAVITY_GATE_DEG[0] and p90 < GRAVITY_GATE_DEG[1]), "gate_deg": list(GRAVITY_GATE_DEG),
            "jumps": jumps[-20:], "series": [[int(i), round(float(v), 2)] for i, v in series[-300:]]}


def moved_enough(prev: Optional[Dict[str, float]], k: Dict[str, float], min_m: float = 0.05, min_deg: float = 3.0) -> bool:
    """A keyframe from (almost) the same spot adds no new view of the world, only another dose of depth noise. Bending
    down or leaning on the spot (body height or pitch, when the keyframes carry them) is a new view too."""
    if prev is None:
        return True
    dyaw = abs((k["yaw"] - prev["yaw"] + np.pi) % (2 * np.pi) - np.pi)
    if float(np.hypot(k["x"] - prev["x"], k["y"] - prev["y"])) >= min_m or float(np.degrees(dyaw)) >= min_deg:
        return True
    try:
        if abs(float(k["z"]) - float(prev["z"])) >= min_m:
            return True
    except (KeyError, TypeError, ValueError):
        pass
    try:
        return float(np.degrees(abs(float(k["pitch"]) - float(prev["pitch"])))) >= min_deg
    except (KeyError, TypeError, ValueError):
        return False


class LiveCloud:
    """The session's live/ folder: per-keyframe chunks of points in voxels nobody filled before."""

    def __init__(self, session: Session, voxel: float, fresh: bool = False) -> None:
        self.dir = session.path / "live"
        if fresh and self.dir.exists():
            shutil.rmtree(self.dir)
        (self.dir / "chunks").mkdir(parents=True, exist_ok=True)
        self.voxel = voxel
        self.keys = np.zeros(0, np.int64)  # sorted: the voxels some chunk already filled
        self.done: set = set()
        self.points = 0
        for f in sorted((self.dir / "chunks").glob("*.bin")):
            pts, _ = unpack_points(f.read_bytes())
            self.keys = np.union1d(self.keys, voxel_keys(pts, voxel))
            self.done.add(int(f.stem))
            self.points += len(pts)

    def add(self, i: int, pts: np.ndarray, cols: np.ndarray) -> int:
        if len(pts):
            k = voxel_keys(pts, self.voxel)
            uk, first = np.unique(k, return_index=True)  # sorted, one point per voxel
            at = np.searchsorted(self.keys, uk)
            seen = (at < len(self.keys)) & (self.keys[np.minimum(at, len(self.keys) - 1)] == uk) if len(self.keys) else np.zeros(len(uk), bool)
            self.keys = np.insert(self.keys, at[~seen], uk[~seen])
            new = first[~seen]
            pts, cols = pts[new], cols[new]
        tmp = self.dir / "chunks" / ("%06d.tmp" % i)
        tmp.write_bytes(pack_points(pts, cols))
        tmp.replace(self.dir / "chunks" / ("%06d.bin" % i))
        self.done.add(i)
        self.points += len(pts)
        return len(pts)

    def save_depth(self, i: int, depth: np.ndarray, valid: np.ndarray) -> None:
        """live/depth/<i>.png: the keyframe's metric depth as the /map3d page shows it."""
        (self.dir / "depth").mkdir(exist_ok=True)
        tmp = self.dir / "depth" / ("%06d.tmp.png" % i)
        depth_image(depth, valid).save(tmp, compress_level=1)  # fast zlib: 3x quicker than the default, ~20 % bigger
        tmp.replace(self.dir / "depth" / ("%06d.png" % i))

    def status(self, **extra) -> None:
        tmp = self.dir / "status.tmp"
        tmp.write_text(json.dumps(dict(extra, points=self.points, frames_done=len(self.done), voxel_m=self.voxel, updated=time.time())))
        tmp.replace(self.dir / "status.json")


def run(session_dir: Path, follow: bool = False, kind: str = "metric", voxel: float = 0.05, max_range: float = 6.0,
        device: Optional[str] = None, fresh: bool = False, idle_exit_s: float = 0.0, plan_every: int = PLAN_EVERY,
        chunks: bool = True, half_decode: bool = True, out_every_s: float = OUT_EVERY_S, writer: bool = True,
        overlap: bool = True, yolo_imgsz: int = YOLO_IMGSZ) -> Dict[str, Any]:
    session = Session(session_dir)
    cloud = LiveCloud(session, voxel, fresh)
    base = {"model": MODELS[kind], "licence": LICENCES[kind], "kind": kind, "pid": os.getpid(), "running": True,
            "note": "rough: monocular depth, floor-anchored scale, dead-reckoned poses"}
    cloud.status(**base, state="loading model")
    t0 = time.time()
    hybrid = kind == "hybrid"
    fkind = "yolo" if hybrid else kind  # the model of the main map (every keyframe)
    depth = Depth(fkind, device, yolo_imgsz)
    plan_depth = Depth("moge", device) if hybrid else None
    base.update(device=depth.device, seconds_model_load=round(time.time() - t0, 1),
                net="onnx-coreml" if getattr(depth, "ort", None) is not None else "torch")
    if fkind == "yolo":
        base["yolo_imgsz"] = yolo_imgsz
    if hybrid:
        base["plan_every"] = plan_every
    rect = None
    times = []
    last_new = time.time()
    infos: Dict[str, Any] = {}
    fused = FusedMap(session)
    plan = FusedMap(session) if hybrid else None  # a second grid (~70 MB) fed only with MoGe-2 depth: the floor plan
    processed = 0
    prev_pose: Optional[Dict[str, float]] = None
    skipped = 0
    last_snap = 0.0
    last_idle_status = 0.0
    poses_seen, frames_done_once, stale = None, False, False
    # writer: the map files (fused map, top-down with walls) and the depth thumbnail are written on a second thread from
    # copies, so a keyframe's time on the frame loop ends when it is in the grid. One write at a time: if the last one
    # is still busy, this round is skipped (the next keyframe brings a newer map anyway)
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(1, thread_name_prefix="r1map-writer") if writer else None
    net_pool = ThreadPoolExecutor(1, thread_name_prefix="r1map-net") if overlap else None
    pending: list = []

    def write(fn, *a, **k):
        """fn(*a, **k) now, or on the writer thread; returns its result when run now."""
        if pool is None:
            return fn(*a, **k)
        pending[:] = [f for f in pending if not f.done()]
        if len(pending) < 2:
            pending.append(pool.submit(fn, *a, **k))
        return None

    def drain() -> None:
        for f in list(pending):
            f.result()
        pending.clear()
    # the session's upright tilt and body height (geometry.keyframe_tilt), settled once TILT_REF_FRAMES keyframes are in
    # and kept from then on, so frames already in the map don't move under later ones
    tilt_ref: Dict[str, float] = {}
    tilt_fixed = False
    gravity: list = []  # [keyframe i, floor vs pose down in degrees] (gravity_summary)
    while True:
        try:  # a new keyframe appends to poses.jsonl: look at it only when it changed, 10 times a second
            st = (session.path / "poses.jsonl").stat()
            sig = (st.st_mtime_ns, st.st_size)
        except FileNotFoundError:
            sig = None
        if follow and sig == poses_seen and frames_done_once:
            if idle_exit_s and time.time() - last_new > idle_exit_s:
                break
            time.sleep(0.1)
            continue
        poses_seen = sig
        frames = session.keyframes()
        if not tilt_fixed:
            tilt_ref = keyframe_tilt(frames)
            tilt_fixed = len(frames) >= TILT_REF_FRAMES
        todo = []
        for k in frames:
            if k["i"] in cloud.done:
                continue
            if not moved_enough(prev_pose, k):  # standing still: nothing new to see
                cloud.add(k["i"], np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8))
                skipped += 1
                continue
            prev_pose = {key: k[key] for key in ("x", "y", "yaw", "z", "pitch") if key in k}
            todo.append(k)
        if todo and rect is None:
            rect = Rectifier(session.camera(session.path / todo[0]["file"]), W, H)

        def prepare(k):
            """Decode, rectify and the depth network for one keyframe (on the net thread, one keyframe ahead)."""
            t1 = time.time()
            rgb, valid = rect(load_frame(session.path / k["file"], half_decode))
            t2 = time.time()
            return rgb, valid, depth(rgb), t1, t2, time.time()

        # overlap: the next keyframe's decode, rectify and network run while this one is fused (the network and the
        # image steps release the GIL; on the robot the network is on the NPU). Keyframes stay in order
        nxt = net_pool.submit(prepare, todo[0]) if (todo and net_pool) else None
        for j, k in enumerate(todo):
            if net_pool is not None:
                rgb, valid, pred, t1, t2, t3 = nxt.result()
                if j + 1 < len(todo):
                    nxt = net_pool.submit(prepare, todo[j + 1])
            else:
                rgb, valid, pred, t1, t2, t3 = prepare(k)
            got: Dict[str, Any] = {}
            c2w = keyframe_c2w(k, tilt_ref, rect.pinhole.pitch_deg, rect.pinhole.height_m)
            pts, cols, info = frame_points(rgb, valid, pred, rect.pinhole, fkind, k, max_range, out=got, c2w=c2w)
            # the depth thumbnail is written for the newest frame; the fused map, top-down and status at most every
            # out_every_s (the viewer polls them every 1.5 s, and together they cost more than fusing a frame), and once
            # more when the keyframes stop (flushed below)
            if "depth" in got and (j == len(todo) - 1 or time.time() - last_snap >= out_every_s):
                write(cloud.save_depth, k["i"], got["depth"], valid)
            out_now = time.time() - last_snap >= out_every_s
            n = cloud.add(k["i"], pts if chunks else pts[:0], cols if chunks else cols[:0])
            t4 = time.time()
            if "depth" in got:
                fused.integrate(got["depth"], valid, rgb, rect.pinhole, c2w)
                if fused.last_floor_deg is not None:
                    gravity.append((k["i"], fused.last_floor_deg))
            t5 = time.time()
            if plan is not None and processed % max(1, plan_every) == 0:
                got_plan: Dict[str, Any] = {}
                frame_points(rgb, valid, plan_depth(rgb), rect.pinhole, "moge", k, max_range, out=got_plan, c2w=c2w)
                if "depth" in got_plan:
                    plan.integrate(got_plan["depth"], valid, rgb, rect.pinhole, c2w)
            processed += 1
            t6 = time.time()
            infos_fused = None
            if out_now and fused.frames:
                infos_fused, last_snap = write((fused.frozen() if pool else fused).snapshot, topdown=plan is None), time.time()
            if out_now and plan is not None and plan.frames:
                write((plan.frozen() if pool else plan).topdown)
            t7 = time.time()
            times.append({"rectify_ms": (t2 - t1) * 1e3, "depth_ms": (t3 - t2) * 1e3, "points_ms": (t4 - t3) * 1e3,
                          "fuse_ms": (t5 - t4 + t7 - t6) * 1e3, "plan_ms": (t6 - t5) * 1e3, "total_ms": (t7 - t1) * 1e3})
            infos = dict(info, i=k["i"], new_points=n, fused_points=infos_fused)
            last_new = time.time()
            stale = not out_now
            if out_now:
                avg = {key: round(float(np.mean([t[key] for t in times[1:] or times])), 1) for key in times[0]}
                cloud.status(**base, state="running", last=infos, ms_per_frame=avg, frames_total=len(frames),
                             skipped_still=skipped, fused_frames=fused.frames, gravity=gravity_summary(gravity), tilt_ref=tilt_ref)
        if not follow or (idle_exit_s and time.time() - last_new > idle_exit_s):
            break
        frames_done_once = True
        if stale and time.time() - last_snap >= out_every_s:  # frames the last output didn't include, and no newer keyframe came
            drain()
            infos_fused, last_snap = fused.snapshot(topdown=plan is None) if fused.frames else None, time.time()
            if plan is not None and plan.frames:
                plan.topdown()
            infos["fused_points"], stale = infos_fused, False
        if todo or time.time() - last_idle_status >= 5.0:  # idle: the status changes little, so every 5 s
            cloud.status(**base, state="waiting for keyframes", last=infos, skipped_still=skipped, fused_frames=fused.frames,
                         gravity=gravity_summary(gravity), tilt_ref=tilt_ref,
                         ms_per_frame={key: round(float(np.mean([t[key] for t in times[1:] or times])), 1) for key in times[0]} if times else None)
            last_idle_status = time.time()
        time.sleep(0.1)
    drain()
    if pool is not None:
        pool.shutdown()
    if net_pool is not None:
        net_pool.shutdown()
    if stale and fused.frames:
        fused.snapshot(topdown=plan is None)
        if plan is not None and plan.frames:
            plan.topdown()
    summary = dict(base, running=False, state="done", last=infos, fused_frames=fused.frames, gravity=gravity_summary(gravity),
                   tilt_ref=tilt_ref,
                   ms_per_frame={key: round(float(np.mean([t[key] for t in times[1:] or times])), 1) for key in times[0]} if times else None)
    cloud.status(**summary)
    return dict(summary, points=cloud.points, frames_done=len(cloud.done))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="rough live 3D from a session's keyframes (YOLO26n-depth by default)")
    ap.add_argument("session", type=Path)
    ap.add_argument("--follow", action="store_true", help="keep going as new keyframes arrive")
    ap.add_argument("--model", choices=sorted(MODELS), default="yolo")
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--max-range", type=float, default=6.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fresh", action="store_true", help="drop live/ and start over")
    ap.add_argument("--idle-exit", type=float, default=0.0, help="with --follow: stop after this many seconds without new keyframes")
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--plan-every", type=int, default=PLAN_EVERY, help="hybrid: MoGe-2 for the floor plan on every N-th keyframe")
    ap.add_argument("--no-chunks", action="store_true", help="no per-keyframe point chunks (only /map3d shows them; the viewer uses fused.bin)")
    ap.add_argument("--full-decode", action="store_true", help="decode 1280 x 720 keyframes at full size instead of 640 x 360")
    ap.add_argument("--out-every", type=float, default=OUT_EVERY_S, help="seconds between rewrites of the fused map and top-down")
    ap.add_argument("--no-writer", action="store_true", help="write the map files and depth thumbnail on the frame loop, not a second thread")
    ap.add_argument("--yolo-imgsz", type=int, default=YOLO_IMGSZ, help="YOLO26n-depth's square input (512; 384 is faster)")
    ap.add_argument("--no-overlap", action="store_true", help="don't run the next keyframe's network while this one is fused")
    args = ap.parse_args(argv)
    try:
        os.nice(args.nice)
    except OSError:
        pass
    out = run(args.session.expanduser(), args.follow, args.model, args.voxel, args.max_range, args.device, args.fresh, args.idle_exit,
              args.plan_every, not args.no_chunks, not args.full_decode, args.out_every, not args.no_writer, not args.no_overlap,
              args.yolo_imgsz)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
