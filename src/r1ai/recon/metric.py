"""Laptop side of the metric reconstruction (MapAnything on a GPU pod): what goes up and what comes back.

prepare(): picks at most max_views keyframes, rectifies them to a pinhole 518 x 336 (one of MapAnything's own input
sizes, so it neither crops nor rescales them and the intrinsics we give stay exact) and writes intrinsics.json.
finish(): takes the pod's raw output (raw.npz with cam-to-world poses, points.ply), aligns it to the map frame with
the dead-reckoned keyframe poses (align.align_cameras) and writes the session's recon/ folder:
    recon/points.ply      coloured cloud in the map frame (x forward, y left, z up, metres), decimated for the browser
    recon/cameras.json    per keyframe: aligned MapAnything pose and the dead-reckoned one, plus the intrinsics
    recon/meta.json       model, timings, alignment (scale, residuals), cost
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .align import align_cameras, apply_to_poses
from .geometry import Rectifier, keyframe_c2w, keyframe_tilt, read_ply, transform, voxel_downsample, write_ply
from .session import Session

PROC_W, PROC_H = 518, 336  # MapAnything's 3:2 bucket
RECT_HFOV_DEG = 110.0
MAX_BROWSER_POINTS = 1_500_000


def pick_views(keyframes: List[Dict[str, Any]], max_views: int) -> List[Dict[str, Any]]:
    """Evenly spaced keyframes, always keeping the first and the last."""
    if len(keyframes) <= max_views:
        return list(keyframes)
    idx = np.unique(np.round(np.linspace(0, len(keyframes) - 1, max_views)).astype(int))
    return [keyframes[i] for i in idx]


def prepare(session: Session, up_dir: Path, max_views: int = 200) -> Dict[str, Any]:
    kfs = session.keyframes()
    if len(kfs) < 2:
        raise ValueError("need at least 2 keyframes, the session has %d" % len(kfs))
    views = pick_views(kfs, max_views)
    model = session.camera()
    rect = Rectifier(model, PROC_W, PROC_H, RECT_HFOV_DEG)
    frames = Path(up_dir) / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for k in views:
        rgb = np.asarray(Image.open(session.path / k["file"]).convert("RGB"))
        out, _ = rect(rgb)
        Image.fromarray(out).save(frames / Path(k["file"]).name, quality=95)
    pin = rect.pinhole
    intr = {"width": pin.width, "height": pin.height, "f": pin.f, "cx": pin.cx, "cy": pin.cy}
    (Path(up_dir) / "intrinsics.json").write_text(json.dumps(intr))
    return {"views": [k["i"] for k in views], "camera": model.as_dict(), "rectified": pin.as_dict()}


def finish(session: Session, raw_dir: Path, prep: Dict[str, Any], run_info: Optional[Dict[str, Any]] = None,
           with_scale: bool = True, voxel_m: float = 0.01) -> Dict[str, Any]:
    raw_dir = Path(raw_dir)
    raw = np.load(raw_dir / "raw.npz")
    files = [str(f) for f in raw["files"]]
    by_name = {Path(k["file"]).name: k for k in session.keyframes()}
    kfs = [by_name[f] for f in files]
    src = raw["cams2world"].astype(np.float64)
    pitch, height = prep["rectified"]["pitch_deg"], prep["rectified"]["height_m"]
    ref = keyframe_tilt(session.keyframes())
    dst = np.stack([keyframe_c2w(k, ref, pitch, height) for k in kfs])
    al = align_cameras(src, dst, with_scale=with_scale)
    pts, cols = read_ply(raw_dir / "points.ply")
    pts = transform(al["T"], pts.astype(np.float64)).astype(np.float32)
    pts, cols = voxel_downsample(pts, cols, voxel_m)
    if len(pts) > MAX_BROWSER_POINTS:
        sel = np.random.RandomState(0).choice(len(pts), MAX_BROWSER_POINTS, replace=False)
        pts, cols = pts[sel], cols[sel]
    out = session.path / "recon"
    out.mkdir(exist_ok=True)
    write_ply(out / "points.ply", pts, cols)
    aligned = apply_to_poses(al["T"], src)
    K = raw["K"][0].tolist()
    cams = [{"i": k["i"], "file": k["file"], "c2w": np.round(aligned[j], 5).tolist(), "dr_c2w": np.round(dst[j], 5).tolist(),
             "err_m": round(float(np.linalg.norm(aligned[j, :3, 3] - dst[j, :3, 3])), 3), "inlier": bool(al["inliers"][j])}
            for j, k in enumerate(kfs)]
    cam_json = {"frame": "map (x forward, y left, z up), OpenCV cam-to-world 4x4", "K": K,
                "proc_wh": [int(raw["proc_w"]), int(raw["proc_h"])], "cameras": cams}
    (out / "cameras.json").write_text(json.dumps(cam_json))
    pod_meta = {}
    try:
        pod_meta = json.loads((raw_dir / "meta.json").read_text())
    except (FileNotFoundError, ValueError):
        pass
    z = pts[:, 2] if len(pts) else np.zeros(1)
    meta = {
        "made": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": "MapAnything (feed-forward multi-view, metric) on rectified keyframes, aligned to the dead-reckoned poses",
        "model": pod_meta.get("model"), "licence": "Apache-2.0 (facebook/map-anything-apache)",
        "views": len(kfs), "points": int(len(pts)), "voxel_m": voxel_m,
        "camera": prep.get("camera"), "rectified": prep.get("rectified"),
        "alignment": {"scale": round(al["s"], 4), "rms_m": round(al["rms_m"], 3), "rot_err_deg": round(al["rot_err_deg"], 2),
                      "cameras_used": int(al["inliers"].sum()), "cameras": len(kfs),
                      "centre_spread_m": al["centre_spread_m"], "with_scale": with_scale,
                      "note": "scale > 1 means the dead-reckoned path is longer than MapAnything's metric one"},
        "floor_z_p5_m": round(float(np.percentile(z, 5)), 3), "pod": pod_meta, "run": run_info or {},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def summarise(meta: Dict[str, Any]) -> str:
    a = meta["alignment"]
    return ("%d views, %d points; alignment on %d/%d cameras: scale %.3f, centre rms %.2f m, rotation error %.1f deg"
            % (meta["views"], meta["points"], a["cameras_used"], a["cameras"], a["scale"], a["rms_m"], a["rot_err_deg"]))


def max_views_for_vram(gb: float) -> int:
    """The team's measured limits: ~220 views on 48 GB, ~130 on 32 GB (one job per GPU)."""
    return int(max(20, min(220, math.floor(gb * 4.4))))
