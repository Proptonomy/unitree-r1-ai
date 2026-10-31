"""Where a thing seen in the camera is, in 3D: a box in the head camera's image -> a point in the robot's body frame.

Direction from the box's centre pixel through the camera model (the R1's equidistant fisheye, or the ideal sim's
pinhole); distance from monocular depth on the rectified view, scaled on the floor like the live map
(recon.live.floor_scale: the camera's height and pitch are known); then camera -> body (x forward, y left, z up,
origin on the floor below the robot). Used by the task skills to put a button within the arm's reach.

Close to a wall the floor is mostly hidden behind it (at 0.6 m only about a quarter of the "floor" pixels are floor), and
a floor fit there comes out far too large. So a Locator keeps the last scale it fitted with enough floor in view and
uses it for the close looks: measure while approaching. That needs a depth model whose scale is steady from frame to
frame: MoGe-2 (3.7 % spread across keyframes), not YOLO26n (17 %); docs/depth-models.md.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .recon.geometry import CameraModel, Rectifier, camera_to_map

DepthFn = Callable[[np.ndarray], np.ndarray]


def pixel_ray(model: CameraModel, u: float, v: float) -> np.ndarray:
    """The camera-frame direction (x right, y down, z forward; unit length) of pixel (u, v)."""
    dx, dy = u - model.cx, v - model.cy
    if model.kind == "equidistant":
        r = math.hypot(dx, dy)
        theta, phi = r / model.f, math.atan2(dy, dx)
        d = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    else:
        d = np.array([dx / model.f, dy / model.f, 1.0])
    return d / np.linalg.norm(d)


class Locator:
    """Keeps the rectifier for one camera model; depth_fn maps the rectified RGB view to depth (recon.live.Depth)."""

    MIN_FLOOR_INLIERS = 0.6  # below this share the "floor" pixels are mostly something else (a wall in front)

    def __init__(self, model: CameraModel, depth_fn: DepthFn, kind: str = "moge") -> None:
        from .recon.live import H, W

        self.model = model
        self.depth_fn = depth_fn
        self.kind = kind
        self.rect = Rectifier(model, W, H)
        self.scale: Optional[float] = None  # depth = prediction * scale, from the last look with the floor in view

    def point(self, rgb: np.ndarray, box: Dict[str, float], window: int = 3) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """box: {x, y, w, h} as fractions of the frame (the vision model's box). Returns (body-frame point or None, info).
        The depth is the median over a (2*window+1)^2 patch at the box centre, so one bad pixel doesn't decide it."""
        from .recon.live import floor_scale

        h, w = rgb.shape[:2]
        m = self.model.scaled(w, h) if (w, h) != (self.model.width, self.model.height) else self.model
        u, v = (box["x"] + box["w"] / 2) * w, (box["y"] + box["h"] / 2) * h
        d = pixel_ray(m, u, v)
        info: Dict[str, Any] = {"pixel": [round(u, 1), round(v, 1)]}
        if d[2] <= 0.05:
            return None, dict(info, why="the box is at the edge of the lens, not in the rectified view")
        view, valid = self.rect(rgb)
        pin = self.rect.pinhole
        pred = self.depth_fn(view)
        depth, fit = floor_scale(pred, valid, pin, self.kind)
        info.update({k: v for k, v in fit.items() if k in ("scale", "floor_inliers")})
        if depth is not None and fit.get("floor_inliers", 0.0) >= self.MIN_FLOOR_INLIERS and "scale" in fit:
            self.scale, info["scale_from"] = float(fit["scale"]), "floor"
        elif self.scale is not None:
            depth, info["scale_from"] = pred * self.scale, "earlier look"
        else:
            return None, dict(info, why="too little floor in view to scale the depth (look from farther away first)")
        pu, pv = pin.cx + pin.f * d[0] / d[2], pin.cy + pin.f * d[1] / d[2]
        iu, iv = int(round(pu - 0.5)), int(round(pv - 0.5))
        if not (0 <= iu < pin.width and 0 <= iv < pin.height):
            return None, dict(info, why="the box is outside the rectified view")
        patch = depth[max(0, iv - window):iv + window + 1, max(0, iu - window):iu + window + 1]
        patch = patch[np.isfinite(patch) & (patch > 0.1)]
        if patch.size < 3:
            return None, dict(info, why="no depth at the box")
        z = float(np.median(patch))  # z-depth along the optical axis, as the rectified view keeps the camera's axes
        p_cam = d / d[2] * z
        T = camera_to_map(0.0, 0.0, 0.0, m.pitch_deg, m.height_m)
        p = T[:3, :3] @ p_cam + T[:3, 3]
        info.update(distance_m=round(float(np.linalg.norm(p_cam)), 3), bearing_deg=round(math.degrees(math.atan2(p[1], p[0])), 1))
        return p, info
