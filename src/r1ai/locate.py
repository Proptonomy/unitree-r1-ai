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
from typing import Any, Callable, Dict, List, Optional, Tuple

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

    def __init__(self, model: CameraModel, depth_fn: DepthFn, kind: str = "moge", cam_forward_m: float = 0.0) -> None:
        """cam_forward_m: how far the camera sits ahead of the body centre (the real R1: 6.2 cm; the sim: 0)."""
        from .recon.live import H, W

        self.model = model
        self.depth_fn = depth_fn
        self.kind = kind
        self.rect = Rectifier(model, W, H)
        self.scale: Optional[float] = None  # depth = prediction * scale, from the last look with the floor in view
        self.cam_forward_m = cam_forward_m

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
        p = T[:3, :3] @ p_cam + T[:3, 3] + np.array([self.cam_forward_m, 0.0, 0.0])
        info.update(distance_m=round(float(np.linalg.norm(p_cam)), 3), bearing_deg=round(math.degrees(math.atan2(p[1], p[0])), 1))
        n = None
        for r in (24, 14):  # a smaller patch when the larger one catches a door edge or the floor
            n = self._wall_normal(depth, pin, iu, iv, T, r)
            if n is not None:
                break
        if n is not None:
            info["normal_body"] = [round(float(n[0]), 3), round(float(n[1]), 3)]
        return p, info

    def _wall_normal(self, depth: np.ndarray, pin, iu: int, iv: int, T: np.ndarray, r: int = 24) -> Optional[np.ndarray]:
        """The horizontal direction the surface around (iu, iv) faces, toward the camera (a plane through the patch's
        points), as a unit (x, y) in the body frame; None when the patch isn't a flat, upright surface."""
        v0, v1, u0, u1 = max(0, iv - r), min(pin.height, iv + r + 1), max(0, iu - r), min(pin.width, iu + r + 1)
        d = depth[v0:v1:2, u0:u1:2]
        ok = np.isfinite(d) & (d > 0.1)
        if ok.sum() < 30:
            return None
        P = pin.rays()[v0:v1:2, u0:u1:2][ok] * d[ok][:, None] @ T[:3, :3].T  # body axes (translation doesn't matter)
        c = P.mean(0)
        w, vecs = np.linalg.eigh(np.cov((P - c).T))
        n = vecs[:, 0]
        if w[0] > 0.3 * w[1] or abs(n[2]) > 0.5:  # not flat, or a floor/ceiling rather than a wall
            return None
        n = n[:2] / np.linalg.norm(n[:2])
        return n if n @ (-c[:2]) > 0 else -n  # toward the camera


def standoff(point_body: np.ndarray, normal_body: Optional[List[float]], aim: Tuple[float, float]) -> Tuple[float, float, float]:
    """Where to stand to press a point: (x, y, heading in radians) in the current body frame, facing the surface (against
    its normal) with the point at `aim` = (ahead, left) of the robot (press.reach_centre). Without a normal, face the
    point from where the robot is."""
    p = np.asarray(point_body[:2], dtype=float)
    if normal_body is not None:
        f = -np.asarray(normal_body, dtype=float)
    else:
        f = p / (np.linalg.norm(p) or 1.0)
    f = f / np.linalg.norm(f)
    left = np.array([-f[1], f[0]])
    s = p - aim[0] * f - aim[1] * left
    return float(s[0]), float(s[1]), math.atan2(f[1], f[0])


def ray_on_plane(model: CameraModel, rgb_shape: Tuple[int, int], box: Dict[str, float], plane_point: np.ndarray,
                 plane_normal: np.ndarray, cam_forward_m: float = 0.0) -> Optional[np.ndarray]:
    """Where the camera ray through the box's centre meets a known plane (both in the body frame): a target's 3D point
    without depth. Up close, monocular depth of a wall that fills the view is far off (43 cm at 0.45 m in the sim,
    docs), while the ray's direction stays good; the wall itself was measured from farther away."""
    h, w = rgb_shape
    m = model.scaled(w, h) if (w, h) != (model.width, model.height) else model
    d = pixel_ray(m, (box["x"] + box["w"] / 2) * w, (box["y"] + box["h"] / 2) * h)
    T = camera_to_map(0.0, 0.0, 0.0, m.pitch_deg, m.height_m)
    o = T[:3, 3] + np.array([cam_forward_m, 0.0, 0.0])
    db = T[:3, :3] @ d
    n = np.asarray(plane_normal, dtype=float)
    den = float(db @ n)
    if abs(den) < 1e-6:
        return None
    t = float((np.asarray(plane_point, dtype=float) - o) @ n) / den
    return o + t * db if t > 0 else None


def body_ray(model: CameraModel, rgb_shape: Tuple[int, int], box: Dict[str, float], cam_forward_m: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """The camera ray through the box's centre in the body frame: (origin, unit direction)."""
    h, w = rgb_shape
    m = model.scaled(w, h) if (w, h) != (model.width, model.height) else model
    d = pixel_ray(m, (box["x"] + box["w"] / 2) * w, (box["y"] + box["h"] / 2) * h)
    T = camera_to_map(0.0, 0.0, 0.0, m.pitch_deg, m.height_m)
    return T[:3, 3] + np.array([cam_forward_m, 0.0, 0.0]), T[:3, :3] @ d


def triangulate(rays: List[Tuple[np.ndarray, np.ndarray]], min_spread_deg: float = 8.0) -> Optional[np.ndarray]:
    """The point closest to all rays (least squares), or None when they are too parallel to fix depth: one target seen
    from two places. Needs no depth model, only the rays' directions and where the camera was (the robot's own pose),
    so up close it beats monocular depth by far."""
    if len(rays) < 2:
        return None
    ds = [d / np.linalg.norm(d) for _, d in rays]
    spread = max(math.degrees(math.acos(min(1.0, abs(float(a @ b))))) for i, a in enumerate(ds) for b in ds[i + 1:])
    if spread < min_spread_deg:
        return None
    A, b = np.zeros((3, 3)), np.zeros(3)
    for (o, _), d in zip(rays, ds):
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def wall_from_scan(scan, bearing_deg: float, half_width_deg: float = 25.0, max_r: float = 2.5) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """The wall in a direction from the obstacle scan's floor edge (obstacle.PolarScan: where the floor ends, from the
    camera's known height and tilt, no depth model): a line through the edge points within half_width_deg of the
    bearing. Returns (the point where the bearing meets it, on the floor; its normal toward the robot), both in the body
    frame (z = 0), or None when the edge isn't one straight wall. In the sim: 2-6 cm and 5-7 deg at 1.0-1.5 m; useless
    under ~0.8 m, where the wall's foot drops out of the view (docs)."""
    az = np.asarray(scan.azimuths_deg, dtype=float)
    rr = np.asarray(scan.ranges_m, dtype=float)
    sel = (np.abs(az - bearing_deg) <= half_width_deg) & (rr < max_r)
    if sel.sum() < 4:
        return None
    a = np.radians(az[sel])
    pts = np.c_[rr[sel] * np.cos(a), rr[sel] * np.sin(a)]
    c = pts.mean(0)
    w, v = np.linalg.eigh(np.cov((pts - c).T))
    along = v[:, 1]
    n = np.array([-along[1], along[0]])
    n = n if n @ (-c) > 0 else -n
    if np.max(np.abs((pts - c) @ n)) > 0.08:  # not one straight wall (a corner, furniture in front)
        return None
    b = math.radians(bearing_deg)
    u = np.array([math.cos(b), math.sin(b)])
    den = float(u @ n)
    if abs(den) < 0.2:
        return None
    t = float(c @ n) / den
    if t <= 0:
        return None
    return np.r_[t * u, 0.0], np.r_[n, 0.0]
