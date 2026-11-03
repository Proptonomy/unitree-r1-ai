"""Camera-based obstacle detection, polar free-space scanning, 2D occupancy grid, and tangent-gap avoidance.

How it works from a single head-camera image (146 deg fisheye on the R1 AIR / r1air sim, or 100 deg pinhole on the ideal sim):
1. Rectify the image into the known 518 x 336, 110 deg wide pinhole camera (1.05 m above the floor, pitched 20 deg down).
2. Estimate per-azimuth obstacle distance across -50..+50 deg (21 bins of ~4.8 deg) using two complementary cues:
   - Ground-plane stixel scan (fast, ~3 ms in pure NumPy): for each azimuth column, scan upward from the near-toe floor
     reference strip (0.72..1.05 m) until chromaticity/brightness or vertical depth gradient departs from the floor plane
     over a sustained vertical band (>= 3 consecutive distance steps). Because the floor is z = 0, the row where the floor
     ends gives a metric horizontal distance directly from camera height and pitch.
   - Monocular depth 3D point cloud (when Depth Anything V2 Small is loaded, ~45 ms on Apple Silicon MPS): scale the
     prediction against the visible floor plane (with a 1-parameter near-strip fallback when a close wall covers the
     mid-field floor), back-project into the robot body frame, fit the local floor plane z_floor(x, y) so walking pitch
     bob never turns the floor into a false obstacle, and take the 5th-percentile range of points 0.12..1.30 m above the
     floor plane in each azimuth bin.
3. Inflate every obstacle range (r, az) by the robot's clearance radius R_SAFE_M = 0.38 m (0.25 m body radius + 0.13 m
   margin), casting an angular shadow half_angle = arcsin(min(1, R_SAFE_M / r)) onto neighbouring azimuth bins to yield
   `safe_ranges_m`.
4. Tangent-gap avoidance (VFH+ / Tangent-Bug style):
   - When the direct path toward the goal is clear (`safe_range(goal_bearing) >= FORWARD_CLEAR_M`), steer and walk toward
     the goal normally, with forward step length capped by `forward_clear_m - STOP_SHORT_M`.
   - When an intermediate obstacle blocks the goal direction (`safe_range < FORWARD_CLEAR_M` and the goal lies behind the
     obstacle), find the passable azimuth gap (`safe_range >= GAP_CLEAR_M`) closest to `goal_bearing` with hysteresis on
     `avoid_side` (+1 left, -1 right) so the robot commits to one side of a symmetric pillar or table.
   - Zero-oscillation tangent rule: once turned to face the open tangent (`|best_gap_deg| <= 12 deg` and `forward_clear_m >= 1.05 m`),
     while `goal_bearing` remains inside the obstacle's inflated shadow cone (`safe_range(goal_bearing) < 1.05 m`), step
     forward along the tangent instead of turning back into the obstacle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .recon.geometry import (
    CAM_HEIGHT_M,
    CAM_PITCH_DEG,
    Pinhole,
    Rectifier,
    backproject,
    body_from_camera,
    floor_depth,
    r1_fisheye,
    sim_pinhole,
)
from .recon.live import W, H, edge_mask, floor_scale

N_BINS = 21
AZ_MAX_DEG = 50.0
MAX_SCAN_M = 4.5
R_SAFE_M = 0.38  # 0.25 m robot radius + 0.13 m clearance margin
OBS_Z_MIN_M = 0.12
OBS_Z_MAX_M = 1.30
FORWARD_CONE_DEG = 10.0
GAP_CLEAR_M = 1.15
STOP_SHORT_M = 0.70
AVOID_STEP_M = 0.50


def azimuth_edges(n_bins: int = N_BINS, az_max_deg: float = AZ_MAX_DEG) -> np.ndarray:
    """Azimuth bin edges from -az_max_deg (right) to +az_max_deg (left)."""
    return np.linspace(-az_max_deg, az_max_deg, n_bins + 1, dtype=np.float32)


def azimuth_centers(n_bins: int = N_BINS, az_max_deg: float = AZ_MAX_DEG) -> np.ndarray:
    edges = azimuth_edges(n_bins, az_max_deg)
    return (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)


def inflate_ranges(ranges_m: np.ndarray, centers_deg: np.ndarray, safe_radius_m: float = R_SAFE_M, max_r: float = MAX_SCAN_M) -> np.ndarray:
    """Inflate each obstacle at (r, az) by `safe_radius_m` so any heading within its angular shadow sees the obstacle range."""
    safe = np.array(ranges_m, dtype=np.float32, copy=True)
    for i, (r, az) in enumerate(zip(ranges_m, centers_deg)):
        if not np.isfinite(r) or r >= max_r - 1e-3:
            continue
        r_eff = max(float(r), 0.25)
        half_deg = math.degrees(math.asin(min(0.98, safe_radius_m / r_eff)))
        covered = np.abs(centers_deg - float(az)) <= half_deg + 2.5
        safe[covered] = np.minimum(safe[covered], float(r))
    return safe


@dataclass
class PolarScan:
    """1D polar clearance profile across the camera's horizontal field of view (-50..+50 deg, left positive)."""

    azimuths_deg: List[float]
    ranges_m: List[float]
    safe_ranges_m: List[float]
    forward_clear_m: float
    left_clear_m: float
    right_clear_m: float
    method: str = "stixel"
    floor_inliers: float = 1.0
    points_b: Optional[np.ndarray] = field(default=None, repr=False)

    def safe_at(self, bearing_deg: float) -> float:
        """Interpolated inflated clearance (m) along `bearing_deg` (left positive)."""
        az = np.asarray(self.azimuths_deg, dtype=np.float32)
        sr = np.asarray(self.safe_ranges_m, dtype=np.float32)
        b = float(np.clip(bearing_deg, az[0], az[-1]))
        idx = int(np.argmin(np.abs(az - b)))
        # Take minimum over immediate neighbour bins within +-5 deg
        near = np.abs(az - b) <= 5.5
        return float(np.min(sr[near])) if np.any(near) else float(sr[idx])

    def raw_at(self, bearing_deg: float) -> float:
        az = np.asarray(self.azimuths_deg, dtype=np.float32)
        rr = np.asarray(self.ranges_m, dtype=np.float32)
        b = float(np.clip(bearing_deg, az[0], az[-1]))
        near = np.abs(az - b) <= 5.5
        return float(np.min(rr[near])) if np.any(near) else float(rr[int(np.argmin(np.abs(az - b)))])

    def as_dict(self) -> Dict[str, Any]:
        return {
            "azimuths_deg": [round(float(a), 1) for a in self.azimuths_deg],
            "ranges_m": [round(float(r), 2) for r in self.ranges_m],
            "safe_ranges_m": [round(float(r), 2) for r in self.safe_ranges_m],
            "forward_clear_m": round(float(self.forward_clear_m), 2),
            "left_clear_m": round(float(self.left_clear_m), 2),
            "right_clear_m": round(float(self.right_clear_m), 2),
            "method": self.method,
            "floor_inliers": round(float(self.floor_inliers), 2),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PolarScan":
        az = [float(x) for x in d["azimuths_deg"]]
        rng = [float(x) for x in d["ranges_m"]]
        safe = [float(x) for x in d.get("safe_ranges_m") or inflate_ranges(np.asarray(rng), np.asarray(az)).tolist()]
        az_arr, safe_arr = np.asarray(az), np.asarray(safe)
        fwd = float(np.min(safe_arr[np.abs(az_arr) <= FORWARD_CONE_DEG])) if len(az_arr) else MAX_SCAN_M
        left = float(np.max(safe_arr[az_arr > FORWARD_CONE_DEG])) if np.any(az_arr > FORWARD_CONE_DEG) else fwd
        right = float(np.max(safe_arr[az_arr < -FORWARD_CONE_DEG])) if np.any(az_arr < -FORWARD_CONE_DEG) else fwd
        return cls(
            azimuths_deg=az,
            ranges_m=rng,
            safe_ranges_m=safe,
            forward_clear_m=float(d.get("forward_clear_m", fwd)),
            left_clear_m=float(d.get("left_clear_m", left)),
            right_clear_m=float(d.get("right_clear_m", right)),
            method=str(d.get("method", "dict")),
            floor_inliers=float(d.get("floor_inliers", 1.0)),
        )


def robust_floor_scale(pred: np.ndarray, valid: np.ndarray, pin: Pinhole, kind: str) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Scale monocular depth/disparity using the floor plane, with a 1-parameter near-toe fallback when a close wall covers the mid-field floor."""
    d, info = floor_scale(pred, valid, pin, kind)
    inl_ok = info.get("floor_inliers", 0.0) >= 0.65
    shift_ok = kind != "relative" or abs(float(info.get("b", 0.0))) <= 0.5 * max(float(info.get("a", 0.0)), 1e-6)
    if d is not None and inl_ok and shift_ok:
        return d, info
    fd = floor_depth(pin)
    rows = np.arange(pin.height)[:, None] >= pin.height * 0.78
    near = valid & rows & np.isfinite(fd) & (fd < 1.35) & np.isfinite(pred) & (pred > 1e-6)
    n = int(near.sum())
    if n < 80:
        return d, info
    truth, p = fd[near], pred[near]
    if kind == "metric":
        s = float(np.median(truth / p))
        depth = pred * s
        inl = float(np.mean(np.abs(depth[near] / truth - 1.0) < 0.15))
        return depth, {"scale": round(s, 3), "floor_inliers": round(inl, 2), "floor_px": n, "near_anchor": True}
    a = float(np.median(p * truth))
    if a <= 0:
        return d, info
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(pred > 1e-6, a / pred, np.inf)
    inl = float(np.mean(np.abs(depth[near] / truth - 1.0) < 0.15))
    return depth, {"a": round(a, 4), "b": 0.0, "floor_inliers": round(inl, 2), "floor_px": n, "near_anchor": True}


def rgb_stixel_scan(rgb: np.ndarray, valid: np.ndarray, pin: Pinhole, max_r: float = MAX_SCAN_M, n_bins: int = N_BINS) -> np.ndarray:
    """Fast CPU-only ground-plane stixel scan (~3 ms): finds sustained vertical departures from the near-toe floor appearance."""
    rays_b = pin.rays() @ body_from_camera(pin.pitch_deg).T
    fwd, left, up = rays_b[..., 0], rays_b[..., 1], rays_b[..., 2]
    horiz = np.hypot(fwd, left)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_floor = np.where(up < -1e-5, pin.height_m * horiz / -up, np.inf)
    az_deg = np.degrees(np.arctan2(left, fwd))

    im = rgb.astype(np.float32)
    luma = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
    s_rgb = np.maximum(im.sum(-1, keepdims=True), 1.0)
    chroma = im / s_rgb
    sat = im.max(-1) - im.min(-1)

    ref_mask = valid & (r_floor >= 0.72) & (r_floor <= 1.05) & (np.abs(az_deg) <= 38.0) & (sat < 48.0)
    if ref_mask.sum() < 80:
        ref_mask = valid & (r_floor >= 0.72) & (r_floor <= 1.35)
    if ref_mask.sum() < 50:
        return np.full(n_bins, max_r, dtype=np.float32)

    ref_c = np.median(chroma[ref_mask], axis=0)
    c_dist = np.linalg.norm(chroma - ref_c, axis=-1)
    c_mad = max(float(np.median(c_dist[ref_mask])), 0.004)
    c_thr = max(3.5 * c_mad, 0.018)

    ref_l = luma[ref_mask]
    l_p20, l_p80 = float(np.percentile(ref_l, 20)), float(np.percentile(ref_l, 80))
    l_dist = np.minimum(np.abs(luma - l_p20), np.abs(luma - l_p80))
    l_thr = max(float(np.median(l_dist[ref_mask])) * 4.0, 38.0)

    non_floor = (c_dist > c_thr) | (l_dist > l_thr)

    edges = azimuth_edges(n_bins)
    scan = np.full(n_bins, max_r, dtype=np.float32)
    r_steps = np.linspace(0.78, max_r, 38)

    for b in range(n_bins):
        in_b = valid & (az_deg >= edges[b]) & (az_deg < edges[b + 1])
        flags = []
        for k in range(len(r_steps) - 1):
            c = in_b & (r_floor >= r_steps[k]) & (r_floor < r_steps[k + 1])
            flags.append(bool(c.sum() >= 5 and np.mean(non_floor[c]) >= 0.55))
        for k in range(len(flags) - 2):
            if flags[k] and flags[k + 1] and flags[k + 2]:
                scan[b] = float(r_steps[k])
                break
    return scan


def stixel_depth_scan(rgb: np.ndarray, pred: np.ndarray, valid: np.ndarray, pin: Pinhole, kind: str = "relative",
                      max_r: float = MAX_SCAN_M, n_bins: int = N_BINS) -> np.ndarray:
    """Detect where each azimuth column transitions from flat floor (depth changes with r_floor) to a vertical obstacle/wall."""
    rays_b = pin.rays() @ body_from_camera(pin.pitch_deg).T
    fwd, left, up = rays_b[..., 0], rays_b[..., 1], rays_b[..., 2]
    horiz = np.hypot(fwd, left)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_floor = np.where(up < -1e-5, pin.height_m * horiz / -up, np.inf)
    az_deg = np.degrees(np.arctan2(left, fwd))
    inv_r = np.where(np.isfinite(r_floor) & (r_floor < 6.0), 1.0 / r_floor, 0.0)

    dv = 6
    if kind == "relative":
        dp = pred[dv:, :] - pred[:-dv, :]
        di = np.maximum(inv_r[dv:, :] - inv_r[:-dv, :], 1e-5)
        slope = np.pad(dp / di, ((dv, 0), (0, 0)), mode="edge")
    else:
        dp = pred[:-dv, :] - pred[dv:, :]
        dr = np.maximum(r_floor[:-dv, :] - r_floor[dv:, :], 1e-5)
        slope = np.pad(dp / dr, ((dv, 0), (0, 0)), mode="edge")

    im = rgb.astype(np.float32)
    step_v = 10
    rgb_step = np.linalg.norm(im[:-step_v, :] - im[step_v:, :], axis=-1)
    rgb_step = np.pad(rgb_step, ((0, step_v), (0, 0)), mode="edge")

    near_m = valid & (r_floor >= 0.80) & (r_floor <= 1.15) & (slope > 0)
    ref_slope = float(np.median(slope[near_m])) if near_m.sum() > 50 else 1.0

    edges = azimuth_edges(n_bins)
    scan = np.full(n_bins, max_r, dtype=np.float32)
    r_bins = np.linspace(0.80, max_r, 38)

    for b in range(n_bins):
        in_b = valid & (az_deg >= edges[b]) & (az_deg < edges[b + 1]) & (r_floor >= 0.80) & (r_floor <= max_r)
        if in_b.sum() < 30:
            continue
        prof_slope, prof_rgb = [], []
        for k in range(len(r_bins) - 1):
            c = in_b & (r_floor >= r_bins[k]) & (r_floor < r_bins[k + 1])
            if c.sum() < 4:
                prof_slope.append(np.nan)
                prof_rgb.append(0.0)
            else:
                prof_slope.append(float(np.median(slope[c])))
                prof_rgb.append(float(np.median(rgb_step[c])))
        for k in range(1, len(r_bins) - 1):
            if not np.isfinite(prof_slope[k]):
                continue
            if prof_slope[k] < 0.18 * ref_slope and (prof_rgb[k] > 18.0 or (k + 1 < len(prof_slope) and prof_slope[k + 1] < 0.18 * ref_slope)):
                scan[b] = float(r_bins[k])
                break
    return scan


def pointcloud_obstacle_scan(depth: np.ndarray, valid: np.ndarray, pin: Pinhole, max_r: float = MAX_SCAN_M,
                             n_bins: int = N_BINS) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project metric depth to 3D body points, fit the floor plane, and return (ranges_m, obstacle_points_b)."""
    fd = floor_depth(pin)
    keep = valid & np.isfinite(depth) & (depth > 0.25) & (depth < max_r) & edge_mask(depth)
    pts_b = backproject(np.where(keep, depth, 0.0), pin) @ body_from_camera(pin.pitch_deg).T
    pts_b[..., 2] += pin.height_m

    fl_mask = keep & np.isfinite(fd) & (fd < 4.0) & (np.abs(depth / fd - 1.0) < 0.15)
    if fl_mask.sum() >= 300:
        P = pts_b[fl_mask][::8].astype(np.float64)
        A = np.stack([P[:, 0], P[:, 1], np.ones(len(P))], axis=1)
        coef = np.linalg.solve(A.T @ A + 1e-4 * np.eye(3), A.T @ P[:, 2])
        z_floor = coef[0] * pts_b[..., 0] + coef[1] * pts_b[..., 1] + coef[2]
    else:
        z_floor = 0.0
    h_above = pts_b[..., 2] - z_floor
    closer_than_floor = (~np.isfinite(fd)) | (depth < 0.86 * fd)
    obs = keep & closer_than_floor & (h_above > OBS_Z_MIN_M) & (h_above < OBS_Z_MAX_M) & (pts_b[..., 0] > 0.25)

    obs_pts = pts_b[obs].astype(np.float32)
    if len(obs_pts) > 600:
        step = max(1, len(obs_pts) // 600)
        obs_pts = obs_pts[::step]

    x, y = pts_b[..., 0][obs], pts_b[..., 1][obs]
    r = np.hypot(x, y)
    az = np.degrees(np.arctan2(y, x))
    edges = azimuth_edges(n_bins)
    scan = np.full(n_bins, max_r, dtype=np.float32)
    if len(r):
        idx = np.clip(np.digitize(az, edges) - 1, 0, n_bins - 1)
        for b in range(n_bins):
            rb = r[idx == b]
            if len(rb) >= 12:
                scan[b] = float(np.percentile(rb, 5))
    return scan, obs_pts


def build_polar_scan(ranges_m: np.ndarray, method: str = "stixel", floor_inliers: float = 1.0,
                     points_b: Optional[np.ndarray] = None, safe_radius_m: float = R_SAFE_M) -> PolarScan:
    centers = azimuth_centers(len(ranges_m))
    rng = np.clip(np.asarray(ranges_m, dtype=np.float32), 0.25, MAX_SCAN_M)
    safe = inflate_ranges(rng, centers, safe_radius_m=safe_radius_m)
    fwd = float(np.min(safe[np.abs(centers) <= FORWARD_CONE_DEG]))
    left = float(np.max(safe[centers > FORWARD_CONE_DEG])) if np.any(centers > FORWARD_CONE_DEG) else fwd
    right = float(np.max(safe[centers < -FORWARD_CONE_DEG])) if np.any(centers < -FORWARD_CONE_DEG) else fwd
    return PolarScan(
        azimuths_deg=centers.tolist(),
        ranges_m=rng.tolist(),
        safe_ranges_m=safe.tolist(),
        forward_clear_m=fwd,
        left_clear_m=left,
        right_clear_m=right,
        method=method,
        floor_inliers=floor_inliers,
        points_b=points_b,
    )


class ObstacleScanner:
    """Rectifies a camera frame and computes a PolarScan using monocular depth + stixels (or fast NumPy stixels)."""

    def __init__(self, mode: str = "auto", depth_kind: str = "relative", device: Optional[str] = None) -> None:
        self.mode = mode  # "auto", "depth", or "fast"
        self.depth_kind = depth_kind
        self.device = device
        self._depth = None
        self._depth_failed = False
        self._rect_fisheye = Rectifier(r1_fisheye(1280, 720, sim=True), W, H)  # TODO real robot: R1 calibration (geometry.R1_CAM_*)
        self._rect_pinhole = Rectifier(sim_pinhole(1280, 800), W, H)

    def _get_depth(self):
        if self.mode == "fast" or self._depth_failed:
            return None
        if self._depth is not None:
            return self._depth
        try:
            from .recon.live import Depth
            self._depth = Depth(self.depth_kind, self.device)
            return self._depth
        except Exception:
            if self.mode == "depth":
                raise
            self._depth_failed = True
            return None

    def rectify(self, frame_rgb: np.ndarray, camera_kind: str = "equidistant") -> Tuple[np.ndarray, np.ndarray, Pinhole]:
        rect = self._rect_pinhole if camera_kind == "pinhole" else self._rect_fisheye
        rgb, valid = rect(frame_rgb)
        return rgb, valid, rect.pinhole

    def scan(self, frame_rgb: np.ndarray, camera_kind: str = "equidistant") -> PolarScan:
        rgb, valid, pin = self.rectify(frame_rgb, camera_kind=camera_kind)
        depth_model = self._get_depth()
        if depth_model is not None:
            pred = depth_model(rgb)
            d, info = robust_floor_scale(pred, valid, pin, self.depth_kind)
            stix = stixel_depth_scan(rgb, pred, valid, pin, self.depth_kind)
            if d is not None:
                pc_scan, obs_pts = pointcloud_obstacle_scan(d, valid, pin)
                combined = np.minimum(pc_scan, stix)
                return build_polar_scan(combined, method=f"depth({self.depth_kind})+stixel",
                                        floor_inliers=float(info.get("floor_inliers", 1.0)), points_b=obs_pts)
            return build_polar_scan(stix, method=f"stixel({self.depth_kind})", floor_inliers=0.0)
        fast = rgb_stixel_scan(rgb, valid, pin)
        return build_polar_scan(fast, method="stixel(rgb)", floor_inliers=1.0)


# -- Tangent-Bug / VFH+ local obstacle avoidance planner ------------------------------------------------------------

def plan_avoidance(
    scan: PolarScan,
    goal_bearing_deg: Optional[float],
    goal_distance_m: Optional[float] = None,
    avoid_side: float = 0.0,
    forward_clear_m: float = 1.0,
    stop_short_m: float = STOP_SHORT_M,
    turn_deadband_deg: float = 12.0,
    turn_min_deg: float = 10.0,
    turn_max_deg: float = 60.0,
    max_step_m: float = 0.8,
) -> Optional[Tuple[Dict[str, float], str, float]]:
    """Compute an obstacle-avoiding move when an intermediate obstacle blocks the direct path to the goal.

    Returns `(move, why, new_avoid_side)` when avoidance should override the nominal move, or `None` when the direct
    line to the goal is clear of intermediate obstacles.
    """
    az = np.asarray(scan.azimuths_deg, dtype=np.float32)
    safe = np.asarray(scan.safe_ranges_m, dtype=np.float32)

    target_deg = 0.0 if goal_bearing_deg is None else float(goal_bearing_deg)
    target_clamped = float(np.clip(target_deg, az[0], az[-1]))
    direct_safe_m = scan.safe_at(target_clamped)
    fwd_safe_m = scan.forward_clear_m

    # If the obstacle IS the goal itself (within 0.40 m of goal_distance_m), let the normal goal approach/stop handle it
    if goal_distance_m is not None and abs(target_deg) <= turn_deadband_deg and goal_distance_m <= fwd_safe_m + 0.35:
        return None
    if abs(avoid_side) < 1.5 and goal_distance_m is not None and abs(target_deg) <= 45.0 and goal_distance_m <= direct_safe_m + 0.35 and fwd_safe_m >= forward_clear_m:
        return None

    max_side_clear = max(scan.left_clear_m, scan.right_clear_m)
    # Start steering around an intermediate obstacle early (~1.6 m out) when a much clearer side corridor (>= 2.0 m) is open
    early_trigger_m = 1.60 if (max_side_clear >= 2.0 and (goal_distance_m is None or goal_distance_m > direct_safe_m + 0.6)) else forward_clear_m
    trigger_m = max(forward_clear_m, GAP_CLEAR_M if avoid_side != 0.0 else early_trigger_m)

    # If we just turned to face an open tangent (abs(avoid_side) >= 1.5), take at least one forward step along it before turning back.
    just_turned = (abs(avoid_side) >= 1.5 and fwd_safe_m >= forward_clear_m)
    direct_blocked = (direct_safe_m < trigger_m) or just_turned
    ahead_blocked = (fwd_safe_m < forward_clear_m)

    if not direct_blocked and not ahead_blocked:
        return None

    # A passable gap must actually be clearer than the obstacle we are avoiding
    req_gap_m = max(GAP_CLEAR_M, min(trigger_m + 0.25, max_side_clear - 0.1))
    passable = np.where(safe >= req_gap_m)[0]
    if len(passable) == 0:
        passable = np.where(safe >= GAP_CLEAR_M)[0]
    if len(passable) == 0:
        # No gap >= 1.15 m inside the current -50..+50 deg view: turn toward the clearer side to find a way around
        side = math.copysign(1.0, avoid_side) if avoid_side != 0.0 else (1.0 if scan.left_clear_m >= scan.right_clear_m else -1.0)
        deg = 35.0 * side
        return {"turn_deg": deg}, "obstacle at %.1f m ahead: turning %s %.0f deg to find open gap" % (
            fwd_safe_m, "left" if side > 0 else "right", abs(deg)
        ), side * 2.0

    # Score passable gaps: prefer directions close to target_deg, with deeper clearance, and hysteresis toward avoid_side
    best_i = None
    best_cost = 1e9
    for i in passable:
        cand_deg = float(az[i])
        dist_to_goal = abs(cand_deg - target_deg)
        # Hysteresis: penalize switching sides once committed to bypassing an obstacle on the left (>0) or right (<0)
        side_pen = 65.0 if (avoid_side > 0 and cand_deg < -2.0) or (avoid_side < 0 and cand_deg > 2.0) else 0.0
        clear_bonus = 4.0 * min(float(safe[i]), 3.5)
        cost = dist_to_goal + side_pen - clear_bonus
        if cost < best_cost:
            best_cost = cost
            best_i = int(i)

    gap_deg = float(az[best_i])  # type: ignore[index]
    gap_safe_m = float(safe[best_i])  # type: ignore[index]
    base_side = math.copysign(1.0, avoid_side) if avoid_side != 0.0 else (1.0 if gap_deg >= 0 else -1.0)

    # Anti-oscillation tangent rule: if we are ALREADY facing a passable corridor (|gap_deg| <= deadband or just_turned)
    # and the forward cone (-10..+10 deg) is clear, walk forward along the open tangent!
    if (abs(gap_deg) <= turn_deadband_deg or just_turned) and fwd_safe_m >= forward_clear_m:
        step = min(AVOID_STEP_M, max_step_m, fwd_safe_m - stop_short_m)
        if step >= 0.15:
            return (
                {"forward_m": round(step, 2)},
                "bypassing obstacle (goal at %+.0f deg blocked at %.1f m; %.1f m clear ahead): forward %.2f m" % (
                    target_deg, direct_safe_m, fwd_safe_m, step
                ),
                base_side,  # 1.0 or -1.0: forward step taken
            )

    # Otherwise turn to align with the open tangent gap (always turning toward base_side when clearing the forward cone)
    if base_side > 0 and gap_deg < turn_min_deg:
        eff_gap_deg = max(gap_deg, 15.0)
    elif base_side < 0 and gap_deg > -turn_min_deg:
        eff_gap_deg = min(gap_deg, -15.0)
    else:
        eff_gap_deg = gap_deg
    turn_deg = math.copysign(min(max(abs(eff_gap_deg), turn_min_deg), turn_max_deg), eff_gap_deg)
    return (
        {"turn_deg": round(turn_deg, 1)},
        "obstacle at %.1f m blocking path: steering %s %.0f deg toward open gap (%.1f m clear)" % (
            min(fwd_safe_m, direct_safe_m), "left" if turn_deg > 0 else "right", abs(turn_deg), gap_safe_m
        ),
        base_side * 2.0,  # +-2.0: just turned, step forward next
    )


# -- 2D metric Occupancy Grid in map coordinates --------------------------------------------------------------------

class OccupancyGrid:
    """2D log-odds occupancy grid (x forward, y left, in metres) built from camera PolarScans and dead-reckoned/odom poses."""

    def __init__(self, cell_m: float = 0.12, max_cells: int = 4000) -> None:
        self.cell_m = cell_m
        self.max_cells = max_cells
        self.log_odds: Dict[Tuple[int, int], float] = {}

    def clear(self) -> None:
        self.log_odds.clear()

    def update(self, x: float, y: float, yaw: float, scan: PolarScan, max_r: float = MAX_SCAN_M) -> None:
        """Ray-cast each azimuth bin: mark cells along the ray as free (-0.4) and obstacle hits (< max_r - 0.15) as occupied (+0.95)."""
        c = self.cell_m
        for az_deg, rng in zip(scan.azimuths_deg, scan.ranges_m):
            r = float(rng)
            ang = yaw + math.radians(float(az_deg))
            ca, sa = math.cos(ang), math.sin(ang)
            free_len = min(r - 0.08, max_r - 0.1)
            steps = int(max(0.0, free_len) / (c * 0.8))
            for s in range(2, steps):
                d = s * c * 0.8
                ix, iy = int(math.floor((x + d * ca) / c)), int(math.floor((y + d * sa) / c))
                self.log_odds[(ix, iy)] = max(-3.0, self.log_odds.get((ix, iy), 0.0) - 0.35)
            if r < max_r - 0.15:
                ox, oy = x + r * ca, y + r * sa
                ix, iy = int(math.floor(ox / c)), int(math.floor(oy / c))
                self.log_odds[(ix, iy)] = min(4.0, self.log_odds.get((ix, iy), 0.0) + 0.95)
        if len(self.log_odds) > self.max_cells:
            # Prune weakly-observed free cells first
            keep = sorted(self.log_odds.items(), key=lambda kv: abs(kv[1]), reverse=True)[: self.max_cells]
            self.log_odds = dict(keep)

    def occupied_cells(self, min_prob: float = 0.65) -> List[Dict[str, float]]:
        """Occupied grid cell centres in map metres: [{"x", "y", "p"}]."""
        thr = math.log(min_prob / (1.0 - min_prob))
        c = self.cell_m
        out = []
        for (ix, iy), lo in self.log_odds.items():
            if lo >= thr:
                p = 1.0 / (1.0 + math.exp(-lo))
                out.append({"x": round((ix + 0.5) * c, 2), "y": round((iy + 0.5) * c, 2), "p": round(p, 2)})
        return out


# -- MoGe-2 600-token ONNX / RK3588 NPU host post-processing & 3D DenseVoxelGrid (from r1-depth-bench) ---------------

NET_W, NET_H = 420, 280


def head_depth(h: np.ndarray, scale: Any, f_px: float, src_w: int = W, src_h: int = H) -> np.ndarray:
    """MoGe-2 head output (3, H_net, W_net) before its final resize -> metric z-depth on the H_net x W_net grid.
    Cutting the RK3588 RKNN model at the head output avoids the NPU register bit-width overflow and gives 1.0000
    correlation with ONNX/PyTorch in 2.8 ms of NumPy."""
    _, h_net, w_net = h.shape
    z = np.exp(np.clip(h[2].astype(np.float32), -10.0, 10.0))
    x, y = h[0].astype(np.float32) * z, h[1].astype(np.float32) * z
    fx, fy = f_px * w_net / src_w, f_px * h_net / src_h
    v, u = np.mgrid[0:h_net, 0:w_net]
    a = ((u + 0.5) - w_net / 2.0) / fx
    b = ((v + 0.5) - h_net / 2.0) / fy
    s = ((a * (x - a * z)).sum() + (b * (y - b * z)).sum()) / max(float((a * a).sum() + (b * b).sum()), 1e-9)
    d = (z + s) * float(np.ravel(scale)[0])
    d[d <= 0] = np.nan
    return d.astype(np.float32)


class MogeHost:
    """Host wrapper for 280x420 (600-token) MoGe-2 ViT-S (ONNX or RKNN NPU runner)."""

    def __init__(self, run: Any, f_px: float, src_w: int = W, src_h: int = H) -> None:
        self.run = run
        self.f_px = f_px
        self.fx = f_px * NET_W / src_w
        self.fy = f_px * NET_H / src_h
        v, u = np.mgrid[0:NET_H, 0:NET_W]
        self.a = ((u + 0.5) - NET_W / 2.0) / self.fx
        self.b = ((v + 0.5) - NET_H / 2.0) / self.fy
        self.src = (src_w, src_h)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        from PIL import Image

        x = np.asarray(Image.fromarray(rgb).resize((NET_W, NET_H), Image.BILINEAR), np.float32) / 255.0
        out = self.run(x.transpose(2, 0, 1)[None])
        if len(out) == 2:
            d = head_depth(out[0][0], out[1], self.f_px, self.src[0], self.src[1])
            return np.asarray(Image.fromarray(d).resize(self.src, Image.NEAREST), np.float32)
        pts, mask, scale = out
        P, m = pts[0], mask[0] > 0.5
        if P.shape[0] == 3 and P.ndim == 3:
            P = P.transpose(1, 2, 0)
        a, b, z = self.a[m], self.b[m], P[..., 2][m]
        num = (a * (P[..., 0][m] - a * z)).sum() + (b * (P[..., 1][m] - b * z)).sum()
        s = num / max(float((a * a).sum() + (b * b).sum()), 1e-9)
        depth = (P[..., 2] + s) * float(np.ravel(scale)[0])
        depth[~m | (depth <= 0)] = np.nan
        return np.asarray(Image.fromarray(depth.astype(np.float32)).resize(self.src, Image.NEAREST), np.float32)


class DenseVoxelGrid:
    """Tesla-style 3D log-odds voxel grid (5 cm voxels, free-space ray carving + RANSAC floor-plane height reference)."""

    def __init__(self, vox_m: float = 0.05, lo: Tuple[float, float, float] = (-10.0, -10.0, -1.0),
                 size_m: Tuple[float, float, float] = (20.0, 20.0, 4.0)) -> None:
        self.vox = vox_m
        self.lo = np.floor(np.array(lo) / vox_m).astype(np.int64)
        self.shape = tuple(int(round(v / vox_m)) for v in size_m)
        self.grid = np.zeros(self.shape, np.float32)

    def carve(self, origin_vox: np.ndarray, dirs: np.ndarray, s_from: np.ndarray, s_to: np.ndarray, hits: np.ndarray,
              lv_free: float = -0.40, lv_occ: float = 0.85, l_min: float = -2.0, l_max: float = 3.5) -> None:
        """One frame's rays: lower every voxel at steps [s_from, s_to) of each ray (voxel of step s: floor(origin_vox +
        dirs * s), float32, in voxels), then raise the hit voxels. A voxel changes at most once per pass, however many
        rays cross it. Uses the native kernel (r1ai.native, Rust) when it is built, else NumPy; both give the same grid."""
        from . import native

        if native.lib() is not None:
            if getattr(self, "_stamp", None) is None:
                self._stamp, self._frame = np.zeros(self.shape, np.uint8), 0
            k = self._frame % 127
            if k == 0:
                self._stamp.fill(0)  # marks 1..254 are reused every 127 frames
            self._frame += 1
            native.carve(self.grid, self._stamp, self.lo, origin_vox, dirs, s_from, s_to, hits, lv_free, lv_occ, l_min,
                         l_max, 2 * k + 1, 2 * k + 2)
            return
        cnt = np.maximum(s_to - s_from, 0)
        ray = np.repeat(np.arange(len(cnt)), cnt)
        step = np.arange(len(ray)) - np.repeat(np.cumsum(cnt) - cnt, cnt) + s_from[ray]
        free = np.floor(origin_vox.astype(np.float32) + dirs[ray] * step[:, None].astype(np.float32)).astype(np.int64)
        self.update_keys(free, lv_free, l_min, l_max)
        self.update_keys(hits, lv_occ, l_min, l_max)

    def update_keys(self, keys: np.ndarray, lv: float, l_min: float = -2.0, l_max: float = 3.5) -> None:
        if len(keys) == 0:
            return
        k = keys - self.lo
        s0, s1, s2 = self.shape
        # one unsigned compare per axis is the bounds check (negatives wrap to huge); no np.unique: a voxel listed
        # twice gets the same new value written twice, so the result is the same without sorting a million keys
        ku = k.astype(np.uint64, copy=False)
        ok = (ku[:, 0] < s0) & (ku[:, 1] < s1) & (ku[:, 2] < s2)
        k = k[ok]
        if not len(k):
            return
        flat = (k[:, 0] * s1 + k[:, 1]) * s2 + k[:, 2]
        f = self.grid.reshape(-1)
        v = f[flat]  # one gather, then in place: no temporaries the size of the key list
        v += np.float32(lv)
        np.clip(v, l_min, l_max, out=v)
        f[flat] = v

    def integrate_depth(self, depth: np.ndarray, valid: np.ndarray, pin: Pinhole, c2w: np.ndarray, stride: int = 3) -> int:
        """Carve free space along camera rays and mark endpoints as occupied, with z measured above the fitted floor."""
        v, u = np.mgrid[0:pin.height:stride, 0:pin.width:stride]
        rays = np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones_like(u, float)], -1)
        d = depth[::stride, ::stride]
        ok = valid[::stride, ::stride] & np.isfinite(d) & (d > 0.3) & (d < 5.0)
        if ok.sum() < 50:
            return 0
        Pc = rays[ok] * d[ok][:, None]
        dist = np.linalg.norm(Pc, axis=1)
        t = np.arange(int(np.ceil(dist.max() / self.vox)))[None, :] * self.vox
        mask = t < (dist[:, None] - 1.5 * self.vox)
        Fc = ((Pc / dist[:, None])[:, None, :] * t[..., None])[mask]

        # Fit floor plane in camera coordinates on lower image
        fd = floor_depth(pin)[::stride, ::stride]
        rows = (np.arange(pin.height)[::stride] >= pin.height * 0.6)[:, None]
        m_fl = ok & rows & np.isfinite(fd) & (fd < 4.0)
        if m_fl.sum() >= 60:
            P_fl = (rays[m_fl] * d[m_fl][:, None])[::4]
            n_true = body_from_camera(pin.pitch_deg).T @ np.array([0.0, 0.0, -1.0])
            c = P_fl.mean(0)
            nrm = np.linalg.eigh(np.cov((P_fl - c).T))[1][:, 0]
            if nrm @ n_true < 0:
                nrm = -nrm
            h_fl = float(nrm @ c)
            to_map = lambda X: np.c_[(X @ c2w[:3, :3].T + c2w[:3, 3])[:, :2], h_fl - X @ nrm]
        else:
            to_map = lambda X: X @ c2w[:3, :3].T + c2w[:3, 3]

        hits = np.floor(to_map(Pc) / self.vox).astype(np.int64)
        free = np.floor(to_map(Fc) / self.vox).astype(np.int64)
        self.update_keys(free, -0.40)
        self.update_keys(hits, 0.85)
        return int(len(Pc))

    def costmap_2d(self, z_band: Tuple[float, float] = (0.10, 1.60)) -> List[Dict[str, float]]:
        """Project 3D occupied voxels in the robot body height band (0.10..1.60 m) to 2D obstacle cells."""
        z0 = max(0, int(math.floor(z_band[0] / self.vox)) - int(self.lo[2]))
        z1 = min(self.shape[2], int(math.ceil(z_band[1] / self.vox)) - int(self.lo[2]))
        if z0 >= z1:
            return []
        band = self.grid[:, :, z0:z1].max(axis=2)
        ix, iy = np.nonzero(band > 0.5)
        out = []
        for x_i, y_i in zip(ix[:1500], iy[:1500]):
            lo = float(band[x_i, y_i])
            wx = round((int(x_i) + int(self.lo[0]) + 0.5) * self.vox, 2)
            wy = round((int(y_i) + int(self.lo[1]) + 0.5) * self.vox, 2)
            p = round(1.0 / (1.0 + math.exp(-lo)), 2)
            out.append({"x": wx, "y": wy, "p": p})
        return out


# -- 2D Bounding Box -> 3D Metric Landmark Back-Projection ----------------------------------------------------------

def locate_box_3d(
    box: Dict[str, float],
    frame_rgb: np.ndarray,
    camera_kind: str = "equidistant",
    depth_map: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Turn a normalized 0..1 2D bounding box {x, y, w, h} into 3D metric {bearing_deg, distance_m, height_m}
    using the rectified depth map when provided, or ground-plane ray intersection at the bottom of the box."""
    bx = float(np.clip(box.get("x", 0.4), 0.0, 0.99))
    by = float(np.clip(box.get("y", 0.4), 0.0, 0.99))
    bw = float(np.clip(box.get("w", 0.2), 0.01, 1.0 - bx))
    bh = float(np.clip(box.get("h", 0.2), 0.01, 1.0 - by))
    cx = bx + bw * 0.5
    cy = by + bh * 0.5
    bot_y = min(0.98, by + bh * 0.92)

    hfov = 100.0 if camera_kind == "pinhole" else 146.0
    bearing_deg = (0.5 - cx) * hfov

    if depth_map is not None and depth_map.ndim == 2:
        dh, dw = depth_map.shape
        u0 = int(np.clip((bx + 0.25 * bw) * dw, 0, dw - 1))
        u1 = max(u0 + 1, int(np.clip((bx + 0.75 * bw) * dw, 1, dw)))
        v0 = int(np.clip((by + 0.25 * bh) * dh, 0, dh - 1))
        v1 = max(v0 + 1, int(np.clip((by + 0.75 * bh) * dh, 1, dh)))
        patch = depth_map[v0:v1, u0:u1]
        valid_d = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 12.0)]
        if len(valid_d) > 0:
            z_d = float(np.median(valid_d))
            pin = Rectifier(sim_pinhole(1280, 800) if camera_kind == "pinhole" else r1_fisheye(1280, 720, sim=True), dw, dh).pinhole
            uc, vc = cx * dw, cy * dh
            ray_c = np.array([(uc - pin.cx) / pin.f, (vc - pin.cy) / pin.f, 1.0]) * z_d
            pt_b = body_from_camera(pin.pitch_deg) @ ray_c
            dist_m = float(math.hypot(pt_b[0], pt_b[1]))
            bear_rad = math.atan2(pt_b[1], pt_b[0])
            height_m = float(pt_b[2] + pin.height_m)
            return {
                "bearing_deg": round(math.degrees(bear_rad), 1),
                "distance_m": round(max(0.3, min(dist_m, 15.0)), 2),
                "height_m": round(max(0.0, min(height_m, 3.0)), 2),
            }

    # Ground-plane fallback: intersect the ray through the bottom of the bounding box with z = 0
    pitch_rad = math.radians(CAM_PITCH_DEG)
    vfov_rad = math.radians(hfov * 9.0 / 16.0)
    el_bot = -pitch_rad + (0.5 - bot_y) * vfov_rad
    el_mid = -pitch_rad + (0.5 - cy) * vfov_rad
    if el_bot < -0.05:
        dist_m = CAM_HEIGHT_M / -math.tan(el_bot)
    else:
        dist_m = 2.5
    dist_m = max(0.4, min(dist_m, 8.0))
    height_m = max(0.0, min(CAM_HEIGHT_M + dist_m * math.tan(el_mid), 2.5))
    return {
        "bearing_deg": round(bearing_deg, 1),
        "distance_m": round(dist_m, 2),
        "height_m": round(height_m, 2),
    }

