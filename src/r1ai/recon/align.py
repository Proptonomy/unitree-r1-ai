"""Put a reconstruction into the map frame: a similarity transform (rotation, translation, scale).

MapAnything returns cameras in its own frame (first camera at the origin, metric-ish scale). We know the same
cameras' poses in the map frame from dead reckoning (memory.py), drifting 10-30 %. Umeyama on the camera centres
alone is degenerate for the walks the robot makes (straight lines, turns on the spot): with collinear centres the
rotation about the walking direction is free and the floor can come out tilted. So every camera contributes three
points: its centre, a point one "arm" along its optical axis and one along its up axis. The arm is fixed in the map
frame and divided by the current scale estimate in the reconstruction frame, iterated a few times.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares s, R, t with dst ~= s * R @ src + t (Umeyama 1991). src, dst: (N, 3)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError("need matching (N, 3) point sets with N >= 3")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (a ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale and var_s > 1e-12 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def _augmented(T: np.ndarray, arm: float) -> np.ndarray:
    """Centre, centre + arm * optical axis, centre + arm * up (OpenCV camera: up = -y), for each 4x4 pose."""
    c = T[:, :3, 3]
    fwd = T[:, :3, 2]
    up = -T[:, :3, 1]
    return np.concatenate([c, c + arm * fwd, c + arm * up])


def align_cameras(src_c2w: np.ndarray, dst_c2w: np.ndarray, arm_m: float = 0.5, with_scale: bool = True,
                  iters: int = 4, robust: bool = True) -> Dict[str, object]:
    """Similarity that maps reconstruction cameras (src) onto map-frame cameras (dst); both (N, 4, 4) OpenCV cam-to-world.

    With robust=True and at least 6 cameras, cameras the reconstruction placed far off (centre residual above
    max(3 x median, 0.25 m), or orientation off by more than 3 x median and 10 degrees) are dropped and the fit is
    redone, twice at most: a feed-forward model sometimes misplaces a few views (textureless walls, repeated tiles).

    Returns {"s", "R", "t", "T" (4x4, scale folded in), "rms_m" (centre residual of the kept cameras, map frame),
    "rot_err_deg" (median angle between aligned and target orientations), "centre_spread_m", "inliers" (bool per camera)}.
    """
    src_c2w, dst_c2w = np.asarray(src_c2w, np.float64), np.asarray(dst_c2w, np.float64)
    if src_c2w.shape != dst_c2w.shape or len(src_c2w) < 1:
        raise ValueError("need the same cameras on both sides")
    keep = np.ones(len(src_c2w), bool)
    for _ in range(3 if robust and len(src_c2w) >= 6 else 0):
        out = _align(src_c2w[keep], dst_c2w[keep], arm_m, with_scale, iters)
        pos_err, rot_err = _residuals(out, src_c2w, dst_c2w)
        new = (pos_err <= max(3 * np.median(pos_err[keep]), 0.25)) & (rot_err <= max(3 * np.median(rot_err[keep]), 10.0))
        if new.sum() < max(3, len(keep) // 2) or (new == keep).all():
            break
        keep = new
    out = _align(src_c2w[keep], dst_c2w[keep], arm_m, with_scale, iters)
    out["inliers"] = keep
    return out


def _residuals(fit: Dict[str, object], src_c2w: np.ndarray, dst_c2w: np.ndarray):
    s, R, t = fit["s"], fit["R"], fit["t"]
    pos = np.linalg.norm((s * (R @ src_c2w[:, :3, 3].T)).T + t - dst_c2w[:, :3, 3], axis=1)
    Ra = np.einsum("ij,njk->nik", R, src_c2w[:, :3, :3])
    cosang = (np.einsum("nij,nij->n", Ra, dst_c2w[:, :3, :3]) - 1) / 2
    return pos, np.degrees(np.arccos(np.clip(cosang, -1, 1)))


def _align(src_c2w: np.ndarray, dst_c2w: np.ndarray, arm_m: float, with_scale: bool, iters: int) -> Dict[str, object]:
    cs, cd = src_c2w[:, :3, 3], dst_c2w[:, :3, 3]
    spread_s = float(np.sqrt(((cs - cs.mean(0)) ** 2).sum(1).mean()))
    spread_d = float(np.sqrt(((cd - cd.mean(0)) ** 2).sum(1).mean()))
    # first guess for the scale from the centres; a walk that only turned on the spot has none, so trust the
    # reconstruction's own (metric) scale there
    s = spread_d / spread_s if with_scale and spread_s > 1e-3 and spread_d > 0.05 else 1.0
    scale_free = with_scale and spread_d > 0.05
    for _ in range(iters):
        s_new, R, t = umeyama(_augmented(src_c2w, arm_m / s), _augmented(dst_c2w, arm_m), with_scale=scale_free)
        if not scale_free:
            s_new, R, t = 1.0, R, t
        done = abs(s_new - s) < 1e-6 * max(s, 1e-9)
        s = s_new
        if done:
            break
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = t
    aligned = (s * (R @ cs.T)).T + t
    rms = float(np.sqrt(((aligned - cd) ** 2).sum(1).mean()))
    Ra = np.einsum("ij,njk->nik", R, src_c2w[:, :3, :3])
    cosang = (np.einsum("nij,nij->n", Ra, dst_c2w[:, :3, :3]) - 1) / 2
    rot_err = float(np.degrees(np.median(np.arccos(np.clip(cosang, -1, 1)))))
    return {"s": float(s), "R": R, "t": t, "T": T, "rms_m": rms, "rot_err_deg": rot_err,
            "centre_spread_m": [round(spread_s, 3), round(spread_d, 3)]}


def apply_to_poses(T: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Move cam-to-world poses with a similarity T (rotation part re-normalised so poses stay rigid)."""
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    R = T[:3, :3] / s
    out = np.array(c2w, np.float64, copy=True)
    out[:, :3, :3] = np.einsum("ij,njk->nik", R, out[:, :3, :3])
    out[:, :3, 3] = (T[:3, :3] @ out[:, :3, 3].T).T + T[:3, 3]
    return out
