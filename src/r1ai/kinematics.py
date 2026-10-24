"""Forward and inverse kinematics for the R1 upper body.

The joint table is copied from unitree_ros robots/r1_a5_description/r1_a5.urdf
(BSD-3-Clause). Frames follow the URDF: x forward, y left, z up, with the
pelvis as the root.

The IK solves the 4 arm joints (shoulder pitch/roll/yaw, elbow) so that the
robot's upper arm and forearm point the same way as a human's. Matching
directions rather than positions makes it independent of body size.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# name: (parent, origin xyz, origin rpy, axis or None for a fixed joint)
_JOINTS: Dict[str, Tuple[Optional[str], Tuple[float, ...], Tuple[float, ...], Optional[Tuple[float, ...]]]] = {
    "waist_yaw": (None, (0, 0, 0), (0, 0, 0), (0, 0, 1)),
    "left_shoulder_pitch": ("waist_yaw", (0, 0.085688, 0.19749), (0.26187, 0, 0), (0, 1, 0)),
    "left_shoulder_roll": ("left_shoulder_pitch", (0.03445, 0.047132, -0.025693), (-0.26187, 0, 0), (1, 0, 0)),
    "left_shoulder_yaw": ("left_shoulder_roll", (-0.03445, 0.0043, -0.10835), (0, 0, 0), (0, 0, 1)),
    "left_elbow": ("left_shoulder_yaw", (0.016191, 0.026461, -0.082858), (0, 0, 0), (0, 1, 0)),
    "left_wrist_roll": ("left_elbow", (0.11218, -0.03002, -0.011702), (0, 0, 0), (1, 0, 0)),
    "right_shoulder_pitch": ("waist_yaw", (0, -0.085688, 0.19749), (-0.26187, 0, 0), (0, 1, 0)),
    "right_shoulder_roll": ("right_shoulder_pitch", (0.03445, -0.047132, -0.025693), (0.26187, 0, 0), (1, 0, 0)),
    "right_shoulder_yaw": ("right_shoulder_roll", (-0.03445, -0.0043, -0.10835), (0, 0, 0), (0, 0, 1)),
    "right_elbow": ("right_shoulder_yaw", (0.016191, -0.026461, -0.082858), (0, 0, 0), (0, 1, 0)),
    "right_wrist_roll": ("right_elbow", (0.11218, 0.03002, -0.011702), (0, 0, 0), (1, 0, 0)),
    "head_pitch": ("waist_yaw", (-0.006, 0.03155, 0.255), (0, 0, 0), (0, 1, 0)),
    "head_yaw": ("head_pitch", (0.0010126, -0.03155, 0.1165), (0, 0, 0), (0, 0, 1)),
    "camera": ("head_yaw", (0.066971, 0, -0.021637), (0, 0.349066, 0), None),
}

# The URDF wrist roll link has no further child, so we add a short hand
# segment along the forearm to get a usable "hand" point.
_HAND_OFFSET = np.array([0.08, 0.0, 0.0])

ARM_IK_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")


def _rot_rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rot_axis(axis: Sequence[float], q: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * k + (1 - np.cos(q)) * (k @ k)


_FIXED = {name: (_rot_rpy(*rpy), np.asarray(xyz, dtype=float)) for name, (_, xyz, rpy, _) in _JOINTS.items()}


def frames(q: Dict[str, float]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """World (pelvis) rotation and position of every joint frame, after the joint rotates."""
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, (parent, _, _, axis) in _JOINTS.items():
        r_fix, p_fix = _FIXED[name]
        if parent is None:
            r_parent, p_parent = np.eye(3), np.zeros(3)
        else:
            r_parent, p_parent = out[parent]
        r = r_parent @ r_fix
        p = p_parent + r_parent @ p_fix
        if axis is not None:
            r = r @ _rot_axis(axis, q.get(name, 0.0))
        out[name] = (r, p)
    return out


def keypoints(q: Dict[str, float]) -> Dict[str, List[float]]:
    """Shoulder, elbow, wrist and hand positions for both arms, plus head and camera."""
    f = frames(q)
    pts: Dict[str, List[float]] = {}
    for side in ("left", "right"):
        pts[side + "_shoulder"] = f[side + "_shoulder_pitch"][1].tolist()
        pts[side + "_elbow"] = f[side + "_elbow"][1].tolist()
        r_w, p_w = f[side + "_wrist_roll"]
        pts[side + "_wrist"] = p_w.tolist()
        pts[side + "_hand"] = (p_w + r_w @ _HAND_OFFSET).tolist()
    pts["neck"] = f["head_pitch"][1].tolist()
    pts["head"] = f["head_yaw"][1].tolist()
    pts["camera"] = f["camera"][1].tolist()
    pts["pelvis"] = [0.0, 0.0, 0.0]
    return pts


def _arm_chain(side: str):
    """Fixed transforms of the arm chain, precomputed once per side."""
    names = [side + "_" + j for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")]
    return [(_FIXED[n][0], _FIXED[n][1], np.asarray(_JOINTS[n][3], dtype=float)) for n in names]


_ARM_CHAINS = {side: _arm_chain(side) for side in ("left", "right")}


def arm_directions(side: str, q4: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Unit upper-arm (shoulder->elbow) and forearm (elbow->wrist) directions in the torso frame.

    Same result as frames() for these joints, but only walks the arm chain, because the IK calls it a lot.
    """
    chain = _ARM_CHAINS[side]
    r = np.eye(3)
    p = np.zeros(3)
    pts = []
    for i, (r_fix, p_fix, axis) in enumerate(chain):
        p = p + r @ p_fix
        r = r @ r_fix
        pts.append(p)
        if i < 4:
            r = r @ _rot_axis(axis, float(q4[i]))
    shoulder, elbow, wrist = pts[0], pts[3], pts[4]
    upper = elbow - shoulder
    fore = wrist - elbow
    return upper / np.linalg.norm(upper), fore / np.linalg.norm(fore)


def solve_arm(
    side: str,
    upper_dir: Sequence[float],
    fore_dir: Sequence[float],
    limits: Dict[str, Tuple[float, float]],
    q_init: Optional[Sequence[float]] = None,
    smooth: float = 0.02,
    iters: int = 20,
) -> np.ndarray:
    """Find shoulder pitch/roll/yaw and elbow that point the arm like (upper_dir, fore_dir).

    Directions are in the torso frame (x forward, y left, z up). Damped
    least squares with a numerical Jacobian, projected onto the joint limits.
    `smooth` pulls the solution toward q_init, which keeps the shoulder yaw
    from jumping when the arm is straight and yaw is undefined. With a warm
    start (q_init) only that seed is solved unless the fit is poor, so it is
    fast enough to run every webcam frame.
    """
    u = np.asarray(upper_dir, dtype=float)
    u = u / np.linalg.norm(u)
    w = np.asarray(fore_dir, dtype=float)
    w = w / np.linalg.norm(w)
    names = [side + "_" + j for j in ARM_IK_JOINTS]
    lo = np.array([limits[n][0] for n in names])
    hi = np.array([limits[n][1] for n in names])

    def residual(q: np.ndarray, q_ref: Optional[np.ndarray]) -> np.ndarray:
        du, dw = arm_directions(side, q)
        reg = smooth * (q - q_ref) if q_ref is not None else np.zeros(4)
        return np.concatenate([du - u, dw - w, reg])

    def solve(seed: np.ndarray, q_ref: Optional[np.ndarray]) -> Tuple[np.ndarray, float]:
        q = seed.copy()
        lam = 1e-2
        r = residual(q, q_ref)
        cost = float(r @ r)
        eye = np.eye(4)
        for _ in range(iters):
            jac = np.empty((r.size, 4))
            for k in range(4):
                dq = q.copy()
                dq[k] += 1e-5
                jac[:, k] = (residual(dq, q_ref) - r) / 1e-5
            step = np.linalg.solve(jac.T @ jac + lam * eye, -jac.T @ r)
            q_new = np.clip(q + step, lo, hi)
            r_new = residual(q_new, q_ref)
            new_cost = float(r_new @ r_new)
            if new_cost < cost:
                q, r, cost, lam = q_new, r_new, new_cost, max(lam * 0.5, 1e-6)
                if cost - new_cost < 1e-10 and np.linalg.norm(step) < 1e-5:
                    break
            else:
                lam *= 4.0
                if lam > 1e4:
                    break
        return q, cost

    roll_out = 1.0 if side == "left" else -1.0
    fixed_seeds = [[0.0, 0.0, 0.0, 1.2], [-1.5, 0.2 * roll_out, 0.0, 0.5], [0.0, 1.4 * roll_out, 0.0, 1.0], [-2.8, 0.2 * roll_out, 0.0, 1.0]]

    best_q, best_cost = None, np.inf
    if q_init is not None:
        q_ref = np.clip(np.asarray(q_init, dtype=float), lo, hi)
        best_q, best_cost = solve(q_ref, q_ref)
        # Directions off by < ~10 degrees: good enough, and staying near the previous frame keeps motion smooth.
        if best_cost < 0.06:
            return best_q
    for s in fixed_seeds:
        q, cost = solve(np.clip(np.array(s), lo, hi), None)
        if cost < best_cost - 1e-9:
            best_q, best_cost = q, cost
    return best_q


def angle_between(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))
