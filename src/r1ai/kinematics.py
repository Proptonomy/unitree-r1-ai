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
    "left_hip_pitch": (None, (0.0325, 0.070467, -0.090235), (-0.436332, 0, 0), (0, 1, 0)),
    "left_hip_roll": ("left_hip_pitch", (0.0248, 0.045, -0.053), (0.436332, 0, 0), (1, 0, 0)),
    "left_hip_yaw": ("left_hip_roll", (-0.019451, -0.0006, -0.0618), (0, 0, 0), (0, 0, 1)),
    "left_knee": ("left_hip_yaw", (-0.02315, 0.01866, -0.159301), (0, 0, 0), (0, 1, 0)),
    "left_ankle_pitch": ("left_knee", (-0.016814, -0.020581, -0.309175), (0, 0, 0), (0, 1, 0)),
    "left_ankle_roll": ("left_ankle_pitch", (0, 0, 0), (0, 0, 0), (1, 0, 0)),
    "right_hip_pitch": (None, (0.0325, -0.070467, -0.090235), (0.436332, 0, 0), (0, 1, 0)),
    "right_hip_roll": ("right_hip_pitch", (0.0248, -0.045, -0.053), (-0.436332, 0, 0), (1, 0, 0)),
    "right_hip_yaw": ("right_hip_roll", (-0.019451, 0.0006, -0.0618), (0, 0, 0), (0, 0, 1)),
    "right_knee": ("right_hip_yaw", (-0.02315, -0.01866, -0.159301), (0, 0, 0), (0, 1, 0)),
    "right_ankle_pitch": ("right_knee", (-0.016814, 0.020581, -0.309175), (0, 0, 0), (0, 1, 0)),
    "right_ankle_roll": ("right_ankle_pitch", (0, 0, 0), (0, 0, 0), (1, 0, 0)),
}

# The URDF wrist roll link has no further child, so we add a short hand
# segment along the forearm to get a usable "hand" point.
_HAND_OFFSET = np.array([0.08, 0.0, 0.0])
_FOOT_OFFSET = np.array([0.09, 0.0, -0.035])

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
    """Shoulder, elbow, wrist and hand positions for both arms, hip/knee/ankle/foot for both legs, plus head and camera."""
    f = frames(q)
    pts: Dict[str, List[float]] = {}
    for side in ("left", "right"):
        pts[side + "_shoulder"] = f[side + "_shoulder_pitch"][1].tolist()
        pts[side + "_elbow"] = f[side + "_elbow"][1].tolist()
        r_w, p_w = f[side + "_wrist_roll"]
        pts[side + "_wrist"] = p_w.tolist()
        pts[side + "_hand"] = (p_w + r_w @ _HAND_OFFSET).tolist()
        pts[side + "_hip"] = f[side + "_hip_roll"][1].tolist()
        pts[side + "_knee"] = f[side + "_knee"][1].tolist()
        r_a, p_a = f[side + "_ankle_roll"]
        pts[side + "_ankle"] = p_a.tolist()
        pts[side + "_foot"] = (p_a + r_a @ _FOOT_OFFSET).tolist()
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


# A relaxed arm (pitch, roll, yaw, elbow) the IK leans toward when the target leaves it a choice.
_REST = {"left": np.array([0.0, 0.15, 0.0, 1.2]), "right": np.array([0.0, -0.15, 0.0, 1.2])}
# Posture weights. Pitch/roll: just enough to prefer lifting the arm sideways over swinging it
# up and over the head (both point the same way). Elbow: none.
_POSTURE = np.array([0.05, 0.02, 0.05, 0.0])
# Extra shoulder-yaw weight when the human arm is straight: yaw is then unobservable, and
# without this the solver twists yaw to its end stop to make up for the R1's link offsets.
_STRAIGHT_YAW = 1.0
_STRAIGHT_BEND = 0.6  # rad of human elbow bend by which the extra yaw weight has faded out


def solve_arm(
    side: str,
    upper_dir: Sequence[float],
    fore_dir: Sequence[float],
    limits: Dict[str, Tuple[float, float]],
    q_init: Optional[Sequence[float]] = None,
    smooth: float = 0.2,
    iters: int = 25,
    max_jump: float = 0.5,
) -> np.ndarray:
    """Find shoulder pitch/roll/yaw and elbow that point the arm like (upper_dir, fore_dir).

    Directions are in the torso frame (x forward, y left, z up). Damped
    least squares with a numerical Jacobian, projected onto the joint limits,
    with a small pull toward a natural posture (see _POSTURE).

    With a warm start (q_init, the previous frame's answer) that seed is
    solved first, with `smooth` pulling toward it so motion stays continuous.
    The fixed seeds are only tried when that fit is poor, and only replace it
    when clearly better and close by (`max_jump` rad per joint). A target the
    arm can only reach through a different configuration (e.g. above the
    shoulder-roll limit) is therefore not chased: the arm stops at its limit
    instead of swinging through a whole new path. Without q_init (first frame,
    or the person was lost) any configuration is allowed.
    """
    u = np.asarray(upper_dir, dtype=float)
    u = u / np.linalg.norm(u)
    w = np.asarray(fore_dir, dtype=float)
    w = w / np.linalg.norm(w)
    names = [side + "_" + j for j in ARM_IK_JOINTS]
    lo = np.array([limits[n][0] for n in names])
    hi = np.array([limits[n][1] for n in names])
    rest = _REST[side]
    weights = _POSTURE.copy()
    weights[2] += _STRAIGHT_YAW * max(0.0, 1.0 - angle_between(u, w) / _STRAIGHT_BEND)

    def residual(q: np.ndarray, q_ref: Optional[np.ndarray]) -> np.ndarray:
        du, dw = arm_directions(side, q)
        reg = smooth * (q - q_ref) if q_ref is not None else np.zeros(4)
        return np.concatenate([du - u, dw - w, weights * (q - rest), reg])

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
                done = cost - new_cost < 1e-9
                q, r, cost, lam = q_new, r_new, new_cost, max(lam * 0.5, 1e-6)
                if done:
                    break
            else:
                lam *= 4.0
                if lam > 1e4:
                    break
        return q, cost

    def fit(q: np.ndarray) -> float:
        """Cost without the warm-start term, so seeds can be compared fairly."""
        r = residual(q, None)
        return float(r @ r)

    roll_out = 1.0 if side == "left" else -1.0
    fixed_seeds = [[0.0, 0.15 * roll_out, 0.0, 1.2], [-1.5, 0.2 * roll_out, 0.0, 0.5], [0.0, 1.4 * roll_out, 0.0, 1.0], [-2.8, 0.2 * roll_out, 0.0, 1.0]]

    best_q, best_fit = None, np.inf
    q_ref = None
    if q_init is not None:
        q_ref = np.clip(np.asarray(q_init, dtype=float), lo, hi)
        # Streaming: stay on the current branch. Any other configuration would be
        # more than max_jump away, which we would refuse anyway.
        return solve(q_ref, q_ref)[0]
    for s in fixed_seeds:
        q = solve(np.clip(np.array(s), lo, hi), None)[0]
        f = fit(q)
        if q_ref is not None and np.max(np.abs(q - q_ref)) > max_jump:
            continue  # a different arm configuration: do not swing over to it mid-stream
        # hysteresis: only leave the warm-start branch for a clearly better fit
        if f < best_fit - (0.05 if q_ref is not None else 1e-9):
            best_q, best_fit = q, f
    return best_q


def angle_between(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


# -- self-collision -----------------------------------------------------------
# Coarse capsule model, in the pelvis frame. Conservative on purpose: it also
# stops claps and crossed arms, because the robot has no collision checking of
# its own when arms are driven over arm_sdk.
_TORSO = (np.array([0.0, 0.0, -0.35]), np.array([0.0, 0.0, 0.25]))  # hips to neck
_TORSO_CLEAR = 0.12  # torso radius ~0.09 + forearm radius ~0.03
_HEAD = np.array([0.0, 0.0, 0.37])
_HEAD_CLEAR = 0.12
_FOREARMS_CLEAR = 0.07


def _segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Closest distance between segments p1-q1 and p2-q2."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    c, b = float(d1 @ r), float(d1 @ d2)
    den = a * e - b * b
    s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-12 else 0.0
    t = (b * s + f) / e if e > 1e-12 else 0.0
    if t < 0.0:
        t, s = 0.0, min(max(-c / a, 0.0), 1.0)
    elif t > 1.0:
        t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
    return float(np.linalg.norm(p1 + d1 * s - (p2 + d2 * t)))


def clearance(q: Dict[str, float]) -> Tuple[float, str]:
    """Smallest margin (metres) between the forearms/hands and the body or each other.

    Negative means the pose is in (or too close to) a self-collision. Returns
    the margin and which pair is tightest. Waist yaw turns the arms and torso
    together, so it is ignored here.
    """
    qa = {k: v for k, v in q.items() if k != "waist_yaw"}
    kp = {n: np.asarray(v) for n, v in keypoints(qa).items()}
    checks = []
    for side in ("left", "right"):
        elbow, hand = kp[side + "_elbow"], kp[side + "_hand"]
        checks.append((_segment_distance(elbow, hand, *_TORSO) - _TORSO_CLEAR, side + " forearm/torso"))
        checks.append((_segment_distance(elbow, hand, _HEAD, _HEAD) - _HEAD_CLEAR, side + " forearm/head"))
    checks.append(
        (
            _segment_distance(kp["left_elbow"], kp["left_hand"], kp["right_elbow"], kp["right_hand"]) - _FOREARMS_CLEAR,
            "forearm/forearm",
        )
    )
    return min(checks)
