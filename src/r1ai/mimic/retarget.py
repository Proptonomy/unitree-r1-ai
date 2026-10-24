"""Human pose (MediaPipe world landmarks) -> R1 arm, waist and head joint targets.

MediaPipe world landmarks are in metres around the hip centre, with x to the
image right, y down and z away from the camera (a right-handed frame). We
build a torso frame from the shoulders (and hips when visible), express the
upper arm and forearm in it, and solve the R1 arm IK to point the robot's arm
the same way. Only directions are matched, so body size does not matter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from ..joints import SOFT_LIMITS
from ..kinematics import ARM_IK_JOINTS, solve_arm

# MediaPipe Pose landmark indices
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP = 23, 24


@dataclass
class RetargetOptions:
    mirror: bool = False  # robot copies you like a mirror image (your right arm -> its left arm)
    waist: bool = True
    head: bool = False  # head from face landmarks; noisier, so off by default
    min_visibility: float = 0.5
    head_pitch_bias: float = 0.25  # the nose sits a bit below the ears when looking straight ahead


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def torso_frame(lm: np.ndarray, vis: np.ndarray, min_vis: float) -> Optional[np.ndarray]:
    """3x3 matrix whose columns are the human's forward, left and up axes, in MediaPipe coordinates."""
    if vis[L_SHOULDER] < min_vis or vis[R_SHOULDER] < min_vis:
        return None
    y = _unit(lm[L_SHOULDER] - lm[R_SHOULDER])
    if vis[L_HIP] >= min_vis and vis[R_HIP] >= min_vis:
        up = (lm[L_SHOULDER] + lm[R_SHOULDER]) / 2 - (lm[L_HIP] + lm[R_HIP]) / 2
    else:
        up = np.array([0.0, -1.0, 0.0])  # hips out of view (sitting at a laptop): assume upright
    z = _unit(up - np.dot(up, y) * y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def _reflect(v: np.ndarray) -> np.ndarray:
    return np.array([v[0], -v[1], v[2]])


def retarget(
    lm: Sequence[Sequence[float]],
    vis: Sequence[float],
    opts: RetargetOptions,
    prev: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Joint targets (radians) for the joints we could see. Empty if the torso is not visible."""
    lm = np.asarray(lm, dtype=float)
    vis = np.asarray(vis, dtype=float)
    prev = prev or {}
    rot = torso_frame(lm, vis, opts.min_visibility)
    if rot is None:
        return {}
    to_torso = rot.T
    out: Dict[str, float] = {}

    human = {"left": (L_SHOULDER, L_ELBOW, L_WRIST), "right": (R_SHOULDER, R_ELBOW, R_WRIST)}
    for robot_side in ("left", "right"):
        human_side = robot_side if not opts.mirror else ("right" if robot_side == "left" else "left")
        s, e, w = human[human_side]
        if min(vis[s], vis[e], vis[w]) < opts.min_visibility:
            continue
        upper = to_torso @ (lm[e] - lm[s])
        fore = to_torso @ (lm[w] - lm[e])
        if opts.mirror:
            upper, fore = _reflect(upper), _reflect(fore)
        names = [robot_side + "_" + j for j in ARM_IK_JOINTS]
        q_init = [prev[n] for n in names] if all(n in prev for n in names) else None
        q = solve_arm(robot_side, upper, fore, SOFT_LIMITS, q_init=q_init)
        out.update({n: float(v) for n, v in zip(names, q)})

    if opts.waist and min(vis[L_HIP], vis[R_HIP]) >= opts.min_visibility:
        hip_y = to_torso @ (lm[L_HIP] - lm[R_HIP])
        # signed angle of the shoulder line (torso y axis) relative to the hip line, about torso z
        yaw = math.atan2(hip_y[0], hip_y[1])
        out["waist_yaw"] = -yaw if opts.mirror else yaw

    if opts.head and min(vis[NOSE], vis[L_EAR], vis[R_EAR]) >= opts.min_visibility:
        n = to_torso @ (lm[NOSE] - (lm[L_EAR] + lm[R_EAR]) / 2)
        yaw = math.atan2(n[1], n[0])
        pitch = math.atan2(-n[2], math.hypot(n[0], n[1])) - opts.head_pitch_bias
        out["head_yaw"] = -yaw if opts.mirror else yaw
        out["head_pitch"] = pitch
    return out
