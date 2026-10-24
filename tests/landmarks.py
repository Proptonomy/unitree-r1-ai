"""Synthetic MediaPipe world landmarks for tests (shared by the retarget and pose tests)."""

import math

import numpy as np

from r1ai.mimic import retarget as rt


def human(arms, torso_yaw=0.0, hips_visible=True, wrists=None):
    """Build MediaPipe world landmarks for a person facing the camera.

    arms: {"left"/"right": (upper_dir, fore_dir)} in the person's torso frame (x fwd, y left, z up).
    torso_yaw: shoulders turned left relative to the hips, radians.
    wrists: {"left"/"right": point} puts that wrist at a point in the torso frame (metres from the
    shoulder midpoint), whatever the forearm length, for poses measured on a real webcam.
    """
    def to_mp(v):  # torso frame -> MediaPipe (x right in image, y down, z away from camera)
        v = np.asarray(v, dtype=float)
        return np.array([v[1], -v[2], -v[0]])

    c, s = math.cos(torso_yaw), math.sin(torso_yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    lm = np.zeros((33, 3))
    vis = np.full(33, 0.99)
    neck = np.array([0, 0, 0.5])
    for side, sign in (("left", 1), ("right", -1)):
        sh = neck + rz @ np.array([0, sign * 0.18, 0])
        up, fo = arms.get(side, ((0, 0, -1), (0, 0, -1)))
        el = sh + rz @ (0.28 * np.asarray(up) / np.linalg.norm(up))
        wr = el + rz @ (0.25 * np.asarray(fo) / np.linalg.norm(fo))
        if wrists and side in wrists:
            wr = neck + rz @ np.asarray(wrists[side], dtype=float)
        idx = (rt.L_SHOULDER, rt.L_ELBOW, rt.L_WRIST) if side == "left" else (rt.R_SHOULDER, rt.R_ELBOW, rt.R_WRIST)
        for i, p in zip(idx, (sh, el, wr)):
            lm[i] = to_mp(p)
    lm[rt.L_HIP] = to_mp([0, 0.12, 0])
    lm[rt.R_HIP] = to_mp([0, -0.12, 0])
    if not hips_visible:
        vis[[rt.L_HIP, rt.R_HIP]] = 0.1
    head = neck + rz @ np.array([0, 0, 0.2])
    lm[rt.L_EAR] = to_mp(head + rz @ np.array([0, 0.07, 0]))
    lm[rt.R_EAR] = to_mp(head + rz @ np.array([0, -0.07, 0]))
    lm[rt.NOSE] = to_mp(head + rz @ np.array([0.1, 0, -0.025]))
    return lm, vis
