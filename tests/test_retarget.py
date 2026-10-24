import math

import numpy as np
import pytest

from r1ai import kinematics as k
from r1ai.mimic import retarget as rt


def human(arms, torso_yaw=0.0, hips_visible=True):
    """Build MediaPipe world landmarks for a person facing the camera.

    arms: {"left"/"right": (upper_dir, fore_dir)} in the person's torso frame (x fwd, y left, z up).
    torso_yaw: shoulders turned left relative to the hips, radians.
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


def robot_dirs(q, side):
    return k.arm_directions(side, [q[side + "_" + j] for j in k.ARM_IK_JOINTS])


def deg(a, b):
    return math.degrees(k.angle_between(a, b))


@pytest.mark.parametrize("hips_visible", [True, False])
def test_t_pose(hips_visible):
    lm, vis = human({"left": ((0, 1, 0), (0, 1, 0)), "right": ((0, -1, 0), (0, -1, 0))}, hips_visible=hips_visible)
    q = rt.retarget(lm, vis, rt.RetargetOptions())
    lu, lf = robot_dirs(q, "left")
    ru, rf = robot_dirs(q, "right")
    assert deg(lu, (0, 1, 0)) < 8 and deg(lf, (0, 1, 0)) < 8
    assert deg(ru, (0, -1, 0)) < 8 and deg(rf, (0, -1, 0)) < 8
    assert q["left_shoulder_roll"] > 1.2 and q["right_shoulder_roll"] < -1.2


def test_arms_forward_and_bent_up():
    lm, vis = human({"left": ((1, 0, 0), (1, 0, 0)), "right": ((0, 0, -1), (1, 0, 0))})
    q = rt.retarget(lm, vis, rt.RetargetOptions())
    lu, lf = robot_dirs(q, "left")
    # the R1's link offsets keep a "straight" arm from being exactly collinear
    assert deg(lu, (1, 0, 0)) < 10 and deg(lf, (1, 0, 0)) < 10
    assert q["left_shoulder_pitch"] < -1.2  # raised forward
    ru, rf = robot_dirs(q, "right")
    assert deg(ru, (0, 0, -1)) < 25  # the robot's upper arm splays out ~20 deg at rest
    assert deg(rf, (1, 0, 0)) < 10


def test_mirror_swaps_sides():
    lm, vis = human({"right": ((0, -1, 0), (0, -1, 0))})  # only the human's right arm out
    q = rt.retarget(lm, vis, rt.RetargetOptions(mirror=True))
    lu, _ = robot_dirs(q, "left")
    ru, _ = robot_dirs(q, "right")
    assert deg(lu, (0, 1, 0)) < 8  # robot's left arm goes out
    assert ru[2] < -0.8  # robot's right arm stays down


def test_waist_yaw_sign():
    lm, vis = human({}, torso_yaw=0.3)
    assert rt.retarget(lm, vis, rt.RetargetOptions())["waist_yaw"] == pytest.approx(0.3, abs=0.02)
    assert rt.retarget(lm, vis, rt.RetargetOptions(mirror=True))["waist_yaw"] == pytest.approx(-0.3, abs=0.02)


def test_hidden_arm_is_skipped_and_no_torso_gives_nothing():
    lm, vis = human({})
    vis[rt.L_WRIST] = 0.1
    q = rt.retarget(lm, vis, rt.RetargetOptions())
    assert "left_elbow" not in q and "right_elbow" in q
    vis[rt.L_SHOULDER] = 0.1
    assert rt.retarget(lm, vis, rt.RetargetOptions()) == {}


def test_head_straight_ahead():
    lm, vis = human({})
    q = rt.retarget(lm, vis, rt.RetargetOptions(head=True))
    assert abs(q["head_yaw"]) < 0.05
    assert abs(q["head_pitch"]) < 0.05
