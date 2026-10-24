import math

import numpy as np
import pytest

from r1ai import kinematics as k
from r1ai.joints import ARM_SDK_JOINTS, IDL_INDEX, LIMITS, SOFT_LIMITS


def test_joint_tables_consistent():
    assert set(ARM_SDK_JOINTS) <= set(IDL_INDEX)
    assert set(ARM_SDK_JOINTS) == set(LIMITS) == set(SOFT_LIMITS)
    # R1 specific: slot 29 is the head pitch (on the G1 it is the arm_sdk weight)
    assert IDL_INDEX["head_pitch"] == 29
    for name, (lo, hi) in SOFT_LIMITS.items():
        assert LIMITS[name][0] <= lo < hi <= LIMITS[name][1]


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_zero_pose_conventions(side, sign):
    upper, fore = k.arm_directions(side, [0, 0, 0, 0])
    assert upper[2] < -0.9  # upper arm hangs down
    assert np.sign(upper[1]) == sign  # and splays a little outward
    assert fore[0] > 0.9  # elbow = 0 is a 90 degree bend, forearm forward
    _, fore = k.arm_directions(side, [0, 0, 0, math.pi / 2])
    assert fore[2] < -0.9  # elbow = +pi/2 is roughly straight
    upper, _ = k.arm_directions(side, [-math.pi / 2, 0, 0, math.pi / 2])
    assert upper[0] > 0.95  # negative pitch raises the arm forward
    upper, _ = k.arm_directions(side, [0, sign * 1.4, 0, math.pi / 2])
    assert upper[1] * sign > 0.95  # roll abducts outward (positive on the left, negative on the right)


def test_keypoints_shape():
    kp = k.keypoints({})
    assert kp["left_shoulder"][1] > 0 > kp["right_shoulder"][1]
    assert kp["camera"][2] > kp["neck"][2]


@pytest.mark.parametrize("side", ["left", "right"])
def test_ik_round_trip(side):
    rng = np.random.default_rng(0)
    names = [side + "_" + j for j in k.ARM_IK_JOINTS]
    lo = np.array([SOFT_LIMITS[n][0] for n in names])
    hi = np.array([SOFT_LIMITS[n][1] for n in names])
    errs = []
    for _ in range(40):
        q_true = lo + (hi - lo) * (0.1 + 0.8 * rng.random(4))
        # skip near-straight elbows: shoulder yaw is unobservable there
        if abs(q_true[3] - math.pi / 2) < 0.3:
            continue
        u, f = k.arm_directions(side, q_true)
        q = k.solve_arm(side, u, f, SOFT_LIMITS)
        u2, f2 = k.arm_directions(side, q)
        errs.append(max(k.angle_between(u, u2), k.angle_between(f, f2)))
    assert np.degrees(np.percentile(errs, 90)) < 3.0
    assert np.degrees(max(errs)) < 10.0


def test_ik_warm_start_is_continuous():
    u, f = k.arm_directions("left", [-0.5, 0.6, 0.3, 0.6])
    q1 = k.solve_arm("left", u, f, SOFT_LIMITS)
    u, f = k.arm_directions("left", [-0.52, 0.61, 0.3, 0.62])
    q2 = k.solve_arm("left", u, f, SOFT_LIMITS, q_init=q1)
    assert np.max(np.abs(q2 - q1)) < 0.1
