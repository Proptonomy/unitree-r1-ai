import math

import pytest

from r1ai.arm_control import ArmController
from r1ai.joints import ARM_SDK_JOINTS, NEUTRAL_POSE, SOFT_LIMITS
from r1ai.safety import Limits, clamp_walk, plan_move


def test_clamp_walk():
    lim = Limits()
    (vx, vy, wz, d), clipped = clamp_walk(lim, 5.0, -5.0, 9.0, 60.0)
    assert (vx, vy, wz, d) == (lim.max_vx, -lim.max_vy, lim.max_wz, lim.max_duration)
    assert clipped
    _, clipped = clamp_walk(lim, 0.1, 0.0, 0.0, 1.0)
    assert not clipped


def test_plan_move_scales_down_long_moves():
    lim = Limits()
    vx, vy, wz, d, short = plan_move(lim, 0.3, 0.0, 0.0)
    assert (vx, d, short) == (pytest.approx(lim.max_vx), pytest.approx(1.0), False)
    vx, vy, wz, d, short = plan_move(lim, 5.0, 0.0, math.radians(30))
    assert short and d == lim.max_duration and vx == pytest.approx(lim.max_vx)
    assert plan_move(lim, 0, 0, 0)[3] == 0.0


class FakeBackend:
    def __init__(self):
        self.q = dict(NEUTRAL_POSE)
        self.sent = []

    def read_arm_q(self):
        return dict(self.q)

    def write_arm_cmd(self, q, weight):
        self.sent.append((dict(q), weight))


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def make(limits=None):
    be, clock = FakeBackend(), Clock()
    return be, clock, ArmController(be, limits or Limits(), rate_hz=50, clock=clock)


def run(ctrl, clock, seconds):
    for _ in range(int(round(seconds * 50))):
        clock.t += 0.02
        ctrl.step()


def test_ramp_in_rate_limit_and_clamp():
    be, clock, ctrl = make()
    applied = ctrl.set_targets({"left_shoulder_pitch": 9.0, "bogus": 1.0}, hold_s=10)
    assert applied == {"left_shoulder_pitch": SOFT_LIMITS["left_shoulder_pitch"][1]}
    ctrl.step()
    q, w = be.sent[-1]
    assert 0 < w < 0.1  # weight ramps, no jump
    assert set(q) == set(ARM_SDK_JOINTS)  # all joints seeded from the measured pose
    run(ctrl, clock, 0.5)
    q, w = be.sent[-1]
    # 1.5 rad/s for ~0.5 s
    assert q["left_shoulder_pitch"] == pytest.approx(0.765, abs=0.05)
    run(ctrl, clock, 3.0)
    q, w = be.sent[-1]
    assert w == 1.0
    assert q["left_shoulder_pitch"] == pytest.approx(SOFT_LIMITS["left_shoulder_pitch"][1])


def test_watchdog_freezes_then_releases():
    lim = Limits()
    be, clock, ctrl = make(lim)
    ctrl.set_targets({"left_elbow": -0.9})  # 1.4 rad away: takes ~0.9 s at 1.5 rad/s
    run(ctrl, clock, lim.arm_hold_timeout + 0.1)  # targets went stale before the arm got there
    frozen = be.sent[-1][0]["left_elbow"]
    assert frozen > -0.9
    run(ctrl, clock, 0.5)  # hold still while stale
    assert be.sent[-1][0]["left_elbow"] == frozen
    run(ctrl, clock, lim.arm_release_timeout + lim.arm_ramp)
    assert be.sent[-1][1] == 0.0
    assert not ctrl.status()["active"]


def test_explicit_release_and_retake():
    be, clock, ctrl = make()
    ctrl.set_targets({"head_yaw": 0.5}, hold_s=5)
    run(ctrl, clock, 1.5)
    ctrl.release()
    run(ctrl, clock, 0.5)
    assert ctrl.status()["releasing"]
    ctrl.set_targets({"head_yaw": 0.2}, hold_s=5)  # retake mid-release continues from the current command
    run(ctrl, clock, 0.1)
    assert not ctrl.status()["releasing"]
    assert be.sent[-1][1] > 0


def test_self_collision_stops_arm_at_the_boundary():
    from r1ai.kinematics import clearance

    be, clock, ctrl = make()
    hand_in_chest = {"left_shoulder_roll": -0.2, "left_shoulder_yaw": -1.9, "left_elbow": -0.9}
    ctrl.set_targets(hand_in_chest, hold_s=10)
    run(ctrl, clock, 4.0)
    q = be.sent[-1][0]
    assert clearance(q)[0] > -0.01  # stopped at (not past) the boundary
    assert q["left_elbow"] > -0.9  # never reached the target
    assert ctrl.status()["blocked_by"] == "left forearm/torso"
    # moving away again is allowed
    ctrl.set_targets(dict(NEUTRAL_POSE), hold_s=10)
    run(ctrl, clock, 3.0)
    assert be.sent[-1][0]["left_elbow"] == pytest.approx(NEUTRAL_POSE["left_elbow"])
    assert ctrl.status()["blocked_by"] == ""


def test_head_still_moves_while_arms_are_blocked():
    be, clock, ctrl = make()
    clap = {"left_shoulder_pitch": -1.3, "right_shoulder_pitch": -1.3, "left_shoulder_roll": -0.1,
            "right_shoulder_roll": 0.1, "left_shoulder_yaw": -0.5, "right_shoulder_yaw": 0.5,
            "left_elbow": 0.9, "right_elbow": 0.9, "head_yaw": 0.8}
    ctrl.set_targets(clap, hold_s=10)
    run(ctrl, clock, 4.0)
    q = be.sent[-1][0]
    assert ctrl.status()["blocked_by"] == "forearm/forearm"
    assert q["head_yaw"] == pytest.approx(0.8)


def test_huge_hold_is_capped():
    from r1ai.arm_control import MAX_HOLD_S

    lim = Limits()
    be, clock, ctrl = make(lim)
    ctrl.set_targets({"head_yaw": 0.3}, hold_s=1e9)
    run(ctrl, clock, MAX_HOLD_S + lim.arm_release_timeout + lim.arm_ramp + 0.5)
    assert not ctrl.status()["active"]


def test_retake_during_release_starts_from_measured_pose():
    be, clock, ctrl = make()
    ctrl.set_targets({"left_elbow": 0.3}, hold_s=5)
    run(ctrl, clock, 2.0)
    ctrl.release()
    run(ctrl, clock, 0.5)
    be.q["left_elbow"] = 0.9  # where the joint really is mid-release
    ctrl.set_targets({"head_yaw": 0.1}, hold_s=5)
    clock.t += 0.02
    ctrl.step()
    # continues from 0.9 (one rate-limited step toward the old target), not from the stale 0.3 command
    assert be.sent[-1][0]["left_elbow"] == pytest.approx(0.9 - 1.5 * 0.02)
