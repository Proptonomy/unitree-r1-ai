import json
import math

import pytest

from r1ai.onrobot import arm_relay as R


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def pkt(q=None, weight=1.0, swing=0.0):
    q = q or {}
    vals = [q.get(n, 0.0) if n else 0.0 for n in R.Q17]
    return json.dumps({"q": vals, "weight": weight, "swing": swing}).encode()


def relay(meas=None):
    c, out = Clock(), []
    r = R.Relay(lambda q, w: out.append((dict(q), w)), lambda: meas, clock=c)
    return r, c, out


def run(r, c, seconds, dt=0.01):
    for _ in range(int(round(seconds / dt))):
        c.t += dt
        r.step(dt)


def test_bad_packets_are_dropped():
    assert R.parse(b"not json") is None
    assert R.parse(json.dumps({"q": [0.0] * 16, "weight": 1}).encode()) is None
    assert R.parse(b'{"q": [NaN, 0,0,0,0,0,0, 0,0,0,0,0,0,0, 0,0,0], "weight": 1}') is None
    assert R.parse(json.dumps({"q": [0.0] * 17, "weight": float("inf")}).encode().replace(b"Infinity", b"1e999")) is None
    p = R.parse(pkt({"left_shoulder_roll": 9.0}, weight=7))
    assert p["weight"] == 1.0 and p["q"]["left_shoulder_roll"] < 3.0  # clamped to the soft limit


def test_ramps_in_from_the_measured_pose_and_rate_limits():
    r, c, out = relay({n: 0.0 for n in R.IDL_INDEX})
    assert r.packet(pkt({"left_shoulder_roll": 1.5}), "10.0.0.2")
    run(r, c, 0.1)
    q, w = out[-1]
    assert w == pytest.approx(0.1, abs=0.011)  # 1 s ramp
    assert q["left_shoulder_roll"] == pytest.approx(0.3, abs=0.031)  # 3 rad/s
    assert not r.packet(pkt({"left_shoulder_roll": -1.0}), "10.0.0.9")  # another sender is ignored


def test_wifi_drop_freezes_then_hands_the_arms_back():
    r, c, out = relay()
    for _ in range(100):  # 1 s of packets at 100 Hz
        r.packet(pkt({"left_shoulder_roll": 1.0}), "a")
        run(r, c, 0.01)
    assert out[-1][1] == pytest.approx(1.0) and out[-1][0]["left_shoulder_roll"] == pytest.approx(1.0, abs=0.01)
    r.packet(pkt({"left_shoulder_roll": -0.2}), "a")  # 1.2 rad away: 0.4 s at 3 rad/s
    run(r, c, 0.5)  # the stream stops: frozen after HOLD_S, short of -0.2
    frozen = out[-1][0]["left_shoulder_roll"]
    assert frozen == pytest.approx(1.0 - 3.0 * R.HOLD_S, abs=0.04) and out[-1][1] == pytest.approx(1.0)
    run(r, c, 1.8)  # after RELEASE_S the weight ramps to 0 and the relay goes quiet
    assert out[-1][1] == 0.0 and not r.active
    n = len(out)
    run(r, c, 0.5)
    assert len(out) == n  # nothing published once handed back
    assert r.packet(pkt(), "b")  # and a new sender may take over


def test_swing_moves_each_arm_with_the_other_leg():
    hips = {n: 0.0 for n in R.IDL_INDEX}
    hips.update(left_hip_pitch=-0.3, right_hip_pitch=0.2)  # left leg forward
    off = R.swing_offsets(hips, 1.0)
    assert off["right_shoulder_pitch"] < 0 < off["left_shoulder_pitch"]  # right arm forward
    assert abs(off["left_shoulder_pitch"]) <= R.SWING_MAX
    assert R.swing_offsets(hips, 0.0) == {} and R.swing_offsets(None, 1.0) == {}
    r, c, out = relay(hips)
    for _ in range(100):
        r.packet(pkt(swing=1.0), "a")
        run(r, c, 0.01)
    assert out[-1][0]["right_shoulder_pitch"] == pytest.approx(off["right_shoulder_pitch"], abs=0.01)
    assert all(math.isfinite(v) for v in out[-1][0].values())


def test_dds_wrapper_arm_backend_writes_joints_weight_and_reads_fresh_lowstate(tmp_path):
    class MotorCmd:
        def __init__(self):
            self.q = self.dq = self.tau = self.kp = self.kd = 0.0

    class PubMsg:
        def __init__(self):
            self.motor_cmd = [MotorCmd() for _ in range(35)]
            self.weight = 0.0
            self.mode_pr = 0

    class FakePub:
        def __init__(self):
            self.msg = PubMsg()
            self.weight = 0.0
            self.writes = 0

        def write(self):
            self.writes += 1

    class MotorState:
        def __init__(self, q=0.0):
            self.q = q

    class LowStateMsg:
        def __init__(self):
            self.tick = 1
            self.motor_state = [MotorState(0.0) for _ in range(35)]

    class FakeSub:
        def __init__(self):
            self.msg = LowStateMsg()

    c = Clock()
    pub, sub = FakePub(), FakeSub()
    sub.msg.motor_state[R.IDL_INDEX["left_elbow"]].q = 0.42
    arm = R.DdsWrapperArm(pub=pub, lowstate_sub=sub, clock=c)

    q0 = arm.read_q()
    assert q0 is not None and q0["left_elbow"] == pytest.approx(0.42)
    c.t += 0.5
    assert arm.read_q() is None  # tick did not advance past STATE_FRESH_S -> marked stale
    sub.msg.tick = 2
    assert arm.read_q() is not None

    arm.publish({"left_elbow": 0.75, "right_shoulder_pitch": -0.2}, 0.65)
    assert pub.writes == 1
    assert pub.weight == pytest.approx(0.65)
    assert pub.msg.mode_pr == 65
    mc = pub.msg.motor_cmd[R.IDL_INDEX["left_elbow"]]
    assert mc.q == pytest.approx(0.75) and mc.kp == R.ARM_SDK_KP["left_elbow"]

    proc_file = tmp_path / "udp"
    proc_file.write_text("  sl  local_address rem_address st\n   0: 00000000:22BB 00000000:0000 07\n")
    assert R.udp_port_bound(8891, str(proc_file)) is True
    assert R.udp_port_bound(8892, str(proc_file)) is False
