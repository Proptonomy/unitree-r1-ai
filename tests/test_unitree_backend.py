"""The real-robot backend against a stub unitree_sdk2py, to pin down the R1-specific details."""

import sys
import types
from types import SimpleNamespace

import pytest

from r1ai.joints import ARM_SDK_JOINTS, ARM_SDK_KP, IDL_INDEX


class FakeLowCmd:
    def __init__(self):
        self.mode_pr = 0
        self.mode_machine = 0
        self.motor_cmd = [SimpleNamespace(q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0) for _ in range(35)]
        self.crc = 0


class FakeLoco:
    instances = []

    def __init__(self):
        self.calls = []
        FakeLoco.instances.append(self)

    def SetTimeout(self, t):
        pass

    def Init(self):
        pass

    def SetVelocity(self, vx, vy, wz, duration=1.0):
        self.calls.append(("SetVelocity", vx, vy, wz, duration))
        return 0

    def SetFsmId(self, fsm):
        self.calls.append(("SetFsmId", fsm))
        return 0

    def SetTaskId(self, task):
        self.calls.append(("SetTaskId", task))
        return 0

    def WaveHand(self, turn=False):
        self.calls.append(("WaveHand", turn))

    def ShakeHand(self, stage=-1):
        self.calls.append(("ShakeHand",))

    def _Call(self, api_id, param):
        return 0, '{"data": 811}'


class FakePublisher:
    written = []

    def __init__(self, topic, typ):
        self.topic = topic

    def Init(self):
        pass

    def Write(self, msg):
        FakePublisher.written.append((self.topic, msg))


class FakeSubscriber:
    handlers = {}

    def __init__(self, topic, typ):
        self.topic = topic

    def Init(self, handler, depth):
        FakeSubscriber.handlers[self.topic] = handler


@pytest.fixture
def backend(monkeypatch):
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    for pkg in ["unitree_sdk2py", "unitree_sdk2py.core", "unitree_sdk2py.idl", "unitree_sdk2py.idl.unitree_hg",
                "unitree_sdk2py.idl.unitree_hg.msg", "unitree_sdk2py.r1", "unitree_sdk2py.r1.loco", "unitree_sdk2py.utils"]:
        mod(pkg)
    mod("unitree_sdk2py.core.channel", ChannelFactoryInitialize=lambda d, i: None, ChannelPublisher=FakePublisher, ChannelSubscriber=FakeSubscriber)
    mod("unitree_sdk2py.idl.default", unitree_hg_msg_dds__LowCmd_=FakeLowCmd)
    mod("unitree_sdk2py.idl.unitree_hg.msg.dds_", LowCmd_=FakeLowCmd, LowState_=object)
    mod("unitree_sdk2py.r1.loco.r1_loco_client", LocoClient=FakeLoco)
    mod("unitree_sdk2py.utils.crc", CRC=lambda: SimpleNamespace(Crc=lambda msg: 1234))
    FakePublisher.written.clear()

    from r1ai.backends.unitree import UnitreeR1

    be = UnitreeR1("eth0", poll_mode=False)
    be._fsm_id = be._read_fsm_id()
    # one rt/lowstate message: every motor at q = slot index / 100, level IMU
    state = SimpleNamespace(
        motor_state=[SimpleNamespace(q=i / 100.0) for i in range(35)],
        imu_state=SimpleNamespace(rpy=[0.01, -0.02, 0.3]),
    )
    FakeSubscriber.handlers["rt/lowstate"](state)
    return be, FakeLoco.instances[-1]


def test_arm_weight_goes_in_mode_pr_and_slot_29_is_head_pitch(backend):
    be, _ = backend
    q = {n: 0.1 * (i + 1) for i, n in enumerate(ARM_SDK_JOINTS)}
    be.write_arm_cmd(q, 0.42)
    topic, msg = FakePublisher.written[-1]
    assert topic == "rt/arm_sdk"
    assert msg.mode_pr == 42
    assert msg.motor_cmd[29].q == pytest.approx(q["head_pitch"])  # not a weight, unlike the G1
    for n in ARM_SDK_JOINTS:
        mc = msg.motor_cmd[IDL_INDEX[n]]
        assert mc.q == pytest.approx(q[n]) and mc.kp == ARM_SDK_KP[n] and mc.dq == 0 and mc.tau == 0
    assert all(msg.motor_cmd[i].kp == 0 for i in range(12))  # legs untouched
    assert msg.crc == 1234
    be.write_arm_cmd(q, 1.7)
    assert FakePublisher.written[-1][1].mode_pr == 100


def test_reads_state_from_lowstate(backend):
    be, _ = backend
    assert be.read_arm_q()["head_pitch"] == pytest.approx(0.29)
    s = be.state()
    assert s["connected"] and s["mode"] == "locomotion" and s["rpy"][2] == pytest.approx(0.3)


def test_walk_forwards_capped_duration_and_no_zero_torque(backend):
    be, loco = backend
    be.walk(0.2, 0.0, 0.1, 1.5)
    assert loco.calls[-1] == ("SetVelocity", 0.2, 0.0, 0.1, 1.5)
    be.stop()
    assert loco.calls[-1][1:4] == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        be.set_mode("zero_torque")
    be.set_mode("damp")
    assert loco.calls[-1] == ("SetFsmId", 1)


def test_gestures_return_codes_and_handshake_takes_hand_back(backend, monkeypatch):
    import time

    be, loco = backend
    assert be.gesture("wave") == 0 and loco.calls[-1] == ("SetTaskId", 0)
    monkeypatch.setattr(type(be), "SHAKE_HOLD_S", 0.05)
    be.gesture("shake_hand")
    assert loco.calls[-1] == ("SetTaskId", 2)  # hand out
    time.sleep(0.2)
    assert loco.calls[-1] == ("SetTaskId", 3)  # and back again, without a second request


def test_stale_lowstate_refuses_arm_control(backend):
    be, _ = backend
    be._last_state_t -= 2.0
    with pytest.raises(RuntimeError):
        be.read_arm_q()
