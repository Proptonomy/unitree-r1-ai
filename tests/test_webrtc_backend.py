"""The Wi-Fi (WebRTC) backend against a stub unitree_webrtc_connect: the exact requests it sends."""

import asyncio
import sys
import time
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient

RTC_TOPIC = {
    "WIRELESS_CONTROLLER": "rt/wirelesscontroller",
    "LOW_STATE": "rt/lf/lowstate",
    "LF_SPORT_MOD_STATE": "rt/lf/sportmodestate",
    "SPORT_MOD": "rt/api/sport/request",
    "ARM_REQUEST": "rt/api/arm/request",
}
LOCO_API = {"SET_FSM_ID": 7101, "SET_VELOCITY": 7105, "SET_ARM_TASK": 7106}
R1_FSM = {"Damping": 1, "Lock": 4, "Run": 811, "StandUp": 701, "LieDown": 702}
ARM_ACTION = {"Release": 99, "Handshake": 27, "HighWave": 26, "Clap": 17}


class FakePubSub:
    def __init__(self):
        self.requests = []
        self.published = []
        self.subs = {}
        self.hang = False

    def publish_without_callback(self, topic, data=None, msg_type=None):
        self.published.append((topic, data))

    async def publish_request_new(self, topic, options):
        self.requests.append((topic, options["api_id"], options["parameter"]))
        if self.hang:
            await asyncio.sleep(60)
        return {"data": {"header": {"status": {"code": 0}}}}

    def subscribe(self, topic, callback=None):
        self.subs[topic] = callback

    def unsubscribe(self, topic):
        self.unsubscribed = getattr(self, "unsubscribed", []) + [topic]


class FakeFrame:
    def to_ndarray(self, format):
        return np.full((4, 6, 3), 7, dtype=np.uint8)


class FakeTrack:
    async def recv(self):
        await asyncio.sleep(0.01)
        return FakeFrame()


class FakeConn:
    last = None

    def __init__(self, method, **kw):
        self.method, self.kw = method, kw
        self.isConnected = False
        self.datachannel = types.SimpleNamespace(pub_sub=FakePubSub())
        self.video = types.SimpleNamespace(switchVideoChannel=lambda on: None, add_track_callback=self._add_track)
        FakeConn.last = self

    def _add_track(self, cb):
        asyncio.ensure_future(cb(FakeTrack()))

    async def connect(self):
        self.isConnected = True

    async def disconnect(self):
        self.isConnected = False


@pytest.fixture
def be(monkeypatch):
    pkg = types.ModuleType("unitree_webrtc_connect")
    consts = types.ModuleType("unitree_webrtc_connect.constants")
    consts.RTC_TOPIC, consts.LOCO_API, consts.R1_FSM, consts.ARM_ACTION = RTC_TOPIC, LOCO_API, R1_FSM, ARM_ACTION
    drv = types.ModuleType("unitree_webrtc_connect.webrtc_driver")
    drv.UnitreeWebRTCConnection = FakeConn
    drv.WebRTCConnectionMethod = types.SimpleNamespace(LocalSTA="sta", LocalAP="ap")
    for name, mod in (("unitree_webrtc_connect", pkg), ("unitree_webrtc_connect.constants", consts), ("unitree_webrtc_connect.webrtc_driver", drv)):
        monkeypatch.setitem(sys.modules, name, mod)
    from r1ai.backends.webrtc import UnitreeR1WebRTC

    b = UnitreeR1WebRTC("192.168.1.50", "00" * 16)
    conn = FakeConn.last
    # one lowstate and one sport-state message, as the robot would publish them
    motors = [{"q": i / 100.0} for i in range(35)]
    conn.datachannel.pub_sub.subs[RTC_TOPIC["LOW_STATE"]]({"data": {"motor_state": motors, "imu_state": {"rpy": [0.01, 0.02, 0.5]}}})
    conn.datachannel.pub_sub.subs[RTC_TOPIC["LF_SPORT_MOD_STATE"]]({"data": {"fsm_id": 811}})
    yield b, conn
    b.close()


def test_connects_like_the_app(be):
    b, conn = be
    assert conn.method == "sta" and conn.kw["ip"] == "192.168.1.50" and conn.kw["device_type"] == "R1"
    assert conn.kw["aes_128_key"] == "00" * 16


def test_walk_streams_joystick_then_centres_and_stop_cuts_it(be):
    b, conn = be
    pub = conn.datachannel.pub_sub.published
    assert b.walk(0.2, 0.0, 0.4, 0.3) == 0
    time.sleep(0.6)
    msgs = [d for t, d in pub if t == "rt/wirelesscontroller"]
    moving = [m for m in msgs if m["ly"] or m["rx"]]
    assert 4 <= len(moving) <= 10  # ~20 Hz for 0.3/2 s + 0.25 s ramp lead
    # forward 0.2 m/s maps to ly 0.25, inside the dead zone: raised to 0.5 (time halved), turn scaled with it
    assert moving[0]["ly"] == pytest.approx(0.5) and moving[0]["rx"] == pytest.approx(-0.4)  # left turn = negative rx
    assert msgs[-1] == {"lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0, "keys": 0}  # ends centred
    # a long command is cut short by stop()
    pub.clear()
    b.walk(0.3, 0.0, 0.0, 2.0)
    time.sleep(0.2)
    b.stop()
    n = len(pub)
    time.sleep(0.3)
    assert len(pub) == n  # nothing more after the stop
    assert pub[-1][1]["ly"] == 0.0


def test_gestures_modes_and_handshake_release(be, monkeypatch):
    import r1ai.backends.webrtc as w

    b, conn = be
    reqs = conn.datachannel.pub_sub.requests
    assert "wave" in b.gestures and "clap" in b.gestures and "hug" not in b.gestures  # only what the robot lists
    b.gesture("wave")
    assert reqs[-1] == ("rt/api/arm/request", 7106, {"data": 26})
    monkeypatch.setattr(w, "HOLD_S", 0.05)
    b.gesture("shake_hand")
    assert reqs[-1][2] == {"data": 27}
    time.sleep(0.3)
    assert reqs[-1][2] == {"data": 99}  # released again by itself
    b.set_mode("stance")
    assert reqs[-1] == ("rt/api/sport/request", 7101, {"data": 4})
    with pytest.raises(ValueError):
        b.set_mode("zero_torque")


def test_state_and_camera(be):
    from r1ai.backends.webrtc import WebRTCCamera

    b, _ = be
    s = b.state()
    assert s["connected"] and s["mode"] == "locomotion" and s["rpy"][2] == pytest.approx(0.5)
    assert s["joints"]["left_elbow"] == pytest.approx(0.18)
    time.sleep(0.1)
    assert WebRTCCamera(b).jpeg()[:2] == b"\xff\xd8"


def test_a_hanging_request_is_a_failure_not_a_hang(be, monkeypatch):
    import r1ai.backends.webrtc as w

    b, conn = be
    monkeypatch.setattr(w, "REQUEST_TIMEOUT", 0.2)
    monkeypatch.setattr(w, "GESTURE_TIMEOUT", 0.3)
    conn.datachannel.pub_sub.hang = True
    t = time.monotonic()
    assert b.gesture("wave") == w.UNCONFIRMED  # sent but not acknowledged: not reported as success or refusal
    assert b.set_mode("stance") == -1  # other requests: a timeout is a failure
    assert time.monotonic() - t < 2.5


def test_bridge_over_webrtc(be):
    from r1ai.backends.webrtc import WebRTCCamera
    from r1ai.bridge.app import create_app

    b, conn = be
    c = TestClient(create_app(b, WebRTCCamera(b)))
    st = c.get("/api/state").json()
    assert st["robot"]["backend"] == "webrtc" and "clap" in st["gestures"]
    # keep the fake robot's state fresh, then walk through the bridge
    conn.datachannel.pub_sub.subs[RTC_TOPIC["LOW_STATE"]]({"data": {"motor_state": [{"q": 0.0}] * 35, "imu_state": {"rpy": [0, 0, 0]}}})
    assert c.post("/api/move", json={"forward_m": 0.3}).status_code == 200
    b.stop()
    # arm streaming needs the cable: a clear 503, not a crash
    r = c.post("/api/head", json={"yaw_deg": 20})
    assert r.status_code == 503 and "Ethernet" in r.json()["detail"]


def test_rejected_key_is_one_clear_line(monkeypatch, be):
    from r1ai.backends import webrtc as w

    class AesKeyRejectedError(Exception):
        pass

    async def bad_connect(self):
        raise AesKeyRejectedError("rejected")

    monkeypatch.setattr(FakeConn, "connect", bad_connect)
    with pytest.raises(SystemExit) as e:
        w.UnitreeR1WebRTC("192.168.1.50", "00" * 16)
    assert "rejected the AES key" in str(e.value)


def test_stick_calibration():
    from r1ai.backends.webrtc import STICK_LEAD_S, UnitreeR1WebRTC as W

    # turn only: no dead zone, held 0.25 s longer for the ramp
    lx, ly, rx, hold = W.sticks_for(0.0, 0.0, 0.6, 0.58)
    assert (lx, ly) == (0.0, 0.0) and rx == pytest.approx(-0.3) and hold == pytest.approx(0.58 + STICK_LEAD_S)
    # forward 0.3 m/s for 1 s (0.3 m): ly 0.375 is in the dead zone -> 0.5 for 0.75 s, same distance at 0.4 m/s
    lx, ly, rx, hold = W.sticks_for(0.3, 0.0, 0.0, 1.0)
    assert ly == pytest.approx(0.5) and hold == pytest.approx(0.75 + STICK_LEAD_S)
    # backwards keeps its sign
    assert W.sticks_for(-0.3, 0.0, 0.0, 1.0)[1] == pytest.approx(-0.5)
    # nothing to do -> no hold
    assert W.sticks_for(0.0, 0.0, 0.0, 0.0)[3] == 0.0


def test_holding_a_key_streams_without_gaps(be):
    """Back-to-back short commands (the viewer resends every 200 ms) must not centre the sticks in between."""
    b, conn = be
    pub = conn.datachannel.pub_sub.published
    pub.clear()
    for _ in range(6):
        b.walk(0.3, 0.0, 0.0, 0.4)
        time.sleep(0.2)
    time.sleep(1.0)
    seq = [d["ly"] for t, d in pub if t == "rt/wirelesscontroller"]
    first_zero = seq.index(0.0)
    assert first_zero > 15  # ~1.2 s+ of continuous forward stick before the first centred message
    assert all(v == 0.0 for v in seq[first_zero:])  # and once released it stays centred


def odom_msg(x, y, yaw, vx=0.0):
    return {"data": {"position": [x, y, 0.74], "velocity": [vx, 0.0, 0.0], "yaw_speed": 0.0,
                     "imu_state": {"rpy": [0.0, 0.0, yaw]}, "foot_force": [0] * 4}}


def test_odometry_from_the_estimator_topics(be, monkeypatch):
    from r1ai.backends import webrtc

    b, conn = be
    ps = conn.datachannel.pub_sub
    assert "odom" not in b.state()  # nothing yet
    assert {"rt/lf/odommodestate", "rt/odommodestate"} <= set(ps.subs)
    ps.subs["rt/odommodestate"](odom_msg(1.0, 2.0, 0.3, vx=0.4))
    od = b.state()["odom"]
    assert od["x"] == 1.0 and od["y"] == 2.0 and od["yaw"] == 0.3 and od["vx"] == 0.4 and od["age_s"] < 0.5
    # malformed or NaN readings are dropped; the last good one stays
    ps.subs["rt/odommodestate"](odom_msg(float("nan"), 2.0, 0.3))
    ps.subs["rt/odommodestate"]({"data": {"position": [0.0, 0.0, 0.0], "imu_state": {"rpy": [0, 0, 0]}}})
    ps.subs["rt/odommodestate"]({"data": "garbage"})
    assert b.state()["odom"]["x"] == 1.0
    # once the ~17 Hz topic has delivered for a while, the ~90 Hz one is dropped (Wi-Fi bandwidth)
    ps.subs["rt/lf/odommodestate"](odom_msg(1.1, 2.0, 0.3))
    assert not getattr(ps, "unsubscribed", [])
    b._odom_lf_first -= 2.0
    ps.subs["rt/lf/odommodestate"](odom_msg(1.2, 2.0, 0.3))
    assert ps.unsubscribed == ["rt/odommodestate"]
    assert b.state()["odom"]["x"] == 1.2 and b.state()["odom"]["source"] == "odommodestate"
    # a position in the sport-mode state is used only when the estimator's topics are silent
    ps.subs["rt/lf/sportmodestate"]({"data": dict(odom_msg(9.0, 9.0, 0.0)["data"], fsm_id=830)})
    assert b.state()["odom"]["x"] == 1.2
    monkeypatch.setattr(webrtc, "ODOM_STALE_S", 0.0)
    assert "odom" not in b.state()  # stale: left out, the map dead-reckons


def test_sport_state_position_as_odometry_when_alone(be):
    b, conn = be
    sport = conn.datachannel.pub_sub.subs["rt/lf/sportmodestate"]
    for _ in range(3):  # a constant position (height only, never integrated) is not odometry: it would freeze the map
        sport({"data": dict(odom_msg(0.0, 0.0, 0.1)["data"], fsm_id=830)})
    assert "odom" not in b.state() and b.state()["fsm_id"] == 830
    sport({"data": dict(odom_msg(0.05, 0.0, 0.1)["data"], fsm_id=830)})  # it moves: it is a live estimate
    od = b.state()["odom"]
    assert (od["x"], od["y"], od["source"]) == (0.05, 0.0, "rt/lf/sportmodestate")


def test_rooted_arm_stream_packets_parse_on_the_robot_relay(be):
    """The bridge's UDP arm packet (rooted) is exactly what onrobot/arm_relay.py accepts, swing included."""
    from r1ai.onrobot.arm_relay import parse

    b, _ = be
    sent = []
    b._udp_sock = types.SimpleNamespace(sendto=lambda data, addr: sent.append((data, addr)))
    b.rooted, b.arm_swing = True, 0.6
    b.write_arm_cmd({"left_elbow": 0.5, "right_shoulder_roll": -1.0, "waist_yaw": 0.2}, 0.4)
    data, addr = sent[-1]
    assert addr == ("192.168.1.50", 8891)
    p = parse(data)
    assert p is not None and p["weight"] == 0.4 and p["swing"] == 0.6
    assert p["q"]["left_elbow"] == 0.5 and p["q"]["right_shoulder_roll"] == -1.0 and p["q"]["waist_yaw"] == 0.2
