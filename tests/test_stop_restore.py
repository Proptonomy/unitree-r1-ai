"""After a STOP: arms back to neutral and the FSM back from our own routine, never from a state we didn't cause."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.base import MODES
from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits
from r1ai.stop_restore import StopRestore, looks_seated

LOCO, STANCE = MODES["locomotion"], MODES["stance"]


class StubR1(SimRobot):
    """The ideal sim plus what the restore needs to see: a slow gesture (acknowledged only when finished, like
    the AIR), a routine that keeps playing through the stop's stick reset, a seated pose, and call counters."""

    performances = ["dance1"]

    def __init__(self):
        super().__init__()
        self.gesture_s = 0.0
        self.seated = False
        self.routine = None
        self.released = 0
        self.restored = []

    def gesture(self, name):
        code = super().gesture(name)
        time.sleep(self.gesture_s)
        return code

    def perform(self, name):
        self.routine = name
        return 0

    def state(self):
        st = super().state()
        if self.routine:
            st.update(mode="performing", fsm_id=601, performing=self.routine)
        if self.seated:  # SitDown over WebRTC: the FSM still says 830 / locomotion, the legs say seated
            st["joints"] = dict(st["joints"], left_knee=1.73, left_hip_pitch=-1.37)
        return st

    def release_arms(self):
        self.released += 1
        return super().release_arms()

    def restore_fsm(self, fsm_id):
        self.restored.append(fsm_id)
        self.routine = None
        return super().restore_fsm(fsm_id)


@pytest.fixture
def bridge():
    sim = StubR1()
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False, allow_performances=True))
    yield c, sim
    sim.close()


def _restored(c, timeout=2.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        last = c.get("/api/state").json()["stop_restore"]
        if last.get("state") in ("done", "failed", "nothing to do"):
            return last
        time.sleep(0.02)
    raise AssertionError("the restore never finished: %s" % last)


def test_stop_mid_gesture_ends_the_sequence_and_brings_the_arms_back(bridge):
    c, sim = bridge
    sim.gesture_s = 1.5
    assert c.post("/api/sequence", json={"steps": [{"gesture": "wave"}, {"move": {"forward_m": 0.6}}]}).json()["running"]
    time.sleep(0.3)
    t0 = time.monotonic()
    r = c.post("/api/stop").json()
    assert time.monotonic() - t0 < 0.2, "the stop must not wait for the restore"
    assert r["code"] == 0 and r["restore"]["arms"] and r["restore"]["fsm"] is None
    st = c.get("/api/sequence").json()
    assert not st["running"] and st["error"] == "stopped"
    last = _restored(c)
    assert last["state"] == "done" and last["arms_code"] == 0 and last["reason"] is None
    assert sim.released == 1 and sim.restored == []
    s = c.get("/api/state").json()["robot"]
    assert s["mode"] == "locomotion" and s["fsm_id"] == LOCO  # still in the walking FSM; nothing else changed
    time.sleep(1.4)  # the gesture call comes back; the sequence must not walk on
    assert not sim.state()["moving"]


def test_stop_mid_routine_goes_back_to_the_stance_it_started_from(bridge):
    c, sim = bridge
    sim.set_mode("stance")
    assert c.post("/api/perform", json={"name": "dance1"}).status_code == 200
    assert c.get("/api/state").json()["robot"]["performing"] == "dance1"
    r = c.post("/api/stop").json()
    assert r["restore"]["fsm"] == STANCE and not r["restore"]["arms"]
    last = _restored(c)
    assert last["state"] == "done" and last["fsm_code"] == 0
    assert sim.restored == [STANCE] and sim.released == 0
    s = c.get("/api/state").json()["robot"]
    assert s["mode"] == "stance" and s["fsm_id"] == STANCE and not s.get("performing")


def test_stop_while_seated_only_stops_and_says_why(bridge):
    c, sim = bridge
    assert c.post("/api/gesture", json={"name": "wave"}).status_code == 200
    sim.seated = True  # someone sat it down with the remote
    r = c.post("/api/stop").json()
    assert r["code"] == 0 and not r["restore"]["arms"] and r["restore"]["fsm"] is None
    assert "seated" in r["restore"]["reason"]
    time.sleep(0.2)
    assert sim.released == 0 and sim.restored == [] and sim.state()["mode"] == "locomotion"
    assert "seated" in c.get("/api/state").json()["stop_restore"]["reason"]


def test_a_plain_stop_restores_nothing(bridge):
    c, sim = bridge
    r = c.post("/api/stop").json()
    assert r["restore"] == {"arms": False, "fsm": None, "reason": None, "stop": r["restore"]["stop"], "state": "nothing to do"}
    assert sim.released == 0 and sim.restored == []


def test_restore_can_be_switched_off():
    sim = StubR1()
    try:
        c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False, restore_on_stop=False))
        assert c.post("/api/gesture", json={"name": "wave"}).status_code == 200
        r = c.post("/api/stop").json()
        assert not r["restore"]["arms"] and "--no-restore-on-stop" in r["restore"]["reason"]
        time.sleep(0.2)
        assert sim.released == 0
    finally:
        sim.close()


def _st(**kw):
    st = {"connected": True, "mode": "stance", "fsm_id": STANCE, "rpy": [0.0, 0.0, 0.0], "joints": {}}
    st.update(kw)
    return st


def test_plan_never_restores_a_state_the_bridge_didnt_cause():
    r = StopRestore(True, max_tilt=0.6)
    for bad, why in [
        (_st(mode="damp", fsm_id=1), "mode damp"),
        (_st(mode="zero_torque", fsm_id=0), "mode zero_torque"),
        (_st(mode="stand_to_lie", fsm_id=702), "mode stand_to_lie"),
        (_st(rpy=[0.0, 0.8, 0.0]), "tilted"),
        (_st(connected=False), "no fresh robot state"),
        (_st(mode="locomotion", fsm_id=830, joints={"left_knee": 1.73, "left_hip_pitch": -1.37}), "seated"),
    ]:
        r.note("routine", _st())
        plan = r.plan(bad)
        assert plan["fsm"] is None and not plan["arms"] and why in plan["reason"], (bad, plan)
    # the FSM before the routine unknown (a mode it couldn't have started from): stop only stops
    r.note("routine", _st(mode="performing", fsm_id=602))
    plan = r.plan(_st(mode="performing", fsm_id=601))
    assert plan["fsm"] is None and "unknown" in plan["reason"]
    # a routine the robot already left (the stop's own Lock): nothing to send
    r.note("routine", _st())
    assert r.plan(_st())["fsm"] is None
    # one stop forgets what it planned: the next restores nothing
    r.note("arms", _st())
    assert r.plan(_st())["arms"] and not r.plan(_st())["arms"]
    # an arm action that has long finished: no Release (the arms are neutral already, maybe walking)
    r.note("arms", _st(), busy_s=13.0, now=100.0)
    assert not r.plan(_st(), now=123.0)["arms"]
    r.note("arms", _st(), busy_s=13.0, now=100.0)
    assert r.plan(_st(), now=105.0)["arms"]
    # the FSM is recorded per routine: a gesture earlier in locomotion doesn't make locomotion the routine's home
    r.note("arms", _st(mode="locomotion", fsm_id=LOCO))
    r.note("routine", _st())
    assert r.plan(_st(mode="performing", fsm_id=601))["fsm"] == STANCE


def test_seated_pose_is_told_apart_from_walking():
    assert looks_seated({"joints": {"left_knee": 1.73, "left_hip_pitch": -1.37}})
    assert not looks_seated({"joints": {"left_knee": 1.12, "left_hip_pitch": -0.66}})  # mid-stride
    assert not looks_seated({"joints": {}})


class StubAir(StubR1):
    """Like the AIR's webrtc backend: stop() itself asks for Lock mid-routine, and the FSM it reports catches up
    a moment later (it arrives with the sport state)."""

    stop_ends_routines = True

    def stop(self):
        if self.routine:
            def lock():
                self.routine = None
                with self._lock:
                    self.mode = "stance"
            threading.Timer(0.3, lock).start()
        return super().stop()


def test_on_the_air_the_stops_own_lock_is_the_only_fsm_request():
    sim = StubAir()
    try:
        c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False, allow_performances=True))
        sim.set_mode("stance")
        assert c.post("/api/perform", json={"name": "dance1"}).status_code == 200
        r = c.post("/api/stop").json()
        assert r["code"] == 0 and r["restore"]["fsm"] == STANCE  # still showing the routine: check it leaves
        last = _restored(c)
        assert last["state"] == "done" and last["fsm_sent_by"] == "stop" and sim.restored == []
        assert c.get("/api/state").json()["robot"]["mode"] == "stance"
    finally:
        sim.close()
