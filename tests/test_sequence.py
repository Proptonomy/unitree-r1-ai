import math
import threading
import time

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits
from r1ai.sequence import SequenceError, SequenceRunner, validate


@pytest.fixture
def client():
    sim = SimRobot()
    yield TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False)), sim
    sim.close()


def test_validation_rejects_bad_sequences_before_anything_runs():
    g = ["wave"]
    for bad, msg in [
        ([], "non-empty"),
        ([{"jump": 1}], "unknown step"),
        ([{"move": {"forward_m": float("nan")}}], "finite"),
        ([{"move": {"up_m": 1}}], "forward_m"),
        ([{"gesture": "moonwalk"}], "gesture must be"),
        ([{"wait": 99}], "0-30"),
        ([{"wait": 1, "gesture": "wave"}], "exactly one key"),
        ([{"wait": 0}] * 101, "at most"),
    ]:
        with pytest.raises(SequenceError, match=msg):
            validate(bad, g)
    assert validate([{"move": {"turn_deg": 30}}, {"stop": True}], g) == [{"move": {"turn_deg": 30.0}}, {"stop": True}]


def test_sequence_runs_steps_in_order(client, monkeypatch):
    import r1ai.sequence as seq

    monkeypatch.setattr(seq, "SETTLE_S", 0.1)
    c, sim = client
    r = c.post("/api/sequence", json={"steps": [{"move": {"turn_deg": 20}}, {"wait": 0.2}, {"move": {"turn_deg": -20}}, {"stop": True}]})
    assert r.status_code == 200 and r.json()["running"]
    for _ in range(60):
        st = c.get("/api/sequence").json()
        if not st["running"]:
            break
        time.sleep(0.1)
    assert st["done"] and st["error"] is None and st["step"] == 4
    assert sim.heading == pytest.approx(0.0, abs=math.radians(3))


def test_stop_aborts_a_running_sequence(client):
    c, sim = client
    c.post("/api/sequence", json={"steps": [{"move": {"forward_m": 0.6}}, {"move": {"forward_m": 0.6}}, {"wait": 10}]})
    time.sleep(0.5)
    assert c.get("/api/sequence").json()["running"]
    assert c.post("/api/stop").status_code == 200
    time.sleep(0.3)
    st = c.get("/api/sequence").json()
    assert not st["running"] and st["error"] == "stopped" and st["step"] == 1
    assert not sim.state()["moving"]
    # only one sequence at a time, and invalid ones are refused with a reason
    assert c.post("/api/sequence", json={"steps": [{"gesture": "moonwalk"}]}).status_code == 400


def test_saved_sequences_are_valid_json_lists(client):
    c, _ = client
    saved = c.get("/api/sequences").json()
    assert "hello" in saved and all(isinstance(v, list) for v in saved.values())


def _wait_for(pred, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return time.monotonic() - t0
        time.sleep(0.005)
    raise AssertionError("timed out")


def test_stop_ends_a_sequence_in_the_middle_of_a_slow_gesture():
    """A gesture the robot acknowledges only when it has finished must not hold a STOP: the sequence reports
    stopped at once and starts no further step, even after the gesture call returns."""
    in_gesture, release = threading.Event(), threading.Event()
    moves = []

    def gesture(name, since):
        in_gesture.set()
        release.wait(5)

    runner = SequenceRunner(lambda vals, since: moves.append(vals) or 0.0, gesture, lambda: None, gesture_time_s=0.0)
    runner.start([{"gesture": "wave"}, {"move": {"forward_m": 0.3}}, {"wait": 0}])
    assert in_gesture.wait(2)
    t0 = time.monotonic()
    runner.cancel()
    took = _wait_for(lambda: not runner.status()["running"])
    assert took < 0.2, took
    st = runner.status()
    assert st["error"] == "stopped" and st["step"] == 1 and not st["done"]
    release.set()  # the robot finishes the gesture after the stop
    time.sleep(0.2)
    assert moves == [] and runner.status() == st, "no step may start after a stop"
    assert time.monotonic() - t0 < 1.0


def test_a_run_left_behind_by_a_stop_never_touches_the_next_one():
    release = threading.Event()
    calls = []

    def gesture(name, since):
        calls.append((name, since))
        release.wait(5)

    runner = SequenceRunner(lambda vals, since: 0.0, gesture, lambda: None, gesture_time_s=0.0)
    runner.start([{"gesture": "wave"}, {"gesture": "clap"}], since=1)
    _wait_for(lambda: calls)
    runner.cancel()
    _wait_for(lambda: not runner.status()["running"])
    runner.start([{"wait": 5}], since=2)  # a new run while the first one's gesture call is still out
    release.set()
    time.sleep(0.2)
    st = runner.status()
    assert st["running"] and st["total"] == 1 and st["step"] == 1 and st["error"] is None
    assert calls == [("wave", 1)], "the stopped run must not go on to its next gesture"
    runner.cancel()


class _SlowGestureSim(SimRobot):
    """Like the AIR (backends/sim_r1air.py): some gestures are acknowledged only when they have finished."""

    def __init__(self):
        super().__init__()
        self.walk_calls = 0

    def gesture(self, name):
        super().gesture(name)
        time.sleep(1.5)
        return 0

    def walk(self, *a, **k):
        self.walk_calls += 1
        return super().walk(*a, **k)


def test_api_stop_ends_a_sequence_mid_gesture():
    sim = _SlowGestureSim()
    try:
        c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False))
        r = c.post("/api/sequence", json={"steps": [{"gesture": "wave"}, {"move": {"forward_m": 0.6}}]})
        assert r.status_code == 200 and r.json()["running"]
        time.sleep(0.3)  # the gesture call is out and blocking
        assert c.get("/api/sequence").json()["current"] == {"gesture": "wave"}
        t0 = time.monotonic()
        assert c.post("/api/stop").status_code == 200
        _wait_for(lambda: not c.get("/api/sequence").json()["running"], timeout=1.0)
        assert time.monotonic() - t0 < 0.2
        st = c.get("/api/sequence").json()
        assert st["error"] == "stopped" and st["step"] == 1
        time.sleep(1.6)  # the gesture call returns; the sequence must not walk on
        assert sim.walk_calls == 0 and not sim.state()["moving"]
        assert c.get("/api/sequence").json() == st
    finally:
        sim.close()
