import math
import time

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits
from r1ai.sequence import SequenceError, validate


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
