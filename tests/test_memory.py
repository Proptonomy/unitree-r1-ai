import json
import math
import time

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits


@pytest.fixture
def c(tmp_path, monkeypatch):
    monkeypatch.setenv("R1AI_SESSIONS_DIR", str(tmp_path))
    sim = SimRobot()
    client = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False))
    yield client, sim, tmp_path
    sim.close()


def settle(c, seconds):
    time.sleep(seconds)
    return c.get("/api/memory").json()


def test_dead_reckoning_follows_the_robot(c):
    client, sim, _ = c
    x0, y0 = sim.x, sim.y
    client.post("/api/move", json={"turn_deg": 30})
    time.sleep(1.2)
    client.post("/api/move", json={"forward_m": 0.6})
    m = settle(client, 2.5)
    # the sim's true motion relative to the start, rotated into the memory frame (heading 0 at start)
    true_dx, true_dy = sim.x - x0, sim.y - y0
    assert m["pose"]["yaw_deg"] == pytest.approx(30, abs=4)
    assert m["pose"]["x"] == pytest.approx(true_dx, abs=0.08) and m["pose"]["y"] == pytest.approx(true_dy, abs=0.08)
    assert len(m["path"]) > 5


def test_a_stop_from_the_pilot_stops_the_map_too(c):
    # the pilot's emergency stop (person stepped in front) ends the walk early; the map must not walk on
    client, sim, _ = c
    x0 = sim.x
    client.post("/api/move", json={"forward_m": 1.0})
    time.sleep(0.5)
    client.app.state.pilot._stop()
    m = settle(client, 2.0)
    assert sim.x - x0 < 0.5
    assert m["pose"]["x"] == pytest.approx(sim.x - x0, abs=0.08)


def test_recording_writes_keyframes_with_poses(c):
    client, sim, root = c
    r = client.post("/api/memory/record", json={"on": True}).json()
    assert r["recording"] and r["session"].startswith(str(root))
    client.post("/api/move", json={"forward_m": 0.5})
    m = settle(client, 2.6)
    client.post("/api/memory/record", json={"on": False})
    session = root / m["session"].split("/")[-1]
    lines = [json.loads(l) for l in (session / "poses.jsonl").read_text().splitlines()]
    assert len(lines) >= 2 and all((session / l["file"]).stat().st_size > 1000 for l in lines)
    assert lines[-1]["x"] > lines[0]["x"]  # keyframes carry the pose at the time they were taken


def test_landmarks_merge_and_answer_where(c):
    client, sim, _ = c
    a = client.post("/api/memory/landmark", json={"label": "door", "bearing_deg": 0, "distance_m": 2.0, "source": "test"}).json()
    b = client.post("/api/memory/landmark", json={"label": "Door", "bearing_deg": 10, "distance_m": 2.0}).json()
    assert a["id"] == b["id"] and b["seen"] == 2  # same thing seen twice
    client.post("/api/memory/landmark", json={"label": "red pillar", "bearing_deg": 90, "distance_m": 1.0})
    w = client.get("/api/memory/where", params={"label": "pillar"}).json()
    assert w["bearing_deg"] == pytest.approx(90, abs=1) and w["distance_m"] == pytest.approx(1.0, abs=0.05)
    assert client.get("/api/memory/where", params={"label": "sofa"}).status_code == 404
    assert client.post("/api/memory/landmark", json={"label": "x", "bearing_deg": 0, "distance_m": 99}).status_code == 400
    raw = '{"label": "x", "bearing_deg": NaN, "distance_m": 1}'
    assert client.post("/api/memory/landmark", content=raw, headers={"content-type": "application/json"}).status_code == 400


def test_battery_in_state_and_low_battery_stops_the_pilot(c, monkeypatch):
    client, sim, _ = c
    assert client.get("/api/state").json()["robot"]["battery"]["percent"] == 87
    orig = sim.state
    monkeypatch.setattr(sim, "state", lambda: dict(orig(), battery={"percent": 6}))
    # the pilot needs a camera + analyzer; with analyzer=False there is none, so test the readiness rule via a sequence-free pilot app
    from test_pilot import ScriptedAnalyzer, look, wait_done

    client2 = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([look("forward")] * 3)))
    client2.post("/api/pilot", json={"goal": "the door", "engine": "gemini"})
    st = wait_done(client2, timeout=10)
    assert "not ready" in st["result"] and not sim.state()["moving"]


def test_two_recorders_in_the_same_second_get_their_own_sessions(tmp_path, monkeypatch):
    from r1ai.memory import Memory

    monkeypatch.setenv("R1AI_SESSIONS_DIR", str(tmp_path))
    monkeypatch.setattr(time, "strftime", lambda fmt, *a: "20261030-210501" if fmt == "%Y%m%d-%H%M%S" else "00:00:00")
    sim = SimRobot()
    try:
        a, b = Memory(sim, None), Memory(sim, None)
        sa, sb = a.set_recording(True)["session"], b.set_recording(True)["session"]
        assert sa.endswith("20261030-210501") and sb.endswith("20261030-210501-2")
    finally:
        sim.close()


def test_a_tracked_thing_stays_one_landmark_and_follows_its_sightings(tmp_path):
    from r1ai.memory import Memory

    sim = SimRobot()
    try:
        m = Memory(sim, None, root=tmp_path)
        a = m.add_landmark("person", 0, 2.0, "detector-auto", key="p1")
        b = m.add_landmark("person", 0, 4.0, "detector-auto", key="p1")  # walked away: further than MERGE_M
        assert b["id"] == a["id"] and b["seen"] == 2 and b["x"] == 3.0
        c = m.add_landmark("person", 0, 4.0, "detector-auto", key="p2")  # another track: another person
        assert c["id"] != a["id"] and len(m.landmarks) == 2
        assert m.add_landmark("chair", 90, 1.0)["seen"] == 1 and m.add_landmark("chair", 90, 1.2)["seen"] == 2  # no key: merge by place
    finally:
        sim.close()
