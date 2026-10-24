import math
import time

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits


@pytest.fixture
def sim():
    s = SimRobot()
    yield s
    s.close()


def client(sim, **kw):
    return TestClient(create_app(sim, SimCamera(sim, 320, 200), Limits(), **kw))


def test_state_and_frame(sim):
    c = client(sim)
    s = c.get("/api/state").json()
    assert s["robot"]["backend"] == "sim" and s["robot"]["mode"] == "locomotion"
    assert set(s["keypoints"]) >= {"left_hand", "right_hand", "head"}
    r = c.get("/api/frame.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    assert c.get("/").status_code == 200


def test_walk_is_clamped_and_moves(sim):
    c = client(sim)
    r = c.post("/api/walk", json={"vx": 5, "vy": 0, "wz": 0, "duration": 0.5}).json()
    assert r["vx"] == Limits().max_vx and r["clipped"]
    time.sleep(0.7)
    pose = c.get("/api/state").json()["robot"]["pose"]
    assert pose["x"] == pytest.approx(-2.5 + 0.15, abs=0.04)


def test_move_plans_relative_motion(sim):
    c = client(sim)
    r = c.post("/api/move", json={"turn_deg": 30}).json()
    assert r["planned"]["turn_deg"] == pytest.approx(30, abs=0.5)
    time.sleep(r["duration"] + 0.2)
    assert c.get("/api/state").json()["robot"]["pose"]["heading_deg"] == pytest.approx(30, abs=3)
    r = c.post("/api/move", json={"forward_m": 10}).json()
    assert r["shortened"] and r["duration"] == Limits().max_duration
    c.post("/api/stop")


def test_bump_into_wall(sim):
    sim.x = 3.6
    c = client(sim)
    c.post("/api/walk", json={"vx": 0.3, "duration": 1.0})
    time.sleep(1.1)
    robot = c.get("/api/state").json()["robot"]
    assert robot["bumped"] and robot["pose"]["x"] < 3.76


def test_modes_locked_by_default(sim):
    assert client(sim).post("/api/mode", json={"name": "damp"}).status_code == 403
    c = client(sim, allow_modes=True)
    assert c.post("/api/mode", json={"name": "zero_torque"}).status_code == 400
    assert c.post("/api/mode", json={"name": "damp"}).status_code == 200
    # outside locomotion the walk is refused, like on the robot
    assert c.post("/api/walk", json={"vx": 0.1}).status_code == 409


def test_token(sim):
    c = client(sim, token="s3cret")
    assert c.get("/api/state").status_code == 401
    assert c.get("/api/state", headers={"X-R1-Token": "s3cret"}).status_code == 200
    assert c.get("/api/frame.jpg?token=s3cret").status_code == 200


def test_tipped_robot_refuses_to_walk(sim, monkeypatch):
    orig = sim.state
    monkeypatch.setattr(sim, "state", lambda: dict(orig(), rpy=[1.2, 0.0, 0.0]))
    c = client(sim)
    assert c.post("/api/walk", json={"vx": 0.1}).status_code == 409


def test_arms_stream_then_release(sim):
    c = client(sim)
    r = c.post("/api/arms", json={"targets": {"left_shoulder_roll": 1.4}, "hold_s": 5})
    assert r.status_code == 200
    assert c.post("/api/arms", json={"targets": {"left_knee": 1.0}}).status_code == 400
    time.sleep(1.5)
    q = c.get("/api/state").json()["robot"]["joints"]
    assert q["left_shoulder_roll"] == pytest.approx(1.4, abs=0.1)
    # gestures are blocked while we hold the arms
    assert c.post("/api/gesture", json={"name": "wave"}).status_code == 409
    c.post("/api/arms/release")
    time.sleep(1.3)
    assert not c.get("/api/state").json()["arms"]["active"]


def test_head_turn_changes_view(sim):
    c = client(sim)
    before = c.get("/api/frame.jpg").content
    r = c.post("/api/head", json={"yaw_deg": 40, "pitch_deg": 0, "hold_s": 3}).json()
    assert r["applied"]["head_yaw"] == pytest.approx(40, abs=0.1)
    time.sleep(1.5)
    q = c.get("/api/state").json()["robot"]["joints"]
    assert q["head_yaw"] == pytest.approx(math.radians(40), abs=0.05)
    assert c.get("/api/frame.jpg").content != before
