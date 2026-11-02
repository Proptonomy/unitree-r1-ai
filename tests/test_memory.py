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


# -- odometry --------------------------------------------------------------------------------------------------
class StubBot:
    """A backend whose state() is whatever the test sets: an IMU yaw and, while given, odometry."""

    name = "stub"

    def __init__(self):
        self.st = {"connected": True, "rpy": [0.0, 0.0, 1.3]}

    def state(self):
        return dict(self.st)

    def set_odom(self, x, y, yaw, vx=0.0, vy=0.0, wz=0.0, age=0.05):
        self.st["odom"] = {"x": x, "y": y, "yaw": yaw, "vx": vx, "vy": vy, "wz": wz, "age_s": age, "source": "odommodestate"}


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def stub_memory(tmp_path, camera=None):
    from r1ai.memory import Memory

    bot, clock = StubBot(), Clock()
    return Memory(bot, camera, root=tmp_path, clock=clock), bot, clock


def step(m, clock, n=1, dt=0.1):
    for _ in range(n):
        clock.t += dt
        m.tick()


def pose(m):
    return m.x, m.y, m.yaw


def test_odometry_sets_the_pose_not_the_command(tmp_path):
    m, bot, clock = stub_memory(tmp_path)
    ox, oy, oyaw = 2.0, -1.0, 0.5  # the robot's odometry frame: some origin and heading of its own
    bot.set_odom(ox, oy, oyaw)
    step(m, clock)
    assert pose(m) == pytest.approx((0, 0, 0), abs=1e-9) and m.pose_source == "odom"  # session start = origin, yaw 0
    m.on_walk(0.5, 0.0, 0.3, 1.0)  # asks for 0.5 m and 0.3 rad ...
    for _ in range(10):  # ... the legs do 0.3 m straight ahead, then turn 0.2 rad
        ox, oy = ox + 0.03 * math.cos(0.5), oy + 0.03 * math.sin(0.5)
        bot.set_odom(ox, oy, oyaw, vx=0.3)
        step(m, clock)
    bot.set_odom(ox, oy, oyaw + 0.2, wz=0.2)
    step(m, clock)
    assert pose(m) == pytest.approx((0.3, 0.0, 0.2), abs=1e-6)
    assert m.snapshot()["pose_source"] == "odom"
    m.reset()  # a new map starts where the robot stands now
    bot.set_odom(ox, oy, oyaw + 0.2)
    step(m, clock)
    assert pose(m) == pytest.approx((0, 0, 0), abs=1e-9)


def test_stale_or_broken_odometry_falls_back_to_dead_reckoning(tmp_path):
    m, bot, clock = stub_memory(tmp_path)
    for od in ({"x": 5.0, "y": 5.0, "yaw": 1.0, "age_s": 0.6},  # too old
               {"x": float("nan"), "y": 5.0, "yaw": 1.0, "age_s": 0.05},  # JSON NaN
               {"x": 5.0, "y": 5.0, "yaw": float("inf"), "age_s": 0.05},
               {"x": 5.0, "y": 5.0, "yaw": 1.0}):  # no age: can't tell it's fresh
        bot.st["odom"] = od
        m.reset()
        step(m, clock)
        m.on_walk(0.4, 0.0, 0.0, 1.0)
        step(m, clock, 10)
        assert m.pose_source == "dead_reckoning"
        assert m.x == pytest.approx(0.4, abs=0.01) and m.y == pytest.approx(0.0, abs=1e-6)


def test_switching_between_odometry_and_dead_reckoning_never_jumps(tmp_path):
    m, bot, clock = stub_memory(tmp_path)
    ox, oy, oyaw = -3.0, 4.0, 2.0
    prev = (0.0, 0.0, 0.0)
    jumps = []

    def tick(imu_yaw=None):
        nonlocal prev
        if imu_yaw is not None:
            bot.st["rpy"] = [0.0, 0.0, imu_yaw]
        step(m, clock)
        jumps.append((math.hypot(m.x - prev[0], m.y - prev[1]), abs(math.atan2(math.sin(m.yaw - prev[2]), math.cos(m.yaw - prev[2])))))
        prev = pose(m)

    m.on_walk(0.4, 0.0, 0.0, 30.0)
    for phase in range(3):
        for _ in range(10):  # odometry: 4 cm per tick along its heading, slowly turning
            ox, oy, oyaw = ox + 0.04 * math.cos(oyaw), oy + 0.04 * math.sin(oyaw), oyaw + 0.01
            bot.set_odom(ox, oy, oyaw, vx=0.4)
            tick(imu_yaw=oyaw + 0.7 + phase)  # the IMU heading has an offset of its own
        assert m.pose_source == "odom"
        bot.st["odom"]["age_s"] = 0.7  # Wi-Fi gap: odometry goes stale
        for i in range(10):  # dead reckoning carries on; a new IMU reading arrives halfway
            ox, oy = ox + 0.04 * math.cos(oyaw), oy + 0.04 * math.sin(oyaw)  # (the robot keeps walking)
            tick(imu_yaw=(oyaw + 3.0 + 0.5 * phase) if i >= 5 else None)  # IMU and odometry headings drift apart
        assert m.pose_source == "dead_reckoning"
        # odometry comes back at wherever the robot's estimate is now: no jump, it continues from the map pose
    assert max(d for d, _ in jumps) < 0.05 and max(a for _, a in jumps) < 0.02


def test_a_gap_in_odometry_during_a_turn_leaves_no_lasting_error(tmp_path):
    # the robot's estimator runs on through a Wi-Fi gap; dead reckoning meanwhile gets the turn 30 % wrong. When the
    # readings return, the map must follow them again, not keep the gap's error for the rest of the walk
    m, bot, clock = stub_memory(tmp_path)
    ox, oy, oyaw = 2.0, -1.0, 0.3
    bot.set_odom(ox, oy, oyaw)
    step(m, clock)
    x0, y0, yaw0 = pose(m)
    m.on_walk(0.0, 0.0, 1.0, 10.0)  # commanded 1 rad/s; the body really turns 0.7 rad/s
    for i in range(20):
        oyaw += 0.07
        bot.set_odom(ox, oy, oyaw, wz=0.7)
        if 5 <= i < 15:
            bot.st["odom"]["age_s"] = 0.9  # a 1 s gap in the middle of the turn
        step(m, clock)
    assert m.pose_source == "odom"
    assert m.yaw == pytest.approx(math.atan2(math.sin(yaw0 + 1.4), math.cos(yaw0 + 1.4)), abs=1e-6)
    assert (m.x, m.y) == pytest.approx((x0, y0), abs=1e-6)  # turning on the spot


def test_an_odometry_reset_does_not_teleport_the_map(tmp_path):
    m, bot, clock = stub_memory(tmp_path)
    bot.set_odom(1.0, 1.0, 0.0)
    step(m, clock)
    bot.set_odom(1.05, 1.0, 0.0)
    step(m, clock)
    bot.set_odom(0.0, 0.0, 1.0)  # the robot's estimator restarted (e.g. after standing up)
    step(m, clock)
    assert m.x == pytest.approx(0.05, abs=1e-6) and m.yaw == pytest.approx(0.0, abs=1e-6)
    bot.set_odom(0.1 * math.cos(1.0), 0.1 * math.sin(1.0), 1.0)  # 10 cm straight ahead in the new frame
    step(m, clock)
    assert (m.x, m.y) == pytest.approx((0.05 + 0.1, 0.0), abs=1e-6)  # and carries on from where it was


def test_a_blocked_robot_does_not_move_the_map(tmp_path):
    m, bot, clock = stub_memory(tmp_path)
    bot.set_odom(0.7, 0.2, -0.4)
    step(m, clock)
    m.on_walk(0.5, 0.0, 0.0, 2.0)  # walks into a wall: legs step, the body stays (odometry ~ still)
    for i in range(20):
        bot.set_odom(0.7 + 0.001 * (i % 2), 0.2, -0.4, vx=0.01)
        step(m, clock)
        assert not m.moving() and not m.snapshot()["moving"]
    assert math.hypot(m.x, m.y) < 0.002
    # the same walk without odometry would have dead-reckoned a metre
    m2, bot2, clock2 = stub_memory(tmp_path)
    m2.on_walk(0.5, 0.0, 0.0, 2.0)
    step(m2, clock2, 20)
    assert m2.x == pytest.approx(1.0, abs=0.05) and m2.moving()


def test_keyframes_carry_the_odometry_pose(tmp_path):
    class Cam:
        def jpeg(self, width=0, quality=0):
            return b"\xff\xd8" + b"0" * 2000

    m, bot, clock = stub_memory(tmp_path, Cam())
    bot.set_odom(3.0, 3.0, 0.0)
    step(m, clock)
    m.set_recording(True)
    ox = 3.0
    for _ in range(25):
        ox += 0.03
        bot.set_odom(ox, 3.0, 0.0, vx=0.3)
        step(m, clock)
    lines = [json.loads(l) for l in (m.session / "poses.jsonl").read_text().splitlines()]
    assert len(lines) >= 2 and all(l["odom"] and l["moving"] for l in lines)
    from r1ai.memory import KEYFRAME_MOVING_S, TICK_S
    period = round(KEYFRAME_MOVING_S / TICK_S)  # ticks per keyframe while moving
    lag = (ox - 3.0) - lines[-1]["x"]  # the newest keyframe is at most one keyframe period behind the odometry
    assert -0.01 <= lag <= 0.03 * period + 0.01
    assert lines[-1]["x"] > lines[0]["x"] and all(l["y"] == 0.0 for l in lines)


def test_r1air_sim_memory_follows_the_robot_on_odometry(tmp_path):
    from r1ai.backends.sim_r1air import R1AirSim
    from r1ai.memory import Memory

    clock = Clock()
    sim = R1AirSim(seed=3, clock=clock, sleep=lambda s: None, start_thread=False, start=(-7.0, 0.0, 0.4))
    m = Memory(sim, None, root=tmp_path, clock=clock)
    x0, y0, h0 = sim.x, sim.y, sim.heading

    def run(seconds):
        for _ in range(int(round(seconds / 0.02))):
            clock.t += 0.02
            sim.advance(0.02, clock.t)
            if round(clock.t * 50) % 5 == 0:
                m.tick()

    run(0.5)
    assert m.pose_source == "odom"
    for fwd, turn in ((0.8, 0), (0, 40), (0.8, 0)):
        vx, vy, wz, d = (0.4, 0.0, 0.0, fwd / 0.4) if fwd else (0.0, 0.0, 1.0, math.radians(turn))
        sim.walk(vx, vy, wz, d)
        m.on_walk(vx, vy, wz, d)
        run(d + 1.5)
    c, s = math.cos(-h0), math.sin(-h0)  # the sim's true motion in the map frame (start heading = yaw 0)
    tx, ty = c * (sim.x - x0) - s * (sim.y - y0), s * (sim.x - x0) + c * (sim.y - y0)
    dist = math.hypot(tx, ty)
    assert dist > 1.0
    assert math.hypot(m.x - tx, m.y - ty) < 0.1 * dist  # odometry: a few % off, not the 10-30 % of dead reckoning


def test_keyframes_carry_tilt_height_and_the_pose_when_the_frame_arrived(tmp_path):
    # a frame 0.3 s old is placed where the robot was 0.3 s ago, with the body tilt and height of that moment
    class Cam:
        age = 0.3
        at = None  # the map pose when the frame was saved

        def jpeg(self, width=0, quality=0):
            self.at = (m.x, m.pitch, m.z)
            return b"\xff\xd8" + b"0" * 2000

        def frame_age(self):
            return self.age

    cam = Cam()
    m, bot, clock = stub_memory(tmp_path, cam)
    bot.set_odom(0.0, 0.0, 0.0)
    step(m, clock)
    m.set_recording(True)
    ox = 0.0
    for i in range(12):
        ox += 0.04  # 0.4 m/s
        bot.st["rpy"] = [0.01, 0.05 * i, 1.3]  # leaning forward a little more each tick
        bot.set_odom(ox, 0.0, 0.0, vx=0.4)
        bot.st["odom"]["z"] = 0.73 - 0.01 * i
        step(m, clock)
    lines = [json.loads(l) for l in (m.session / "poses.jsonl").read_text().splitlines()]
    k = lines[-1]
    assert k["frame_age_s"] == pytest.approx(0.3) and {"roll", "pitch", "z"} <= set(k)
    # three ticks (0.12 m, 0.15 rad, 3 cm) behind the pose at the tick that saved it
    x, pitch, z = cam.at
    assert k["x"] == pytest.approx(x - 0.12, abs=1e-6)
    assert k["pitch"] == pytest.approx(pitch - 0.15, abs=1e-6) and k["z"] == pytest.approx(z + 0.03, abs=1e-6)
    cam.age = float("nan")  # an unusable age: the pose of the tick, as before
    step(m, clock, 6)
    k = json.loads((m.session / "poses.jsonl").read_text().splitlines()[-1])
    assert "frame_age_s" not in k and k["x"] == pytest.approx(cam.at[0], abs=1e-6)
