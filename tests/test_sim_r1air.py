"""The r1air simulator profile: the robot as measured (docs/robot.md), driven with a fake clock."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from r1ai.backends import webrtc
from r1ai.backends.sim import SimRobot, make_sim
from r1ai.backends.base import Backend
from r1ai.backends.sim_r1air import LOW_BATTERY, R1AirProfile, R1AirSim
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits, plan_move
from r1ai.simworld import scene as sc

OPEN = (-7.0, 0.0, 0.0)  # a free spot in the lobby, facing east down the room


class Clock:
    def __init__(self) -> None:
        self.t = 100.0
        self.slept = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def sim(seed=1, profile=R1AirProfile(), **kw):
    c = Clock()
    s = R1AirSim(profile=profile, seed=seed, clock=c, sleep=c.sleep, start_thread=False, start=kw.pop("start", OPEN), **kw)
    return s, c


def run(s, c, seconds, dt=0.02):
    for _ in range(int(round(seconds / dt))):
        c.t += dt
        s.advance(dt, c.t)


def move(s, c, forward=0.0, turn_deg=0.0, settle=1.5):
    vx, vy, wz, d, _ = plan_move(Limits(), forward, 0.0, math.radians(turn_deg))
    assert s.walk(vx, vy, wz, d) == 0
    run(s, c, d + settle)


def test_forward_step_lands_within_ten_percent_and_starts_late():
    dists = []
    for seed in range(8):
        s, c = sim(seed)
        x0 = s.x
        vx, vy, wz, d, _ = plan_move(Limits(), 0.3, 0.0, 0.0)
        s.walk(vx, vy, wz, d)
        run(s, c, 0.12)
        assert s.x == x0  # nothing yet: the gait takes a moment to start
        run(s, c, d + 1.5)
        dists.append(math.hypot(s.x - x0, s.y))
    assert np.mean(dists) == pytest.approx(0.3, abs=0.05)
    assert all(0.22 < d < 0.38 for d in dists)
    assert np.std(dists) > 0.002  # not a perfect robot


def test_forward_dead_zone_like_the_robot(monkeypatch):
    # if the bridge sent a forward stick under half (as before the dead-zone fix), the robot doesn't walk
    monkeypatch.setattr(webrtc, "MIN_FWD_STICK", 0.3)
    s, c = sim()
    x0 = s.x
    s.walk(0.24, 0.0, 0.0, 1.0)  # stick 0.3
    run(s, c, 2.0)
    assert s.x == pytest.approx(x0, abs=1e-6)
    s.walk(0.4, 0.0, 0.0, 1.0)  # stick 0.5 walks
    run(s, c, 2.0)
    assert s.x - x0 > 0.25


def test_turns_are_asymmetric_and_noisy():
    ends = []
    for seed in range(10):
        s, c = sim(seed)
        for deg in (30, -60, 30):
            move(s, c, turn_deg=deg)
        ends.append(math.degrees(s.heading))
    # measured on the robot: the 30/-60/30 there-and-back ended at -15 deg
    assert np.mean(ends) == pytest.approx(-15, abs=6)
    assert np.std(ends) > 1.0
    s, c = sim(3)
    move(s, c, turn_deg=45)
    left = math.degrees(s.heading)
    s, c = sim(3)
    move(s, c, turn_deg=-45)
    assert abs(math.degrees(s.heading)) > left


def test_stop_cuts_a_turn_short():
    s, c = sim()
    s.walk(0.0, 0.0, 0.6, 2.0)
    run(s, c, 0.4)
    s.stop()
    run(s, c, 1.0)
    assert 1.0 < math.degrees(s.heading) < 10.0  # robot: a STOP early in a 2 s turn ended after ~5 deg


def test_same_seed_same_walk():
    out = []
    for _ in range(2):
        s, c = sim(seed=42)
        move(s, c, forward=0.3)
        move(s, c, turn_deg=-40)
        out.append((s.x, s.y, s.heading))
    assert out[0] == out[1]


def test_state_arrives_about_once_a_second():
    s, c = sim()
    assert not s.state()["connected"]  # nothing has arrived yet
    seen, last = [], None
    for _ in range(600):  # 12 s
        run(s, c, 0.02)
        st = s.state()
        if st["connected"] and st["rpy"] != last:
            seen.append(c.t)
            last = st["rpy"]
    gaps = np.diff(seen)
    assert 8 <= len(seen) <= 16
    assert np.median(gaps) == pytest.approx(1.0, abs=0.25)
    st = s.state()
    assert st["mode"] == "locomotion" and st["fsm_id"] == 830
    assert set(st["battery"]) == {"percent", "current_ma", "voltage_v", "age_s"}
    assert "pose" in st and "joints" in st


def test_state_lags_but_pose_is_live():
    s, c = sim()
    run(s, c, 1.5)
    yaw0 = s.state()["rpy"][2]
    move(s, c, turn_deg=40, settle=0.0)
    st = s.state()
    assert st["pose"]["heading_deg"] > 20  # truth, for tests
    assert math.degrees(st["rpy"][2] - yaw0) < st["pose"]["heading_deg"]  # the IMU yaw lags (1 Hz)


def test_battery_drains_and_robot_stops_walking_when_empty():
    s, c = sim(battery_pct=5.4)
    run(s, c, 1.5)
    assert s.state()["battery"]["percent"] == 5
    run(s, c, 30)  # 1 %/min standing
    x0 = s.x
    assert s.walk(0.4, 0.0, 0.0, 1.0) == LOW_BATTERY
    run(s, c, 2.0)
    assert s.soc < 5.0 and s.x == x0
    assert "Battery under 5%" in s.refusal(LOW_BATTERY)


def test_walks_only_in_locomotion():
    s, c = sim()
    assert s.set_mode("stance") == 0
    x0 = s.x
    assert s.walk(0.4, 0.0, 0.0, 1.0) == 0  # the stick stream is accepted, as on the robot ...
    run(s, c, 2.0)
    assert s.x == x0  # ... and ignored
    with pytest.raises(ValueError):
        s.set_mode("zero_torque")


def test_gestures_take_seconds_and_some_ack_only_when_finished():
    s, c = sim(seed=5)
    assert "hands_up" in s.gestures and "wave" in s.gestures
    t0 = c.t
    code = s.gesture("wave")
    took = c.t - t0
    assert 6.0 <= took <= webrtc.GESTURE_TIMEOUT
    assert code == (webrtc.UNCONFIRMED if took == webrtc.GESTURE_TIMEOUT else 0)
    t0 = c.t
    assert s.gesture("clap") == 0 and c.t - t0 < 1.0  # acknowledged at once, plays on
    codes = set()
    for seed in range(12):
        s2, _ = sim(seed=seed)
        codes.add(s2.gesture("wave"))
    assert codes == {0, webrtc.UNCONFIRMED}  # sometimes longer than the bridge's 8 s ack timeout
    with pytest.raises(RuntimeError):
        s.read_arm_q()  # no arm SDK on the AIR


def test_bumps_into_people_and_furniture():
    s, c = sim(start=(-3.3, 0.5, 0.0))  # facing the high table with three people
    for _ in range(5):
        move(s, c, forward=0.3, settle=0.5)
    assert s.bumped
    assert s.x < -2.5


def test_people_walk_and_world_has_them():
    s, c = sim()
    walkers = {p.id for p in s.scene.people if len(p.path) > 1}
    w0 = {p["id"]: p["pos"] for p in s.world()["people"]}
    run(s, c, 5.0)
    w = s.world()
    moved = [p["id"] for p in w["people"] if p["pos"] != w0[p["id"]]]
    assert set(moved) <= walkers and len(moved) >= 3
    assert {"room", "pillars", "door", "walls", "boxes", "people", "animals", "regions"} <= set(w)
    assert w["room"][1] - w["room"][0] >= 40 and w["room"][3] - w["room"][2] >= 30  # lobby + plaza
    dog = w["animals"][0]
    assert dog["kind"] == "dog" and dog["holder"] in w0 and dog["radius"] > 0.1


def _empty_venue():
    v = sc.load()
    v.people, v.animals = [], []
    return v


def test_walk_out_through_the_open_door_and_exposure_adapts():
    s, c = sim(scene=_empty_venue(), start=(2.7, 4.6, math.radians(90)))  # inside, facing an open door
    run(s, c, 1.0)
    gains = []
    for _ in range(8):
        move(s, c, forward=0.3, settle=0.3)
        c.t += 0.07
        s.video_frame()
        gains.append(s._sensor.gain)
    assert not s.bumped and s.y > 6.6  # through the doorway, onto the plaza
    for _ in range(15):  # stand outside: the camera settles on daylight
        c.t += 0.07
        s.video_frame()
    assert s._sensor.gain < 0.7 * gains[0]
    s2, c2 = sim(scene=_empty_venue(), start=(5.0, 4.6, math.radians(90)))  # facing the glass beside the door
    for _ in range(4):
        move(s2, c2, forward=0.3, settle=0.3)
    assert s2.bumped and s2.y < 6.0  # glass stops the robot


def test_dog_comes_to_the_robot_and_blocks_it():
    v = sc.load()
    v.people = [p for p in v.people if p.id == "w_dog"]
    s, c = sim(scene=v, start=(5.0, 13.0, math.radians(-90)))  # on the plaza, near the dog walker's path
    dmin = 9.0
    for _ in range(600):  # 12 s
        run(s, c, 0.02)
        d = s.world()["animals"][0]
        dmin = min(dmin, math.hypot(d["pos"][0] - s.x, d["pos"][1] - s.y))
    assert 0.5 <= dmin < 1.0  # it came to sniff, and stopped short
    d = s.world()["animals"][0]
    head = math.atan2(d["pos"][1] - s.y, d["pos"][0] - s.x)
    s.heading = head
    for _ in range(3):
        move(s, c, forward=0.3, settle=0.3)
    assert s.bumped  # the robot can't walk through it


def test_lobby_alone_is_still_selectable():
    lob = sc.load("lobby")
    assert lob.bounds == (-10.0, 22.0, -6.0, 6.0) and not lob.animals
    assert all(w.mat != "clear_glass" for w in lob.walls)  # closed facade with a painted outside
    s, c = sim(scene=lob)
    run(s, c, 0.5)
    assert s.video_frame().shape == (720, 1280, 3)


def test_camera_frame_like_the_robot():
    s, c = sim()
    run(s, c, 0.5)
    f = s.video_frame()
    assert f.shape == (720, 1280, 3) and f.dtype == np.uint8
    assert s.video_frame() is f  # 15 fps: the same frame until the next one is due
    c.t += 0.1
    assert s.video_frame() is not f
    # corners darker than the centre (fisheye vignetting)
    assert f[:40, :40].mean() < f[300:420, 560:720].mean()


def test_bridge_on_the_r1air_sim():
    s, c = sim()
    s.clock = c
    run(s, c, 1.5)
    client = TestClient(create_app(s, SimCamera(s), Limits(), analyzer=False))
    st = client.get("/api/state").json()
    assert st["robot"]["profile"] == "r1air" and "hands_up" in st["gestures"]
    assert client.post("/api/move", json={"forward_m": 0.3}).status_code == 200
    assert client.post("/api/head", json={"yaw_deg": 10}).status_code == 503  # no head motors on the AIR
    r = client.get("/api/frame.jpg?width=640")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    s.close()


def test_make_sim_profiles():
    assert isinstance(make_sim("ideal"), SimRobot)
    with pytest.raises(ValueError):
        make_sim("perfect")


def test_scene_json_round_trip():
    sc0 = sc.load("lobby")
    assert len(sc0.walls) > 20 and any(w.mat == "glass" for w in sc0.walls)
    assert any(s.front.startswith("banner") for s in sc0.solids)
    tiny = sc.load({"bounds": [0, 4, 0, 4], "walls": [{"from": [0, 0], "to": [4, 0]}, {"from": [4, 0], "to": [4, 4]},
                                                     {"from": [4, 4], "to": [0, 4]}, {"from": [0, 4], "to": [0, 0]}],
                    "objects": [{"type": "high_table", "pos": [2, 2]}], "people": [{"pos": [3, 3]}],
                    "robot_start": {"x": 1, "y": 1, "heading_deg": 45}})
    assert sc.collides(tiny, 2.0, 2.5, 0.25) == "high_table"
    assert sc.collides(tiny, 1.0, 1.0, 0.25) is None


def test_stream_thread_serves_the_latest_frame_at_once():
    import time

    s = R1AirSim(seed=1, start=OPEN)  # real time, as in the bridge
    try:
        f1 = s.video_frame()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:  # a slow CI machine renders slower; wait for a new frame
            t0 = time.perf_counter()
            f2 = s.video_frame()
            assert time.perf_counter() - t0 < 0.02  # no rendering in the caller: like the robot's video track
            if f2 is not f1:
                break
            time.sleep(0.05)
        assert f2 is not f1
    finally:
        s.close()


def test_a_person_waves_when_the_robot_comes_close_and_looks():
    lob = sc.load("lobby")
    lob.people = [p for p in lob.people if p.waves]
    assert [p.id for p in lob.people] == ["waver"]
    s, c = sim(scene=lob, start=(-8.0, 0.0, 0.0))  # 3.2 m away, looking at them
    seen, frames, t_on = [], set(), None
    for _ in range(int(25 / 0.05)):
        run(s, c, 0.05)
        w = s.world()["people"][0]
        seen.append(w["waving"])
        if w["waving"]:
            t_on = t_on if t_on is not None else c.t
            frames.add(s.people_views()[0].frame)
    assert t_on is not None and t_on - 100.0 < 6.0  # starts within a few seconds
    on = sum(seen) * 0.05
    assert 3.0 <= on <= 4.1  # one wave of 3-4 s, then a 15-25 s pause
    assert frames == {"wave1", "wave2"}  # the hand swings
    assert not s.world()["people"][0]["waving"]
    s2, c2 = sim(scene=lob, start=(-8.0, 0.0, math.pi))  # looking the other way: no wave
    run(s2, c2, 10.0)
    assert not any(s2.world()["people"][0]["waving"] for _ in range(1))
    assert s2._walkers[0].wave_until < 0


def test_waving_frames_render_taller_than_the_person_only_by_the_hand():
    from r1ai.simworld import people

    down, up = people.sprite("p07", "front"), people.sprite("p07", "wave1")
    assert 1.0 <= up.height_scale < 1.25 and down.height_scale == 1.0
    drawn = people.draw_person(dict(people.LOOKS["p07"], _frame="wave1"), "wave1")
    assert drawn.size[1] > 0  # the fallback draws a raised arm too


def test_low_battery_walk_is_refused_with_a_reason_and_charging_fixes_it():
    s, c = sim(battery_pct=4.0)
    run(s, c, 1.5)
    client = TestClient(create_app(s, SimCamera(s), Limits(), analyzer=False))
    r = client.post("/api/move", json={"forward_m": 0.3})
    assert r.status_code == 409
    assert "Battery under 5%" in r.json()["detail"] and "/api/sim/charge" in r.json()["detail"]  # shown in the viewer
    r = client.post("/api/sim/charge")
    assert r.status_code == 200 and r.json()["percent"] == 100.0
    run(s, c, 1.5)  # the next state packet reports it
    assert client.get("/api/state").json()["robot"]["battery"]["percent"] == 100
    assert client.post("/api/move", json={"forward_m": 0.3}).status_code == 200


def test_an_empty_battery_sits_the_robot_down_and_charging_stands_it_up():
    s, c = sim(battery_pct=0.01)
    run(s, c, 2.0)
    assert s.mode == "damp"
    assert s.charge()["mode"] == "locomotion"


def test_charge_is_for_simulators_only():
    class NotASim(Backend):
        def state(self):
            return {"connected": True, "mode": "locomotion"}

    client = TestClient(create_app(NotASim(), None, Limits(), analyzer=False, start_threads=False))
    assert client.post("/api/sim/charge").status_code == 404
    ideal = SimRobot()
    try:
        assert TestClient(create_app(ideal, SimCamera(ideal, 160, 100), Limits(), analyzer=False)).post("/api/sim/charge").json()["percent"] == 100.0
    finally:
        ideal.close()


def test_rooted_toggle_unlocks_arms_yaml_motions_and_firmware_actions():
    s, c = sim()
    run(s, c, 1.5)
    client = TestClient(create_app(s, SimCamera(s), Limits(), analyzer=False))
    # Default: unrooted
    assert client.get("/api/rooted").json()["rooted"] is False
    assert client.post("/api/arm-action", json={"name": "ultraman_ray"}).status_code == 403
    assert client.post("/api/taught/create", json={"name": "ro_ro"}).status_code == 403
    assert client.post("/api/arms", json={"targets": {"left_shoulder_pitch": -0.8}}).status_code == 503

    # Toggle rooted on
    assert client.post("/api/rooted", json={"rooted": True}).json()["rooted"] is True
    assert client.get("/api/state").json()["rooted"] is True
    # Synthesize ro_ro.yaml and play it
    created = client.post("/api/taught/create", json={"name": "ro_ro"}).json()
    assert created["created"]["name"] == "ro_ro"
    assert "ro_ro" in created["taught"]["names"]
    assert client.post("/api/taught/play", json={"name": "ro_ro"}).status_code == 200
    run(s, c, 1.5)
    assert s.state()["joints"]["left_shoulder_pitch"] != 0.0
    # Firmware 22 arm actions work when rooted
    assert client.post("/api/arm-action", json={"name": "ultraman_ray"}).status_code == 200
    # 100 Hz Arm SDK streaming works when rooted
    assert client.post("/api/arms", json={"targets": {"left_shoulder_roll": 1.1}, "hold_s": 4.0}).status_code == 200
    # Full-body keypoints include legs
    kp = client.get("/api/state").json()["keypoints"]
    assert {"left_hip", "left_knee", "left_ankle", "left_foot", "right_hip", "right_knee", "right_ankle", "right_foot"} <= set(kp)


def test_odometry_like_the_robot_estimator():
    s, c = sim(seed=5)
    # ~17 Hz with the odd short Wi-Fi gap: over 30 s, distinct readings and how often one is fresh
    seen, fresh = set(), 0
    for _ in range(1500):
        run(s, c, 0.02)
        od = s.state().get("odom")
        if od is not None:
            assert od["source"] == "odommodestate" and set(od) >= {"x", "y", "yaw", "vx", "vy", "wz", "age_s"}
            if od["age_s"] == 0:  # a reading that arrived this step
                seen.add(c.t)
            fresh += od["age_s"] <= 0.5
    assert 30 * 15 <= len(seen) <= 30 * 18
    assert fresh > 0.9 * 1500
    x0, y0, od0 = s.x, s.y, s.state()["odom"]
    move(s, c, forward=1.0)
    od1 = s.state()["odom"]
    true_d, odom_d = math.hypot(s.x - x0, s.y - y0), math.hypot(od1["x"] - od0["x"], od1["y"] - od0["y"])
    assert odom_d == pytest.approx(true_d, rel=0.1)  # a few % off
    assert od1["vx"] == pytest.approx(0, abs=1e-3) and od1["vy"] == pytest.approx(0, abs=1e-3)  # standing again
    # walking into the high table with three people: the body stops, so does odometry
    s, c = sim(seed=5, start=(-3.3, 0.5, 0.0))
    for _ in range(5):
        move(s, c, forward=0.3, settle=0.5)
    assert s.bumped
    od, x = s.state()["odom"], s.x
    move(s, c, forward=0.3, settle=0.5)
    assert s.x == x and math.hypot(s.state()["odom"]["x"] - od["x"], s.state()["odom"]["y"] - od["y"]) < 0.01
    # a profile without odometry reports none (memory then dead-reckons)
    s, c = sim(profile=R1AirProfile(odom=False))
    run(s, c, 1.0)
    assert "odom" not in s.state()


def test_odometry_does_not_change_the_seeded_walk():
    a, ca = sim(seed=9)
    b, cb = sim(seed=9, profile=R1AirProfile(odom=False))
    for s, c in ((a, ca), (b, cb)):
        move(s, c, forward=0.6, turn_deg=20)
    assert (a.x, a.y, a.heading) == (b.x, b.y, b.heading)
