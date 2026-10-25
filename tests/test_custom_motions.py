"""Check the entire new choreography, including between-keyframe motion.

These are geometric checks against the repo's coarse R1 model, not hardware
balance/contact validation. No robot or network connection is used.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim_r1air import R1AirSim
from r1ai.backends.webrtc import CUSTOM_YAML_PRESETS
from r1ai.bridge.app import create_app
from r1ai.custom_motions import PROPTONOMY_MOTIONS, YAML_JOINTS, motion_yaml
from r1ai.joints import SOFT_LIMITS
from r1ai.kinematics import clearance


@pytest.mark.parametrize("name", PROPTONOMY_MOTIONS)
def test_complete_motion_path(name):
    spec = PROPTONOMY_MOTIONS[name]
    ts, qs = np.asarray(spec["time"]), np.asarray(spec["q"])
    assert CUSTOM_YAML_PRESETS[name] is spec
    assert spec["hold"] is False
    assert ts[0] == 0 and 0 < ts[-1] <= 20
    assert qs.shape == (len(ts), 17)
    assert np.isfinite(qs).all() and np.isfinite(ts).all()
    assert (np.diff(ts) > 0).all() and np.diff(ts).max() <= 0.010001
    # No commands for the AIR's absent wrist, waist, or head joints.
    assert (qs[:, [4, 5, 6, 11, 12, 13, 14, 15, 16]] == 0).all()
    assert np.array_equal(qs[0], qs[-1])
    # Neutral settling time at both ends, plus eased first/last transitions.
    assert np.array_equal(qs[ts <= 0.25], np.tile(qs[0], ((ts <= 0.25).sum(), 1)))
    assert np.array_equal(qs[ts >= ts[-1] - 0.25], np.tile(qs[-1], ((ts >= ts[-1] - 0.25).sum(), 1)))
    speeds = np.diff(qs, axis=0) / np.diff(ts)[:, None]
    assert abs(speeds).max() <= 2.5  # rad/s, deliberately below the URDF actuator maximum
    accelerations = np.diff(speeds, axis=0) / ((np.diff(ts)[1:] + np.diff(ts)[:-1]) / 2)[:, None]
    assert abs(accelerations).max() <= 10.0  # finite difference of the emitted trajectory
    for idx, joint in YAML_JOINTS.items():
        lo, hi = SOFT_LIMITS[joint]
        assert lo <= qs[:, idx].min() <= qs[:, idx].max() <= hi
    # Match MotionLoader's linear interpolation at its actual 100 Hz step.
    # The 2 cm margin is in addition to the capsule model's collision radii.
    for t in np.arange(0.0, ts[-1] + 0.001, 0.01):
        q = {joint: float(np.interp(t, ts, qs[:, idx])) for idx, joint in YAML_JOINTS.items()}
        margin, pair = clearance(q)
        assert margin >= 0.02, (name, t, pair, margin)


@pytest.mark.parametrize("name,old_duration", [
    ("proptonomy_welcome", 12.0), ("disco_spotlight", 14.0),
    ("robot_ripple", 12.5), ("maestro", 12.5),
    ("victory_pulse", 10.5), ("proptonomy_showtime", 19.0),
])
def test_brisk_phrases_do_not_stop_at_each_beat(name, old_duration):
    spec = PROPTONOMY_MOTIONS[name]
    ts, qs = np.asarray(spec["time"]), np.asarray(spec["q"])
    assert ts[-1] <= old_duration * (2 / 3) + 1e-6
    # Exclude only the first/last second of the neutral transition. The first
    # version spent 15-25% of the remaining path below 0.1 rad/s on every motor.
    # Allow a small tolerance for a deliberate accent, not repeated full stops.
    speeds = abs(np.diff(qs, axis=0) / np.diff(ts)[:, None]).max(axis=1)
    phrase = speeds[(ts[:-1] >= 1.0) & (ts[:-1] < ts[-1] - 1.0)]
    assert np.mean(phrase < 0.1) < 0.05


@pytest.mark.parametrize("name", PROPTONOMY_MOTIONS)
def test_committed_yaml_matches_playable_catalog(name):
    spec = PROPTONOMY_MOTIONS[name]
    exported = Path(__file__).resolve().parents[1] / "motions" / "proptonomy" / (name + ".yaml")
    text = exported.read_text(encoding="utf-8")
    assert text == motion_yaml(spec)
    # Flow-style numeric arrays are also JSON; inspect without optional PyYAML.
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    assert lines[0] == "hold: false" and lines[2] == "q:"
    assert json.loads(lines[1].removeprefix("time: ")) == spec["time"]
    assert [json.loads(line.removeprefix("  - ")) for line in lines[3:]] == spec["q"]
    # The robot uses YAML 1.1 (PyYAML), which treats JSON's `1e-06` as text.
    # Require decimal notation for all angles, including near-zero easing.
    assert all(re.fullmatch(r"  - \[-?\d+\.\d+(, -?\d+\.\d+){16}\]", line) for line in lines[3:])


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def advance(sim, clock, seconds):
    for _ in range(round(seconds / 0.02)):
        clock.t += 0.02
        sim.advance(0.02, clock.t)


@pytest.mark.parametrize("name", PROPTONOMY_MOTIONS)
def test_remote_control_catalog_create_play_and_stop_in_sim(name):
    clock = Clock()
    sim = R1AirSim(clock=clock, sleep=clock.sleep, start_thread=False)
    advance(sim, clock, 1.5)  # establish fresh state packets, like the real bridge requires
    app = create_app(sim, None, start_threads=False, analyzer=False)
    with TestClient(app) as client:
        catalog = client.get("/api/rooted").json()["yaml_presets"]
        entry = next(p for p in catalog if p["name"] == name)
        spec = PROPTONOMY_MOTIONS[name]
        assert entry["label"] == spec["label"]
        assert entry["duration"] == spec["time"][-1]
        assert client.post("/api/taught/create", json={"name": name}).status_code == 403
        assert client.post("/api/rooted", json={"rooted": True}).status_code == 200
        created = client.post("/api/taught/create", json={"name": name})
        assert created.status_code == 200
        assert name in created.json()["taught"]["names"]
        assert created.json()["created"]["time"] == spec["time"][-1]
        started = clock.t
        assert client.post("/api/taught/play", json={"name": name}).status_code == 200
        advance(sim, clock, 2.5)
        state = sim.state()
        assert state["taught_playing"]["name"] == name
        elapsed = state["taught_playing"]["elapsed_s"]
        # State metadata is rounded to 0.1 s; compare with the exact play clock.
        actual_elapsed = clock.t - started
        assert abs(elapsed - actual_elapsed) <= 0.05
        for idx, joint in YAML_JOINTS.items():
            expected = np.interp(actual_elapsed, spec["time"], np.asarray(spec["q"])[:, idx])
            assert state["joints"][joint] == pytest.approx(expected)
        assert client.post("/api/stop").status_code == 200
        assert sim.state()["taught_playing"] is None


def test_motion_finishes_without_looping_or_holding():
    clock = Clock()
    sim = R1AirSim(clock=clock, sleep=clock.sleep, start_thread=False)
    try:
        sim.set_rooted(True)
        sim.create_custom_motion("proptonomy_showtime")
        assert sim.play_taught("proptonomy_showtime") == 0
        advance(sim, clock, 20.0)
        assert sim.state()["taught_playing"] is None
    finally:
        sim.close()
