import math

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.map_targets import target_hint
from r1ai.memory import Memory
from r1ai.pilot import PilotRunner
from test_pilot import ScriptedAnalyzer, look
from test_pilot import wait_done


def ref(source="sim", kind="pillar", key="0", map_id="sim", label="red pillar"):
    return dict(source=source, kind=kind, key=key, map_id=map_id, label=label)


@pytest.fixture
def sim():
    s = SimRobot()
    yield s
    s.close()


def test_sim_object_identity_and_fresh_bearing(sim):
    memory = Memory(sim)
    first = target_hint(ref(), sim, memory)
    assert first["label"] == "red pillar"
    assert first["distance_m"] == pytest.approx(math.hypot(2.6 - sim.x, 1.6 - sim.y))
    original = first["bearing_deg"]
    sim.heading = math.radians(90)
    second = target_hint(ref(), sim, memory)
    assert second["bearing_deg"] == pytest.approx(original - 90)
    sim.x += 1
    assert target_hint(ref(), sim, memory)["distance_m"] < second["distance_m"]


def test_memory_selection_is_exact_and_invalid_after_reset(sim):
    memory = Memory(sim)
    memory.add_landmark("chair", 0, 2)
    other = memory.add_landmark("chair", 90, 2)
    target = ref("memory", "landmark", str(other["id"]), memory.map_id, "chair")
    assert target_hint(target, sim, memory)["bearing_deg"] == pytest.approx(90)
    memory.reset()
    memory.add_landmark("chair", 0, 2)
    with pytest.raises(ValueError, match="memory map changed"):
        target_hint(target, sim, memory)


@pytest.mark.parametrize("override", [
    {"source": "other"}, {"kind": "wall"}, {"key": "999"},
    {"label": "different pillar"}, {"map_id": "another scene"}, {"key": float("nan")},
])
def test_missing_stale_and_invalid_targets_rejected(sim, override):
    with pytest.raises(ValueError):
        target_hint(dict(ref(), **override), sim, Memory(sim))


def test_sim_targets_never_resolve_on_real_backend(sim):
    class Real:
        name = "webrtc"

        def world(self):
            raise AssertionError("must not read simulator data on a real connection")
    with pytest.raises(ValueError, match="require the simulator"):
        target_hint(ref(), Real(), Memory(sim))


def test_moving_sim_object_resolved_by_id_not_position_in_list(sim, monkeypatch):
    world = {"name": "test", "people": [{"id": "one", "pos": [2, 1]}, {"id": "two", "pos": [3, -1]}]}
    monkeypatch.setattr(sim, "world", lambda: world)
    target = ref(kind="person", key="two", map_id="test", label="Person two")
    before = target_hint(target, sim, Memory(sim))
    world["people"].reverse()
    world["people"][0]["pos"] = [4, -2]
    after = target_hint(target, sim, Memory(sim))
    assert after["distance_m"] > before["distance_m"]
    assert "(4.00, -2.00)" in after["hint"]


@pytest.mark.parametrize("engine", ["gemini", "jev"])
def test_map_walk_uses_existing_pilot_with_refreshed_target_context(sim, monkeypatch, engine):
    analyzer = ScriptedAnalyzer([look("done")])
    recorded = {}

    class Jev:
        def available(self): return True
        def set_target_reference(self, crop, hint=""): pass
        def pilot_step(self, goal, history, stop_when=""):
            return {"analysis": look("done"), "received_goal": goal, "stop_when": stop_when}

    def capture(self, goal, *args, **kw):
        recorded.update(goal=goal, **kw)

    monkeypatch.setattr(PilotRunner, "start", capture)
    app = create_app(sim, SimCamera(sim, 160, 100), analyzer=analyzer, jev_looker=Jev(), start_threads=False)
    with TestClient(app) as client:
        response = client.post("/api/pilot", json={"goal": "red pillar", "engine": engine, "map_target": ref()})
        assert response.status_code == 200
        assert recorded["goal"] == "red pillar" and recorded["scan"] == "left"
        wrapper = recorded["look"]
        wrapper("red pillar", [])
        sim.heading = math.radians(90)
        response = wrapper("red pillar", [], **({"stop_when": "person waves"} if engine == "jev" else {}))
        goal = response["received_goal"] if engine == "jev" else analyzer.calls[-1][0]
        expected = target_hint(ref(), sim, app.state.memory)
        assert expected["hint"] in goal
        assert "not proof of a clear route" in goal
        if engine == "jev": assert response["stop_when"] == "person waves"
        assert not sim.state()["moving"]


def test_invalid_map_request_does_not_start_pilot(sim, monkeypatch):
    starts = []
    monkeypatch.setattr(PilotRunner, "start", lambda *a, **kw: starts.append(kw))
    app = create_app(sim, SimCamera(sim, 160, 100), analyzer=ScriptedAnalyzer([]), start_threads=False)
    with TestClient(app) as client:
        for target in (dict(ref(), label="wrong"), dict(ref(), source="memory")):
            response = client.post("/api/pilot", json={"goal": "pillar", "engine": "gemini", "map_target": target})
            assert response.status_code == 400
        assert not starts and not sim.state()["moving"]


def test_selected_object_walk_runs_camera_checks_and_bounded_bridge_moves(sim):
    analyzer = ScriptedAnalyzer([look("forward", path_ahead_clear_m=2.0), look("done")])
    app = create_app(sim, SimCamera(sim, 160, 100), analyzer=analyzer, start_threads=False, pilot_settle_s=0)
    with TestClient(app) as client:
        x0 = sim.x
        response = client.post("/api/pilot", json={"goal": "red pillar", "engine": "gemini", "map_target": ref()})
        assert response.status_code == 200
        result = wait_done(client, timeout=8)
        assert result["result"] == "goal reached"
        assert 0.2 < sim.x - x0 < 0.5
        assert len(analyzer.calls) == 2
        assert all("Selected sim map object 'red pillar'" in goal for goal, _ in analyzer.calls)
        assert analyzer.calls[0][0] != analyzer.calls[1][0], "Position hint must update after the step"
        assert result["log"][0]["move"] == {"forward_m": 0.4}
