import importlib.util
import json
from pathlib import Path
import sys

import pytest

path = Path(__file__).resolve().parents[1] / "sim/teleop/skill_program.py"
spec = importlib.util.spec_from_file_location("skill_program", path)
P = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = P
spec.loader.exec_module(P)


class Environment:
    def __init__(self):
        self.hands = {s: {"pos": [0, 0, 1], "quat": [1, 0, 0, 0], "grip": 0} for s in P.SIDES}
        self.calls = []
        self.stopped = False

    def observe(self):
        return {**self.hands, "success": True, "cloth_vertices": [999]}

    def tick(self, action):
        self.calls.append(action)
        self.hands = action

    def stop(self):
        self.stopped = True


def program(steps):
    return {"version": 1, "name": "fixture", "steps": steps}


def test_composes_motion_and_regrasp_with_trace_without_oracle_fields():
    env = Environment()
    candidate = program([{"op": "grip", "side": "left", "ticks": 2},
        {"op": "move", "side": "left", "delta": [0.1, 0, 0], "ticks": 5},
        {"op": "release", "side": "left", "ticks": 1}])
    result = P.execute(candidate, env)
    assert result["ticks"] == 8 and len(result["trace"]) == 3
    assert result["task_success"] is None and env.stopped
    assert env.hands["left"]["pos"] == pytest.approx([0.1, 0, 1])
    assert env.hands["left"]["grip"] == 0
    assert "cloth_vertices" not in json.dumps(result)
    assert "success" not in result["trace"][0]["before"]


@pytest.mark.parametrize("step", [
    {"op": "python", "ticks": 1},
    {"op": "wait", "ticks": 1000},
    {"op": "wait", "ticks": True},
    {"op": "wait", "ticks": 1, "code": "import os"},
    {"op": "move", "side": "left", "ticks": 1, "delta": [float("nan"), 0, 0]},
    {"op": "move", "side": "left", "ticks": 1, "delta": [1, 0, 0]},
])
def test_invalid_candidate_has_no_execution_side_effect(step):
    env = Environment()
    with pytest.raises(ValueError):
        P.execute(program([step]), env)
    assert not env.calls


def test_wall_budget_stops_between_ticks():
    env = Environment()
    times = iter([0, 0.1, 61, 61])
    with pytest.raises(P.ExecutionFailure) as failure:
        P.execute(program([{"op": "wait", "ticks": 3}]), env, clock=lambda: next(times))
    assert len(env.calls) == 1 and env.stopped
    assert failure.value.result["failure_kind"] == "TimeoutError"
    assert failure.value.result["ticks"] == 1


def test_environment_error_keeps_partial_trace_without_privileged_exception_text():
    class Broken(Environment):
        def tick(self, action):
            raise ValueError("private cloth vertex at [1, 2, 3]")
    env = Broken()
    with pytest.raises(P.ExecutionFailure) as failure:
        P.execute(program([{"op": "wait", "ticks": 3}]), env)
    result = failure.value.result
    assert env.stopped and result["trace"][0]["status"] == "running"
    assert result["failure_kind"] == "ValueError"
    assert "private cloth" not in json.dumps(result)


def test_partition_checks_actual_resets_and_shared_groups():
    partitions = {name: [{"reset": {"world": i, "mass": 0.5}, "groups": {"material_family": f"linen{i}"}}]
                  for i, name in enumerate(("development", "validation", "heldout"))}
    assert P.verify_partitions(partitions)["heldout"]["cases"] == 1
    partitions["heldout"][0]["reset"] = partitions["development"][0]["reset"]
    with pytest.raises(ValueError, match="partition leakage"):
        P.verify_partitions(partitions)
    partitions["heldout"][0]["reset"] = {"world": 99}
    partitions["heldout"][0]["groups"] = partitions["development"][0]["groups"]
    with pytest.raises(ValueError, match="partition leakage"):
        P.verify_partitions(partitions)


def test_failed_trial_is_recorded_without_accepting_passing_geometry(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    monkeypatch.syspath_prepend(str(path.parent))
    import run_skill as R
    class Scene:
        world = {"material": "fixture"}
        d = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2))
        m = SimpleNamespace(opt=SimpleNamespace(timestep=0.01), geom_friction=np.ones((1, 3)))
        def reset(self, *args): pass
        def score(self): return {"success": True}
        def tick(self, action): pass
    class Broken(Environment):
        def tick(self, action): raise ValueError("private evaluator detail")
    monkeypatch.setitem(sys.modules, "scene", SimpleNamespace(make_scene=lambda *a, **kw: Scene()))
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(__version__="fixture", mj_sizeModel=lambda m: 8,
        mj_saveModel=lambda m, buffer: buffer.fill(0)))
    monkeypatch.setattr(R, "SceneEnvironment", lambda sc: Broken())
    out = tmp_path / "trial"
    result = R.run(program([{"op": "wait", "ticks": 1}]), task="case_on", seed=0, out=out, max_ticks=2, settle_ticks=1)
    assert result["status"] == "failed" and result["failure_kind"] == "ValueError"
    assert result["evaluation"]["after_release_and_settle"]["success"]
    assert result["evaluation"]["verified_mechanical_success"] is None
    assert json.loads((out / "trace.json").read_text())["status"] == "failed"
