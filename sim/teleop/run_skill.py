"""Run a bounded JSON skill on local MuJoCo cloth; never connects to a bridge/robot.

python sim/teleop/run_skill.py candidate.json --task case_on_started --seed 7 --out NEW_DIRECTORY
The interpreter accepts data, not Python programs. Task scoring remains outside it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from skill_program import Budget, ExecutionFailure, execute, fingerprint, validate


class SceneEnvironment:
    def __init__(self, scene):
        self.scene = scene

    def observe(self):
        sc = self.scene
        return {side: {"pos": sc.d.mocap_pos[sc.mocap[side]].tolist(),
                       "quat": sc.d.mocap_quat[sc.mocap[side]].tolist(), "grip": int(sc.grip[side])}
                for side in ("left", "right")}

    def tick(self, action):
        self.scene.tick(action)

    def stop(self):
        for side in ("left", "right"):
            self.scene._grip(side, False, "auto")


def run(program: dict, *, task: str, seed: int, out: Path, max_ticks: int = 900, settle_ticks: int = 30):
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(settle_ticks, bool) or not isinstance(settle_ticks, int) or not 0 <= settle_ticks < max_ticks:
        raise ValueError("settling ticks must fit inside the total physics budget")
    budget = Budget(max_steps=max_ticks - settle_ticks)
    validate(program, budget)
    if out.exists():
        raise FileExistsError("run output must be new")
    import mujoco
    import scene as S

    if task not in ("case_on", "case_on_started", "case_off", "case_swap"):
        raise ValueError("this pilot supports pillowcase tasks only")
    sc = S.make_scene(task, threads=1)
    sc.reset(task, seed)
    source_hashes = {}
    for module in ("scene.py", "../household/manip.py", "../household/linen.py", "../household/bags.py"):
        path = Path(__file__).parent / module
        if path.is_file():
            source_hashes[module] = hashlib.sha256(path.read_bytes()).hexdigest()
    model_bytes = np.empty(mujoco.mj_sizeModel(sc.m), dtype=np.uint8)
    mujoco.mj_saveModel(sc.m, buffer=model_bytes)
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    reset = {"task": task, "world": getattr(sc, "world", {}), "qpos": sc.d.qpos.tolist(),
             "qvel": sc.d.qvel.tolist(), "mujoco": mujoco.__version__, "physics_source": source_hashes,
             "compiled_model_hash": model_hash,
             "timestep": sc.m.opt.timestep, "friction": sc.m.geom_friction.tolist()}
    started = time.monotonic()
    initial = sc.score()
    try:
        result = execute(program, SceneEnvironment(sc), budget=budget)
    except ExecutionFailure as error:
        result = error.result
    if result.get("failure_kind") == "StopFailed":
        settle_ticks = 0
    for _ in range(settle_ticks):
        sc.tick({})
    # These privileged fields are evaluator output, never interpreter observations.
    final_score = sc.score()
    evaluation = {"initial": initial, "after_release_and_settle": final_score, "settle_ticks": settle_ticks,
                  "verified_mechanical_success": bool(final_score.get("success")) if result["status"] == "executed" and settle_ticks > 0 else None,
                  "physics_ticks": result["ticks"] + settle_ticks,
                  "claim_scope": "local simulated cloth and helper grips; no physical robot/visual adjudication"}
    out.mkdir(parents=True)
    (out / "program.json").write_text(json.dumps(program, indent=2) + "\n")
    (out / "trace.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    manifest = {"schema": "r1ai.skill_trial.v1", "task": task, "seed": seed,
                "status": result["status"], "failure_kind": result.get("failure_kind"),
                "reset_hash": fingerprint(reset), "program_hash": result["program_hash"],
                "compiled_model_hash": model_hash,
                "physics_sources": source_hashes, "budget": budget.__dict__, "evaluation": evaluation,
                "wall_seconds": time.monotonic() - started}
    (out / "result.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--task", choices=["case_on", "case_on_started", "case_off", "case_swap"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-ticks", type=int, default=900)
    parser.add_argument("--settle-ticks", type=int, default=30)
    args = parser.parse_args()
    result = run(json.loads(args.program.read_text()), task=args.task, seed=args.seed, out=args.out,
        max_ticks=args.max_ticks, settle_ticks=args.settle_ticks)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "executed" else 1)


if __name__ == "__main__":
    main()
