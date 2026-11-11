"""Bounded declarative skill programs: no generated Python, eval, plugins or hardware.

The interpreter receives only the declared environment interface. A program can
compose new motion/regrasp sequences; it cannot change physics, scores or resets.
This is a simulation primitive harness, not a claim of autonomous skill discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Protocol

SIDES = ("left", "right")
OPS = {"move", "grip", "release", "wait"}


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Budget:
    max_steps: int = 900
    max_seconds: float = 60.0
    max_program_ops: int = 100
    max_displacement_m: float = 0.25

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (self.max_steps, self.max_program_ops)):
            raise ValueError("step and operation budgets must be positive integers")
        if any(not math.isfinite(v) or v <= 0 for v in (self.max_seconds, self.max_displacement_m)):
            raise ValueError("time and displacement budgets must be finite and positive")


class Environment(Protocol):
    def observe(self) -> dict: ...
    def tick(self, action: dict) -> None: ...
    def stop(self) -> None: ...


class ExecutionFailure(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f"skill failed: {result['failure_kind']}")


def validate(program: dict, budget: Budget) -> list[dict]:
    if (not isinstance(program, dict) or set(program) != {"version", "name", "steps"}
            or type(program["version"]) is not int or program["version"] != 1):
        raise ValueError("program needs version=1, name and steps only")
    if not isinstance(program["name"], str) or not 1 <= len(program["name"]) <= 120:
        raise ValueError("program name must contain 1..120 characters")
    steps = program["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= budget.max_program_ops:
        raise ValueError("program operation count exceeds budget")
    count = 0
    for step in steps:
        if not isinstance(step, dict) or step.get("op") not in OPS:
            raise ValueError("unknown primitive")
        op = step["op"]
        expected = {"op", "ticks"} | ({"side"} if op != "wait" else set()) | ({"delta"} if op == "move" else set())
        if set(step) != expected:
            raise ValueError(f"{op}: unexpected or missing fields")
        ticks = step["ticks"]
        if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks <= 0:
            raise ValueError("ticks must be a positive integer")
        if op != "wait" and step["side"] not in SIDES:
            raise ValueError("unknown hand")
        if op == "move":
            delta = step["delta"]
            if (not isinstance(delta, list) or len(delta) != 3
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in delta)
                    or math.sqrt(sum(x * x for x in delta)) > budget.max_displacement_m):
                raise ValueError("move delta is nonfinite or exceeds primitive displacement cap")
        count += ticks
    if count > budget.max_steps:
        raise ValueError("program physics ticks exceed budget")
    return steps


def _observe(environment: Environment) -> dict:
    """Copy a positive sensor allowlist; never pass through arbitrary environment fields."""
    value = environment.observe()
    out = {}
    for side in SIDES:
        hand = value[side]
        pos, quat = hand["pos"], hand["quat"]
        if len(pos) != 3 or len(quat) != 4 or not all(math.isfinite(float(x)) for x in [*pos, *quat]):
            raise ValueError("invalid hand observation")
        grip = hand["grip"]
        if grip not in (0, 1):
            raise ValueError("invalid commanded grip observation")
        out[side] = {"pos": [float(x) for x in pos], "quat": [float(x) for x in quat], "grip": int(grip)}
    return out


def execute(program: dict, environment: Environment, *, budget: Budget = Budget(), clock=time.monotonic) -> dict:
    steps = validate(program, budget)
    start = clock()
    trace, used, failure = [], 0, None
    try:
        state = _observe(environment)
        commands = json.loads(json.dumps(state))
        for index, step in enumerate(steps):
            before = _observe(environment)
            side, op = step.get("side"), step["op"]
            origin = before[side]["pos"] if side else None
            entry = {"operation": index, "primitive": step, "before": before, "status": "running"}
            trace.append(entry)
            for tick in range(step["ticks"]):
                if used >= budget.max_steps or clock() - start >= budget.max_seconds:
                    raise TimeoutError("skill budget exhausted")
                if op == "move":
                    fraction = (tick + 1) / step["ticks"]
                    commands[side]["pos"] = [a + fraction * b for a, b in zip(origin, step["delta"], strict=True)]
                elif op in ("grip", "release"):
                    commands[side]["grip"] = int(op == "grip")
                environment.tick(json.loads(json.dumps(commands)))
                used += 1
                entry["requested"] = json.loads(json.dumps(commands))
                entry["cumulative_ticks"] = used
            after = _observe(environment)
            entry.update({"after": after, "status": "completed"})
    except Exception as error:
        # Do not leak private evaluator/physics details embedded in exception text.
        failure = type(error).__name__
    finally:
        try:
            environment.stop()
        except Exception:
            failure = "StopFailed"
    result = {"program_hash": fingerprint(program), "ticks": used, "wall_seconds": clock() - start, "trace": trace,
              "observation_profile": "simulated wrist pose and commanded grip only; no outcome/oracle state",
              "status": "failed" if failure else "executed", "task_success": None}
    if failure:
        result["failure_kind"] = failure
        raise ExecutionFailure(result)
    return result


def verify_partitions(partitions: dict[str, list[dict]]) -> dict:
    """Check actual reset fingerprints and group IDs, not numeric seed inequality alone."""
    if set(partitions) != {"development", "validation", "heldout"}:
        raise ValueError("development, validation and heldout partitions are required")
    seen = {}
    summary = {}
    for partition, cases in partitions.items():
        if not cases:
            raise ValueError(f"{partition} is empty")
        local = set()
        for case in cases:
            if not isinstance(case.get("reset"), dict) or not case["reset"]:
                raise ValueError("every case requires its actual reset/configuration, not just a seed")
            digest = fingerprint(case["reset"])
            if digest in local:
                raise ValueError("duplicate actual reset inside partition")
            local.add(digest)
            groups = case.get("groups", {})
            if (not isinstance(groups, dict) or not groups
                    or any(not isinstance(key, str) or not key or not isinstance(value, str) or not value for key, value in groups.items())):
                raise ValueError("every case requires explicit independent group assignments")
            identities = [("reset", digest)]
            identities += list(groups.items())
            for identity in identities:
                if identity in seen and seen[identity] != partition:
                    raise ValueError(f"partition leakage: {identity[0]} shared by {seen[identity]} and {partition}")
                seen[identity] = partition
        summary[partition] = {"cases": len(cases), "reset_hashes": sorted(local)}
    return summary
