"""A task attempt on the Safari route: the checks, mirror and recorder of avp/training, stepped by the server's tick rather than by their own loop. Simulation only.

tasks.py and recording.py are tasks-train's and are called, not copied. TaskRun is play.Attempt's rule (the check holding for SUCCESS_HOLD_S, or the time up, or a fall) in a form that
takes one tick at a time, because here the ticks belong to the server. PackageMirror is scene.TaskMirror on a package's physics/<robot>.mjb instead of its synthetic apartment.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "avp/training"))

RECORDINGS = Path.home() / ".cache/r1ai/avp_training/recordings"
COUNTDOWN_S = 3.0
SYNTHETIC_WORLD = "synthetic_apartment"     # recording.WORLD_SYNTHETIC: the task library's world, whatever the apartment's package is called


def goals_of(success: dict) -> list[dict]:
    """The regions a success check looks at, to draw them."""
    if success["type"] == "all":
        return [g for s in success["of"] for g in goals_of(s)]
    return [{"center": success["region"]["center"], "half": success["region"]["half"], "kind": success["type"]}]


def tasks_of(world) -> dict[str, dict]:
    """id -> task. The library's on the apartment; world.json's elsewhere, and any of world.json's the library hasn't got."""
    import tasks as T
    out = {}
    if world.id == "apartment":
        for t in T.synthetic_tasks():
            out[t["id"]] = {**t, "library": True}
    if world.id == "floor":
        return out
    for t in world.doc.get("tasks", []):
        if t.get("id") in out:
            continue
        try:
            T.validate_task(t)
        except (ValueError, KeyError, TypeError) as e:
            print(f"{world.id}: task {t.get('id')} left out: {e}", flush=True)
            continue
        out[t["id"]] = t
    return out


def _prop_of(m, name: str) -> dict | None:
    """A package's movable as tasks.prop describes one: what TaskMirror needs to place it and what a hand needs to grip it."""
    import mujoco
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    if b < 0 or m.body_geomnum[b] == 0:
        return None
    g = m.body_geomadr[b]
    size = m.geom_size[g]
    cylinder = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER
    half = [float(size[0]), float(size[1])] if cylinder else [float(v) for v in size]
    pos = [0.0, 0.0, 0.0]
    if m.body_jntnum[b]:
        adr = m.jnt_qposadr[m.body_jntadr[b]]
        pos = [float(v) for v in m.qpos0[adr:adr + 3]]
    return {"name": name, "kind": "cylinder" if cylinder else "box", "half": half, "pos": pos, "fixed": False, "jitter": [0.0, 0.0], "yaw_jitter": 0.0, "tool": True}


def stand_at(world, spawn_id: str | None) -> dict:
    spawns = world.doc.get("spawns") or []
    for s in spawns:
        if s.get("id") == spawn_id:
            return {"x": float(s["x"]), "y": float(s["y"]), "yaw": float(s.get("yaw", 0.0))}
    if spawns:
        s = spawns[0]
        return {"x": float(s["x"]), "y": float(s["y"]), "yaw": float(s.get("yaw", 0.0))}
    return {"x": 0.0, "y": 0.0, "yaw": 0.0}


def physics_hash(path: Path) -> str:
    meta = path.with_suffix(".json")
    try:
        return str(json.loads(meta.read_text())["hash"])
    except (OSError, ValueError, KeyError):
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def package_mirror(world, robot: str, task: dict | None, seed: int, spawn: str | None = None, walk: bool = True):
    """A TaskMirror on this package's physics. With no task, a person free to do what they like in the world: every movable can be gripped, nothing is scored."""
    import mujoco
    import scene as Sc
    path = world.physics(robot)
    if path is None:
        raise FileNotFoundError(f"{world.id} has no physics/{robot}.mjb")
    model = mujoco.MjModel.from_binary_path(str(path))      # a fresh copy each time: grips write the model's eq_data
    digest = physics_hash(path)
    names = [n for n in (world.doc.get("movables") or []) if _prop_of(model, n)]
    props = [_prop_of(model, n) for n in names]
    stand = stand_at(world, (task or {}).get("spawn") or spawn)
    spec = dict(task) if task else {"id": "free", "title": "Free play", "room": "", "needs": [], "seconds": 1e9, "success": {"type": "all", "of": []}}
    spec.update({"props": props, "stand": stand})
    keep = Sc.model_for
    Sc.model_for = lambda _task: (model, digest)     # TaskMirror asks for its model here; tasks-train has been asked for a parameter instead
    try:
        return Sc.TaskMirror(spec, seed, walk=walk, start_noise=0.0)
    finally:
        Sc.model_for = keep


class TaskRun:
    """One attempt, from the choosing to the result. Timer starts when the person is there and the countdown is over."""

    def __init__(self, task: dict, mirror, world_id: str, root: Path, who: str, note: str | None, source: int | None):
        import tasks as T
        self.T = T
        self.task, self.mirror = task, mirror
        self.world_id = SYNTHETIC_WORLD if task.get("library") else world_id
        self.root, self.who, self.note, self.source = Path(root), who, note, source
        self.state = T.MjState(mirror.m, mirror.d, mirror.hands.is_held)
        self.phase = "waiting"      # waiting for a person -> countdown -> running -> done
        self.since = time.monotonic()
        self.rec = None
        self.t0 = None
        self.held_for = 0.0
        self.last = T.check(task["success"], self.state)
        self.best = self.last["counted"]
        self.ticks = 0
        self.result: dict | None = None
        self.wall = None

    def before_step(self, fresh: bool, who: str):
        if self.phase == "waiting" and fresh:
            self.phase, self.since, self.who = "countdown", time.monotonic(), who
        elif self.phase == "countdown":
            if not fresh:
                self.phase = "waiting"
            elif time.monotonic() - self.since >= COUNTDOWN_S:
                self._begin(who)

    def _begin(self, who: str):
        import recording as R
        import wire
        self.who = who
        self.source = wire.SYNTHETIC if who == "desktop_stand_in" else wire.WEBXR
        self.note = "Keyboard and mouse: a made-up hand shape, no real hand motion. Don't train from this as if a person's hand had moved so." if who == "desktop_stand_in" else None
        try:
            self.rec = R.Recorder(self.mirror, self.root, who, world=self.world_id, source=self.source, note=self.note)
        except Exception:  # noqa: BLE001 - a disk problem mustn't stop someone playing
            traceback.print_exc()
            self.rec = None
        self.phase, self.t0, self.wall = "running", self.mirror.t, time.perf_counter()
        self.mirror.max_tilt = 0.0

    def after_step(self, head, hands):
        if self.phase != "running":
            return
        m = self.mirror
        self.ticks += 1
        if self.rec:
            try:
                self.rec.tick(head, hands)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                self.rec = None
        self.last = self.T.check(self.task["success"], self.state)
        self.best = max(self.best, self.last["counted"])
        self.held_for = self.held_for + m.r.step_dt if self.last["pass"] else 0.0
        if m.fell():
            self.finish("fell")
        elif self.held_for >= self.T.SUCCESS_HOLD_S:
            self.finish("passed")
        elif m.t - self.t0 >= self.task["seconds"]:
            self.finish("time")
        if len(m.err) > 100:
            del m.err[:50]

    def finish(self, reason: str):
        """The end of it, with play.Attempt's fields."""
        if self.phase == "done":
            return self.result
        m = self.mirror
        started = self.phase == "running"
        ok = reason == "passed"
        self.result = {"success": bool(ok and not m.fell()), "reason": reason, "seconds": round(m.t - self.t0, 2) if self.t0 is not None else 0.0, "counted": self.last["counted"], "needed": self.last["needed"],
                       "total": self.last["total"], "best_counted": self.best, "check_at_end": bool(self.last["pass"]), "max_tilt_deg": round(m.max_tilt, 1), "fell": bool(m.fell()), "seed": m.seed,
                       "task": self.task["id"], "who": self.who, "wall_s": round(time.perf_counter() - self.wall, 1) if self.wall else 0.0, "ticks": self.ticks}
        self.phase = "done"
        if started and self.rec and self.ticks:
            try:
                self.result["folder"] = str(self.rec.close(self.result))
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        elif self.rec:      # nothing happened: no empty recording
            import shutil
            for fh in (self.rec.frames, self.rec.input):
                fh.close()
            shutil.rmtree(self.rec.dir, ignore_errors=True)
        self.rec = None
        print(f"Task {self.task['id']}: {reason}, {self.result['counted']}/{self.result['needed']} in {self.result['seconds']} s" + (f", saved in {self.result['folder']}" if self.result.get("folder") else ""), flush=True)
        return self.result

    def snapshot(self) -> dict:
        left = None
        if self.phase == "running":
            left = max(0.0, self.task["seconds"] - (self.mirror.t - self.t0))
        elif self.phase == "countdown":
            left = max(0.0, COUNTDOWN_S - (time.monotonic() - self.since))
        out = {"id": self.task["id"], "title": self.task["title"], "phase": self.phase, "left": None if left is None else round(left, 1), "seconds": self.task["seconds"],
               "counted": self.last["counted"], "needed": self.last["needed"], "total": self.last["total"], "best": self.best, "holding_pass": round(self.held_for, 1), "hold_s": self.T.SUCCESS_HOLD_S}
        if self.result:
            r = self.result
            out["result"] = {"success": r["success"], "reason": r["reason"], "seconds": r["seconds"], "counted": r["counted"], "needed": r["needed"], "total": r["total"], "tilt": r["max_tilt_deg"],
                             "saved": bool(r.get("folder"))}
        return out


def fresh_seed() -> int:
    return random.randrange(1 << 30)


__all__ = ["TaskRun", "package_mirror", "tasks_of", "goals_of", "fresh_seed", "RECORDINGS", "stand_at", "np"]
