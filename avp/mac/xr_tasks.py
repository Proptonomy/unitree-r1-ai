"""A task attempt on the Safari route: the checks, mirror and recorder of avp/training, stepped by the server's tick rather than by their own loop. Simulation only.

tasks.py and recording.py are tasks-train's and are called, not copied. TaskRun is play.Attempt's rule (the check holding for SUCCESS_HOLD_S, or the time up, or a fall) in a form that
takes one tick at a time, because here the ticks belong to the server. package_mirror is scene.TaskMirror on a package's physics/<robot>.mjb instead of its synthetic apartment.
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

import g1_live as L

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


def training_scene():
    """avp/training/scene.py, by its path: sim/teleop has a scene.py too, and which `import scene` finds depends on who imported what first. Recording and the player import it by name,
    so it's put where they'll find it."""
    import importlib.util
    mod = sys.modules.get("scene")
    want = ROOT / "avp/training/scene.py"
    if mod is not None and Path(getattr(mod, "__file__", "")).resolve() == want:
        return mod
    spec = importlib.util.spec_from_file_location("scene", want)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scene"] = mod
    spec.loader.exec_module(mod)
    return mod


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


R1_POLICY = "816_154"       # legs and waist only, the arms are ours: as native-sim's, and the one that's on the real robot's firmware


class R1IK(L.ArmIK):
    """g1_live.ArmIK for the R1's five-joint arms: no wrist pitch or yaw, so a hand's orientation can only be met in part. The wrist's weight in the fit is what's left to give."""
    ROT_W = 0.1
    REST = np.array([-0.4, 0.25, 0.0, 0.3, 0.0])
    MIRROR = np.array([1, -1, -1, 1, -1])
    NAMES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")

    def __init__(self, m):
        import mujoco
        self.m = m
        self.kin = mujoco.MjData(m)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.qa = {s: np.array([m.jnt_qposadr[jid(f"{s}_{j}_joint")] for j in self.NAMES]) for s in L.SIDES}
        self.va = {s: np.array([m.jnt_dofadr[jid(f"{s}_{j}_joint")] for j in self.NAMES]) for s in L.SIDES}
        self.lo = {s: m.jnt_range[[jid(f"{s}_{j}_joint") for j in self.NAMES], 0].copy() for s in L.SIDES}
        self.hi = {s: m.jnt_range[[jid(f"{s}_{j}_joint") for j in self.NAMES], 1].copy() for s in L.SIDES}
        self.wrist = {s: m.body(f"{s}_wrist_roll_link").id for s in L.SIDES}
        self.elbow = {s: m.body(f"{s}_elbow_link").id for s in L.SIDES}
        self.shoulder = {s: m.body(f"{s}_shoulder_pitch_link").id for s in L.SIDES}
        mujoco.mj_kinematics(m, self.kin)
        self.upper = float(np.linalg.norm(self.kin.xpos[self.elbow["left"]] - self.kin.xpos[self.shoulder["left"]]))
        self.fore = float(np.linalg.norm(self.kin.xpos[self.wrist["left"]] - self.kin.xpos[self.elbow["left"]]))
        self.err = {s: 0.0 for s in L.SIDES}


def r1_geometry(model) -> dict:
    """Where the R1's shoulders are in Mapper's frame, whose pelvis is the G1's 0.793, and how long its arm is. From the model, nothing typed in."""
    import mujoco
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    pelvis = d.xpos[model.body("pelvis").id]
    shoulder = d.xpos[model.body("left_shoulder_pitch_link").id]
    elbow = d.xpos[model.body("left_elbow_link").id]
    wrist = d.xpos[model.body("left_wrist_roll_link").id]
    arm = float(np.linalg.norm(elbow - shoulder) + np.linalg.norm(wrist - elbow))
    return {"human_arm_m": arm, "robot_arm_m": arm, "robot_shoulder_z": 0.793 + float(shoulder[2] - pelvis[2]), "robot_shoulder_x": float(shoulder[0] - pelvis[0])}


def r1_mirror(spec: dict, seed: int, model, digest: str, home: tuple, walk: bool):
    """The R1 in a TaskMirror, with g1.G1, the IK and the proportions swapped for its own while it's built. No fingers: a pinch still grips, as it does on any robot here, by a constraint at the hand."""
    import r1 as R1M
    Sc = training_scene()

    class R1Mirror(Sc.TaskMirror):
        def step(self, head, hands):
            self.five = False
            super().step(head, hands)
            self.r.hand_target = {"left": np.zeros(0), "right": np.zeros(0)}     # it has no fingers: recording.py expects none

    keep = L.G1M.G1, L.ArmIK, Sc.ONE_TO_ONE
    L.G1M.G1 = lambda m, hand_joints=None: R1M.R1(m, policy=R1_POLICY, hand_joints=[])
    L.ArmIK = R1IK
    Sc.ONE_TO_ONE = r1_geometry(model)
    try:
        return R1Mirror(spec, seed, walk=walk, start_noise=0.0, model=(model, digest), home=home)
    finally:
        L.G1M.G1, L.ArmIK, Sc.ONE_TO_ONE = keep


def package_mirror(world, robot: str, task: dict | None, seed: int, spawn: str | None = None, walk: bool = True):
    """A TaskMirror on this package's physics. With no task, a person free to do what they like in the world: every movable can be gripped, nothing is scored."""
    import mujoco
    Sc = training_scene()
    if task and task.get("props") and robot == "g1" and world.path and (world.path / "scene.xml").exists():
        # A task with its own things and maybe a target that moves per seed: scene.py builds that from the world's scene.xml, and recording.py knows how to find the model again.
        return Sc.TaskMirror({**task, "world_dir": str(world.path)}, seed, walk=walk)
    path = world.physics(robot)
    if path is None:
        raise FileNotFoundError(f"{world.id} has no physics/{robot}.mjb")
    model = mujoco.MjModel.from_binary_path(str(path))      # a fresh copy each time: grips write the model's eq_data
    stand = stand_at(world, (task or {}).get("spawn") or spawn)
    spec = dict(task) if task else {"id": "free", "title": "Free play", "room": "", "needs": [], "seconds": 1e9, "success": {"type": "all", "of": []}}
    for key in ("plan", "moved", "stand"):      # for a model built with the task's things. Here its bodies start where this model has them
        spec.pop(key, None)
    spec["props"] = []
    home = (stand["x"], stand["y"], stand["yaw"])
    if robot == "r1":
        return r1_mirror(spec, seed, model, physics_hash(path), home, walk)
    return Sc.TaskMirror(spec, seed, walk=walk, start_noise=0.0, model=(model, physics_hash(path)), home=home)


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
        training_scene()
        import recording as R
        import wire
        self.who = who
        self.source = wire.SYNTHETIC if who == "desktop_stand_in" else wire.WEBXR
        self.note = "Keyboard and mouse: a made-up hand shape, no real hand motion. Don't train from this as if a person's hand had moved so." if who == "desktop_stand_in" else None
        try:
            self.rec = R.Recorder(self.mirror, self.root, who, world=self.world_id, source=self.source, note=self.note)
            if getattr(self.mirror, "robot_id", "g1") == "r1":      # ten arm joints and no fingers: the columns recording.validate reads an R1's as
                self.rec.names = R.column_names(self.mirror.m.nq, self.mirror.m.nv, 10, 0)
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


__all__ = ["TaskRun", "package_mirror", "tasks_of", "goals_of", "fresh_seed", "training_scene", "RECORDINGS", "stand_at", "np"]
