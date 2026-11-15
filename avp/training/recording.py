"""Play recordings as avp/worlds/FORMAT.md defines them: one folder per attempt, written while a TaskMirror runs, read back, validated, and re-scored from the file alone.

    <recordings>/<world_id>/<task_id>/<utc>/
      meta.json     world, task, robot, model hash, person or "scripted", success, seconds, app version, columns
      frames.bin    little-endian float32, one row per 50 Hz tick: see `columns`
      input.avp     the person's head and hands, as avp/mac/wire.py reads them

Columns: t, qpos[...], qvel[...], arm_target[14], hand_target[40], base_cmd[3], height, wrist_target (per side pos 3 + quat wxyz 4), closed[2], crouch, tracked[2], and holding[2]:
what each hand grips, an index into meta["held_names"], -1 for nothing. The grip is state the physics can't show in qpos.

    sim/household/.venv/bin/python avp/training/recording.py validate <folder or recordings root>
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]
WORLD_SYNTHETIC = "synthetic_apartment"
RECORDINGS = Path.home() / ".cache/r1ai/avp_training/recordings"       # where play recordings go unless told otherwise
SIDES = ("left", "right")
TICK = 0.02


def scene_mod():
    import scene
    return scene


def manip_mod():
    import manip
    return manip


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def column_names(nq: int, nv: int, arms: int = 14, hands: int = 40) -> list[str]:
    """arms, hands: the G1 with Dex5 hands; the R1 in the app has 10 and 0 (5-joint arms, fixed fists)."""
    names = ["t"] + [f"qpos[{i}]" for i in range(nq)] + [f"qvel[{i}]" for i in range(nv)]
    names += [f"arm_target[{i}]" for i in range(arms)] + [f"hand_target[{i}]" for i in range(hands)] + [f"base_cmd[{a}]" for a in ("vx", "vy", "wz")] + ["height"]
    for s in SIDES:
        names += [f"wrist_target.{s}.{a}" for a in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    names += ["closed.left", "closed.right", "crouch", "tracked.left", "tracked.right", "holding.left", "holding.right"]
    return names


class Recorder:
    """Attach to a TaskMirror; call tick() after each mirror.step."""

    def __init__(self, mirror, root: Path, person: str, world: str = WORLD_SYNTHETIC, source: int | None = None, note: str | None = None):
        import wire
        self.wire = wire
        self.mirror = mirror
        self.task = mirror.task
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.dir = Path(root) / world / self.task["id"] / f"{stamp}_s{mirror.seed}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames = open(self.dir / "frames.bin", "wb")
        self.input = open(self.dir / "input.avp", "wb")
        self.person = person
        self.world = world
        self.source = wire.SYNTHETIC if source is None else source
        self.note = note
        self.n = 0
        self.seq = 0
        self.names = column_names(mirror.m.nq, mirror.m.nv, *((10, 0) if getattr(mirror, "robot_id", "g1") == "r1" else (14, 40)))
        self.held_names = sorted(mirror.hands.tool) + ["sheet", "nothing"]
        self.index = {n: i for i, n in enumerate(self.held_names)}

    def _packet(self, data: bytes):
        self.input.write(len(data).to_bytes(2, "little") + data)

    def tick(self, head: np.ndarray | None, hands: dict | None):
        """After mirror.step(head, hands): the row of what's now true and the input that led there. A policy has no person: head and hands None, no packets."""
        w, m = self.wire, self.mirror
        if head is not None:
            self._packet(w.encode(w.HEAD, m.t, np.asarray(head, "<f4").tobytes(), source=self.source, tracked=1, seq=self.seq))
            self.seq += 1
        for s, side_id in (("left", w.LEFT), ("right", w.RIGHT)):
            if hands and hands.get(s, (None, False))[0] is not None:
                j, seen = hands[s]
                mask = (1 << 27) - 1 if np.linalg.norm(np.asarray(j)[self.wire.J["forearmWrist"], :3] - np.asarray(j)[self.wire.J["forearmArm"], :3]) > 0.01 else (1 << 25) - 1
                self._packet(w.encode(w.HAND, m.t, int(mask).to_bytes(4, "little") + np.asarray(j, "<f4").tobytes(), source=self.source, side=side_id, tracked=int(bool(seen)), seq=self.seq))
                self.seq += 1
        tg = m.last_targets
        r = m.r
        wrists = []
        for s in SIDES:
            p, q = tg.wrist_pose(s)
            wrists += [*p, *q]
        holding = [self.index.get(m.hands.holding[s], -1) for s in SIDES]
        row = np.concatenate([[m.t], m.d.qpos, m.d.qvel, m.arm_q["left"], m.arm_q["right"], r.hand_target["left"], r.hand_target["right"], r.cmd, [getattr(r, "g_height", 0.74)],
                              wrists, [tg.closed["left"], tg.closed["right"], tg.crouch, tg.tracked["left"], tg.tracked["right"]], holding])
        self.frames.write(row.astype("<f4").tobytes())
        self.n += 1

    def close(self, result: dict) -> Path:
        self.frames.close()
        self.input.close()
        m = self.mirror
        meta = {"format": 1, "world": self.world, "task": self.task["id"], "robot": getattr(m, "robot_id", "g1"), "model_hash": m.model_hash, "person": self.person, "success": bool(result["success"]),
                "seconds": round(self.n * TICK, 2), "app_version": f"avp/training {git_sha()}", "seed": m.seed, "rate_hz": 50, "nq": m.m.nq, "nv": m.m.nv, "columns": self.names,
                "held_names": self.held_names, "arms_yield": bool(getattr(m, "arms_yield", False)), "realism": sorted(getattr(m, "realism", ())), "dyn": getattr(m, "dyn", {}),
                "grip_reach": scene_mod().GRIP_REACH, "grip_soft": scene_mod().GRIP_SOFT, "tool_hold": {t: manip_mod().TOOL_HOLD.get(t, ("weld", None))[0] for t in m.hands.sizes}, "home": list(m.home), "starts": m.starts, "result": result, "task_spec": self.task, "note": self.note}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))
        return self.dir


class Recording:
    """A recording read back."""

    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.columns = self.meta["columns"]
        self.index = {n: i for i, n in enumerate(self.columns)}
        self.frames = np.fromfile(self.dir / "frames.bin", "<f4").reshape(-1, len(self.columns))

    def col(self, name: str) -> np.ndarray:
        return self.frames[:, self.index[name]]

    def qpos(self, row: int = -1) -> np.ndarray:
        i = self.index["qpos[0]"]
        return self.frames[row, i:i + self.meta["nq"]].astype(np.float64)

    def qvel(self, row: int = -1) -> np.ndarray:
        i = self.index["qvel[0]"]
        return self.frames[row, i:i + self.meta["nv"]].astype(np.float64)

    def holding(self, row: int = -1) -> dict:
        names = self.meta["held_names"]
        return {s: (names[int(v)] if (v := self.frames[row, self.index[f"holding.{s}"]]) >= 0 else None) for s in SIDES}

    def block(self, prefix: str) -> np.ndarray:
        idx = [i for n, i in self.index.items() if n.startswith(prefix)]
        return self.frames[:, idx]

    def tracks(self):
        import wire
        return wire.load(self.dir / "input.avp")


REQUIRED_META = ("format", "world", "task", "robot", "model_hash", "person", "success", "seconds", "app_version", "columns", "seed", "nq", "nv", "task_spec", "held_names")


def validate(folder: Path, rescore: bool = True) -> list[str]:
    """What's wrong with a recording, [] if nothing. rescore: run the task's check on the last row against the model (slower), and it must agree with meta."""
    folder = Path(folder)
    problems = []
    if not (folder / "meta.json").exists():
        return ["no meta.json"]
    meta = json.loads((folder / "meta.json").read_text())
    for k in REQUIRED_META:
        if k not in meta:
            problems.append(f"meta.json has no {k}")
    if problems:
        return problems
    if meta["format"] != 1:
        problems.append(f"format {meta['format']}")
    if meta["columns"] != column_names(meta["nq"], meta["nv"], *((10, 0) if meta["robot"] == "r1" else (14, 40))):
        problems.append("columns aren't what this reader knows")
    size = (folder / "frames.bin").stat().st_size if (folder / "frames.bin").exists() else -1
    width = len(meta["columns"]) * 4
    if size < 0:
        return problems + ["no frames.bin"]
    if size == 0 or size % width:
        return problems + [f"frames.bin is {size} bytes, not a whole number of {width}-byte rows"]
    rec = Recording(folder)
    if not np.isfinite(rec.frames).all():
        problems.append("frames.bin has NaN or infinity")
    t = rec.col("t")
    steps = np.diff(t)
    if len(steps) and (abs(steps - TICK) > 1e-3).any():
        problems.append(f"ticks aren't 20 ms: {steps.min():.4f}..{steps.max():.4f}")
    if abs(len(t) * TICK - meta["seconds"]) > 0.05:
        problems.append(f"{len(t)} rows against {meta['seconds']} s in meta")
    if meta["person"] != "policy":
        if not (folder / "input.avp").exists():
            problems.append("no input.avp")
        else:
            tr = rec.tracks()
            if len(tr.t["head"]) != len(t) and "takeover_s" not in meta["result"]:
                problems.append(f"{len(tr.t['head'])} head poses against {len(t)} rows")
            if meta["person"] == "scripted" and tr.source not in ("synthetic", "unknown"):
                problems.append(f"a scripted attempt whose input says {tr.source}")
    if rescore:
        try:
            got = rescore_last(rec)
        except ValueError as e:     # another model's hash: it can't be scored against this one, which says nothing about how it was played
            return problems + [str(e)]
        if got["pass"] != bool(meta["result"].get("check_at_end", got["pass"])):
            problems.append(f"check on the last row says {got}, the attempt said {meta['result'].get('check_at_end')}")
    return problems


WORLDS = Path.home() / ".cache/r1ai/avp_worlds"


def model_of(meta: dict):
    """The model a recording was made in: a world package's compiled physics (what the app runs, FORMAT.md), or this tool's own for the synthetic tasks."""
    import os
    import mujoco
    import scene
    task = meta["task_spec"]
    if meta["world"] == WORLD_SYNTHETIC or str(meta["world"]).startswith("procedural") or task.get("world_dir") or task.get("layout_id"):
        prev = os.environ.get("R1AI_REALISM")
        try:
            os.environ["R1AI_REALISM"] = ",".join(meta.get("realism") or ())
            m, h = scene.model_for(task)
        finally:
            if prev is None:
                os.environ.pop("R1AI_REALISM", None)
            else:
                os.environ["R1AI_REALISM"] = prev
    else:
        # the app compiles its own physics when it's bundled (avp/native/tools/bundle_assets.py), and its recordings carry that hash
        bundled = ROOT / "avp/native/G1Assets/worlds" / meta["world"] / "physics"
        physics = bundled if str(meta.get("app_version", "")).startswith("avp/native") and bundled.exists() else WORLDS / meta["world"] / "physics"
        h = json.loads((physics / f"{meta['robot']}.json").read_text())["hash"]
        m = mujoco.MjModel.from_binary_path(str(physics / f"{meta['robot']}.mjb"))
    if h != meta["model_hash"]:
        raise ValueError(f"model hash {h}, the recording says {meta['model_hash']}")
    return m


def rescore_last(rec: Recording) -> dict:
    """The task's check, from the file and the model only: what a person's attempt will be scored by afterwards."""
    import mujoco
    import tasks as T
    task = rec.meta["task_spec"]
    m = model_of(rec.meta)
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = rec.qpos(), rec.qvel()
    mujoco.mj_kinematics(m, d)
    held = set(rec.holding().values())
    return T.check(task["success"], T.MjState(m, d, lambda n: n in held))


def fake_app_recording(folder: Path, world: str, task: dict, m, h: str, rows: int = 5, success: bool = False) -> Path:
    """What the app would write, at rest, for testing the reader on a world package with no headset. Not data."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = column_names(m.nq, m.nv)
    frames = np.zeros((rows, len(names)), "<f4")
    frames[:, 0] = np.arange(rows) * TICK
    frames[:, 1:1 + m.nq] = m.qpos0
    frames[:, names.index("holding.left"):names.index("holding.right") + 1] = -1
    frames.tofile(folder / "frames.bin")
    import wire
    with open(folder / "input.avp", "wb") as f:
        for i in range(rows):
            p = wire.encode(wire.HEAD, i * TICK, np.array([0, 1.5, 0, 0, 0, 0, 1], "<f4").tobytes(), source=wire.ARKIT, tracked=1, seq=i)
            f.write(len(p).to_bytes(2, "little") + p)
    meta = {"format": 1, "world": world, "task": task["id"], "robot": "g1", "model_hash": h, "person": "test", "success": success, "seconds": rows * TICK, "app_version": "test", "seed": 0, "rate_hz": 50, "nq": m.nq, "nv": m.nv,
            "columns": names, "held_names": ["nothing"], "home": [0, 0, 0], "starts": {}, "result": {"success": success, "check_at_end": False}, "task_spec": task}
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder


def find(root: Path) -> list[Path]:
    root = Path(root)
    return sorted(p.parent for p in root.rglob("meta.json"))


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "validate":
        raise SystemExit(__doc__)
    bad = 0
    folders = find(Path(sys.argv[2]))
    for f in folders:
        p = validate(f)
        if p:
            bad += 1
            print(f, p)
    print(f"{len(folders)} recordings, {bad} with problems")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
