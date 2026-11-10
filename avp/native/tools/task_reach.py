"""Can this robot do this task at all, from where a route can take it? An estimate from the world's fixed geometry, for the menu: physics decides in the end.

    Writes physics/reach.json, {task: {robot: "" or why not}}. Called by bundle_assets.py.

Where the robot itself has been tried (physics/reach_probe.json, from `g1sim-check reach`: mac/ReachCheck.swift), that overrules the estimate for what's picked up:
a robot that never got a hand within NEVER_NEAR of the thing in any try can't do the chore, whatever the geometry says; one that got there can, as far as the pick-up goes.
A result counts only while its stamp (the robot's files and its model in this world, `stamp()`) is the one it was tried with.

The robot can stand wherever a route keeps 26 cm clear (HouseWalker's tightest), from the task's spawn. A hand gets arm + hand + the grip's reach from the shoulder, at the robot's lowest crouch.
What's to be picked up has to be within that; a region things go into only has to be within it across the floor, since they can be dropped in from above. Dirt on the floor with no tool: its feet have to get there.
Calibrated on the scripted runs: a G1 pinched a pillow with a site 0.64 m from its shoulder. The T1's hand used to stop about 30 cm short wherever it stood, its
arm IK holding the hand's turn; since 2a86515 (its IK goes by where the hand is) the tries find it reaching pillows and laundry, still not the rubbish.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

KEEP = 0.26
NEVER_NEAR = 0.12   # m: no try came closer than this to the thing, so the robot can't get a hand to it (ScriptedPerson pinches at 8.5 cm)
FOOT = 0.25
HAND = {"g1": 0.25, "r1": 0.16, "r1_air": 0.16, "t1": 0.16, "h1": 0.2, "h1_2": 0.2, "x1": 0.09, "bhl": 0.09}     # past the wrist: the site, and the grip's reach


def reachable(grid: np.ndarray, lo: np.ndarray, cell: float, start) -> np.ndarray:
    """Grid cells a route can reach from start, walking only where it's clear."""
    open_ = grid >= KEEP
    seen = np.zeros(grid.shape, bool)
    i0, j0 = np.clip(((np.array(start) - lo) / cell).round().astype(int), 0, np.array(grid.shape) - 1)
    if not open_[i0, j0]:       # a spawn nudged against something: the nearest open cell
        ii, jj = np.nonzero(open_)
        if not len(ii):
            return seen
        k = np.argmin((ii - i0) ** 2 + (jj - j0) ** 2)
        i0, j0 = ii[k], jj[k]
    q = deque([(i0, j0)])
    seen[i0, j0] = True
    while q:
        i, j = q.popleft()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < grid.shape[0] and 0 <= b < grid.shape[1] and open_[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return seen


def leaves(s: dict):
    if s["type"] == "all":
        for x in s["of"]:
            yield from leaves(x)
    else:
        yield s


def box_gap(points: np.ndarray, center, half) -> np.ndarray:
    return np.linalg.norm(np.maximum(np.abs(points - np.asarray(center)) - np.asarray(half), 0), axis=1)


def body_box(m, d, name: str):
    """A body's world bounds, from its geoms. None if the model hasn't got it."""
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    if b < 0:
        return None
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b:
            r = m.geom_aabb[g][3:] if m.geom_aabb.shape[1] == 6 else np.full(3, m.geom_rbound[g])
            R = np.abs(d.geom_xmat[g].reshape(3, 3))
            ext = R @ r
            lo, hi = np.minimum(lo, d.geom_xpos[g] - ext), np.maximum(hi, d.geom_xpos[g] + ext)
    if not np.isfinite(lo).all():
        return d.xpos[b].copy(), np.zeros(3)
    return (lo + hi) / 2, (hi - lo) / 2


def check_task(task: dict, spawn, m, d, grid, lo, cell, arm: float, shoulder_z: float, floor_z: float) -> str:
    seen = reachable(grid, lo, cell, spawn)
    if not seen.any():
        return "nowhere to stand here"
    ii, jj = np.nonzero(seen)
    xy = lo + np.stack([ii, jj], axis=1) * cell
    shoulders = np.column_stack([xy, np.full(len(xy), floor_z + shoulder_z)])
    for name in task.get("needs", []):
        box = body_box(m, d, name)
        if box is not None and box_gap(shoulders, *box).min() > arm:
            return f"it can't reach the {name}"
    tool = bool(task.get("needs"))
    for s in leaves(task["success"]):
        region = s.get("region")
        if s["type"] in ("moved_to", "placed_in") and region:
            flat = np.column_stack([xy, np.zeros(len(xy))])
            if box_gap(flat, [*region["center"][:2], 0], [*region["half"][:2], 0]).min() > arm:
                return "it can't reach where it goes"
        elif s["type"] == "cleared":
            want = s.get("fraction", 1.0)
            at = [p for p in (body_box(m, d, n) for n in s["bodies"]) if p is not None]
            if not at:
                continue
            if tool or at[0][0][2] > 0.2:
                ok = sum(box_gap(shoulders, c, h).min() <= arm + (0.1 if tool else 0) for c, h in at)
            else:
                ok = sum(np.linalg.norm(xy - c[:2], axis=1).min() <= FOOT for c, h in at)
            if ok < want * len(at):
                return "it can't reach enough of it"
    return ""


def stamp(robot_dir: Path, out: Path, rid: str, tool: str = "") -> str:
    """What a reach try was made with: the robot's own files (definition, policies, bare model), its model in this world, and the tool that tried it
    (tool: g1sim-check's own hash, so a change to the app's Swift tries again). Any change makes a try stale."""
    h = hashlib.sha1(tool.encode())
    for p in sorted(robot_dir.iterdir()):
        if p.is_file() and not p.name.startswith(("render", ".")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    for p in (out / f"{rid}.json", out / f"{rid}.mjb"):
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def tried(out: Path, stamps: dict[str, str]) -> dict:
    """physics/reach_probe.json's results still current: {task: {robot: result}}."""
    f = out / "reach_probe.json"
    if not f.exists():
        return {}
    probe = json.loads(f.read_text())
    fresh = {r for r, s in probe.get("robots", {}).items() if stamps.get(r) == s}
    return {t: {r: v for r, v in rs.items() if r in fresh} for t, rs in probe.get("tasks", {}).items()}


def write(world: Path, out: Path, scene: Path, robots: dict[str, dict], stamps: dict[str, str] | None = None) -> dict:
    """robots: id to robot.json. scene: the world's own model, or a compiled one with a robot in it: where things are before anyone's touched them.
    stamps: id to stamp(); with them, current tries in physics/reach_probe.json overrule the estimate for what's picked up."""
    clearance = out / "clearance.bin"
    if not clearance.exists():
        return {}
    raw = clearance.read_bytes()
    x0, y0, cell, nx, ny = np.frombuffer(raw[:32], dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("c", "<f8"), ("nx", "<u4"), ("ny", "<u4")]))[0].tolist()
    grid = np.frombuffer(raw[32:], "<u2").reshape(nx, ny) / 1000.0
    lo = np.array([x0, y0])
    info = json.loads((world / "world.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(scene)) if scene.suffix == ".xml" else mujoco.MjModel.from_binary_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    spawns = {s["id"]: s for s in info["spawns"]}
    probe = tried(out, stamps or {})
    result = {}
    for task in info["tasks"]:
        s = spawns.get(task.get("spawn")) or info["spawns"][0]
        floor = info["floors"][s["floor"]]["z"] if s.get("floor") is not None else 0.0
        result[task["id"]] = {}
        for rid, r in robots.items():
            g = r["geometry"]
            args = ((s["x"], s["y"]), m, d, grid, lo, cell, g["arm_m"] + HAND.get(rid, 0.16), g["shoulder_z"] - r.get("max_crouch", 0.0), floor)
            why = check_task(task, *args)
            t = probe.get(task["id"], {}).get(rid)
            if t is not None:
                if t["passes"] == 0 and t["min_gap_m"] > NEVER_NEAR:
                    why = f"it couldn't get a hand to the {t['thing']} when tried"
                elif t["passes"] > 0 and why.startswith(f"it can't reach the {t['thing']}"):
                    why = check_task({**task, "needs": [n for n in task.get("needs", []) if n != t["thing"]]}, *args)       # it did: the rest of the estimate still stands
            result[task["id"]][rid] = why
    (out / "reach.json").write_text(json.dumps(result))
    return result
