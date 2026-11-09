"""A world's physics: scene.xml (colliders and free bodies, no robot) and physics/g1.mjb (that, with the G1, compiled here because the app has no compiler).

Colliders are boxes: a tick has to stay under 8 ms with the robot in it. The robot is g1_live's with Dex5 hands, visual geoms discarded and each collision mesh cut to its hull:
avp/native/tools/export_assets.py's recipe, which is what made it 14.5 MB. Grips are house.py's: inactive welds from each hand to each tool, turned on where the tool is at the time of a pinch.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import deps

deps.ready()
os.environ.setdefault("R1AI_G1_POLICY", "groot")
for p in ("avp/mac", "sim/teleop", "sim/household", "avp/native/tools"):
    if str(deps.ROOT / p) not in sys.path:
        sys.path.insert(0, str(deps.ROOT / p))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import pieces as P  # noqa: E402

TIMESTEP = 0.004       # as house.py and the task library: what its policies learned on
GROUP_STATIC = 1        # what isn't a person's to see: the visual comes from visual.g1h
ROBOT_NAMES = "pelvis"
TOOLS: dict = {}        # what a hand can grip is said by each Movable, from the task library's props
REST_MOVES_M = 0.05


@dataclass
class Movable:
    name: str
    shape: str          # box, cylinder
    size: tuple
    pos: tuple
    mass: float
    rgba: tuple
    friction: tuple = (1.0, 0.01, 0.001)
    hold: bool = False  # a site marking where it's held: sponge_hold, as manip.grip_tool reads it
    tool: bool = False  # a hand can grip it: grip constraints in the model
    yaw: float = 0.0

    @property
    def grippable(self) -> bool:
        return self.tool or self.name in TOOLS


def scene_xml(boxes: list[P.Box], movables: list[Movable]) -> str:
    def f(v) -> str:
        return " ".join(f"{float(x):.5g}" for x in v)

    lines = [f'<mujoco model="world"><option timestep="{TIMESTEP}" integrator="implicitfast" solver="CG" jacobian="sparse" iterations="30" cone="elliptic"/>',
             '<visual><global offwidth="1920" offheight="1080"/></visual>', "<worldbody>",
             '<geom name="floor" type="plane" size="0 0 0.05" rgba="0.6 0.5 0.4 1" condim="3" friction="1 0.005 0.0001"/>']
    seen: dict[str, int] = {}
    for b in boxes:
        seen[b.name] = seen.get(b.name, 0) + 1
        name = f"{b.name}_{seen[b.name]}"
        hx, hy, hz = (max(float(v), 1e-3) for v in b.h)
        c, s = np.cos(b.yaw / 2), np.sin(b.yaw / 2)
        lines.append(f'<geom name="{name}" type="box" pos="{f(b.c)}" size="{f((hx, hy, hz))}" quat="{c:.6f} 0 0 {s:.6f}" rgba="0.8 0.8 0.78 1" group="{GROUP_STATIC}"/>')
    for m in movables:
        c, s = np.cos(m.yaw / 2), np.sin(m.yaw / 2)
        lines.append(f'<body name="{m.name}" pos="{f(m.pos)}" quat="{c:.6f} 0 0 {s:.6f}"><freejoint/>')
        lines.append(f'<geom name="{m.name}" type="{m.shape}" size="{f(m.size)}" mass="{m.mass}" rgba="{f(m.rgba)}" friction="{f(m.friction)}"/>')
        if m.hold:
            lines.append(f'<site name="{m.name}_hold" pos="0 0 {m.size[-1]:.4f}" size="0.005"/>')
        lines.append("</body>")
    lines += ["</worldbody>", "</mujoco>"]
    return "\n".join(lines)


def _training_scene():
    """avp/training/scene.py, by its file: sim/teleop has a scene.py too, and whichever was imported first would answer to the name."""
    name = "training_scene"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, deps.ROOT / "avp/training/scene.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _attach_robot(xml: str, movables: list[Movable]) -> mujoco.MjSpec:
    """avp/training/scene.py's add_robot_and_grips: the same G1, grasp sites, grips and arms through cloth as every other tool."""
    return _training_scene().add_robot_and_grips(mujoco.MjSpec.from_string(xml), [m.name for m in movables if m.grippable])


def compile_robot(xml: str, movables: list[Movable], out: Path) -> mujoco.MjModel:
    """No visual geoms, each collision mesh its hull: export_house.robot_physics's recipe, on this world."""
    from export_assets import hull_vertices

    first = _attach_robot(xml, movables)
    first.compiler.discardvisual = True
    m0 = first.compile()
    spec = _attach_robot(xml, movables)
    spec.compiler.discardvisual = True
    for mesh in spec.meshes:
        i = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_MESH, mesh.name)
        if i < 0 or m0.mesh_graphadr[i] < 0:
            continue
        mesh.uservert = hull_vertices(m0, i).flatten().tolist()
        mesh.file = ""
        mesh.scale = [1, 1, 1]
        mesh.maxhullvert = -1
    m = spec.compile()
    out.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(m, str(out))
    _write_meta(m, out)
    return m


def _write_meta(m: mujoco.MjModel, mjb: Path):
    """What the tools read next to a model, in the shape of the apartment package: its numbers, and the floor's distance from everything for the walking law."""
    import walk as W

    buf = np.empty(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    meta = {"robot": mjb.stem, "hash": hashlib.sha256(buf.tobytes()).hexdigest()[:16], "mb": round(mjb.stat().st_size / 1e6, 1), "nq": int(m.nq), "nv": int(m.nv), "nbody": int(m.nbody),
            "ngeom": int(m.ngeom), "nflex": int(m.nflex), "neq": int(m.neq), "timestep": float(m.opt.timestep)}
    mjb.with_suffix(".json").write_text(json.dumps(meta))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    clear = W.Clearance(m, d)
    grid = np.clip(np.round(clear.grid * 1000), 0, 65535).astype("<u2")
    with (mjb.parent / "clearance.bin").open("wb") as fh:
        fh.write(struct.pack("<dddII", float(clear.lo[0]), float(clear.lo[1]), W.CELL, grid.shape[0], grid.shape[1]))
        fh.write(grid.tobytes())


def robot_geoms(m: mujoco.MjModel, pelvis: int) -> set[int]:
    return {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == pelvis}


def touching_at_spawn(m: mujoco.MjModel, d: mujoco.MjData, pelvis: int) -> list[str]:
    """What the robot touches other than the floor at a spawn, standing still in its default pose."""
    rob = robot_geoms(m, pelvis)
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    hits = []
    for i in range(d.ncon):
        a, b = int(d.contact.geom1[i]), int(d.contact.geom2[i])
        if floor in (a, b):
            continue
        if (a in rob) != (b in rob):
            other = b if a in rob else a
            hits.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or f"geom{other}")
    return sorted(set(hits))


def settle_stations(m: mujoco.MjModel, spawns: list[dict], tasks: list[dict], step: float = 0.04, limit: float = 0.3):
    """A chore's station stands close to its surface, and the robot's forearms stick out when it balances. Walk each one back along its line of sight until the arms are clear."""
    import dex5
    import g1 as G1M

    d = mujoco.MjData(m)
    r = G1M.G1(m, hand_joints=dex5.JOINTS)
    used = {t["spawn"] for t in tasks}
    for s in spawns:
        if s["id"] not in used or s.get("chore"):       # the library's stands are measured from its working edges, for its own starting pose
            continue
        backed = 0.0
        while backed <= limit:
            mujoco.mj_resetData(m, d)
            r.place(d, s["x"], s["y"], s["yaw"])
            d.qpos[r.qadr] = r.default
            mujoco.mj_forward(m, d)
            if not touching_at_spawn(m, d, r.pelvis):
                break
            s["x"] = round(s["x"] - step * np.cos(s["yaw"]), 3)
            s["y"] = round(s["y"] - step * np.sin(s["yaw"]), 3)
            backed += step


def rest_test(m: mujoco.MjModel, names: list[str], seconds: float = 3.0) -> dict:
    """Every free body left alone, with no robot near it: none should drift, sink or be flung. A thing that does started inside something or on nothing."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ids = {n: m.body(n).id for n in names}
    start = {n: d.xpos[i].copy() for n, i in ids.items()}
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    moved = {n: float(np.linalg.norm(d.xpos[i] - start[n])) for n, i in ids.items()}
    bad = {n: round(v, 3) for n, v in moved.items() if v > REST_MOVES_M}
    if bad:
        worst = max(bad, key=bad.get)
        contact = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) for c in range(d.ncon) for g in (d.contact.geom1[c], d.contact.geom2[c]) if m.geom_bodyid[d.contact.geom1[c]] == ids[worst] or m.geom_bodyid[d.contact.geom2[c]] == ids[worst]]
        print(f"    {worst} moved {bad[worst]} m: from {np.round(start[worst], 3).tolist()} to {np.round(d.xpos[ids[worst]], 3).tolist()}, on {sorted(set(n for n in contact if n and n != worst))}")
    return {"bodies": len(names), "worst_m": round(max(moved.values(), default=0.0), 4), "moved": bad}


def stand_test(m: mujoco.MjModel, spawn: dict, seconds: float = 10.0) -> dict:
    """The robot at a spawn under its balance policy. Returns whether it stayed up and where, what it touched at the start, and the time per 50 Hz tick."""
    import dex5
    import g1 as G1M

    d = mujoco.MjData(m)
    r = G1M.G1(m, hand_joints=dex5.JOINTS)
    r.place(d, spawn["x"], spawn["y"], spawn["yaw"])
    d.qpos[r.qadr] = r.default
    mujoco.mj_forward(m, d)
    touching = [] if spawn.get("chore") else touching_at_spawn(m, d, r.pelvis)      # a chore's stand is measured for the task's own starting pose, with the arms in, not this one
    dec = int(round(r.step_dt / m.opt.timestep))
    ticks = int(seconds / r.step_dt)
    spent = []
    low = 9.0
    for _ in range(ticks):
        t = time.perf_counter()
        r.policy_step(d)
        for _ in range(dec):
            r.apply_pd(d)
            mujoco.mj_step(m, d)
        spent.append(time.perf_counter() - t)
        low = min(low, float(d.qpos[r.root_q + 2]))
    base = d.qpos[r.root_q:r.root_q + 3]
    moved = float(np.hypot(base[0] - spawn["x"], base[1] - spawn["y"]))
    return {"stood": bool(low > 0.55), "lowest_pelvis_m": round(low, 3), "moved_m": round(moved, 3), "touching_at_start": touching,
            "tick_ms_mean": round(1000 * float(np.mean(spent[50:])), 2), "tick_ms_p99": round(1000 * float(np.percentile(spent[50:], 99)), 2), "contacts_end": int(d.ncon)}
