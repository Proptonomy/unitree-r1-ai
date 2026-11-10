"""A world package's physics/<robot>.mjb: its scene.xml with that robot in it, compiled here because the app has no compiler (avp/worlds/FORMAT.md).

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/build_world_physics.py <world_id> [g1 r1 ...]
    ... apartment [--no-cloth]     the simulator's apartment as a world package: visual, world.json, tasks, physics

Reads and writes ~/.cache/r1ai/avp_worlds/<world_id>/. For each robot:
    physics/<robot>.mjb       no visual geoms, collision meshes cut to hulls, grip_<side>_<movable> welds, inactive
    physics/<robot>.json      what compiling it decided: hash, sizes, cost per tick here on the Mac
    physics/clearance.bin     how far each spot on the floor is from anything fixed (avp/mac/walk.py's Clearance, in mm: Logic/HouseWalker.swift reads it). One per world: taken with no robot's parts in it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household"), str(ROOT / "avp/house_app"), str(ROOT / "avp/training")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import robots as RB  # noqa: E402

WORLDS = Path.home() / ".cache/r1ai/avp_worlds"
HOLD = {"grip_weld": True}


def add_grips(spec: mujoco.MjSpec, movables: list[str]):
    """An inactive weld from each hand to each movable that can be gripped. WorldHands sets the relative pose when it turns one on, where the thing is at that moment."""
    bodies = {b.name for b in spec.bodies}
    for name in movables:
        if name not in bodies:
            raise SystemExit(f"world.json lists a movable {name!r} that scene.xml doesn't have")
        for side in ("left", "right"):
            spec.add_equality(name=f"grip_{side}_{name}", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                              name1=f"{side}_wrist_yaw_link", name2=name, active=False, solref=[0.02, 1.0])


def attach(world: mujoco.MjSpec, robot: str) -> mujoco.MjSpec:
    r = RB.spec(robot)
    # Its own bits, so a thing in its hand can leave its mask and still hit the world (WorldHands.tie): robot and world collide through the world's 1, robot and itself through 8.
    for g in r.geoms:
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = 8, 9
    world.worldbody.add_frame().attach_body(r.body("pelvis"), "", "")
    # the robot's own option and excludes come with it; world's timestep must be the robot's: the policies were trained at 2 ms
    world.option.timestep = 0.002
    world.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # things lying still needn't be solved for: 0.22 to 0.13 ms a step in the apartment, and a push wakes them
    world.option.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
    world.option.sleep_tolerance = 5e-3
    return world


def compile_for(make_world, robot: str, grippable: list[str]) -> tuple[mujoco.MjModel, mujoco.MjModel]:
    """(full, physics). make_world makes a fresh spec with no robot."""

    def make():
        s = attach(make_world(), robot)
        add_grips(s, grippable)
        return s

    full = make().compile()
    physics = RB.cut_to_hulls(make)
    for attr in ("nq", "nv", "nu", "nbody", "neq"):
        if getattr(full, attr) != getattr(physics, attr):
            raise SystemExit(f"{robot}: cutting to hulls changed {attr}: {getattr(full, attr)} to {getattr(physics, attr)}")
    worst = float(np.abs(physics.body_mass - full.body_mass).max())
    if worst > 1e-3:
        raise SystemExit(f"{robot}: body masses moved by {worst} kg")
    return full, physics


def write_clearance(m: mujoco.MjModel, out: Path):
    import walk as W
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    clear = W.Clearance(m, d)
    if clear.grid is None:
        return False
    grid = np.clip(np.round(clear.grid * 1000), 0, 65535).astype("<u2")
    with out.open("wb") as fh:
        fh.write(struct.pack("<dddII", float(clear.lo[0]), float(clear.lo[1]), W.CELL, grid.shape[0], grid.shape[1]))
        fh.write(grid.tobytes())
    return True


def build(world_id: str, make_world, robots: list[str], grippable: list[str], name: str = "", out: Path | None = None, clearance: bool = True) -> None:
    folder = out or WORLDS / world_id / "physics"
    folder.mkdir(parents=True, exist_ok=True)
    first = clearance
    for robot in robots:
        t0 = time.time()
        full, physics = compile_for(make_world, robot, grippable)
        path = folder / f"{robot}{name}.mjb"
        if path.exists():       # never through a hard link into the generator's own copy
            path.unlink()
        mujoco.mj_saveModel(physics, str(path))
        if first:
            write_clearance(physics, folder / "clearance.bin")
            first = False
        info = {"robot": robot, "hash": hashlib.sha256(path.read_bytes()).hexdigest()[:16], "mb": round(path.stat().st_size / 1e6, 1), "nq": physics.nq, "nv": physics.nv, "nbody": physics.nbody,
                "ngeom": physics.ngeom, "nflex": physics.nflex, "neq": physics.neq, "timestep": physics.opt.timestep}
        (folder / f"{robot}{name}.json").write_text(json.dumps(info))
        print(f"{world_id}/{robot}{name}: {info['mb']} MB, nq {physics.nq}, {physics.ngeom} geoms, {physics.nflex} flex, {physics.neq} equalities, {time.time() - t0:.0f} s")


# ---- the simulator's apartment as a world package -----------------------------------------------------------------------------------------

PILLOW_AT = [2.27, 6.1]     # its edge over the side of the bed: a G1 reaches 0.47 m past its feet, and the bed keeps it 0.36 m away


def apartment_spec(cloth: bool) -> mujoco.MjSpec:
    import apartment as A
    import house
    import sim as S
    house.ROOMS = ("bedroom", "kitchen", "living", "hall", "bathroom")
    spec = A.build(house.LAYOUT, sheet=cloth, dirt=True, rooms=house.ROOMS, furnish=True)     # dirt: the crumbs come with it, and the rest of it is taken out below
    for b in list(spec.bodies):
        if b.name.startswith("dirt"):       # free bodies nobody touches: contacts every step for nothing. Fixed below and out of collisions; deleting one now fails on the furniture's attached meshes
            for g in b.geoms:
                g.contype = g.conaffinity = 0
    L = house.LAYOUT
    spec.body("pillow").pos = PILLOW_AT[:2] + [L.mattress_top + 0.08]     # at the far end of the bed: g1_live's spot lets a passing arm knock it into the basket, task done
    spec.body("sponge").pos[0] -= 0.15
    spec.body("sponge").pos[1] -= 0.07
    for b in spec.bodies:
        if b.name.startswith("crumb"):
            b.pos[1] -= 0.1
    house._stairs(spec)
    S._freeze_props(spec, keep=("pillow", "sponge", "laundry", "crumb"))
    return spec


def apartment_package(robots: list[str], cloth: bool):
    """world.json and visual.g1h from what avp/house_app's export_house.py made (its geometry is the same house), with the robot and the moving things left out."""
    import house
    world = WORLDS / "apartment"
    world.mkdir(parents=True, exist_ok=True)
    src = Path.home() / ".cache/g1house/house_raw.g1h"      # version 1, unbaked: Generated/house.g1h is baked now, in another form. bake_worlds.sh bakes what's written here
    if not src.exists():
        raise SystemExit(f"{src}: run avp/house_app/export_house.py first")
    raw = src.read_bytes()
    n = struct.unpack("<I", raw[8:12])[0]
    header = json.loads(raw[12:12 + n])
    at = 12 + n
    keep, blobs = [], []
    for g in header["groups"]:
        size = g["vertices"] * 24 + g["triangles"] * 12
        if g["kind"] not in ("robot", "prop"):
            keep.append(g)
            blobs.append(raw[at:at + size])
        at += size
    header["groups"] = keep
    header["triangles"] = sum(g["triangles"] for g in keep)
    header["robotTriangles"] = 0
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    (world / "visual.g1h").write_bytes(b"G1HS" + struct.pack("<II", 1, len(text)) + text + b"".join(blobs))
    print(f"visual.g1h {(world / 'visual.g1h').stat().st_size / 1e6:.1f} MB, {header['triangles']} triangles, {len(keep)} draw calls")

    L = house.LAYOUT
    rooms = [{"id": r["name"], "label": r["name"].capitalize(), "kind": r["name"] if r["name"] != "hall" else "hall",
              "polygon": [[r["x0"], r["y0"]], [r["x1"], r["y0"]], [r["x1"], r["y1"]], [r["x0"], r["y1"]]], "floor": 0} for r in header["rooms"]]
    spawns = [{"id": p["id"], "label": p["title"], "x": p["x"], "y": p["y"], "yaw": p["yaw"]} for p in header["places"]]
    for k, s in house.STATIONS.items():
        if not any(sp["id"] == k for sp in spawns):
            spawns.append({"id": k, "label": k.capitalize(), "x": s.x, "y": s.y, "yaw": float(s.yaw)})
    start = next(i for i, s in enumerate(spawns) if s["id"] == header["start"])
    spawns.insert(0, spawns.pop(start))
    def station(k):
        s = house.STATIONS[k]
        spawn = f"station_{k}"
        spawns.append({"id": spawn, "label": k.capitalize(), "x": s.x, "y": s.y, "yaw": float(s.yaw)})
        return spawn
    bx, by = L.basket
    kx, ky = L.counter
    crumbs = [b.name for b in apartment_spec(cloth).bodies if b.name.startswith("crumb")]
    tasks = [
        {"id": "pillow_in_basket", "title": "Put the pillow in the basket", "room": "bedroom", "spawn": "bedroom", "needs": ["pillow"], "seconds": 120,
         "success": {"type": "placed_in", "bodies": ["pillow"], "region": {"center": [bx, by, 0.3], "half": [0.35, 0.28, 0.32]}, "fraction": 1.0}},
        {"id": "wipe_counter", "title": "Wipe the crumbs off the kitchen counter", "room": "kitchen", "spawn": station("kitchen"), "needs": ["sponge"], "seconds": 120,
         "success": {"type": "cleared", "bodies": crumbs, "region": {"center": [kx, ky, L.counter_top + 0.05], "half": [L.counter_size[0] / 2, L.counter_size[1] / 2, 0.08]}, "fraction": 0.75}},
        {"id": "laundry_to_stairs", "title": "Put the folded laundry on the stairs", "room": "hall", "spawn": station("stairs"), "needs": ["laundry"], "seconds": 120,
         "success": {"type": "moved_to", "bodies": ["laundry"], "region": {"center": [(house.STAIR_X[0] + house.STAIR_X[1]) / 2, house.STAIR_Y + house.STEP_RUN * house.STEPS / 2, 0.6],
                                                                         "half": [(house.STAIR_X[1] - house.STAIR_X[0]) / 2, house.STEP_RUN * house.STEPS / 2, 0.6]}, "fraction": 1.0}},
    ]
    info = {"format": 1, "id": "apartment", "name": "The apartment", "kind": "synthetic", "scale_check": {"rooms": [], "worst_pct": 0},
            "floors": [{"z": 0.0, "height": header["wallHeight"]}], "rooms": rooms, "spawns": spawns, "movables": ["pillow", "sponge", "laundry"], "tasks": tasks}
    (world / "world.json").write_text(json.dumps(info, indent=1))
    # the props' own look, in their bodies' frames: avp/house_app made them for the same bodies
    props = ROOT / "avp/house_app/G1House/Generated/Robot/robot_render.g1h"
    if props.exists():
        raw2 = props.read_bytes()
        n2 = struct.unpack("<I", raw2[8:12])[0]
        h2 = json.loads(raw2[12:12 + n2])
        at2 = 12 + n2
        keep2, blobs2 = [], []
        for g in h2["groups"]:
            size = g["vertices"] * 24 + g["triangles"] * 12
            if g["kind"] == "prop":
                keep2.append(g)
                blobs2.append(raw2[at2:at2 + size])
            at2 += size
        h2["groups"] = keep2
        h2["triangles"] = sum(g["triangles"] for g in keep2)
        h2["robotTriangles"] = 0
        text2 = json.dumps(h2, separators=(",", ":")).encode()
        text2 += b" " * (-len(text2) % 4)
        (world / "props.g1h").write_bytes(b"G1HS" + struct.pack("<II", 1, len(text2)) + text2 + b"".join(blobs2))
    build("apartment", lambda: apartment_spec(cloth), robots, ["pillow", "sponge", "laundry"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("world")
    ap.add_argument("robots", nargs="*", default=["g1", "r1", "h1", "h1_2", "t1", "x1", "bhl"])
    ap.add_argument("--cloth", action="store_true", help="apartment: with the sheet, which costs real time")
    args = ap.parse_args()
    if args.world == "apartment":
        apartment_package(args.robots, args.cloth)
        return
    folder = WORLDS / args.world
    info = json.loads((folder / "world.json").read_text())

    def make():
        return mujoco.MjSpec.from_file(str(folder / "scene.xml"))

    build(args.world, make, args.robots, list(info.get("movables", [])))


if __name__ == "__main__":
    main()
