"""Cleaning tasks: the Task schema of avp/worlds/FORMAT.md, checks on physics state, and a library parametric to room kinds. Simulation only.

The checks read three things per body: position, linear speed, and whether a hand holds it. Nothing else, so avp/native can port them line for
line: fixtures/checks.json holds hand-built states and their answers for that port (`write_fixtures`).

    region   axis-aligned in world coordinates, center + half, inclusive on the boundary
    n        needed = ceil(fraction * len(bodies) - 1e-9)
    cleared  a body counts when outside the region and not held
    placed_in / moved_to   a body counts when inside, slower than REST_SPEED, and not held
    covered  a cloth vertex body counts when inside; its speed and held flag are not read
    all      {"type": "all", "of": [success, ...]}: every sub-check passes

An attempt succeeds when its check stays true for SUCCESS_HOLD_S and the robot has not fallen (pelvis under FALLEN_Z, or tipped: g1_live's fell).

Beyond FORMAT.md's fields a Task carries, for the tools only:
    stand   where the robot starts, {"x", "y", "yaw"} (`spawn` names it in a world.json)
    props   what the task adds to the scene (`prop` below)
    plan    what the scripted player needs: surfaces and points, nothing it couldn't see
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REST_SPEED = 0.05       # m/s
SUCCESS_HOLD_S = 1.0
FALLEN_Z = 0.45         # m, the pelvis: g1_live.G1Mirror.fell
HERE = Path(__file__).resolve().parent


class DictState:
    """State from plain data: {"body": {"pos": [x, y, z], "speed": s, "held": bool}}. The fixtures' form."""

    def __init__(self, bodies: dict):
        self.bodies = bodies

    def pos(self, name: str) -> np.ndarray:
        return np.asarray(self.bodies[name]["pos"], float)

    def speed(self, name: str) -> float:
        return float(self.bodies[name].get("speed", 0.0))

    def held(self, name: str) -> bool:
        return bool(self.bodies[name].get("held", False))


class MjState:
    """State from MuJoCo. held: a callable, name -> bool (TaskHands.is_held); None holds nothing."""

    def __init__(self, m, d, held=None):
        import mujoco
        self.m, self.d = m, d
        self._held = held
        self._id = {}
        self._mj = mujoco

    def _b(self, name: str) -> int:
        b = self._id.get(name)
        if b is None:
            b = self._id[name] = self._mj.mj_name2id(self.m, self._mj.mjtObj.mjOBJ_BODY, name)
            if b < 0:
                raise KeyError(f"no body {name!r} in the model")
        return b

    def pos(self, name: str) -> np.ndarray:
        return self.d.xpos[self._b(name)]

    def speed(self, name: str) -> float:
        b = self._b(name)
        # a free body's velocity from the root of its own joint; a cloth vertex has only sliding joints: subtree linear velocity serves both
        return float(np.linalg.norm(self.d.cvel[b, 3:6])) if self.m.body_jntnum[b] == 0 else float(np.linalg.norm(self._linear(b)))

    def _linear(self, b: int) -> np.ndarray:
        j = self.m.body_jntadr[b]
        return self.d.qvel[self.m.jnt_dofadr[j]:self.m.jnt_dofadr[j] + min(3, self.m.body_dofnum[b])]

    def held(self, name: str) -> bool:
        return bool(self._held and self._held(name))


def inside(p, region: dict) -> bool:
    c, h = region["center"], region["half"]
    return all(abs(float(p[i]) - c[i]) <= h[i] for i in range(3))


def needed(n: int, fraction: float) -> int:
    return math.ceil(fraction * n - 1e-9)


def check(success: dict, state) -> dict:
    """{"pass": bool, "counted": int, "needed": int, "total": int}, for `all` the sum over its parts."""
    kind = success["type"]
    if kind == "all":
        parts = [check(s, state) for s in success["of"]]
        return {"pass": all(p["pass"] for p in parts), "counted": sum(p["counted"] for p in parts),
                "needed": sum(p["needed"] for p in parts), "total": sum(p["total"] for p in parts)}
    bodies = success["bodies"]
    region = success["region"]
    frac = float(success.get("fraction", 1.0))
    if kind == "cleared":
        n = sum(1 for b in bodies if not inside(state.pos(b), region) and not state.held(b))
    elif kind in ("placed_in", "moved_to"):
        if kind == "moved_to" and len(bodies) != 1:
            raise ValueError("moved_to is for one body")
        n = sum(1 for b in bodies if inside(state.pos(b), region) and state.speed(b) < REST_SPEED and not state.held(b))
    elif kind == "covered":
        n = sum(1 for b in bodies if inside(state.pos(b), region))
    else:
        raise ValueError(f"success type {kind!r}")
    need = needed(len(bodies), frac)
    return {"pass": n >= need, "counted": n, "needed": need, "total": len(bodies)}


def validate_task(t: dict):
    """A task's fields, against FORMAT.md. Raises ValueError."""
    for k in ("id", "title", "room", "needs", "seconds", "success"):
        if k not in t:
            raise ValueError(f"task {t.get('id')}: no {k}")

    def walk(s):
        if s["type"] == "all":
            if not s.get("of"):
                raise ValueError(f"task {t['id']}: `all` with nothing in `of`")
            for x in s["of"]:
                walk(x)
            return
        if s["type"] not in ("cleared", "placed_in", "moved_to", "covered"):
            raise ValueError(f"task {t['id']}: success type {s['type']}")
        if not s.get("bodies"):
            raise ValueError(f"task {t['id']}: no bodies")
        r = s.get("region") or {}
        if len(r.get("center", ())) != 3 or len(r.get("half", ())) != 3 or min(r["half"]) <= 0:
            raise ValueError(f"task {t['id']}: bad region {r}")
        if not 0 < float(s.get("fraction", 1.0)) <= 1:
            raise ValueError(f"task {t['id']}: fraction {s.get('fraction')}")
    walk(t["success"])


def success_bodies(s: dict) -> list[str]:
    if s["type"] == "all":
        return [b for x in s["of"] for b in success_bodies(x)]
    return list(s["bodies"])


# ---- the props a task brings ---------------------------------------------------------------------------------------------------------------

def prop(name: str, kind: str, half, pos, *, fixed: bool = False, mass: float = 0.1, rgba=(0.7, 0.7, 0.7, 1.0), friction=(1.0, 0.01, 0.001),
         jitter=(0.0, 0.0), yaw_jitter: float = 0.0, tool: bool = False) -> dict:
    """kind: box (half = hx, hy, hz) or cylinder (half = r, h). jitter: uniform in x, y per seed, inside what the task allows.
    tool: a hand can grip it. A fixed prop's `parts` (open_box) replace its own geom."""
    return {"name": name, "kind": kind, "half": [float(v) for v in half], "pos": [float(v) for v in pos], "fixed": fixed, "mass": mass,
            "rgba": list(rgba), "friction": list(friction), "jitter": [float(v) for v in jitter], "yaw_jitter": float(yaw_jitter), "tool": tool}


def open_box(name: str, center_xy, half_xy, rim: float, wall: float = 0.012, rgba=(0.45, 0.47, 0.5, 1.0)) -> dict:
    """A bin or basket on the floor: floor and four walls, as apartment.py's basket."""
    hx, hy = half_xy
    p = prop(name, "open_box", [hx, hy, rim / 2], [center_xy[0], center_xy[1], 0.0], fixed=True, rgba=rgba)
    p["parts"] = [("floor", (0, 0, wall / 2), (hx, hy, wall / 2)),
                  ("w", (-hx + wall / 2, 0, rim / 2), (wall / 2, hy, rim / 2)), ("e", (hx - wall / 2, 0, rim / 2), (wall / 2, hy, rim / 2)),
                  ("s", (0, -hy + wall / 2, rim / 2), (hx, wall / 2, rim / 2)), ("n", (0, hy - wall / 2, rim / 2), (hx, wall / 2, rim / 2))]
    return p


def crumbs(prefix: str, n: int, area_center, area_half, z: float, r: float = 0.012, h: float = 0.005, seed: int = 3) -> list[dict]:
    """Small loose discs in a rectangle, as apartment.py's. Their jitter is the whole area, so seeds cover it."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        x = area_center[0] + rng.uniform(-area_half[0], area_half[0])
        y = area_center[1] + rng.uniform(-area_half[1], area_half[1])
        p = prop(f"{prefix}{i}", "cylinder", [r, h], [x, y, z + h + 0.001], mass=0.002, rgba=(0.25, 0.2, 0.12, 1.0))
        p["area"] = {"center": [float(v) for v in area_center[:2]], "half": [float(v) for v in area_half[:2]]}
        out.append(p)
    return out


def props_xml(props: list[dict]) -> str:
    """An MJCF fragment for a world's scene.xml: free bodies and fixed colliders with plain geoms."""
    rows = []
    for p in props:
        rgba = " ".join(f"{v:g}" for v in p["rgba"])
        fr = " ".join(f"{v:g}" for v in p["friction"])
        pos = " ".join(f"{v:.4f}" for v in p["pos"])
        yaw = float(p.get("yaw", 0.0))
        quat = f' quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"' if yaw else ""
        rows.append(f'<body name="{p["name"]}" pos="{pos}"{quat}>')
        if not p["fixed"]:
            rows.append("  <freejoint/>")
        if p["kind"] == "open_box":
            for part, c, h in p["parts"]:
                rows.append(f'  <geom name="{p["name"]}_{part}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{h[0]:.4f} {h[1]:.4f} {h[2]:.4f}" rgba="{rgba}"/>')
        else:
            size = " ".join(f"{v:.4f}" for v in p["half"])
            mass = "" if p["fixed"] else f' mass="{p["mass"]:g}"'
            rows.append(f'  <geom name="{p["name"]}" type="{p["kind"]}" size="{size}" rgba="{rgba}" friction="{fr}"{mass}/>')
            if p.get("hold") is not None:
                rows.append(f'  <site name="{p["name"]}_hold" pos="0 0 {p["hold"]:g}" size="0.005"/>')
        rows.append("</body>")
    return "\n".join(rows)


# ---- anchors and the library -----------------------------------------------------------------------------------------------------------

@dataclass
class Surface:
    """A flat top: center of the top face, half sizes in x and y."""
    center: tuple
    half: tuple

    @property
    def z(self) -> float:
        return float(self.center[2])

    def region(self, above: float = 0.06, below: float = 0.015) -> dict:
        """Everything lying on this surface: a crumb that has fallen off is below it."""
        return {"center": [self.center[0], self.center[1], self.z + (above - below) / 2], "half": [self.half[0], self.half[1], (above + below) / 2]}


def stand(x: float, y: float, yaw: float, jitter=(0.07, 0.03), yaw_jitter: float = 0.15) -> dict:
    """jitter: along the working edge, and away from it. Wide along it, where there's reach to spare; a few centimetres further away and the far side of the task is out of reach."""
    return {"x": x, "y": y, "yaw": yaw, "jitter": list(jitter), "yaw_jitter": yaw_jitter}


# How much starts vary was a measured choice. At +-3 cm a demonstration replayed blind, whatever the state, passed as often as the policy (72 against 74 %, 90 against 96 %, 54 against 52 %): a pinch reaches 11 cm, so those starts asked for no
# feedback at all. These are as wide as the arm's reach leaves room for, with the target of a carrying task moving too (`moved`).
def moved(task: dict, bodies, half) -> dict:
    """The target moves per seed: these fixed bodies, the region, where to walk and let go, all by one offset in +-half."""
    task["moved"] = {"bodies": list(bodies), "half": list(half)}
    return task


def wipe_counter(counter: Surface, sink_x: float, sponge_xy, crumb_center, crumb_half, where: dict, *, n: int = 8, fraction: float = 0.75, room: str = "kitchen") -> dict:
    """Pick the sponge up, wipe the crumbs along the counter into the sink. A crumb is cleared once it has left the top, however it did."""
    top = counter.z
    return {"id": "wipe_counter", "title": "Wipe the kitchen counter", "room": room, "spawn": room, "stand": where,
            "needs": ["sponge"], "seconds": 90,
            "props": [prop("sponge", "box", (0.06, 0.04, 0.02), (*sponge_xy, top + 0.021), mass=0.04, rgba=(0.95, 0.8, 0.2, 1), friction=(1.2, 0.01, 0.001), jitter=(0.03, 0.03), yaw_jitter=0.4, tool=True)]
            + crumbs("crumb", n, crumb_center, crumb_half, top),
            "success": {"type": "cleared", "bodies": [f"crumb{i}" for i in range(n)], "region": counter.region(), "fraction": fraction},
            "plan": {"kind": "wipe", "forearm": True, "top": top, "edge_x": sink_x, "crumb_center": list(crumb_center), "crumb_half": list(crumb_half), "hand": "right"}}


def sweep_crumbs(table: Surface, crumb_center, crumb_half, brush_xy, where: dict, *, n: int = 8, fraction: float = 0.75, room: str = "dining") -> dict:
    """With a hand brush: draw the crumbs off the near edge. On the floor is off the table, and that's all this asks."""
    top = table.z
    brush = prop("brush", "box", (0.085, 0.035, 0.02), (*brush_xy, top + 0.021), mass=0.08, rgba=(0.55, 0.3, 0.2, 1), friction=(0.8, 0.01, 0.001), jitter=(0.03, 0.025), yaw_jitter=0.2, tool=True)
    brush["hold"] = 0.02
    return {"id": "sweep_crumbs", "title": "Sweep the crumbs off the table", "room": room, "spawn": room, "stand": where, "needs": ["brush"], "seconds": 90,
            "props": [brush] + crumbs("tcrumb", n, crumb_center, crumb_half, top, r=0.016, h=0.006),
            "success": {"type": "cleared", "bodies": [f"tcrumb{i}" for i in range(n)], "region": table.region(), "fraction": fraction},
            "plan": {"kind": "sweep", "forearm": True, "top": top, "edge_y": table.center[1] - table.half[1], "crumb_center": list(crumb_center), "crumb_half": list(crumb_half), "hand": "right", "tool": "brush"}}


def strip_sheet(bed: Surface, sheet_vertices: int, where: dict, back_to_y: float, *, fraction: float = 0.9, room: str = "bedroom") -> dict:
    """Pinch the sheet at the foot of the bed with both hands, walk backwards. Off the mattress, wherever it went."""
    top = bed.z
    region = {"center": [bed.center[0], bed.center[1], top + 0.09], "half": [bed.half[0], bed.half[1], 0.12]}
    return {"id": "strip_sheet", "title": "Strip the sheet off the bed", "room": room, "spawn": room, "stand": where, "needs": ["sheet"], "seconds": 60,
            "props": [], "cloth": ["sheet"],
            "success": {"type": "cleared", "bodies": [f"sheet_{k}" for k in range(sheet_vertices)], "region": region, "fraction": fraction},
            "plan": {"kind": "strip", "top": top, "foot_y": bed.center[1] - bed.half[1], "center_x": bed.center[0], "back_to_y": back_to_y}}


def place_one(task_id: str, title: str, body: dict, source: Surface | None, target_region: dict, where: dict, *, drop_z: float, hand: str = "right", walk_to: dict | None = None,
              seconds: int = 60, extra_props: list | None = None, room: str = "other", release_xy=None) -> dict:
    """Pick one thing up, carry it, let go over the target. The shared form of laundry, pillow and rubbish."""
    return {"id": task_id, "title": title, "room": room, "spawn": room, "stand": where, "needs": [body["name"]], "seconds": seconds,
            "props": [body] + (extra_props or []),
            "success": {"type": "moved_to", "bodies": [body["name"]], "region": target_region},
            "plan": {"kind": "place", "items": [body["name"]], "hand": hand, "walk_to": walk_to, "drop_z": drop_z, "release_xy": list(release_xy or target_region["center"][:2]),
                     "source_z": source.z if source else None}}


def laundry_to_basket(table: Surface, basket_center, basket_half, rim: float, where: dict, walk_to: dict, *, hand: str = "right", room: str = "bedroom", extra_props=None) -> dict:
    body = prop("laundry", "box", (0.13, 0.11, 0.045), (table.center[0], table.center[1] - 0.06, table.z + 0.047), mass=0.5, rgba=(0.93, 0.93, 0.97, 1), jitter=(0.08, 0.05), yaw_jitter=0.4, tool=True)
    region = {"center": [basket_center[0], basket_center[1], rim / 2 + 0.02], "half": [basket_half[0], basket_half[1], rim / 2 + 0.02]}
    return place_one("laundry_to_basket", "Put the laundry in the basket", body, table, region, where, drop_z=rim + 0.3, hand=hand, walk_to=walk_to, room=room, extra_props=extra_props)


def pillow_on_bed(table: Surface, bed: Surface, where: dict, walk_to: dict, release_xy, *, hand: str = "left", room: str = "bedroom", extra_props=None) -> dict:
    body = prop("pillow", "box", (0.35, 0.22, 0.06), (table.center[0], table.center[1], table.z + 0.062), mass=0.6, rgba=(0.95, 0.95, 0.98, 1), jitter=(0.08, 0.06), yaw_jitter=0.2, tool=True)
    region = {"center": [bed.center[0], bed.center[1], bed.z + 0.1], "half": [bed.half[0], bed.half[1], 0.15]}
    t = place_one("pillow_on_bed", "Put the pillow on the bed", body, table, region, where, drop_z=bed.z + 0.28, hand=hand, walk_to=walk_to, room=room, extra_props=extra_props, release_xy=release_xy)
    t["plan"]["pickup_z"] = table.z + 0.18
    t["plan"]["lift_z"] = max(bed.z + 0.30, table.z + 0.18)
    t["plan"]["carry_ahead"] = 0.16
    t["plan"]["carry_side"] = 0.10
    t["plan"]["carry_z_rel"] = 0.10
    return t


def rubbish_to_bin(surface: Surface, xy, bin_center, bin_half, rim: float, where: dict, walk_to: dict, *, hand: str = "left", room: str = "kitchen", extra_props=None, release_xy=None) -> dict:
    body = prop("rubbish0", "box", (0.035, 0.03, 0.03), (xy[0], xy[1], surface.z + 0.031), mass=0.05, rgba=(0.8, 0.8, 0.72, 1), jitter=(0.08, 0.05), yaw_jitter=1.0, tool=True)
    region = {"center": [bin_center[0], bin_center[1], rim / 2], "half": [bin_half[0], bin_half[1], rim / 2 + 0.01]}
    bin_prop = open_box("bin", bin_center, bin_half, rim)
    return place_one("rubbish_to_bin", "Take the rubbish to the bin", body, surface, region, where, drop_z=rim + 0.14, hand=hand, walk_to=walk_to, room=room, extra_props=[bin_prop] + (extra_props or []), release_xy=release_xy)


def tidy_to_shelf(table: Surface, shelf: Surface, starts, slots, where: dict, *, hand: str = "left", room: str = "dining", fraction: float = 1.0, extra_props=None) -> dict:
    """Things off the table onto a shelf, one at a time, each to its own place."""
    items = [prop(f"item{i}", "cylinder", (0.038, 0.03), (x, y, table.z + 0.031), mass=0.2, rgba=(0.3 + 0.2 * i, 0.5, 0.75 - 0.2 * i, 1), jitter=(0.035, 0.04), tool=True) for i, (x, y) in enumerate(starts)]
    region = shelf.region(above=0.2)
    return {"id": "tidy_to_shelf", "title": "Tidy the things onto the shelf", "room": room, "spawn": room, "stand": where, "needs": [p["name"] for p in items], "seconds": 90,
            "props": items + (extra_props or []),
            "success": {"type": "placed_in", "bodies": [p["name"] for p in items], "region": region, "fraction": fraction},
            "plan": {"kind": "place", "items": [p["name"] for p in items], "hand": hand, "walk_to": None, "drop_z": shelf.z + 0.16, "lift_z": shelf.z + 0.25, "slots": [list(s) for s in slots], "source_z": table.z}}


class Frame:
    """A task's own coordinates, where the robot faces +y, to a world's: (ax, ay) goes to (ex, ey), and +y to the direction `face`."""

    def __init__(self, ax: float, ay: float, ex: float, ey: float, face: float, dz: float = 0.0):
        self.a, self.e, self.face, self.dz = (float(ax), float(ay)), (float(ex), float(ey)), float(face), float(dz)
        self.theta = self.face - math.pi / 2
        self.c, self.s = math.cos(self.theta), math.sin(self.theta)

    def xy(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.a[0], y - self.a[1]
        return (self.e[0] + self.c * dx - self.s * dy, self.e[1] + self.s * dx + self.c * dy)

    def local(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.e[0], y - self.e[1]
        return (self.a[0] + self.c * dx + self.s * dy, self.a[1] - self.s * dx + self.c * dy)

    def yaw(self, a: float) -> float:
        return a + self.theta

    def to_dict(self) -> dict:
        return {"a": list(self.a), "e": list(self.e), "face": self.face, "dz": self.dz}

    @staticmethod
    def from_dict(d: dict | None) -> "Frame | None":
        return Frame(d["a"][0], d["a"][1], d["e"][0], d["e"][1], d["face"], d.get("dz", 0.0)) if d else None


def _turn_region(region: dict, f: Frame) -> dict:
    """The box, turned, as an axis-aligned box around it: FORMAT.md's regions are axis-aligned, so off a right angle it's a little generous."""
    cx, cy, cz = region["center"]
    hx, hy, hz = region["half"]
    x, y = f.xy(cx, cy)
    c, s = abs(f.c), abs(f.s)
    return {"center": [x, y, cz + f.dz], "half": [c * hx + s * hy, s * hx + c * hy, hz]}


def place_task(task: dict, f: Frame, world_dir=None, prop_dz: dict | None = None) -> dict:
    """A task moved by one rotation and translation. Crumbs are still drawn in their area in the task's own coordinates (TaskMirror maps them), and the player's plan keeps its numbers there too, in plan["frame"]."""
    t = json.loads(json.dumps(task))
    if world_dir is not None:
        t["world_dir"] = str(world_dir)
    st = t["stand"]
    st["x"], st["y"] = f.xy(st["x"], st["y"])
    st["yaw"] = f.yaw(st["yaw"])
    prop_dz = prop_dz or {}
    for p in t["props"]:
        p["pos"][0], p["pos"][1] = f.xy(p["pos"][0], p["pos"][1])
        p["pos"][2] += prop_dz.get(p["name"], f.dz if not p["fixed"] else 0.0)
        p["yaw"] = f.theta
    pl = t["plan"]
    pl["frame"] = f.to_dict()
    if pl.get("source_z") is not None:
        pl["source_z"] += f.dz
    if pl.get("top") is not None:
        pl["top"] += f.dz
    if pl.get("lift_z") is not None:
        pl["lift_z"] += f.dz
    if pl.get("pickup_z") is not None:
        pl["pickup_z"] += f.dz
    if pl.get("release_xy"):
        pl["release_xy"] = list(f.xy(*pl["release_xy"]))
    if pl.get("slots"):
        pl["slots"] = [list(f.xy(*x)) for x in pl["slots"]]
    if pl.get("walk_to"):
        legs = pl["walk_to"] if isinstance(pl["walk_to"], list) else [pl["walk_to"]]
        moved = []
        for w in legs:
            x, y = f.xy(w["x"], w["y"])
            moved.append({"x": x, "y": y, "yaw": f.yaw(w["yaw"])})
        pl["walk_to"] = moved
    t["success"]["region"] = _turn_region(t["success"]["region"], f)
    return t


# What a room kind can hold.
ROOM_TASKS = {"kitchen": ("wipe_counter", "rubbish_to_bin"), "dining": ("sweep_crumbs", "tidy_to_shelf"), "living": ("sweep_crumbs", "tidy_to_shelf"),
              "bedroom": ("strip_sheet", "pillow_on_bed", "laundry_to_basket"), "laundry": ("laundry_to_basket",), "bathroom": ("laundry_to_basket",), "hall": (), "stairs": (), "other": ()}


def for_room(kind: str, anchors: dict) -> tuple[list[dict], str]:
    """Tasks for a room of a world and the props to put in its scene.xml. A task whose anchors aren't there is left out: a room with no counter has no counter to wipe.

    anchors, in the world's coordinates:
      stand                 {"x", "y", "yaw"} about 0.2 m from the working edge, facing it
      facing_yaw            the direction from the stand to the working edge. Given, every "half" below is (along the edge, away from it), so a surface at any angle works. Not given: the robot faces +y and half is (x, y)
      surface               {"center": [x, y, ztop], "half": [..]}: a counter or table in reach of `stand`
      sink_xy               a point on the counter's end the wiped crumbs go over (sink_x, without facing_yaw)
      bed                   surface of the mattress, plus sheet_vertices if the bed has a cloth sheet
      side                  a surface to start things on, beside `stand`
      basket, bin           {"center": [x, y], "half": [..], "rim": z}
      shelf                 a surface to put things on, in reach of `stand`
      walk_to               {"x", "y", "yaw"}: where to carry things to, in reach of the basket, bin or bed
    """
    a = dict(anchors)
    f = None
    if a.get("facing_yaw") is not None:
        st = a["stand"]
        f = Frame(0.0, 0.0, st["x"], st["y"], a["facing_yaw"])

        def here(pt):
            return list(f.local(pt[0], pt[1]))

        for k in ("surface", "side", "bed", "shelf"):
            if a.get(k):
                a[k] = {**a[k], "center": [*here(a[k]["center"]), a[k]["center"][2]]}
        for k in ("basket", "bin"):
            if a.get(k):
                a[k] = {**a[k], "center": here(a[k]["center"])}
        if a.get("sink_xy"):
            a["sink_x"] = here(a["sink_xy"])[0]
        if a.get("walk_to"):
            x, y = f.local(a["walk_to"]["x"], a["walk_to"]["y"])
            a["walk_to"] = {"x": x, "y": y, "yaw": UP + float(a["walk_to"].get("yaw", a["facing_yaw"])) - float(a["facing_yaw"])}
        a["stand"] = {"x": 0.0, "y": 0.0, "yaw": UP}
    out = []
    where = stand(a["stand"]["x"], a["stand"]["y"], a["stand"].get("yaw", 0.0))
    s = Surface(tuple(a["surface"]["center"]), tuple(a["surface"]["half"])) if a.get("surface") else None
    side = Surface(tuple(a["side"]["center"]), tuple(a["side"]["half"])) if a.get("side") else None
    bed = Surface(tuple(a["bed"]["center"]), tuple(a["bed"]["half"])) if a.get("bed") else None
    shelf = Surface(tuple(a["shelf"]["center"]), tuple(a["shelf"]["half"])) if a.get("shelf") else None
    wants = ROOM_TASKS.get(kind, ())
    if "wipe_counter" in wants and s and a.get("sink_x") is not None:
        # measured from the stand and the sink's edge, as on the synthetic counter: crumbs next to the edge, the sponge just across the middle of the robot
        edge_near = s.center[1] - s.half[1]
        c, h = (a["sink_x"] - 0.11, edge_near + 0.08), (0.07, 0.05)
        out.append(wipe_counter(s, a["sink_x"], (a["sink_x"] - 0.27, edge_near + 0.06), c, h, where, room=kind))
    if "sweep_crumbs" in wants and s:
        edge_near = s.center[1] - s.half[1]
        out.append(sweep_crumbs(s, (where["x"] + 0.22, edge_near + 0.08), (0.1, 0.05), (where["x"] + 0.02, edge_near + 0.09), where, room=kind))
    if "rubbish_to_bin" in wants and s and a.get("bin") and a.get("walk_to"):
        b = a["bin"]
        edge_near = s.center[1] - s.half[1]
        out.append(rubbish_to_bin(s, (where["x"] - 0.14, edge_near + 0.12), b["center"], b["half"], b["rim"], where, a["walk_to"], room=kind))
    if "strip_sheet" in wants and bed and a["bed"].get("sheet_vertices"):
        out.append(strip_sheet(bed, a["bed"]["sheet_vertices"], where, a.get("back_to_y", where["y"] - 1.8), room=kind))
    if "pillow_on_bed" in wants and bed and side and a.get("walk_to"):
        out.append(pillow_on_bed(side, bed, where, a["walk_to"], (a["walk_to"]["x"], bed.center[1] - bed.half[1] + 0.14), room=kind))
    if "laundry_to_basket" in wants and side and a.get("basket") and a.get("walk_to"):
        b = a["basket"]
        out.append(laundry_to_basket(side, b["center"], b["half"], b["rim"], where, a["walk_to"], room=kind))
    if "tidy_to_shelf" in wants and s and shelf:
        edge_near = s.center[1] - s.half[1]
        starts = [(where["x"] + 0.3, edge_near + 0.1), (where["x"] + 0.16, edge_near + 0.12)]
        slots = [(where["x"] - 0.1, shelf.center[1] - 0.05), (where["x"], shelf.center[1] - 0.03)]
        out.append(tidy_to_shelf(s, shelf, starts, slots, where, hand="right", room=kind))
    if f is not None:
        out = [place_task(t, f) for t in out]
    for t in out:
        validate_task(t)
    seen, props = set(), []
    for t in out:
        for p in t["props"]:
            if p["name"] not in seen:
                seen.add(p["name"])
                props.append(p)
    return out, props_xml(props)


# ---- the synthetic apartment (sim/household/apartment.py + avp/mac/house.py's LAYOUT) ------------------------------------------------------------

UP = math.pi / 2       # the robot faces +y, the apartment's north


def synthetic_tasks(sheet_vertices: int = 11 * 12) -> list[dict]:
    """The library on the synthetic apartment: generic, safe to send to the PC. Geometry from house.LAYOUT; nothing here comes from a real plan."""
    counter = Surface((4.925, 6.7, 0.90), (0.875, 0.3))          # worktop left of the sink: dishwasher end and the wiped part, x 4.05 .. 5.6
    table = Surface((6.8, 4.8, 0.76), (0.9, 0.45))               # dining table
    bed = Surface((1.7, 5.88, 0.72), (0.8, 1.0))                 # mattress
    ltable = Surface((2.95, 4.02, 0.74), (0.2, 0.2))
    ptable = Surface((0.75, 4.36, 0.72), (0.4, 0.28))
    shelf = Surface((6.5, 4.5, 0.82), (0.2, 0.15))    # a riser on the table, in reach of the same hand as the things to tidy
    fixed_top = lambda name, s: prop(name, "box", (s.half[0], s.half[1], s.z / 2), (s.center[0], s.center[1], s.z / 2), fixed=True, rgba=(0.55, 0.38, 0.24, 1))  # noqa: E731

    # Reach, measured by IK from a standing base (avp/training/README.md): the grasp point goes about 0.40 m ahead of the base, from 0.1 m across the body to 0.35 m out to
    # its own side, at any height from 0.75 to 1.05 m. So the robot stands 0.18 m from a working edge: a station further back has it reaching with nothing left.
    tasks = [
        wipe_counter(counter, 5.6, (5.33, 6.46), (5.49, 6.48), (0.07, 0.05), stand(5.31, 6.27, UP, jitter=(0.03, 0.03))),
        sweep_crumbs(table, (7.02, 4.43), (0.1, 0.05), (6.82, 4.44), stand(6.8, 4.22, UP)),
        strip_sheet(bed, sheet_vertices, stand(1.7, 4.7, UP), 2.75),
        moved(laundry_to_basket(ltable, (2.4, 4.45), (0.25, 0.18), 0.34, stand(2.95, 3.63, UP), [{"x": 2.3, "y": 3.6, "yaw": UP}, {"x": 2.3, "y": 4.1, "yaw": UP}], extra_props=[fixed_top("laundry_table", ltable)]), ["basket"], (0.1, 0.06)),
        pillow_on_bed(ptable, bed, stand(0.62, 3.92, UP), [{"x": 1.7, "y": 3.9, "yaw": UP}, {"x": 1.7, "y": 4.62, "yaw": UP}], (1.75, 5.02), hand="right", extra_props=[fixed_top("pillow_table", ptable)]),
        moved(rubbish_to_bin(counter, (4.96, 6.52), (4.7, 5.85), (0.16, 0.16), 0.5, stand(5.1, 6.27, UP), {"x": 5.1, "y": 5.72, "yaw": UP}, release_xy=(4.74, 5.85)), ["bin"], (0.07, 0.1)),
        # two things: one hand reaches 0.4 m across, at most, standing still. Things, then the riser, within that
        tidy_to_shelf(table, shelf, [(6.9, 4.45), (6.76, 4.47)], [(6.5, 4.45), (6.6, 4.47)], stand(6.6, 4.2, UP), hand="right", extra_props=[fixed_top("shelf", shelf)]),
    ]
    for t in tasks:
        validate_task(t)
    return tasks


def synthetic_by_id() -> dict:
    return {t["id"]: t for t in synthetic_tasks()}


def procedural_task(task_id: str, seed: int, n_layouts: int = 96) -> dict:
    """Diverse synthetic room geometries (heights, compass angles, left/right approaches, 90/180-deg turns)
    so policies learn layout-invariant closed-loop control rather than memorizing one apartment's coordinates."""
    lid = int(seed) % n_layouts
    rng = np.random.default_rng(50_000 + lid * 97 + sum(ord(c) for c in task_id))
    face = float(rng.choice([0.0, UP, math.pi, -UP]))
    ox, oy = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0))
    fixed_top = lambda name, s: prop(name, "box", (s.half[0], s.half[1], s.z / 2), (s.center[0], s.center[1], s.z / 2), fixed=True, rgba=(0.55, 0.38, 0.24, 1))  # noqa: E731

    if task_id == "wipe_counter":
        z = float(rng.uniform(0.86, 0.93))
        hx, hy = float(rng.uniform(0.65, 1.15)), float(rng.uniform(0.22, 0.30))
        sink_x = float(rng.uniform(0.26, 0.32))
        # Stand ~0.14 m off near edge (matching synthetic_tasks 6.40 - 6.27 = 0.13 m) so all 3 wipe lanes stay well inside arm reach.
        counter = Surface((sink_x - hx, hy + 0.14, z), (hx, hy))
        cx = sink_x - 0.11
        cy = 0.14 + 0.07
        sponge_x = cx - 0.16
        t = wipe_counter(counter, sink_x, (sponge_x, cy - 0.02), (cx, cy), (0.07, 0.05), stand(0.0, 0.0, UP, jitter=(0.03, 0.025)), room="kitchen")
        t["props"].append(fixed_top("proc_counter", counter))

    elif task_id == "sweep_crumbs":
        z = float(rng.uniform(0.73, 0.79))
        hx, hy = float(rng.uniform(0.75, 1.05)), float(rng.uniform(0.38, 0.46))
        table = Surface((0.0, hy + 0.13, z), (hx, hy))
        cx = float(rng.uniform(0.18, 0.24))
        bx = cx - 0.20
        t = sweep_crumbs(table, (cx, 0.21), (0.10, 0.05), (bx, 0.22), stand(0.0, 0.0, UP, jitter=(0.04, 0.025)), room="dining")
        t["props"].append(fixed_top("proc_table", table))

    elif task_id == "rubbish_to_bin":
        z = float(rng.uniform(0.85, 0.93))
        hx, hy = float(rng.uniform(0.65, 1.15)), float(rng.uniform(0.22, 0.30))
        counter = Surface((0.0, hy + 0.14, z), (hx, hy))
        rim = float(rng.uniform(0.42, 0.52))
        mode = int(rng.integers(0, 3))
        if mode == 0:
            bc = (-float(rng.uniform(0.36, 0.42)), -float(rng.uniform(0.40, 0.56)))
            walk = [{"x": 0.0, "y": bc[1] - 0.12, "yaw": UP}]
            rel_xy = (bc[0] + 0.03, bc[1])
        elif mode == 1:
            bx = -float(rng.uniform(0.65, 1.05))
            by = -float(rng.uniform(0.48, 0.85))
            bc = (bx, by)
            walk = [{"x": 0.0, "y": -0.35, "yaw": math.pi}, {"x": bx + 0.36, "y": by, "yaw": math.pi}]
            rel_xy = bc
        else:
            bx = float(rng.uniform(-0.35, 0.25))
            by = -float(rng.uniform(0.80, 1.20))
            bc = (bx, by)
            walk = [{"x": bx, "y": -0.35, "yaw": -UP}, {"x": bx, "y": by + 0.36, "yaw": -UP}]
            rel_xy = bc
        rx = float(rng.uniform(-0.16, -0.08))
        t = rubbish_to_bin(counter, (rx, 0.25), bc, (0.16, 0.16), rim, stand(0.0, 0.0, UP), walk, room="kitchen",
                           extra_props=[fixed_top("proc_counter", counter)], release_xy=rel_xy)

    elif task_id == "laundry_to_basket":
        tz = float(rng.uniform(0.70, 0.77))
        ltable = Surface((0.0, 0.39, tz), (0.20, 0.20))
        rim = float(rng.uniform(0.31, 0.36))
        mode = int(rng.integers(0, 4))
        if mode == 0:
            side_s = float(rng.choice([-1.0, 1.0]))
            bx = side_s * float(rng.uniform(0.58, 0.85))
            by = float(rng.uniform(0.72, 1.05))
            walk = [{"x": bx, "y": -0.05, "yaw": UP}, {"x": bx, "y": by - 0.35, "yaw": UP}]
        elif mode == 1:
            bx = float(rng.uniform(-0.65, 0.65))
            by = -float(rng.uniform(0.85, 1.45))
            walk = [{"x": bx, "y": -0.35, "yaw": -UP}, {"x": bx, "y": by + 0.35, "yaw": -UP}]
        elif mode == 2:
            side_s = float(rng.choice([-1.0, 1.0]))
            bx = side_s * float(rng.uniform(0.85, 1.35))
            by = float(rng.uniform(-0.50, 0.30))
            wx = bx - side_s * 0.37
            at_yaw = 0.0 if side_s > 0 else math.pi
            walk = [{"x": 0.0, "y": -0.28, "yaw": at_yaw}, {"x": wx, "y": by, "yaw": at_yaw}]
        else:
            side_s = float(rng.choice([-1.0, 1.0]))
            bx = side_s * float(rng.uniform(0.62, 1.05))
            by = float(rng.uniform(0.35, 0.75))
            walk = [{"x": bx, "y": -0.15, "yaw": UP}, {"x": bx, "y": by - 0.35, "yaw": UP}]
        basket = open_box("basket", (bx, by), (0.25, 0.18), rim)
        t = laundry_to_basket(ltable, (bx, by), (0.25, 0.18), rim, stand(0.0, 0.0, UP), walk, hand="right", room="bedroom",
                              extra_props=[basket, fixed_top("laundry_table", ltable)])

    elif task_id == "pillow_on_bed":
        tz = float(rng.uniform(0.68, 0.75))
        bz = float(rng.uniform(0.50, 0.74))
        # Match chores.place_pillow: table 0.44 m straight ahead (with light lateral jitter), bed in all 4 directions & heights!
        tx = float(rng.uniform(-0.04, 0.12))
        ptable = Surface((tx, 0.44, tz), (0.38, 0.26))
        bhx, bhy = float(rng.uniform(0.80, 0.98)), float(rng.uniform(0.95, 1.06))
        mode = int(rng.integers(0, 4))
        if mode == 0:
            side_s = float(rng.choice([-1.0, 1.0]))
            bcx = side_s * float(rng.uniform(1.05, 1.35))
            bcy = float(rng.uniform(1.55, 1.95))
            bed = Surface((bcx, bcy, bz), (bhx, bhy))
            walk = [{"x": bcx, "y": -0.05, "yaw": UP}, {"x": bcx, "y": bcy - bhy - 0.25, "yaw": UP}]
            rel = (bcx, bcy - bhy + 0.24)
        elif mode == 1:
            bcx = float(rng.uniform(1.55, 2.15))
            bcy = float(rng.uniform(-0.35, 0.35))
            bed = Surface((bcx, bcy, bz), (bhy, bhx))
            slide = float(rng.uniform(-0.25, 0.25))
            walk = [{"x": 0.0, "y": -0.28, "yaw": 0.0}, {"x": bcx - bhy - 0.25, "y": bcy + slide, "yaw": 0.0}]
            rel = (bcx - bhy + 0.24, bcy + slide)
        elif mode == 2:
            bcx = -float(rng.uniform(1.55, 2.15))
            bcy = float(rng.uniform(-0.35, 0.35))
            bed = Surface((bcx, bcy, bz), (bhy, bhx))
            slide = float(rng.uniform(-0.25, 0.25))
            walk = [{"x": 0.0, "y": -0.28, "yaw": math.pi}, {"x": bcx + bhy + 0.25, "y": bcy + slide, "yaw": math.pi}]
            rel = (bcx + bhy - 0.24, bcy + slide)
        else:
            bcx = float(rng.uniform(-0.55, 0.55))
            bcy = -float(rng.uniform(1.65, 2.10))
            bed = Surface((bcx, bcy, bz), (bhx, bhy))
            walk = [{"x": bcx, "y": -0.32, "yaw": -UP}, {"x": bcx, "y": bcy + bhy + 0.25, "yaw": -UP}]
            rel = (bcx, bcy + bhy - 0.24)
        t = pillow_on_bed(ptable, bed, stand(0.0, 0.0, UP), walk, rel, hand="right", room="bedroom",
                          extra_props=[fixed_top("pillow_table", ptable), fixed_top("proc_bed", bed)])

    elif task_id == "tidy_to_shelf":
        tz = float(rng.uniform(0.73, 0.80))
        sz = tz + float(rng.uniform(0.05, 0.09))
        table = Surface((0.15, 0.58, tz), (0.85, 0.42))
        shelf = Surface((-0.10, 0.30, sz), (0.20, 0.15))
        starts = [(0.30, 0.25), (0.16, 0.27)]
        slots = [(-0.10, 0.25), (0.0, 0.27)]
        t = tidy_to_shelf(table, shelf, starts, slots, stand(0.0, 0.0, UP, jitter=(0.04, 0.025)), hand="right", room="dining",
                          extra_props=[fixed_top("proc_table", table), fixed_top("shelf", shelf)])

    else:
        return synthetic_by_id()[task_id]

    f = Frame(0.0, 0.0, ox, oy, face)
    placed = place_task(t, f)
    placed["layout_id"] = f"proc_{task_id}_{lid:03d}"
    validate_task(placed)
    return placed


# ---- fixtures for the Swift port -------------------------------------------------------------------------------------------------------

REGION = {"center": [1.0, 2.0, 1.0], "half": [0.5, 0.5, 0.25]}


def fixture_cases() -> list[dict]:
    """Hand-built states with their answers: every rule, both sides of every number."""
    def body(pos, speed=0.0, held=False):
        return {"pos": list(pos), "speed": speed, "held": held}
    inx, out = [1.0, 2.0, 1.0], [3.0, 2.0, 1.0]
    corner = [1.5, 2.5, 1.25]        # exactly on the boundary: inside
    below = [1.0, 2.0, 0.74]         # fallen off below: outside
    cases = []

    def case(name, success, bodies, ok, counted, need):
        cases.append({"name": name, "success": success, "bodies": bodies, "pass": ok, "counted": counted, "needed": need, "total": len(next_bodies(success))})

    def next_bodies(s):
        return success_bodies(s)

    a = lambda names, kind="placed_in", frac=1.0: {"type": kind, "bodies": names, "region": REGION, "fraction": frac}  # noqa: E731
    case("cleared: all out", a(["a", "b"], "cleared"), {"a": body(out), "b": body(below)}, True, 2, 2)
    case("cleared: one still in", a(["a", "b"], "cleared"), {"a": body(out), "b": body(inx)}, False, 1, 2)
    case("cleared: boundary is inside", a(["a"], "cleared"), {"a": body(corner)}, False, 0, 1)
    case("cleared: a held body has not left", a(["a"], "cleared"), {"a": body(out, held=True)}, False, 0, 1)
    case("cleared: moving doesn't matter", a(["a"], "cleared"), {"a": body(out, speed=3.0)}, True, 1, 1)
    case("cleared: fraction 0.75 of 8 needs 6", a([f"c{i}" for i in range(8)], "cleared", 0.75),
         {f"c{i}": body(out if i < 6 else inx) for i in range(8)}, True, 6, 6)
    case("cleared: fraction 0.75 of 8, 5 is short", a([f"c{i}" for i in range(8)], "cleared", 0.75),
         {f"c{i}": body(out if i < 5 else inx) for i in range(8)}, False, 5, 6)
    case("cleared: fraction 0.7 of 3 needs 3 (ceil)", a(["a", "b", "c"], "cleared", 0.7), {"a": body(out), "b": body(out), "c": body(inx)}, False, 2, 3)
    case("cleared: exact product doesn't round up (0.1 x 30 = 3)", a([f"c{i}" for i in range(30)], "cleared", 0.1),
         {f"c{i}": body(out if i < 3 else inx) for i in range(30)}, True, 3, 3)
    case("placed_in: inside, still", a(["a"]), {"a": body(inx)}, True, 1, 1)
    case("placed_in: on the boundary", a(["a"]), {"a": body(corner)}, True, 1, 1)
    case("placed_in: outside", a(["a"]), {"a": body(out)}, False, 0, 1)
    case("placed_in: speed just under the limit", a(["a"]), {"a": body(inx, speed=0.0499)}, True, 1, 1)
    case("placed_in: speed at the limit is moving", a(["a"]), {"a": body(inx, speed=0.05)}, False, 0, 1)
    case("placed_in: held in the air over it", a(["a"]), {"a": body(inx, held=True)}, False, 0, 1)
    case("placed_in: fraction, one of two", a(["a", "b"], "placed_in", 0.5), {"a": body(inx), "b": body(out)}, True, 1, 1)
    case("moved_to: inside, still", a(["a"], "moved_to"), {"a": body(inx)}, True, 1, 1)
    case("moved_to: still falling", a(["a"], "moved_to"), {"a": body(inx, speed=1.0)}, False, 0, 1)
    case("covered: moving and held vertices still count", a(["a", "b"], "covered"), {"a": body(inx, speed=2.0, held=True), "b": body(inx)}, True, 2, 2)
    case("covered: half of them, fraction 0.5", a(["a", "b"], "covered", 0.5), {"a": body(inx), "b": body(out)}, True, 1, 1)
    case("covered: too few", a(["a", "b", "c"], "covered", 0.9), {"a": body(inx), "b": body(inx), "c": body(out)}, False, 2, 3)
    both = {"type": "all", "of": [a(["a"], "cleared"), a(["b"], "placed_in")]}
    case("all: both", both, {"a": body(out), "b": body(inx)}, True, 2, 2)
    case("all: one fails", both, {"a": body(inx), "b": body(inx)}, False, 1, 2)
    return cases


def write_fixtures(path: Path | None = None) -> Path:
    path = path or HERE / "fixtures/checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"about": "State -> answer for the task checks, avp/training/tasks.py. Port them to Swift and run these.",
           "rest_speed": REST_SPEED, "success_hold_s": SUCCESS_HOLD_S, "fallen_z": FALLEN_Z, "cases": fixture_cases()}
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return path


if __name__ == "__main__":
    print(write_fixtures())
    for t in synthetic_tasks():
        print(t["id"], t["success"]["type"], t["seconds"], "s")
