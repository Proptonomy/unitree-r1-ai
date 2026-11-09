"""Movable cleaning things placed by room, and the chores defined on them from physics state only (FORMAT.md). The agent's training side owns what the chores mean; this file places them.
"""

from __future__ import annotations

import math
import sys

import deps

deps.ready()

import numpy as np  # noqa: E402

import furnish as F  # noqa: E402
import mesh as M  # noqa: E402
import physics as Y  # noqa: E402
import pieces as P  # noqa: E402
import shell as S  # noqa: E402

CRUMBS = 10
DIRT = 8
STAND_GAP = 0.18         # m from a working edge: what the task library's reach was measured at (avp/training/README.md)
WALK_TO_GAP = 0.5        # m from what's carried to
STAND_CLEAR = 0.1        # m of floor round a chore's stand, as avp/training/world_eval.py asks
BASKET_CLEAR = 0.85     # m from any spawn: the robot's forearms and the basket's half width
ROBOT_REACH_EDGE = 0.32     # m in from a counter's front edge: the G1's arm, 0.39 m from a shoulder that can't lean over much


def _nearest_spawn(spawns: list[dict], x: float, y: float) -> dict | None:
    return min(spawns, key=lambda s: (s["x"] - x) ** 2 + (s["y"] - y) ** 2) if spawns else None


def _station(grid, spawns: list[dict], at: np.ndarray, normal: np.ndarray, stand_off: float, room_id: str, sid: str) -> dict | None:
    """A spawn where the robot stands facing something: the nearest free cell to a point in front of it. Needed because a chore's first frame shouldn't be a walk."""
    want = at + normal * stand_off
    dist = np.hypot(grid.X - want[0], grid.Y - want[1])
    dist[grid.clear <= 0.27] = 99
    i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
    if dist[i, j] > 0.5:
        return None
    x, y = float(grid.X[i, j]), float(grid.Y[i, j])
    return {"id": sid, "label": sid.replace("_", " ").capitalize(), "x": round(x, 3), "y": round(y, 3), "yaw": round(math.atan2(at[1] - y, at[0] - x), 3)}


def plan_tasks(shell: S.Shell, furn: F.Furnisher, grid, spawns: list[dict]) -> tuple[list[Y.Movable], list[dict], list[str]]:
    movables: list[Y.Movable] = []
    tasks: list[dict] = []
    notes: list[str] = []
    rng = np.random.default_rng(3)
    counters = sorted([s for s in furn.surfaces if s.kind == "counter" and s.width >= 0.5], key=lambda s: -s.width)
    if counters:
        s = counters[0]
        front_edge = s.depth / 2
        # the crumbs: on the worktop's far end from the sink side, within reach of the front edge
        lo, hi = s.free_span()
        mid = (lo + hi) / 2
        half = max(min((hi - lo) / 2 - 0.06, 0.45), 0.08)
        xs = rng.uniform(mid - half, mid + half, CRUMBS)
        ys = rng.uniform(front_edge - ROBOT_REACH_EDGE, front_edge - 0.06, CRUMBS)
        crumbs = []
        for i in range(CRUMBS):
            p = s.frame.point((xs[i], ys[i], s.z + Y.CRUMB[1] + 0.001))
            name = f"crumb{i}"
            crumbs.append(name)
            movables.append(Y.Movable(name, "cylinder", Y.CRUMB, tuple(p), 0.002, (0.25, 0.2, 0.12, 1)))
        sponge_at = s.frame.point((float(np.clip(mid + half + 0.04, lo + 0.08, hi - 0.08)), front_edge - 0.16, s.z + 0.022))      # still on the free stretch: beyond it may be the sink
        movables.append(Y.Movable("sponge", "box", Y.TOOLS["sponge"], tuple(sponge_at), 0.04, (0.95, 0.8, 0.2, 1), (1.2, 0.01, 0.001), hold=True))
        centre = s.frame.point((mid, front_edge - ROBOT_REACH_EDGE / 2, s.z + 0.05))
        normal = s.frame.R[:2, 1]
        spawn = _station(grid, spawns, np.array(s.frame.point((mid, 0, 0))[:2]), normal, s.depth / 2 + 0.36, s.room.id, "counter")
        if spawn:
            spawns.append(spawn)
        tasks.append({"id": "wipe_counter", "title": "Wipe the kitchen counter", "room": s.room.id, "spawn": spawn["id"] if spawn else s.room.id, "needs": ["sponge"], "seconds": 120,
                      "success": {"type": "cleared", "bodies": crumbs, "region": {"center": [round(float(v), 3) for v in centre], "half": [round(float(half) + 0.04, 3), round(ROBOT_REACH_EDGE, 3), 0.06]}, "fraction": 0.8}})
    # floor dirt in the hall or the living room: a broom-free chore, nudged out of a patch of floor
    floor_rooms = [r for r in shell.rooms if r.label and r.kind in ("hall", "living", "dining", "kitchen", "other")]
    if floor_rooms:
        r = max(floor_rooms, key=lambda q: q.interior.area)
        free = np.argwhere((grid.clear > 0.35) & _in_room(grid, r))
        if len(free) > DIRT:
            picks = free[rng.choice(len(free), 1)[0]]
            cx, cy = grid.X[tuple(picks)], grid.Y[tuple(picks)]
            names = []
            for i in range(DIRT):
                x, y = cx + rng.uniform(-0.25, 0.25), cy + rng.uniform(-0.25, 0.25)
                if grid.at(x, y) > 0.05:
                    names.append(f"dirt{i}")
                    movables.append(Y.Movable(f"dirt{i}", "cylinder", Y.DIRT, (x, y, Y.DIRT[1] + 0.001), 0.002, (0.25, 0.2, 0.12, 1)))
            if names:
                sp = _nearest_spawn([s for s in spawns if s["id"] == r.id] or spawns, cx, cy)
                tasks.append({"id": "sweep_floor", "title": "Sweep the crumbs off the floor", "room": r.id, "spawn": sp["id"] if sp else r.id, "needs": [], "seconds": 90,
                              "success": {"type": "cleared", "bodies": names, "region": {"center": [round(float(cx), 3), round(float(cy), 3), 0.02], "half": [0.32, 0.32, 0.03]}, "fraction": 0.8}})
    beds = sorted(furn.beds, key=lambda p: -p.width)
    basket_room = None
    if beds:
        b = beds[0]
        hx = b.width / 2
        pillow_at = b.frame.point((0.0, b.depth / 2 - 0.4, 0.52 + 0.09))
        movables.append(Y.Movable("pillow", "box", Y.TOOLS["pillow"], tuple(pillow_at), 0.6, (0.95, 0.95, 0.98, 1)))
        head = b.frame.point((0, -b.depth / 2 + 0.34, 0.65))
        normal = b.frame.R[:2, 1]
        spawn = _station(grid, spawns, np.array(pillow_at[:2]), normal, 0.75, b.room.id, "bed")
        if spawn is None:
            spawn = _station(grid, spawns, np.array(pillow_at[:2]), b.frame.R[:2, 0], hx + 0.42, b.room.id, "bed")
        if spawn:
            spawns.append(spawn)
        tasks.append({"id": "pillow_on_bed", "title": "Put the pillow back at the head of the bed", "room": b.room.id, "spawn": spawn["id"] if spawn else b.room.id, "needs": ["pillow"], "seconds": 90,
                      "success": {"type": "moved_to", "bodies": ["pillow"], "region": {"center": [round(float(v), 3) for v in head], "half": [round(hx, 3), 0.36, 0.2]}, "fraction": 1.0}})
        basket_room = b.room
    laundry_room = next((r for r in shell.rooms if r.kind == "laundry" and r.label), None) or basket_room
    if laundry_room is not None:
        at = _basket_place(grid, laundry_room, spawns)
        if at is not None:
            furn.basket = at, laundry_room
            frame = P.Frame(at[0], at[1], 0.0)
            furn.boxes += _basket_boxes(frame)
            laundry_from = _laundry_place(grid, furn, laundry_room, at)
            movables.append(Y.Movable("laundry", "box", Y.TOOLS["laundry"], (laundry_from[0], laundry_from[1], laundry_from[2] + 0.05), 0.5, (0.93, 0.93, 0.97, 1)))
            sp = _nearest_spawn([s for s in spawns if s["id"] == laundry_room.id] or spawns, at[0], at[1])
            tasks.append({"id": "laundry_to_basket", "title": "Put the laundry in the basket", "room": laundry_room.id, "spawn": sp["id"] if sp else laundry_room.id, "needs": ["laundry"], "seconds": 90,
                          "success": {"type": "placed_in", "bodies": ["laundry"], "region": {"center": [round(at[0], 3), round(at[1], 3), 0.2], "half": [0.25, 0.18, 0.2]}, "fraction": 1.0}})
    if not tasks:
        notes.append("no chores: nothing in the plan to do them on")
    return movables, tasks, notes


def anchors(shell: S.Shell, furn: F.Furnisher, grid, spawns: list[dict]) -> dict:
    """Per room, avp/training/tasks.py for_room's vocabulary: what's where, so the task library can place its chores. `facing_yaw` is the direction from `stand` to the working edge; every `half` is (along that edge, away from it)."""
    def stand_at(s: F.Surface, along: float = 0.0, gap: float = STAND_GAP) -> dict:
        n = s.frame.R[:2, 1]
        u = s.frame.R[:2, 0]
        p = s.frame.t[:2] + u * along + n * (s.depth / 2 + gap)
        return {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "yaw": round(float(math.atan2(-n[1], -n[0])), 3)}

    def best_side(s: F.Surface, gap: float = STAND_GAP) -> dict | None:
        """A table's chairs are round it: whichever side has the most floor. Nothing, if the robot can't stand at any."""
        best, clear = None, STAND_CLEAR
        u, n = s.frame.R[:2, 0], s.frame.R[:2, 1]
        for out, half, along in ((n, s.depth / 2, u), (-n, s.depth / 2, u), (u, s.width / 2, n), (-u, s.width / 2, n)):
            for slide in (0.0, -0.25, 0.25):
                p = s.frame.t[:2] + out * (half + gap) + along * slide
                c = grid.at(float(p[0]), float(p[1]))
                if c > clear:
                    clear = c
                    best = {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "yaw": round(float(math.atan2(-out[1], -out[0])), 3)}
        return best

    def top(s: F.Surface, facing: float) -> dict:
        ahead = np.array([math.cos(facing), math.sin(facing)])
        side = np.array([ahead[1], -ahead[0]])
        half = [abs(s.frame.R[:2, 0] @ d) * s.width / 2 + abs(s.frame.R[:2, 1] @ d) * s.depth / 2 for d in (side, ahead)]
        return {"center": [round(float(s.frame.t[0]), 3), round(float(s.frame.t[1]), 3), round(float(s.z), 3)], "half": [round(float(v), 3) for v in half]}

    def near(x: float, y: float, dist: float = WALK_TO_GAP) -> dict | None:
        """A free cell about a reach from a point, facing it."""
        d = np.abs(np.hypot(grid.X - x, grid.Y - y) - dist)
        d[grid.clear <= 0.27] = 9
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        if d[i, j] > 0.2:
            return None
        px, py = float(grid.X[i, j]), float(grid.Y[i, j])
        return {"x": round(px, 3), "y": round(py, 3), "yaw": round(math.atan2(y - py, x - px), 3)}

    out: dict[str, dict] = {}
    basket = getattr(furn, "basket", None)
    for r in shell.rooms:
        if not r.label:
            continue
        here = [s for s in furn.surfaces if s.room is r]
        counters = sorted([s for s in here if s.kind == "counter" and s.width >= 0.7], key=lambda s: -s.width)
        tables = sorted([s for s in here if s.kind == "table" and s.z > 0.6 and not s.round], key=lambda s: -s.width * s.depth)      # a round table's edge isn't where a square library task thinks it is
        sides = [s for s in here if s.kind in ("sideboard", "table") and s.z > 0.5 and not s.round]
        beds = [s for s in here if s.kind == "bed"]
        a: dict = {"kind": r.kind}
        counters = [c for c in counters if grid.at(*(c.frame.t[:2] + c.frame.R[:2, 1] * (c.depth / 2 + STAND_GAP))) > STAND_CLEAR or c.width > 1.2]
        main = (counters or tables or beds or sides or [None])[0]
        if main is None:
            s = next((q for q in spawns if q["id"] == r.id), None)
            if s:
                a["stand"] = {"x": s["x"], "y": s["y"], "yaw": s["yaw"]}
            out[r.id] = a
            continue
        if counters:
            # the wiped crumbs go off the far edge of the sink, with the worktop on the robot's left of it. Robot's right is the frame's -x: so what's wiped lies towards +x of the edge
            c = counters[0]
            has_room = c.busy and c.width / 2 - c.busy[0][1] >= 0.45
            edge = c.busy[0][1] if has_room else 0.0
            if c.busy:
                x0, x1 = c.busy[0]
                a["sink_basin"] = {"center": [round(float(v), 3) for v in c.frame.point(((x0 + x1) / 2, 0, 0))[:2]], "half_along": round((x1 - x0) / 2, 3), "yaw": round(float(c.frame.yaw), 3)}
            if has_room:        # no sink with room beside it: the library has nothing to wipe into, and chores.py's own stays
                a["sink_xy"] = [round(float(v), 3) for v in c.frame.point((edge, 0, 0))[:2]]
            a["stand"] = stand_at(c, edge + 0.29 if has_room else 0.0)
        else:
            a["stand"] = best_side(main) or (stand_at(main) if main.kind == "bed" else None)
            if a["stand"] is None:      # chairs on every side: no chore at this table
                del a["stand"]
                out[r.id] = a
                continue
        facing = a["stand"]["yaw"]
        a["facing_yaw"] = facing
        if counters or tables:
            a["surface"] = top((counters or tables)[0], facing)
        if beds:
            a["bed"] = top(beds[0], facing)
        others = [s for s in sides if s is not (counters or tables or [None])[0]]
        if others:
            a["side"] = top(others[0], facing)
        if len(tables) > 1:
            a["shelf"] = top(tables[1], facing)
        target = None
        if basket and basket[1] is r:
            (x, y), _ = basket
            a["basket"] = {"center": [round(x, 3), round(y, 3)], "half": [0.25, 0.18], "rim": 0.34}
            target = (x, y)
        elif beds:
            target = tuple(beds[0].frame.point((0, beds[0].depth / 2 - 0.3, 0))[:2])
        if counters:
            bin_at = _basket_place(grid, r, spawns)
            if bin_at is not None:
                a["bin"] = {"center": [round(bin_at[0], 3), round(bin_at[1], 3)], "half": [0.16, 0.16], "rim": 0.5}
                target = bin_at
        if target is not None:
            w = near(*target)
            if w:
                a["walk_to"] = w
        out[r.id] = a
    return out


def _fits(task: dict, a: dict, placed: list[dict]) -> bool:
    """What the library starts a chore with has to fit where it says, and not be where something else is: one side table is all a bedroom may have, and it would be asked to hold both a pillow and the laundry."""
    basin = a.get("sink_basin")
    for p in task["props"]:
        if p["fixed"] or p["kind"] != "box":
            continue
        if basin:       # nothing starts over the sink's hole, or it starts in the sink
            along = np.array([math.cos(basin["yaw"]), math.sin(basin["yaw"])])
            off = np.array(p["pos"][:2]) - np.array(basin["center"])
            if abs(off @ along) < basin["half_along"] + max(p["half"][:2]) and abs(off @ np.array([-along[1], along[0]])) < 0.3 and p["name"] != "sponge":
                return False
        if p["name"] in ("pillow", "laundry") and a.get("side"):
            hw, hd = a["side"]["half"]
            if p["half"][0] > hw or p["half"][1] > hd - 0.02:
                return False
        for q in placed:
            if q["name"] == p["name"]:
                continue
            reach = np.array(p["half"][:2]) + (np.array(q["half"][:2]) if q["kind"] == "box" else q["half"][0])
            if (np.abs(np.array(p["pos"][:2]) - np.array(q["pos"][:2])) < reach).all() and abs(p["pos"][2] - q["pos"][2]) < 0.3:
                return False
    return True


def from_library(anchors_by_room: dict, tasks: list[dict], movables: list[Y.Movable], furn: F.Furnisher, vis) -> tuple[list[dict], list[Y.Movable], list[str]]:
    """The chores of avp/training/tasks.py where a room's anchors allow them, with their props built into the world. What it can't place stays as chores.py placed it."""
    root = str(deps.ROOT / "avp/training")
    if root not in sys.path:
        sys.path.insert(0, root)
    import tasks as Library

    notes, got, placed = [], {}, []
    for room, a in anchors_by_room.items():
        if not a.get("stand"):
            continue
        kind = a["kind"]
        chosen = {k: v for k, v in a.items() if k != "kind"}
        try:
            made, _ = Library.for_room(kind, chosen)
        except Exception as e:      # noqa: BLE001 - the library's shape can change under us: a world still builds, and says so
            notes.append(f"the task library refused {room}: {e}")
            continue
        for t in made:
            if t["id"] in got or not _fits(t, a, placed):
                continue
            t["room"] = room
            got[t["id"]] = t
            placed += [p for p in t["props"] if not p["fixed"]]
    if not got:
        return tasks, movables, notes
    taken_bodies = {n for t in got.values() for n in Library.success_bodies(t["success"])} | {p["name"] for t in got.values() for p in t["props"]}
    keep_tasks = [t for t in tasks if t["id"] not in got and not (set(Library.success_bodies(t["success"])) & taken_bodies)]
    keep_moving = [m for m in movables if m.name not in taken_bodies and not (m.name.startswith("crumb") and any(n.startswith("crumb") for n in taken_bodies))]
    used = {n for t in keep_tasks for n in Library.success_bodies(t["success"])}
    keep_moving = [m for m in keep_moving if m.name in used or m.grippable and m.name not in taken_bodies]
    seen = {m.name for m in keep_moving}
    for t in got.values():
        for p in t["props"]:
            if p["name"] in seen:
                continue
            seen.add(p["name"])
            if p["fixed"]:
                x, y = p["pos"][:2]
                furn.boxes += [P.Box(f"{p['name']}_{part}", (x + c[0], y + c[1], c[2]), tuple(h), 0.0, "basket") for part, c, h in p.get("parts", [])]
                fixed = P.mat(vis, "steel" if p["name"] == "bin" else "basket")
                for part, c, h in p.get("parts", []):
                    fixed.add(M.box(h, (x + c[0], y + c[1], c[2])))
                continue
            shape = p["kind"]
            size = tuple(p["half"]) if shape == "box" else (p["half"][0], p["half"][1])
            keep_moving.append(Y.Movable(p["name"], shape, size, tuple(p["pos"]), p["mass"], tuple(p["rgba"]), tuple(p["friction"]), hold=p["name"] == "sponge", tool=bool(p.get("tool"))))
    return keep_tasks + list(got.values()), keep_moving, notes


def _in_room(grid, room: S.Room) -> np.ndarray:
    import shapely
    return shapely.contains_xy(room.poly, grid.X.ravel(), grid.Y.ravel()).reshape(grid.shape)


def _basket_place(grid, room: S.Room, spawns: list[dict]) -> tuple[float, float] | None:
    """A free spot beside a wall: little clearance on one side, enough for the basket and a person's feet, and not where the robot starts."""
    inside = _in_room(grid, room)
    away = np.ones(grid.shape, bool)
    for s in spawns:
        away &= np.hypot(grid.X - s["x"], grid.Y - s["y"]) > BASKET_CLEAR
    ok = inside & away & (grid.clear > 0.28) & (grid.clear < 0.5)
    if not ok.any():
        ok = inside & away & (grid.clear > 0.28)
    if not ok.any():
        return None
    cells = np.argwhere(ok)
    c = np.array(room.interior.centroid.coords[0])
    d = np.hypot(grid.X[ok] - c[0], grid.Y[ok] - c[1])
    i, j = cells[int(np.argmin(d))]
    return float(grid.X[i, j]), float(grid.Y[i, j])


def _laundry_place(grid, furn: F.Furnisher, room: S.Room, basket) -> tuple[float, float, float]:
    """On something in the room at a height the robot reaches, otherwise on the floor beside the basket."""
    around = [s for s in furn.surfaces if s.room is room and s.kind in ("table", "sideboard", "bed") and s.z > 0.4]
    if around:
        s = min(around, key=lambda q: np.hypot(q.frame.t[0] - basket[0], q.frame.t[1] - basket[1]))
        p = s.frame.point((0, s.depth / 2 - 0.2, s.z))
        return float(p[0]), float(p[1]), float(s.z)
    # on the floor by the basket, where there's floor
    dist = np.abs(np.hypot(grid.X - basket[0], grid.Y - basket[1]) - 0.5)
    dist[grid.clear <= 0.16] = 9
    i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
    return float(grid.X[i, j]), float(grid.Y[i, j]), 0.0


def _basket_boxes(f: P.Frame) -> list[P.Box]:
    out = []
    for nm, c, h in [("bk_floor", (0, 0, 0.01), (0.25, 0.18, 0.01)), ("bk_w", (-0.24, 0, 0.17), (0.01, 0.18, 0.17)), ("bk_e", (0.24, 0, 0.17), (0.01, 0.18, 0.17)),
                     ("bk_s", (0, -0.17, 0.17), (0.25, 0.01, 0.17)), ("bk_n", (0, 0.17, 0.17), (0.25, 0.01, 0.17))]:
        out.append(P.Box(nm, tuple(f.point(c)), h, f.yaw, "basket"))
    return out


def draw_props(vis: M.Visual, shell: S.Shell, furn: F.Furnisher, movables: list[Y.Movable]):
    """Movables in their starting place, kind "prop": the static viewer shows them there, the live app draws them from the simulation by name."""
    for m in movables:
        group = "crumbs" if m.name.startswith(("crumb", "dirt")) else m.name
        b = vis.material(group, "prop", list(m.rgba), 0.8)
        if m.shape == "cylinder":
            b.add(M.moved(M.cylinder(m.size[0], -m.size[1], m.size[1], 10), t=m.pos))
        elif m.name == "pillow":
            b.add(M.moved(M.pillow(tuple(m.size[:2]) + (m.size[2] + 0.02,)), t=m.pos))
        else:
            b.add(M.box(m.size, m.pos))
    at = getattr(furn, "basket", None)
    if at:
        (x, y), _ = at
        f = P.Frame(x, y, 0.0)
        bk = P.mat(vis, "basket")
        bk.add(f.m(M.z_box(0.25, 0.18, 0.0, 0.02)))
        for sx in (-1, 1):
            bk.add(f.m(M.z_box(0.01, 0.18, 0.0, 0.34, sx * 0.24, 0)))
        for sy in (-1, 1):
            bk.add(f.m(M.z_box(0.25, 0.01, 0.0, 0.34, 0, sy * 0.17)))
