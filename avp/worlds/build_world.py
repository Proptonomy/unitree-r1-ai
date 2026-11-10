"""A floor plan on this machine (sources.json) as a world package (FORMAT.md) in ~/.cache/r1ai/avp_worlds/<id>/.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/worlds/build_world.py <id> [<id> ...]
    ... --no-physics      skip the robot model and the stand test: for looking at it
    ... --all             every world in sources.json with a DXF
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import deps  # noqa: E402

deps.ready()

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import Point  # noqa: E402

import furnish as F  # noqa: E402
import mesh as M  # noqa: E402
import outside  # noqa: E402
import pieces as P  # noqa: E402
import physics as Y  # noqa: E402
import plan_dxf  # noqa: E402
import shell as S  # noqa: E402
import chores as T  # noqa: E402

CELL = 0.03             # m: the plan's raster, for what's free to stand on
ROBOT_R = 0.27          # the G1 from above with its arms at its sides: 0.45 m across the shoulders, plus its elbows and a margin
ROBOT_TALL = 1.32       # m
EYE = 1.6
SPAWN_EVERY_M2 = 30.0
LAMP_MIN_M2 = 0.7
VIEW_TRIES = 90
LEAF_OPEN = math.radians(92)
LEAF_MAY_COST = 0.985    # of the reachable floor: a leaf can't take more of it than this
PREVIEW_BIN = Path.home() / ".cache/avpworlds-swiftpm/debug/world-preview"
BAKE_BIN = Path.home() / ".cache/g1house-swiftpm/house-bake"       # avp/house_app/bake/build.sh
BAKE_SPP = int(os.environ.get("BAKE_SPP", 4096))
SUN_ELEVATION = 38.0
SUN_OFF_AXIS = 28.0     # degrees off the window's normal: a patch of sun at an angle reads better than one straight in


def fnv(s: str) -> int:
    h = 2166136261
    for c in s.encode():
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h


class Grid:
    """The plan as a raster: what's blocked for something standing on the floor, and how far each free cell is from anything."""

    def __init__(self, shell: S.Shell, boxes: list[P.Box]):
        x0, y0, x1, y1 = shell.footprint.bounds
        self.lo = np.array([x0 - 0.2, y0 - 0.2])
        self.clear_cell = CELL
        self.shape = (int((x1 - x0 + 0.4) / CELL) + 1, int((y1 - y0 + 0.4) / CELL) + 1)
        xs = self.lo[0] + (np.arange(self.shape[0]) + 0.5) * CELL
        ys = self.lo[1] + (np.arange(self.shape[1]) + 0.5) * CELL
        self.X, self.Y = np.meshgrid(xs, ys, indexing="ij")
        import shapely
        inside = shapely.contains_xy(shell.footprint, self.X.ravel(), self.Y.ravel()).reshape(self.shape)
        blocked = ~inside
        walls = shapely.contains_xy(shell.solid_cut, self.X.ravel(), self.Y.ravel()).reshape(self.shape)
        blocked |= walls
        for b in boxes:
            if b.c[2] - b.h[2] > ROBOT_TALL - 0.02:     # over its head
                continue
            cx, cy = b.c[0], b.c[1]
            c, s = math.cos(b.yaw), math.sin(b.yaw)
            dx, dy = self.X - cx, self.Y - cy
            blocked |= (np.abs(c * dx + s * dy) <= b.h[0]) & (np.abs(-s * dx + c * dy) <= b.h[1])
        if shell.roof:      # too low to stand under
            blocked |= shell.roof.at(self.X, self.Y) < S.HEAD
        self.blocked = blocked
        self.clear = ndimage.distance_transform_edt(~blocked) * CELL

    def at(self, x: float, y: float) -> float:
        i, j = int((x - self.lo[0]) / CELL), int((y - self.lo[1]) / CELL)
        if 0 <= i < self.shape[0] and 0 <= j < self.shape[1]:
            return float(self.clear[i, j])
        return 0.0


def choose_spawns(shell: S.Shell, grid: Grid) -> list[dict]:
    """In each room with room for the robot: the point with the most clearance near the room's middle, looking along the longest free ray."""
    import shapely
    spawns = []
    for r in shell.rooms:
        if not r.label or r.height < ROBOT_TALL + 0.05:
            continue
        inside = shapely.contains_xy(r.poly, grid.X.ravel(), grid.Y.ravel()).reshape(grid.shape)
        ok = inside & (grid.clear > ROBOT_R)
        if not ok.any():
            continue
        c = np.array(r.interior.representative_point().coords[0]) if r.interior.area else np.array(r.poly.centroid.coords[0])
        c = np.array(r.interior.centroid.coords[0]) if r.interior.area else c
        dist = np.hypot(grid.X - c[0], grid.Y - c[1])
        score = np.minimum(grid.clear, 0.6) - 0.15 * dist
        score[~ok] = -9
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        x, y = float(grid.X[i, j]), float(grid.Y[i, j])
        spawns.append({"id": r.id, "label": r.label, "x": round(x, 3), "y": round(y, 3), "yaw": round(_best_look(grid, x, y), 3)})
        # a big open floor with one room in it gets more than one place: spaced out from those it already has
        for k in range(int(r.interior.area // SPAWN_EVERY_M2)):
            far = np.full(grid.shape, np.inf)
            for s in spawns:
                far = np.minimum(far, np.hypot(grid.X - s["x"], grid.Y - s["y"]))
            far[~ok] = 0
            far[grid.clear < 0.45] = 0
            i, j = np.unravel_index(int(np.argmax(far)), far.shape)
            if far[i, j] < 2.5:
                break
            x, y = float(grid.X[i, j]), float(grid.Y[i, j])
            spawns.append({"id": f"{r.id}_{k + 2}", "label": f"{r.label} {k + 2}", "x": round(x, 3), "y": round(y, 3), "yaw": round(_best_look(grid, x, y), 3)})
    return spawns


def _open_ahead(grid: Grid, x: float, y: float, a: float, keep: float = 0.12) -> float:
    """How far the floor runs straight ahead along a, with keep of clearance either side (ROBOT_R: room for the robot itself to walk on)."""
    d = 0.0
    while d < 8 and grid.at(x + d * math.cos(a), y + d * math.sin(a)) > keep:
        d += CELL * 2
    return d


def _best_look(grid: Grid, x: float, y: float, keep: float = 0.12) -> float:
    best, reach = 0.0, -1.0
    for a in np.linspace(-math.pi, math.pi, 24, endpoint=False):
        d = _open_ahead(grid, x, y, float(a), keep)
        if d > reach:
            best, reach = float(a), d
    return best


def _main_floor(grid: Grid, labels: np.ndarray) -> int:
    """The largest connected floor: what "cut off" is measured from, whichever room happens to be listed first."""
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return int(np.argmax(sizes))


def _room_near(grid: Grid, p, step: float = 0.3) -> bool:
    near = np.hypot(grid.X - p[0], grid.Y - p[1]) < step
    return bool((grid.clear[near] >= ROBOT_R).any())


def reachability(shell: S.Shell, grid: Grid, spawns: list[dict], boxes: list[P.Box]) -> dict:
    """Where the robot can walk, with its width: which rooms are connected, and each door's verdict."""
    free = grid.clear > ROBOT_R
    labels, count = ndimage.label(free)
    if not spawns:
        return {"rooms_reachable": [], "rooms_cut_off": [r.id for r in shell.rooms if r.label], "doors": []}
    main = _main_floor(grid, labels)
    reach, cut = [], []
    for s in [q for q in spawns if not q.get("chore")]:     # a chore's stand is close to its counter by design
        a, b = int((s["x"] - grid.lo[0]) / CELL), int((s["y"] - grid.lo[1]) / CELL)
        (reach if labels[a, b] == main else cut).append(s["id"])
    no_spawn = [r.id for r in shell.rooms if r.label and r.id not in reach + cut]
    doors = []
    for o in shell.openings:
        if o.kind == "window":
            continue
        d = {"kind": o.kind, "width_m": round(o.width, 3), "at": [round(float(v), 2) for v in o.centre], "exterior": o.exterior}
        if o.exterior:
            d["passable"] = False
            d["why"] = "exterior: closed, there's nothing modelled beyond it"
        else:
            sides = [o.centre + s * 0.35 * o.v for s in (-1, 1)]
            # it can get to the door from both sides: somewhere within a step of each side is wide enough
            ok = all(_room_near(grid, p) for p in sides)
            mid = grid.at(*o.centre)
            d["clearance_centre_m"] = round(mid, 3)
            d["passable"] = bool(mid >= ROBOT_R and ok)
            if not d["passable"]:
                near = sorted((min(F.Furnisher._box_poly(b).distance(Point(*p)) for p in sides + [o.centre]), b.name) for b in boxes if b.c[2] - b.h[2] < ROBOT_TALL and not F.structural(b))
                names = list(dict.fromkeys(n.split("_")[0] for g, n in near if g < 0.45))
                d["why"] = "narrower than the robot" if o.width < 2 * ROBOT_R else ("it opens onto the stairs" if any(n.startswith("tread") for n in names) else "in the way: " + ", ".join(names)[:60] or "a wall close by")
        doors.append(d)
    return {"rooms_reachable": reach, "rooms_cut_off": cut, "rooms_without_a_spawn": no_spawn, "doors": doors}


def door_leaves(shell: S.Shell, furn: F.Furnisher, vis: M.Visual, others: list[P.Box]) -> tuple[list[P.Box], list[str]]:
    """Doors on the plan get a leaf, and the plan doesn't say how it swings. Tried each way on the raster: the swing that leaves the robot the most floor it can reach, then the one closest to a wall.
    Left out if every swing costs real floor: the robot's way through matters more than a door nobody can close. An exterior door stays shut."""
    import shapely
    out, notes = [], []
    grid = Grid(shell, others)
    blocked = grid.blocked.copy()

    def reachable(mask: np.ndarray) -> int:
        free = ndimage.distance_transform_edt(~mask) * CELL > ROBOT_R
        labels, count = ndimage.label(free)
        return int(np.bincount(labels.ravel())[1:].max()) if count else 0

    for o in shell.openings:
        if o.kind != "door":
            continue
        if o.exterior:
            shell.draw_leaf(vis, o, -1.0, 1.0, 0.0)
            continue
        before = reachable(blocked)
        best = None
        for hinge in (-1.0, 1.0):
            for swing in (-1.0, 1.0):
                if shell.room_at(*(o.centre + o.v * swing * 0.4)) is None:
                    continue
                d = o.u * (-hinge) * math.cos(LEAF_OPEN) + o.v * swing * math.sin(LEAF_OPEN)
                base = o.centre + o.u * hinge * (o.width / 2 - 0.012) + o.v * swing * (max(o.rect["d"], 0.06) / 2 + 0.002)
                tip = base + d * (o.width - 0.03)
                leaf = shapely.LineString([base, tip]).buffer(0.03, cap_style=2)
                if shell.solid_cut.buffer(-0.005).intersects(leaf):
                    continue
                if any(F.Furnisher._box_poly(b).intersects(leaf) for b in others if b.c[2] - b.h[2] < 1.8 and not F.structural(b)):
                    continue
                if any(q is not o and q.kind != "window" and leaf.distance(Point(*q.centre)) < q.width / 2 + 0.1 for q in shell.openings):       # not across the way to the next door
                    continue
                cells = shapely.contains_xy(leaf, grid.X.ravel(), grid.Y.ravel()).reshape(grid.shape)
                after = reachable(blocked | cells)
                score = (after, -shell.solid_cut.distance(Point(*tip)))
                if best is None or score > best[0]:
                    best = (score, hinge, swing, cells)
        if best is None or best[0][0] < before * LEAF_MAY_COST:
            notes.append(f"a door {o.width:.2f} m wide at {tuple(round(float(v), 1) for v in o.centre)} has no leaf: every swing " + ("hits something" if best is None else "cuts off floor"))
            continue
        blocked |= best[3]
        out.append(shell.draw_leaf(vis, o, best[1], best[2], LEAF_OPEN))
    return out, notes


def header(shell: S.Shell, furn: F.Furnisher, spawns: list[dict], start: str, boxes: list[P.Box]) -> dict:
    x0, y0, x1, y1 = shell.footprint.bounds
    blockers = []
    raised = []
    for b in boxes:
        if F.structural(b):
            continue
        p = F.Furnisher._box_poly(b)
        a, c, e, f = p.bounds
        if b.name.startswith("tread"):
            raised.append([round(a, 3), round(e, 3), round(c, 3), round(f, 3), round(b.c[2] + b.h[2], 3)])
        elif b.c[2] + b.h[2] > 0.2 and b.c[2] - b.h[2] < 1.9 and (e - a) * (f - c) > 0.03:
            blockers.append([round(a, 3), round(e, 3), round(c, 3), round(f, 3)])
    lit = [r for r in shell.rooms if r.label and r.interior.area > LAMP_MIN_M2]     # baked: a lamp costs no frame time, and a windowless room without one is black
    lamps = []
    for r in lit:
        c = r.interior.centroid
        p = c if r.interior.contains(c) else r.interior.representative_point()
        if shell.roof:      # the highest place in the room: a lamp under a slope hangs from where there's height
            x0_, y0_, x1_, y1_ = r.interior.bounds
            X, Y = np.meshgrid(np.linspace(x0_, x1_, 16), np.linspace(y0_, y1_, 16))
            inside = shapely.contains_xy(r.interior.buffer(-0.15), X.ravel(), Y.ravel())
            if inside.any():
                xs, ys = X.ravel()[inside], Y.ravel()[inside]
                score = shell.roof.at(xs, ys) - 0.05 * np.hypot(xs - c.x, ys - c.y)
                k = int(np.argmax(score))
                p = Point(xs[k], ys[k])
        lamps.append({"room": r.id, "x": round(p.x, 3), "y": round(p.y, 3), "z": round(shell.ceiling_at(p.x, p.y) - 0.03, 3)})
    rooms = [{"name": r.id, "x0": round(r.poly.bounds[0], 3), "x1": round(r.poly.bounds[2], 3), "y0": round(r.poly.bounds[1], 3), "y1": round(r.poly.bounds[3], 3)} for r in shell.rooms if r.label]
    return {"note": "A world from a floor plan. Coordinates: metres, x east, y up, z = -north. Plans in MuJoCo's: [x0, x1, y0, y1] with y north.",
            "wallHeight": round(shell.height, 3), "rooms": rooms,
            "places": [{"id": s["id"], "title": s["label"], "x": s["x"], "y": s["y"], "yaw": s["yaw"]} for s in spawns if not s.get("chore")],
            "lamps": lamps, "walls": shell.wall_rects(), "blockers": blockers, "raised": raised,
            "footprint": [round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)], "start": start}


def choose_sun(shell) -> dict:
    """The plan has no north. So the sun is put where it comes in at the largest room's biggest window, and the notes say that's a choice."""
    windows = [o for o in shell.openings if o.kind == "window" and o.z0 > 0]
    if not windows:
        return {"azimuth_deg": 215.0, "elevation_deg": SUN_ELEVATION}
    best = max(windows, key=lambda o: o.width * (shell.room_at(*(o.centre + o.v * shell._inside_sign(o) * 0.3)).interior.area if shell.room_at(*(o.centre + o.v * shell._inside_sign(o) * 0.3)) else 0.0))
    out = -best.v * shell._inside_sign(best)
    return {"azimuth_deg": round(math.degrees(math.atan2(out[1], out[0])) + SUN_OFF_AXIS, 1), "elevation_deg": SUN_ELEVATION}


def preview_views(shell: S.Shell, grid: Grid, spawns: list[dict]) -> list[dict]:
    """From a person's eye: each room seen from wherever you see the most of it, towards its middle. And one from above."""
    import shapely
    views = []
    for r in shell.rooms:
        if not r.label or r.interior.area < 1.5:
            continue
        inside = shapely.contains_xy(r.poly, grid.X.ravel(), grid.Y.ravel()).reshape(grid.shape)
        ok = inside & (grid.clear > 0.22)
        if shell.roof:
            ok &= shell.roof.at(grid.X, grid.Y) > EYE + 0.12
        if not ok.any():
            continue
        c = np.array(r.interior.centroid.coords[0])
        cells = np.argwhere(ok)
        rng = np.random.default_rng(1)
        best, chosen = -1.0, None
        for i, j in cells[rng.choice(len(cells), min(VIEW_TRIES, len(cells)), replace=False)]:
            x, y = float(grid.X[i, j]), float(grid.Y[i, j])
            to = math.atan2(c[1] - y, c[0] - x)
            sight = 0.0
            for a in np.radians(np.linspace(-35, 35, 9)):
                d = 0.0
                while d < 7 and grid.at(x + d * math.cos(to + a), y + d * math.sin(to + a)) > 0.03:
                    d += CELL * 2
                sight += min(d, 7.0)
            # a long look across the room, from a little way off a wall rather than pressed against it
            score = sight + 1.5 * min(grid.at(x, y), 0.45)
            if score > best:
                best, chosen = score, (x, y, to)
        x, y, yaw = chosen
        views.append({"name": r.id, "x": x, "y": y, "eye": min(EYE, shell.ceiling_at(x, y) - 0.15), "yaw": yaw, "pitch": -0.12, "fov": 75})
    x0, y0, x1, y1 = shell.footprint.bounds
    span = max(x1 - x0, y1 - y0)
    views.append({"name": "above", "x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "eye": span * 0.5 / math.tan(math.radians(9)) + 0.5, "yaw": math.pi / 2, "pitch": -math.pi / 2 + 0.001, "fov": 20, "ceiling": False})     # a long lens: a wide one shows walls' inner faces leaning outwards, and they read as diagonal corners
    return views


def draw_reach(shell: S.Shell, grid: Grid, spawns: list[dict], path: Path):
    """Where the robot can stand, as a picture: white free, light where only its centre can't go, dark blocked; doors green or red; spawns as dots."""
    from PIL import Image, ImageDraw
    scale = 3
    free = grid.clear > ROBOT_R
    labels, _ = ndimage.label(free)
    img = np.full((*grid.shape, 3), 60, dtype=np.uint8)
    img[~grid.blocked] = (200, 200, 200)
    palette = [(255, 255, 255), (190, 225, 255), (255, 225, 190), (215, 255, 200), (240, 205, 255), (255, 250, 180)]
    for k in range(1, labels.max() + 1):
        img[labels == k] = palette[(k - 1) % len(palette)]
    im = Image.fromarray(np.transpose(img, (1, 0, 2))[::-1]).resize((grid.shape[0] * scale, grid.shape[1] * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    H = grid.shape[1] * scale

    def at(x, y):
        return (x - grid.lo[0]) / CELL * scale, H - (y - grid.lo[1]) / CELL * scale

    for o in shell.openings:
        if o.kind == "window":
            continue
        a, b = o.centre - o.u * o.width / 2, o.centre + o.u * o.width / 2
        passable = (not o.exterior) and grid.at(*o.centre) >= ROBOT_R
        d.line([at(*a), at(*b)], fill=(0, 170, 0) if passable else ((220, 150, 0) if o.exterior else (220, 0, 0)), width=3)
    for s in spawns:
        x, y = at(s["x"], s["y"])
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(0, 0, 220))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def scale_check(shell: S.Shell) -> tuple[dict, list[str]]:
    """Each labelled room's floor as built (its polygon less the walls) against the CSV. Worst percentage. Over 5 % gets a reason: the CSV rounds to 0.1 m2, so a nook's percentage is mostly that."""
    rows, worst, notes = [], 0.0, []
    for r in shell.rooms:
        if not r.label or not r.area_plan:
            continue
        built = float(r.interior.area)
        pct = 100 * abs(built - r.area_plan) / r.area_plan
        rows.append({"name": r.label, "plan_m2": r.area_plan, "built_m2": round(built, 2), "pct": round(pct, 1)})
        worst = max(worst, pct)
        if pct > 5:
            rounding = abs(built - r.area_plan) <= 0.06
            notes.append(f"scale: {r.label} is {pct:.1f}% off ({built:.2f} against {r.area_plan} m2)" + (": within the 0.05 m2 of the CSV's rounding, on a room this small" if rounding else ""))
    return {"rooms": rows, "worst_pct": round(worst, 1)}, notes


def pinches(shell: S.Shell, grid: Grid, spawns: list[dict], boxes: list[P.Box]) -> list[str]:
    """Why a room is cut off: the widest way to it from the first room, and what stands at the narrowest point. The plan's real furniture is left where it is, so it gets said."""
    if not spawns:
        return []
    cell = lambda s: (int((s["x"] - grid.lo[0]) / CELL), int((s["y"] - grid.lo[1]) / CELL))     # noqa: E731
    notes = []
    labels, _ = ndimage.label(grid.clear > ROBOT_R)
    main = _main_floor(grid, labels)
    start = tuple(np.argwhere(labels == main)[0])
    name = next((q["label"] for q in spawns if labels[cell(q)] == main), "the rest")
    for s in [q for q in spawns if not q.get("chore")]:
        if labels[cell(s)] == main:
            continue
        width, at = None, None
        for thr in np.arange(ROBOT_R - CELL, 0.03, -CELL):
            lab, _ = ndimage.label(grid.clear > thr)
            if lab[cell(s)] == lab[start]:
                wider, _ = ndimage.label(grid.clear > thr + CELL)
                # the narrow place: the cell nearest both sides
                thin = (lab == lab[start]) & (wider != wider[start]) & (wider != wider[cell(s)])
                if thin.any():
                    both = ndimage.distance_transform_edt(wider != wider[start]) + ndimage.distance_transform_edt(wider != wider[cell(s)])
                    both[~thin] = np.inf
                    i, j = np.unravel_index(int(np.argmin(both)), both.shape)
                    at = np.array([grid.X[i, j], grid.Y[i, j]])
                width = 2 * thr
                break
        if width is None:
            notes.append(f"{s['label']}: closed off from {name} for the robot, by walls or a door it can't use. A spawn puts it there")
            continue
        names = []
        if at is not None:
            near = sorted(((F.Furnisher._box_poly(b).distance(Point(*at)), b.name) for b in boxes if b.c[2] - b.h[2] < ROBOT_TALL))
            names = list(dict.fromkeys(("wall" if F.structural(P.Box(n, (0, 0, 0), (0, 0, 0))) else n.split("_")[0]) for d, n in near if d < 0.4))[:3]
        notes.append(f"{s['label']}: cut off for the robot's {2 * ROBOT_R:.2f} m width: the widest way there is {width:.2f} m" + (" between " + ", ".join(names) if names else "") + ". A spawn puts it there")
    return notes


def plan_match(shell: S.Shell, png: Path, px_per_m: float = 100.0) -> dict | None:
    """The built walls against the source's own picture of them: Polycam's plan image, at its 100 pixels a metre, in any of four turns, at the best shift. Intersection over union of wall pixels."""
    if not png.exists():
        return None
    from PIL import Image
    from scipy.signal import fftconvolve

    a = np.asarray(Image.open(png).convert("RGB"), float)
    mask = np.any([np.linalg.norm(a - np.array(c, float), axis=2) < 26 for c in ((91, 95, 117), (109, 113, 132))], axis=0)
    mask = ndimage.binary_opening(mask, structure=np.ones((4, 4)))
    x0, y0, x1, y1 = shell.footprint.bounds
    xs = np.arange(x0, x1, 1 / px_per_m)
    ys = np.arange(y0, y1, 1 / px_per_m)
    X, Y = np.meshgrid(xs, ys[::-1])
    built = shapely.contains_xy(shell.solid_cut, X.ravel(), Y.ravel()).reshape(X.shape)
    best = None
    source = mask.astype(np.float32)
    for k in range(4):
        b = np.rot90(built, k)
        corr = fftconvolve(source[::2, ::2], b[::-1, ::-1][::2, ::2].astype(np.float32), mode="same")
        cy, cx = np.unravel_index(int(np.argmax(corr)), corr.shape)
        # corr's peak: where b's middle lands on the picture, at half scale
        y_off, x_off = 2 * cy - b.shape[0] // 2, 2 * cx - b.shape[1] // 2
        bestk = None
        for dy in range(-4, 5, 2):
            for dx in range(-4, 5, 2):
                yy, xx = max(y_off + dy, 0), max(x_off + dx, 0)
                sub = mask[yy:yy + b.shape[0], xx:xx + b.shape[1]]
                part = b[:sub.shape[0], :sub.shape[1]]
                inter = float((sub & part).sum())
                union = float((sub | part).sum()) + float(b.sum() - part.sum())
                iou = inter / max(union, 1.0)
                if bestk is None or iou > bestk:
                    bestk = iou
        if best is None or bestk > best[0]:
            best = (bestk, k * 90)
    return {"wall_iou": round(best[0], 3), "turned_deg": best[1]}


def closed_check(shell: S.Shell) -> dict:
    """The floor's outline lies on walls all the way round: nowhere to walk out of the plan."""
    bad = 0.0
    for g in M.polygons(shell.footprint):
        bad += g.exterior.difference(shell.solid.buffer(0.06)).length
    return {"open_outline_m": round(float(bad), 3), "closed": bool(bad < 0.05)}


def build(world_id: str, source: dict, physics: bool = True, render: bool = True) -> dict:
    """Once as scanned; again with the chairs pushed in if chairs are what cuts a room off."""
    world = _build(world_id, source, physics=False, render=False, pull_chairs=False, baked=False)
    pinched = any("cut off" in n and "chair" in n for n in world["notes"])     # the words pinches() writes
    return _build(world_id, source, physics, render, pull_chairs=pinched)


def _build(world_id: str, source: dict, physics: bool, render: bool, pull_chairs: bool, baked: bool = True) -> dict:
    t0 = time.time()
    src = deps.SRC / world_id
    if (src / "hand.json").exists():
        import plan_raster
        plan = plan_raster.parse(src)
    else:
        plan = plan_dxf.parse(src / "plan.dxf", src / "plan.csv" if (src / "plan.csv").exists() else None)
    out = deps.CACHE / world_id
    out.mkdir(parents=True, exist_ok=True)
    plan_dxf.write(plan, out / "plan.json")
    seed = fnv(world_id) % 97
    P.set_look(source.get("options", {}).get("look"))
    shell = S.Shell(plan, source.get("options", {}))
    vis = M.Visual()
    _nudge(plan, shell, source.get("options", {}))
    if plan.get("traced"):
        shell.notes.append("hand-traced from a picture of the plan, at 100 pixels a metre: walls by their colour, openings and furniture by eye from it. No plan file exists; room names and areas are the picture's, ceiling height a guess")
        shell.notes += plan.get("notes", [])
    F.classify_rooms(shell)
    furn = F.Furnisher(shell, vis, seed, pull_chairs)
    furn.run()
    return package(world_id, source, shell, vis, furn, physics, render, t0, baked)


def _nudge(plan: dict, shell, options: dict):
    """sources.json can move a scanned piece a little ({"type": "sofa", "index": 0, "by": [dx, dy]}) when a real gap is narrower than the robot. It says so."""
    for n in options.get("nudges", []):
        same = [o for o in plan["objects"] if o["type"] == n["type"]]
        o = same[n.get("index", 0)]
        o["rect"]["c"] = [o["rect"]["c"][0] + n["by"][0], o["rect"]["c"][1] + n["by"][1]]
        shell.notes.append(f"the {n['type']} is moved {math.hypot(*n['by']):.2f} m from where the scan had it, so the robot fits past it")


def bake(raw: Path, out: Path):
    """house_app's path tracer: daylight, bounce and lamps in the textures. Nothing needs a live light after it."""
    if not BAKE_BIN.exists():
        subprocess.run([str(deps.ROOT / "avp/house_app/bake/build.sh")], check=True, capture_output=True)
    r = subprocess.run([str(BAKE_BIN), str(raw), str(out), "--spp", str(BAKE_SPP)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"bake failed: {r.stdout[-600:]} {r.stderr[-600:]}")


def package(world_id: str, source: dict, shell, vis: M.Visual, furn, physics: bool, render: bool, t0: float, baked: bool = True) -> dict:
    """What every kind of world shares from here on: door leaves, colliders, floors, spawns, chores, the files, and the checks."""
    out = deps.CACHE / world_id
    out.mkdir(parents=True, exist_ok=True)
    shell_boxes = shell.wall_colliders() + shell.roof_colliders()
    leaves, leaf_notes = door_leaves(shell, furn, vis, shell_boxes + furn.boxes)
    look = source.get("options", {}).get("look", {})
    wood = vis.material("floor", "floor", list(look.get("floor", [0.70, 0.54, 0.38])) + [1.0], 0.6)
    tile = vis.material("tile", "tile", list(look.get("floor_tile", [0.86, 0.87, 0.87])) + [1.0], 0.35)
    floors = {"bathroom": tile, "laundry": tile, "default": wood}
    for kind, rgb in look.get("floor_kinds", {}).items():       # a kind of room the photos show with another floor: linoleum in bedrooms, say
        b = vis.material(f"floor_{kind}", "floor", list(rgb) + [1.0], 0.6)
        if look.get("floor_kinds_finish", {}).get(kind, "wood") != "wood":
            b.made_of = "plastic"        # linoleum: plain, not planks
        floors[kind] = b
    shell.draw(vis, floors)
    outside.draw(vis, shell, source.get("options", {}))
    boxes = shell_boxes + furn.boxes + leaves
    grid = Grid(shell, boxes)
    spawns = choose_spawns(shell, grid)
    movables, tasks, task_notes, room_anchors = T.plan_tasks(shell, furn, grid, spawns, vis, one_room=source.get("kind", "floorplan") != "floorplan")
    boxes = shell_boxes + furn.boxes + leaves          # the chores' tables, basket and bin came with them
    grid = Grid(shell, boxes)
    # a room's place looks along the floor the robot can walk on, with the chores' furniture in: not at a wardrobe a step away. Chore stands face their work.
    for s in spawns:
        if not s.get("chore"):
            s["yaw"] = round(_best_look(grid, s["x"], s["y"], ROBOT_R), 3)
    T.draw_props(vis, movables)
    reach = reachability(shell, grid, spawns, boxes)
    views = preview_views(shell, grid, spawns)
    # where a person starts: a hall if there is one, on the largest floor, else the place there with the most floor ahead; not whichever room came first
    main_labels, _ = ndimage.label(grid.clear > ROBOT_R)
    main = _main_floor(grid, main_labels)
    on_main = [s for s in spawns if not s.get("chore") and main_labels[int((s["x"] - grid.lo[0]) / CELL), int((s["y"] - grid.lo[1]) / CELL)] == main] or spawns
    halls = {r.id for r in shell.rooms if r.kind == "hall"}
    open_ = [s for s in on_main if not s.get("chore")]
    start = next((s["id"] for s in on_main if s["id"] in halls), max(open_, key=lambda s: _open_ahead(grid, s["x"], s["y"], s["yaw"], ROBOT_R))["id"] if open_ else on_main[0]["id"] if on_main else "")
    # the app opens a world, and the tutorial starts, at spawns[0]: the start, with the most floor ahead, first
    if start:
        spawns.insert(0, spawns.pop(next(i for i, s in enumerate(spawns) if s["id"] == start)))
    raw = deps.CACHE / "_work" / f"{world_id}.raw.g1h"
    sun = choose_sun(shell) if hasattr(shell, "openings") and shell.openings else {"azimuth_deg": 215.0, "elevation_deg": SUN_ELEVATION}
    hdr = vis.write(raw, {**header(shell, furn, spawns, start, boxes), "sun": sun})
    if baked:
        bake(raw, out / "visual.g1h")
    xml = Y.scene_xml(boxes, movables)
    (out / "scene.xml").write_text(xml)
    scale, scale_notes = scale_check(shell)
    notes = list(dict.fromkeys(shell.notes + furn.notes + leaf_notes + task_notes + scale_notes + pinches(shell, grid, spawns, boxes)))
    notes.append(f"the sun's direction is chosen, not measured: azimuth {sun['azimuth_deg']} degrees from +x, so it comes in at the biggest window; hills, sky and ground are invented")
    look = source.get("options", {}).get("look")
    if look and look.get("from"):
        notes.append("from the unit's photos: " + look["from"])
    if not source.get("kind", "floorplan") == "scan":
        notes.insert(0, f"door head {shell.door_h} m, window {shell.sill}-{shell.head} m ({source.get('options', {}).get('openings_from', 'assumed defaults')}); walls 0.1 m thick as Polycam draws them; furniture heights assumed")
    world = {"format": 1, "id": world_id, "name": source["name"], "kind": source.get("kind", "floorplan"), "scale_check": scale,
             "floors": [{"z": 0.0, "height": round(shell.height, 3)}],
             "rooms": [{"id": r.id, "label": r.label, "kind": r.kind, "polygon": [[round(x, 3), round(y, 3)] for x, y in list(r.poly.exterior.coords)[:-1]], "floor": 0} for r in shell.rooms if r.label],
             "spawns": spawns, "movables": [m.name for m in movables if m.grippable], "loose": [m.name for m in movables if not m.grippable], "tasks": tasks, "anchors": room_anchors, "notes": notes,
             "checks": {"walls": closed_check(shell), "reach": reach, "plan_match": plan_match(shell, deps.SRC / world_id / "plan.png")}, "triangles": hdr["triangles"], "draw_calls": len(hdr["groups"])}
    if physics:
        m = Y.compile_robot(xml, movables, out / "physics" / "g1.mjb")
        world["checks"]["mjb_mb"] = round((out / "physics/g1.mjb").stat().st_size / 1e6, 1)
        Y.settle_stations(m, spawns, tasks)
        world["notes"] += Y.settle_chores(m, spawns, tasks)
        results = {}
        for s in spawns:
            results[s["id"]] = Y.stand_test(m, s, 10.0 if s is spawns[0] else 2.0)
        world["checks"]["stand"] = results
        world["checks"]["movables_rest"] = Y.rest_test(m, [q.name for q in movables])
        world["checks"]["ngeom"] = int(m.ngeom)
    (out / "world.json").write_text(json.dumps(world, indent=1))
    draw_reach(shell, grid, spawns, out / "previews" / "_reach.png")
    (out / "views.json").write_text(json.dumps(views))
    if render and PREVIEW_BIN.exists():
        r = subprocess.run([str(PREVIEW_BIN), str(out / "visual.g1h"), str(out / "views.json"), str(out / "previews")], capture_output=True, text=True)
        if r.returncode:
            print(r.stdout, r.stderr)
    if baked:
        print(f"{world_id}: {hdr['triangles']} triangles, {len(hdr['groups'])} groups, {len(boxes)} colliders, {len(spawns)} spawns, {len(movables)} movables, {len(tasks)} tasks, scale worst {world['scale_check']['worst_pct']}%, {time.time() - t0:.0f} s")
    return world


def main():
    sys.modules["build_world"] = sys.modules[__name__]      # office.py imports this module: not a second copy of it
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    sources = deps.sources()
    ids = list(sources) if args.all else args.ids
    for i in ids:
        if sources[i].get("scene"):
            import office
            office.build(i, sources[i], physics=not args.no_physics, render=not args.no_render)
        else:
            build(i, sources[i], physics=not args.no_physics, render=not args.no_render)


if __name__ == "__main__":
    main()
