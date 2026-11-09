"""A floor plan on this machine (sources.json) as a world package (FORMAT.md) in ~/.cache/r1ai/avp_worlds/<id>/.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/worlds/build_world.py <id> [<id> ...]
    ... --no-physics      skip the robot model and the stand test: for looking at it
    ... --all             every world in sources.json with a DXF
"""

from __future__ import annotations

import argparse
import json
import math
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
LEAF_OPEN = math.radians(92)
LEAF_MAY_COST = 0.97    # of the reachable floor: a leaf can't take more of it than this
PREVIEW_BIN = Path.home() / ".cache/avpworlds-swiftpm/debug/world-preview"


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
    return spawns


def _best_look(grid: Grid, x: float, y: float) -> float:
    best, reach = 0.0, -1.0
    for a in np.linspace(-math.pi, math.pi, 24, endpoint=False):
        d = 0.0
        while d < 8 and grid.at(x + d * math.cos(a), y + d * math.sin(a)) > 0.12:
            d += CELL * 2
        if d > reach:
            best, reach = float(a), d
    return best


def reachability(shell: S.Shell, grid: Grid, spawns: list[dict]) -> dict:
    """Where the robot can walk, with its width: which rooms are connected, and each door's verdict."""
    free = grid.clear > ROBOT_R
    labels, count = ndimage.label(free)
    if not spawns:
        return {"rooms_reachable": [], "rooms_cut_off": [r.id for r in shell.rooms if r.label], "doors": []}
    first = spawns[0]
    i, j = int((first["x"] - grid.lo[0]) / CELL), int((first["y"] - grid.lo[1]) / CELL)
    main = labels[i, j]
    reach, cut = [], []
    for s in spawns:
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
            ok = all(grid.at(*p) > ROBOT_R * 0.8 for p in sides)
            mid = grid.at(*o.centre)
            d["clearance_centre_m"] = round(mid, 3)
            d["passable"] = bool(mid >= ROBOT_R and ok)
            if not d["passable"]:
                d["why"] = "narrower than the robot" if o.width < 2 * ROBOT_R else "furniture or a door leaf in the way"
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
    lit = sorted([r for r in shell.rooms if r.label and r.interior.area > 2.5], key=lambda r: -r.interior.area)[:8]
    lamps = []
    for r in lit:
        c = r.interior.centroid
        p = c if r.interior.contains(c) else r.interior.representative_point()
        lamps.append({"room": r.id, "x": round(p.x, 3), "y": round(p.y, 3)})
    rooms = [{"name": r.id, "x0": round(r.poly.bounds[0], 3), "x1": round(r.poly.bounds[2], 3), "y0": round(r.poly.bounds[1], 3), "y1": round(r.poly.bounds[3], 3)} for r in shell.rooms if r.label]
    return {"note": "A world from a floor plan. Coordinates: metres, x east, y up, z = -north. Plans in MuJoCo's: [x0, x1, y0, y1] with y north.",
            "wallHeight": round(shell.height, 3), "rooms": rooms,
            "places": [{"id": s["id"], "title": s["label"], "x": s["x"], "y": s["y"], "yaw": s["yaw"]} for s in spawns],
            "lamps": lamps, "walls": shell.wall_rects(), "blockers": blockers, "raised": raised,
            "footprint": [round(x0, 3), round(x1, 3), round(y0, 3), round(y1, 3)], "start": start}


def preview_views(shell: S.Shell, grid: Grid, spawns: list[dict]) -> list[dict]:
    """From a person's eye: each room seen from its most open corner, towards its middle. And one from above."""
    import shapely
    views = []
    for r in shell.rooms:
        if not r.label or r.interior.area < 1.5:
            continue
        inside = shapely.contains_xy(r.poly, grid.X.ravel(), grid.Y.ravel()).reshape(grid.shape)
        ok = inside & (grid.clear > 0.33)
        if not ok.any():
            ok = inside & (grid.clear > 0.2)
        if not ok.any():
            continue
        c = np.array(r.interior.centroid.coords[0])
        d = np.hypot(grid.X - c[0], grid.Y - c[1])
        d[~ok] = -1
        i, j = np.unravel_index(int(np.argmax(d)), d.shape)
        x, y = float(grid.X[i, j]), float(grid.Y[i, j])
        yaw = math.atan2(c[1] - y, c[0] - x)
        views.append({"name": r.id, "x": x, "y": y, "eye": min(EYE, r.height - 0.15), "yaw": yaw, "pitch": -0.12, "fov": 80})
    x0, y0, x1, y1 = shell.footprint.bounds
    span = max(x1 - x0, y1 - y0)
    views.append({"name": "above", "x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "eye": span * 0.5 / math.tan(math.radians(25)) + 0.5, "yaw": math.pi / 2, "pitch": -math.pi / 2 + 0.001, "fov": 55, "ceiling": False})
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


def scale_check(shell: S.Shell) -> dict:
    """Each labelled room's floor as built (its polygon less the walls) against the CSV. Worst percentage."""
    rows, worst = [], 0.0
    for r in shell.rooms:
        if not r.label or not r.area_plan:
            continue
        built = float(r.interior.area)
        pct = 100 * abs(built - r.area_plan) / r.area_plan
        rows.append({"name": r.label, "plan_m2": r.area_plan, "built_m2": round(built, 2), "pct": round(pct, 1)})
        worst = max(worst, pct)
    return {"rooms": rows, "worst_pct": round(worst, 1)}


def closed_check(shell: S.Shell) -> dict:
    """Every room's edge lies on a wall or on another room: nowhere to fall out of the plan."""
    from shapely.ops import unary_union
    outline = unary_union([r.poly for r in shell.rooms]).buffer(0)
    bad = 0.0
    for g in M.polygons(outline):
        line = g.exterior
        rest = line.difference(shell.solid.buffer(0.06))
        bad += rest.length
    return {"open_outline_m": round(float(bad), 3), "closed": bool(bad < 0.05)}


def build(world_id: str, source: dict, physics: bool = True, render: bool = True) -> dict:
    t0 = time.time()
    src = deps.SRC / world_id
    plan = plan_dxf.parse(src / "plan.dxf", src / "plan.csv" if (src / "plan.csv").exists() else None)
    out = deps.CACHE / world_id
    out.mkdir(parents=True, exist_ok=True)
    plan_dxf.write(plan, out / "plan.json")
    seed = fnv(world_id) % 97
    shell = S.Shell(plan, source.get("options", {}))
    vis = M.Visual()
    F.classify_rooms(shell)
    furn = F.Furnisher(shell, vis, seed)
    furn.run()
    shell_boxes = shell.wall_colliders()
    leaves, leaf_notes = door_leaves(shell, furn, vis, furn.boxes)
    boxes = shell_boxes + furn.boxes + leaves
    wood = vis.material("floor", "floor", [0.70, 0.54, 0.38, 1], 0.6)
    tile = vis.material("tile", "tile", [0.86, 0.87, 0.87, 1], 0.35)
    shell.draw(vis, {"bathroom": tile, "laundry": tile, "default": wood})
    outside.draw(vis, shell, source.get("options", {}))
    grid = Grid(shell, boxes)
    spawns = choose_spawns(shell, grid)
    movables, tasks, task_notes = T.plan_tasks(shell, furn, grid, spawns)
    T.draw_props(vis, shell, furn, movables)
    reach = reachability(shell, grid, spawns)
    views = preview_views(shell, grid, spawns)
    start = next((s["id"] for s in spawns if s["id"] in [r.id for r in shell.rooms if r.kind == "hall"]), spawns[0]["id"] if spawns else "")
    hdr = vis.write(out / "visual.g1h", header(shell, furn, spawns, start, boxes))
    xml = Y.scene_xml(boxes, movables)
    (out / "scene.xml").write_text(xml)
    notes = list(dict.fromkeys(shell.notes + furn.notes + leaf_notes + task_notes))
    notes.insert(0, f"door head {shell.door_h} m, window {shell.sill}-{shell.head} m ({source.get('options', {}).get('openings_from', 'assumed defaults')}); walls {0.1} m thick as Polycam draws them; furniture heights assumed")
    world = {"format": 1, "id": world_id, "name": source["name"], "kind": source.get("kind", "floorplan"), "scale_check": scale_check(shell),
             "floors": [{"z": 0.0, "height": round(shell.height, 3)}],
             "rooms": [{"id": r.id, "label": r.label, "kind": r.kind, "polygon": [[round(x, 3), round(y, 3)] for x, y in list(r.poly.exterior.coords)[:-1]], "floor": 0} for r in shell.rooms if r.label],
             "spawns": spawns, "movables": [m.name for m in movables], "tasks": tasks, "notes": notes,
             "checks": {"walls": closed_check(shell), "reach": reach}, "triangles": hdr["triangles"], "draw_calls": len(hdr["groups"])}
    if physics:
        m = Y.compile_robot(xml, movables, out / "physics" / "g1.mjb")
        world["checks"]["mjb_mb"] = round((out / "physics/g1.mjb").stat().st_size / 1e6, 1)
        Y.settle_stations(m, spawns, tasks)
        results = {}
        for s in spawns:
            results[s["id"]] = Y.stand_test(m, s, 10.0 if s is spawns[0] else 2.0)
        world["checks"]["stand"] = results
        world["checks"]["ngeom"] = int(m.ngeom)
    (out / "world.json").write_text(json.dumps(world, indent=1))
    draw_reach(shell, grid, spawns, out / "previews" / "_reach.png")
    (out / "views.json").write_text(json.dumps(views))
    if render and PREVIEW_BIN.exists():
        r = subprocess.run([str(PREVIEW_BIN), str(out / "visual.g1h"), str(out / "views.json"), str(out / "previews")], capture_output=True, text=True)
        if r.returncode:
            print(r.stdout, r.stderr)
    print(f"{world_id}: {hdr['triangles']} triangles, {len(hdr['groups'])} groups, {len(boxes)} colliders, {len(spawns)} spawns, {len(movables)} movables, {len(tasks)} tasks, scale worst {world['scale_check']['worst_pct']}%, {time.time() - t0:.0f} s")
    return world


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    sources = deps.sources()
    ids = [k for k, v in sources.items() if v.get("files", {}).get("dxf")] if args.all else args.ids
    for i in ids:
        build(i, sources[i], physics=not args.no_physics, render=not args.no_render)


if __name__ == "__main__":
    main()
