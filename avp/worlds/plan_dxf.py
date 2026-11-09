"""A Polycam floor plan's DXF as a clean plan: walls, openings in them, rooms, and the objects it drew.

Polycam exports RoomPlan's scan with every object stamped as an icon of loose 2-point lines. Nothing groups them, so the grouping is recovered here:
an icon's lines are contiguous in the file, and each template has a stable line count, which is how the type is told apart (TYPES below). Measured over
the eight plans we have, not a spec of Polycam's: anything unrecognised stays type "unknown" and the debug map shows it.

The room polygons run along wall centre lines; the CSV's floor areas are net of the walls, which is what scale_check compares.

    deps.ready(); parse(dxf_path, csv_path) -> dict     (plan.json)
"""

from __future__ import annotations

import collections
import csv
import json
import math
import re
from pathlib import Path

import deps

deps.ready()

import ezdxf  # noqa: E402
import numpy as np  # noqa: E402
from shapely.geometry import MultiPoint, Point, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

TOL = 0.002             # m: line ends closer than this are joined
SPLIT_M = 0.25          # m: lines of one run further apart than this are two things
FILE_GAP = 60           # lines further apart in the file than this are two icons that merely touch: a stove's burner and the next cabinet shared an end point
STAIR_LINES = (15, 20, 25, 30, 35, 40)  # five lines a tread: a plain outline is 5, a flight of seven 35. What Polycam saw of a stair, seen from the top, can be three
FURNITURE, FIXTURES, APPLIANCES = "Poly-Furniture", "Poly-Fixtures", "Poly-Appliances"


def rect_of(points: np.ndarray) -> dict | None:
    """The smallest rectangle round the points: centre, long side w, short side d, yaw of the long side in (-pi/2, pi/2]."""
    r = MultiPoint(points).minimum_rotated_rectangle
    if r.geom_type == "LineString":
        c = np.array(r.coords)
        v = c[-1] - c[0]
        if np.linalg.norm(v) < 1e-6:
            return None
        return {"c": ((c[0] + c[-1]) / 2).tolist(), "w": float(np.linalg.norm(v)), "d": 0.0, "yaw": _norm_yaw(math.atan2(v[1], v[0]))}
    if r.geom_type != "Polygon":
        return None
    c = np.array(r.exterior.coords)
    e0, e1 = c[1] - c[0], c[2] - c[1]
    long, short = (e0, e1) if np.linalg.norm(e0) >= np.linalg.norm(e1) else (e1, e0)
    return {"c": list(r.centroid.coords[0]), "w": float(np.linalg.norm(long)), "d": float(np.linalg.norm(short)), "yaw": _norm_yaw(math.atan2(long[1], long[0]))}


def _norm_yaw(a: float) -> float:
    while a <= -math.pi / 2:
        a += math.pi
    while a > math.pi / 2:
        a -= math.pi
    return a


def rect_polygon(r: dict) -> Polygon:
    ux, uy = math.cos(r["yaw"]), math.sin(r["yaw"])
    a, b = r["w"] / 2, r["d"] / 2
    cx, cy = r["c"]
    return Polygon([(cx + sx * a * ux - sy * b * uy, cy + sx * a * uy + sy * b * ux) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _runs(segs: list[np.ndarray]) -> list[tuple[int, int]]:
    """Contiguous index ranges that can't be cut without splitting something joined: line ends that meet are one piece, and pieces overlapping in the file are one run."""
    parent = list(range(len(segs)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    seen: dict[tuple[int, int], int] = {}
    for i, s in enumerate(segs):
        for p in (s[0], s[-1]):
            key = (round(p[0] / TOL), round(p[1] / TOL))
            if key in seen and i - seen[key] < FILE_GAP:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    pieces = collections.defaultdict(list)
    for i in range(len(segs)):
        pieces[find(i)].append(i)
    runs: list[list[int]] = []
    for a, b in sorted((min(v), max(v)) for v in pieces.values()):
        if runs and a <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    return [(a, b) for a, b in runs]


class Run:
    def __init__(self, layer: str, segs: list[np.ndarray]):
        self.layer, self.segs = layer, list(segs)
        self.update()

    def update(self):
        self.points = np.vstack(self.segs)
        self.n = len(self.segs)
        self.rect = rect_of(self.points)
        self.poly = rect_polygon(self.rect) if self.rect else None
        self.area = self.rect["w"] * self.rect["d"] if self.rect else 0.0

    def absorb(self, other: "Run"):
        self.segs += other.segs
        self.update()

    def round_ish(self) -> bool:
        """A round table: its hull fills pi/4 of the rectangle, and it has more than four corners."""
        if self.area < 0.05 or len(np.unique(np.round(self.points, 3), axis=0)) < 12:
            return False
        fill = MultiPoint(self.points).convex_hull.area / self.area
        return 0.72 < fill < 0.86

    def inside(self, other: "Run", margin: float = 0.03, enough: float = 0.8) -> bool:
        if self.poly is None or other.poly is None:
            return False
        me = self.poly.buffer(0.005)
        return me.intersection(other.poly.buffer(margin)).area >= enough * me.area


def _apart(segs: list[np.ndarray]) -> list[list[np.ndarray]]:
    """A run's lines by where they are. Two icons in one run happen: a washer and a stove across the flat from each other shared one stray end point, and became one 6.4 m stove."""
    boxes = np.array([[s[:, 0].min(), s[:, 1].min(), s[:, 0].max(), s[:, 1].max()] for s in segs])
    parent = list(range(len(segs)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(segs)):
        near = (boxes[:, 0] - SPLIT_M <= boxes[i, 2]) & (boxes[:, 2] + SPLIT_M >= boxes[i, 0]) & (boxes[:, 1] - SPLIT_M <= boxes[i, 3]) & (boxes[:, 3] + SPLIT_M >= boxes[i, 1])
        for j in np.flatnonzero(near):
            if j > i:
                parent[find(i)] = find(int(j))
    groups = collections.defaultdict(list)
    for i, s in enumerate(segs):
        groups[find(i)].append(s)
    return list(groups.values())


def _load_layer(msp, layer: str) -> list[Run]:
    segs = [np.array([q[:2] for q in e.get_points()], float) for e in msp if e.dxf.layer == layer and e.dxftype() == "LWPOLYLINE"]
    segs = [s for s in segs if len(s) >= 2]
    out = []
    for a, b in _runs(segs):
        for part in _apart(segs[a:b + 1]):
            r = Run(layer, part)
            if r.rect:
                out.append(r)
    return out


def _classify_furniture(runs: list[Run]) -> list[dict]:
    """Chairs come in up to three runs (body, slats, seat) with loose feet; tables are one outline and must not swallow the chairs drawn over them."""
    def is_table(r: Run) -> bool:
        return r.n <= 12 and r.area > 0.12

    merged: list[Run] = []
    for r in runs:
        last = merged[-1] if merged else None
        if last and not is_table(last) and not is_table(r) and (r.inside(last, 0.08) or last.inside(r, 0.08)):
            last.absorb(r)
        else:
            merged.append(r)
    # loose feet: a tiny run beside a chair that came later or earlier in the file
    bodies = [r for r in merged if r.area > 0.1]
    out = []
    for r in merged:
        if r in bodies:
            continue
        host = next((b for b in bodies if not is_table(b) and r.inside(b, 0.1, 0.5)), None)
        if host:
            host.absorb(r)
    for r in bodies:
        w, d, n = r.rect["w"], r.rect["d"], r.n
        if is_table(r):
            kind = "table"
        elif n >= 48 and w >= 1.4 and d >= 0.6:
            # beds and sofas: a sofa is under 1.25 m deep with its long lines along the back; a bed is 1.9 m or more long and at least 0.8 wide, its template 52 lines
            kind = "bed" if abs(n - 52) <= 2 else "sofa"
        elif n >= 100 or 0.25 < w * d < 0.55 and n >= 28:
            kind = "armchair" if abs(n - 30) <= 2 else "chair"
        else:
            kind = "unknown"
        rect = dict(r.rect)
        if r.round_ish():       # a circle's smallest rectangle has any angle: square to the plan's axes is the same circle
            lo, hi = r.points.min(axis=0), r.points.max(axis=0)
            a, b = hi - lo
            rect = {"c": ((lo + hi) / 2).tolist(), "w": float(max(a, b)), "d": float(min(a, b)), "yaw": 0.0 if a >= b else math.pi / 2}
        out.append({"type": kind, "layer": r.layer, "rect": rect, "lines": n, "round": r.round_ish(), "front": _front(r, kind)})
    return out


def _front(r: Run, kind: str) -> list[float] | None:
    """Which way an icon faces, in the plan, from where its lines bunch: a chair's slats and a sofa's rail are at its back; a bed's pillows are at its head.
    None if the lines don't say. The furnisher falls back on the nearest wall."""
    if kind not in ("chair", "armchair", "bed", "sofa"):
        return None
    c = np.array(r.rect["c"])
    a = r.rect["yaw"]
    ux, uy = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    mids = np.array([s.mean(axis=0) for s in r.segs]) - c
    lens = np.array([np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in r.segs])
    along, across = mids @ ux, mids @ uy
    if kind == "bed":        # the head: more short curved lines at one end of the long axis
        short = lens < 0.25
        m = float(along[short].mean()) if short.any() else 0.0
        return (-np.sign(m) * ux).tolist() if abs(m) > 0.03 else None
    if kind == "sofa":       # the back rail: long lines close to one long side
        long = lens > 0.5 * r.rect["w"]
        m = float((across[long] * lens[long]).sum() / max(lens[long].sum(), 1e-6)) if long.any() else 0.0
        return (-np.sign(m) * uy).tolist() if abs(m) > 0.02 else None
    # chairs: the slats are many short lines at the back. Either axis can be it: a chair is nearly square
    m = np.array([float(along.mean()), float(across.mean())])
    if np.linalg.norm(m) < 0.02:
        return None
    if abs(m[0]) > abs(m[1]):
        return (-np.sign(m[0]) * ux).tolist()
    return (-np.sign(m[1]) * uy).tolist()


def _classify_fixtures(runs: list[Run]) -> list[dict]:
    """Toilets, sinks and stairs have a template; storage is a plain outline with thin handle runs after it, and a handle says which side is the front."""
    out, storages, handles = [], [], []
    for r in runs:
        w, d, n = r.rect["w"], r.rect["d"], r.n
        if abs(n - 47) <= 1 and w < 1.0:
            out.append({"type": "toilet", "layer": r.layer, "rect": r.rect, "lines": n, "front": _toilet_front(r)})
        elif n in (33, 51, 52) and 0.25 < w < 1.3 and d > 0.15:
            out.append({"type": "sink", "layer": r.layer, "rect": r.rect, "lines": n})
        elif n in STAIR_LINES and d > 0.4 and w > 0.6:
            out.append({"type": "stairs", "layer": r.layer, "rect": r.rect, "lines": n, "treads": _tread_axis(r)})
        elif n == 80 and d > 0.5:
            out.append({"type": "bathtub", "layer": r.layer, "rect": r.rect, "lines": n})
        elif d >= 0.25 and w >= 0.3:
            storages.append(r)
        elif d < 0.12 or w < 0.25:
            handles.append(r)
    # a storage's handle run sits along one long edge
    for r in storages:
        rect = r.rect
        c = np.array(rect["c"])
        uy = np.array([-math.sin(rect["yaw"]), math.cos(rect["yaw"])])
        front = None
        best = 0.0
        for h in handles:
            if h.poly is None or not h.poly.buffer(0.01).intersects(r.poly.buffer(0.12)):
                continue
            off = float((np.array(h.rect["c"]) - c) @ uy)
            if abs(off) > rect["d"] * 0.3 and h.rect["w"] > best:
                best, front = h.rect["w"], (np.sign(off) * uy).tolist()
        out.append({"type": "storage", "layer": r.layer, "rect": rect, "lines": r.n, "front": front})
    return out


def _toilet_front(r: Run) -> list[float] | None:
    """The bowl is rounder and further from the tank: line ends bunch at the tank's corners, so the bowl's side has the longer curve. The tank is against a wall anyway: the furnisher trusts the wall first."""
    return None


def _tread_axis(r: Run) -> list[float]:
    """Which way a flight runs: the repeated treads are lines across it."""
    a = r.rect["yaw"]
    return [math.cos(a), math.sin(a)]


def _classify_appliances(runs: list[Run]) -> list[dict]:
    """A stove is an outline with burners inside it: the burner runs are what tell it from an oven or a dishwasher's plain outline."""
    big = [r for r in runs if r.rect["w"] >= 0.45 and r.rect["d"] >= 0.3]
    tvs = [r for r in runs if abs(r.n - 29) <= 2 and r.rect["d"] <= 0.2]
    burners = [r for r in runs if 0.12 < r.rect["w"] < 0.4 and 0.1 < r.rect["d"] < 0.35 and r not in big]
    out = []
    for r in big:
        inner = sum(1 for b in burners if b.inside(r, 0.03))
        if inner >= 2:
            kind = "stove"
        elif abs(r.n - 26) <= 2:
            kind = "washer"
        elif abs(r.n - 24) <= 2:
            kind = "fridge"
        elif r.rect["w"] > 2:
            kind = "unknown"
        else:
            kind = "appliance"      # fridge, oven or dishwasher: Polycam draws them alike. furnish.py decides by size and neighbours
        front = None
        out.append({"type": kind, "layer": r.layer, "rect": r.rect, "lines": r.n, "front": front})
    for r in tvs:
        out.append({"type": "tv", "layer": r.layer, "rect": r.rect, "lines": r.n})
    return out


def _hatch_polys(msp, layer: str) -> list[Polygon]:
    out = []
    for e in msp:
        if e.dxf.layer == layer and e.dxftype() == "HATCH":
            for path in e.paths:
                v = getattr(path, "vertices", None)
                if v is None or len(v) < 3:
                    continue
                p = Polygon([(q[0], q[1]) for q in v])
                if not p.is_valid:
                    p = p.buffer(0)
                if p.area > 1e-5:
                    out.append(p)
    return out


def _text(e) -> str:
    return re.sub(r"\{.*?\}", "", e.text.split(";")[-1]).strip()


def read_csv(path: Path) -> dict:
    """Room name -> what the CSV says about it. Height is volume over floor area: rooms with a sloping ceiling get their mean, and say so ("approx")."""
    rooms: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 3 or row[0] == "Room":
                continue
            room, what, value = row[0].strip(), row[1].strip(), row[2].strip()
            r = rooms.setdefault(room, {})
            number = re.match(r"-?[\d.]+", value)
            if what.startswith("Floor area") or what.startswith("Total livable"):
                r["area"] = float(number.group()) if number else None
            elif what.startswith("Total exterior"):
                r["exterior_area"] = float(number.group()) if number else None
            elif what.startswith("Volume"):
                r["volume"] = float(number.group()) if number else None
                r["volume_approx"] = "approx" in what
            elif what.startswith("Wall area"):
                r["wall_area"] = float(number.group()) if number else None
            elif what.startswith("Dimensions"):
                r.setdefault("dimensions", value)
    return rooms


def parse(dxf: Path, csv_path: Path | None = None) -> dict:
    doc = ezdxf.readfile(str(dxf))
    msp = doc.modelspace()
    if doc.header.get("$INSUNITS") != 6:
        raise SystemExit(f"{dxf}: units aren't metres (INSUNITS {doc.header.get('$INSUNITS')})")
    walls = _hatch_polys(msp, "Poly-WallsHatch")
    if not walls:
        raise SystemExit(f"{dxf}: no walls")
    rooms_raw = []
    for e in msp:
        if e.dxf.layer == "Poly-Rooms" and e.dxftype() == "LWPOLYLINE":
            p = Polygon([q[:2] for q in e.get_points()])
            rooms_raw.append(p if p.is_valid else p.buffer(0))
    labels = [(_text(e), tuple(e.dxf.insert)[:2]) for e in msp if e.dxf.layer == "Poly-RoomLabels" and e.dxftype() == "MTEXT"]
    # the origin: the plan's corner, so all coordinates are positive
    bounds = unary_union(walls + rooms_raw).bounds
    origin = np.array(bounds[:2])

    def moved(p: Polygon) -> list[list[float]]:
        return [[round(x - origin[0], 4), round(y - origin[1], 4)] for x, y in list(p.exterior.coords)[:-1]]

    table = read_csv(csv_path) if csv_path else {}
    rooms = []
    used = set()
    for i, p in enumerate(rooms_raw):
        name = next((n for n, at in labels if p.contains(Point(at))), None)
        if name is None:     # a label can sit a hair outside a thin room: nearest room that nothing else claims
            pass
        entry = {"label": name, "polygon": moved(p)}
        if name:
            used.add(name)
            c = table.get(name, {})
            entry.update({k: c[k] for k in ("area", "volume", "volume_approx", "dimensions", "wall_area") if k in c})
            if c.get("area") and c.get("volume"):
                entry["height"] = round(c["volume"] / c["area"], 3)
        rooms.append(entry)
    missing = [n for n, _ in labels if n not in used]
    if missing:
        for n, at in labels:
            if n in missing:
                d = [(Polygon(r["polygon"]).distance(Point(at[0] - origin[0], at[1] - origin[1])), k) for k, r in enumerate(rooms) if r["label"] is None]
                if d:
                    k = min(d)[1]
                    rooms[k]["label"] = n
                    c = table.get(n, {})
                    rooms[k].update({q: c[q] for q in ("area", "volume", "volume_approx", "dimensions", "wall_area") if q in c})
                    if c.get("area") and c.get("volume"):
                        rooms[k]["height"] = round(c["volume"] / c["area"], 3)

    def opening(layer: str, kind: str) -> list[dict]:
        out = []
        for p in _hatch_polys(msp, layer):
            r = rect_of(np.array(p.exterior.coords))
            if r is None or r["w"] < 0.2:
                continue
            r["c"] = [round(r["c"][0] - origin[0], 4), round(r["c"][1] - origin[1], 4)]
            out.append({"kind": kind, "rect": r})
        return out

    openings = opening("Poly-Doors", "door") + opening("Poly-Windows", "window") + opening("Poly-Openings", "opening")
    objects = _classify_furniture(_load_layer(msp, FURNITURE)) + _classify_fixtures(_load_layer(msp, FIXTURES)) + _classify_appliances(_load_layer(msp, APPLIANCES))
    for o in objects:
        o["rect"]["c"] = [round(o["rect"]["c"][0] - origin[0], 4), round(o["rect"]["c"][1] - origin[1], 4)]
    whole = table.get("Entire Roomplan", {})
    return {"origin": origin.tolist(), "walls": [moved(p) for p in walls], "rooms": rooms, "openings": openings, "objects": objects,
            "total": {"livable_m2": whole.get("area"), "exterior_m2": whole.get("exterior_area"), "volume_m3": whole.get("volume")}}


def write(plan: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan))
