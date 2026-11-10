"""A plan's building: walls with real openings, floors, ceilings, skirting, frames, glass, door leaves, and the colliders that go with them.

Real from the plan: every wall footprint, opening position and width, room polygon, and (from the CSV's volume over area) room height.
Assumed, and said so in world.json's notes: the heights of doors and windows unless sources.json gives them, the wall thickness Polycam draws, which way a door swings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import deps

deps.ready()

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box as sbox  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import mesh as M  # noqa: E402
import pieces as P  # noqa: E402
import plan_dxf  # noqa: E402

GAP_FILL_MIN = 0.12             # m: a stretch of the plan's outline with no wall under it, longer than this, gets a wall. Shorter is a mitre's corner
WALL_T_FILL = 0.1
SKIRT_H, SKIRT_T = 0.07, 0.012
HEIGHT_SNAP = 0.12              # rooms within this of the common height share it: scan noise, and a step in a ceiling you can walk under looks like a mistake
LEAF_T = 0.04
NOTCH_REACH = 1.2               # m
SLIT = 0.08                     # m
KNEE = 0.6                      # m: where a slope meets the wall at the lowest, whatever the fit says
ROOF_FITS_RMS = 0.03            # m: a gable this good, with rooms this different in height, is what's there
ROOF_HEIGHT_RANGE = 0.35        # m
HEAD = 1.34                     # m: the robot's height and a little: lower than this under a slope, it can't stand
TILE_SKIN = 0.006               # m
PAINT_SKIN = 0.002              # m
WINDOW_MIN = 0.7                # m tall
DOOR_HEAD_CLEAR = 0.05          # a door head stays this far under a low ceiling


@dataclass
class Roof:
    """A gable fitted to the rooms' mean heights: the source's volumes hold the shape of a sloping ceiling. Flat for half_flat each side of the ridge, then falling at `tan` per metre, down to a knee wall."""
    axis: int           # the ridge's coordinate is along this axis of the plan: 0 x, 1 y
    ridge: float
    half_flat: float
    tan: float
    top: float
    rms: float

    def at(self, x, y):
        t = np.abs((x if self.axis == 0 else y) - self.ridge)
        return np.maximum(self.top - self.tan * np.maximum(t - self.half_flat, 0.0), KNEE)

    @property
    def pitch_deg(self) -> float:
        return math.degrees(math.atan(self.tan))


def fit_roof(rooms: list[dict]) -> tuple[Roof | None, float]:
    """The gable that best explains each room's mean height: a search over ridge axis and place, pitch and flat part, with the height following. Returns it and what a plain flat ceiling's error would be."""
    cells = []
    for r in rooms:
        p = Polygon(r["polygon"])
        p = p if p.is_valid else p.buffer(0)
        x0, y0, x1, y1 = p.bounds
        X, Y = np.meshgrid(np.arange(x0, x1, 0.1), np.arange(y0, y1, 0.1))
        inside = shapely.contains_xy(p, X.ravel(), Y.ravel())
        if inside.any():
            cells.append((X.ravel()[inside], Y.ravel()[inside], r["height"], r["area"]))
    if len(cells) < 3:
        return None, 0.0
    h, w = np.array([c[2] for c in cells]), np.array([c[3] for c in cells])
    plain = float(np.sqrt(np.average((h - np.average(h, weights=w)) ** 2, weights=w)))
    best = None
    for axis in (0, 1):
        lo, hi = min(c[axis].min() for c in cells), max(c[axis].max() for c in cells)
        for ridge in np.arange(lo, hi, 0.2):
            for pitch in range(20, 60, 5):
                tan = math.tan(math.radians(pitch))
                for half_flat in np.arange(0, 3.1, 0.5):
                    down = np.array([(tan * np.maximum(np.abs(c[axis] - ridge) - half_flat, 0.0)).mean() for c in cells])
                    top = float(np.sum(w * (h + down)) / w.sum())
                    err = float(np.sqrt(np.sum(w * (h - (top - down)) ** 2) / w.sum()))
                    if best is None or err < best[0]:
                        best = (err, axis, float(ridge), float(half_flat), tan, top)
    err, axis, ridge, half_flat, tan, top = best
    return Roof(axis, round(ridge, 3), half_flat, tan, round(top, 3), round(err, 3)), plain


@dataclass
class Opening:
    kind: str                   # door, window, opening
    rect: dict
    z0: float
    z1: float
    exterior: bool = False
    u: np.ndarray = None        # along the wall
    v: np.ndarray = None        # across it
    centre: np.ndarray = None
    width: float = 0.0
    cut: Polygon = None
    ok_clear: bool = True
    leaf: dict | None = None


@dataclass
class Room:
    index: int
    label: str | None
    poly: Polygon
    height: float
    source_height: float | None
    area_plan: float | None
    kind: str = "other"
    id: str = ""
    objects: list = field(default_factory=list)
    interior: Polygon = None
    tiled: bool = False


class Shell:
    def __init__(self, plan: dict, opts: dict):
        self.plan, self.opts = plan, opts
        self.notes: list[str] = []
        self.door_h = float(opts.get("door_h", 2.0))
        self.sill = float(opts.get("window_sill", 0.9))
        self.head = float(opts.get("window_head", 2.1))
        self.walls_raw = [Polygon(w) for w in plan["walls"]]
        self.walls_raw = [w if w.is_valid else w.buffer(0) for w in self.walls_raw]
        self._rooms()
        self._openings()
        self._close_gaps()
        self.footprint = unary_union([r.poly for r in self.rooms] + [self.solid]).buffer(SLIT, join_style=2).buffer(-SLIT, join_style=2).buffer(0)
        self.cuts = unary_union([o.cut for o in self.openings])
        self.solid_cut = self.solid.difference(self.cuts).buffer(0)
        self.height = max(r.height for r in self.rooms)
        for r in self.rooms:
            r.interior = r.poly.difference(self.solid).buffer(0)
        self.colliders: list[P.Box] = []
        self._cap_openings()

    def _cap_openings(self):
        """Nothing goes through its ceiling: door heads stop under a low one, and a window under a slope comes down with it. Before colliders and drawing, which both use the result."""
        for o in self.openings:
            over = self._ceiling_over(o) - DOOR_HEAD_CLEAR
            if o.kind == "window":
                if self.roof and o.z1 > over:
                    o.z1 = over
                    o.z0 = max(min(o.z0, o.z1 - WINDOW_MIN), 0.2)
            else:
                o.z1 = min(o.z1, over)

    def _rooms(self):
        labelled = [r for r in self.plan["rooms"] if r.get("label")]
        heights = [r["height"] for r in labelled if r.get("height")]
        common = float(np.median(heights)) if heights else float(self.opts.get("ceiling", 2.4))
        if not heights:
            self.notes.append(f"ceiling height assumed {common} m: the source has none")
        self.common_height = common
        self.rooms: list[Room] = []
        for i, r in enumerate(self.plan["rooms"]):
            p = Polygon(r["polygon"])
            p = p if p.is_valid else p.buffer(0)
            h = r.get("height") or common
            snapped = common if abs(h - common) < HEIGHT_SNAP else h
            self.rooms.append(Room(i, r.get("label"), p, round(snapped, 3), r.get("height"), r.get("area")))
        self.roof = None
        known = [r for r in self.plan["rooms"] if r.get("label") and r.get("height") and (r.get("area") or 0) >= 0.8]
        wanted = self.opts.get("roof")
        if known and wanted is not False and (wanted or max(r["height"] for r in known) - min(r["height"] for r in known) >= ROOF_HEIGHT_RANGE):
            roof, plain = fit_roof(known)
            if roof and (wanted or roof.rms <= ROOF_FITS_RMS):
                self.roof = roof
                for r in self.rooms:
                    r.height = roof.top
                why = " The fit is loose; photos of the unit show slopes" if wanted else ""
                self.notes.append(f"a sloping ceiling, fitted to the rooms' volumes: a gable of {roof.pitch_deg:.0f} degrees with its ridge at {'xy'[roof.axis]} = {roof.ridge} m, {roof.top} m high, flat for {roof.half_flat} m each side. It explains the rooms' mean heights to {roof.rms * 100:.1f} cm, against {plain * 100:.1f} cm for a flat one.{why}")
        low = [r for r in self.rooms if r.label and r.height < common - HEIGHT_SNAP]
        if low:
            self.notes.append("flat ceilings at each room's mean height (volume over floor area) where the source's rooms are lower, so a sloping ceiling is drawn flat: " + ", ".join(f"{r.label} {r.height:.2f} m" for r in low))

    def _openings(self):
        self.openings: list[Opening] = []
        rooms = unary_union([r.poly for r in self.rooms])
        walls = unary_union(self.walls_raw)
        for o in self.plan["openings"]:
            rect = o["rect"]
            a = rect["yaw"]
            u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            c = np.array(rect["c"])
            cut = plan_dxf.rect_polygon({"c": rect["c"], "w": rect["w"], "d": max(rect["d"], WALL_T_FILL) + 0.1, "yaw": a})
            if o["kind"] == "window":
                z0, z1 = self.sill, self.head
            else:
                z0, z1 = 0.0, self.door_h
            sides = [c + s * 0.35 * v for s in (-1, 1)]
            outside = [not rooms.contains(Point(p)) for p in sides]
            self.openings.append(Opening(o["kind"], rect, z0, z1, exterior=any(outside), u=u, v=v, centre=c, width=rect["w"], cut=cut))
        self.solid = unary_union(self.walls_raw + [plan_dxf.rect_polygon({"c": o.rect["c"], "w": o.rect["w"], "d": max(o.rect["d"], 0.06), "yaw": o.rect["yaw"]}) for o in self.openings]).buffer(0)
        self._bridge_notches()

    def _bridge_notches(self):
        """A door whose far side is outside every room polygon but with a room just beyond it: a real passage the scan left out of its rooms (a door, a metre of nothing, then a gap in the next room's wall). It becomes floor."""
        for o in self.openings:
            if o.kind == "window" or not o.exterior:
                continue
            rooms = unary_union([r.poly for r in self.rooms])
            for sign in (1.0, -1.0):
                if rooms.contains(Point(*(o.centre + sign * 0.35 * o.v))):
                    continue
                reach = next((t for t in np.arange(0.2, NOTCH_REACH, 0.05) if rooms.contains(Point(*(o.centre + sign * t * o.v)))), None)
                if reach is None:
                    continue
                a, b = o.centre + sign * 0.02 * o.v, o.centre + sign * (reach + 0.03) * o.v
                notch = LineString([a, b]).buffer(o.width / 2, cap_style=2)
                if notch.intersection(unary_union(self.walls_raw)).area > 0.35 * notch.area:
                    continue        # a wall is in the way: it really is outside
                self.rooms.append(Room(len(self.rooms), None, notch, self.common_height, None, None))
                o.exterior = False
                self.notes.append(f"a door {o.width:.2f} m wide at {tuple(round(float(v), 1) for v in o.centre)} opens onto {reach:.2f} m that no room in the plan covers, then another room: drawn as floor")
                break

    def _close_gaps(self):
        """Where the plan's outline has no wall, the scan didn't see one. Nothing lives outside, so a wall goes there: a wall the source doesn't show, and the notes say where."""
        union = unary_union([r.poly for r in self.rooms]).buffer(SLIT, join_style=2).buffer(-SLIT, join_style=2).buffer(0)      # a traced plan's rooms can leave a slit where they're open to each other
        added = []
        for g in M.polygons(union):
            line = LineString(g.exterior.coords)
            rest = line.difference(self.solid.buffer(0.02))
            parts = list(rest.geoms) if hasattr(rest, "geoms") else ([rest] if not rest.is_empty else [])
            for part in parts:
                if part.length > GAP_FILL_MIN:
                    # straight pieces each: one collider's box round a line that turns a corner fills the room inside the corner
                    coords = list(part.coords)
                    added += [LineString([a, b]).buffer(WALL_T_FILL / 2, cap_style=2) for a, b in zip(coords[:-1], coords[1:]) if math.dist(a, b) > 0.01]
                    self.notes.append(f"added a wall the plan doesn't have, {part.length:.2f} m, closing the outline at {tuple(round(v, 1) for v in part.centroid.coords[0])}")
        if added:
            self.solid = unary_union([self.solid] + added).buffer(0)
            self.walls_raw += added

    def ceiling_at(self, x: float, y: float) -> float:
        if self.roof:
            return float(self.roof.at(x, y))
        r = self.room_at(x, y)
        return r.height if r else self.height

    def room_at(self, x: float, y: float) -> Room | None:
        p = Point(x, y)
        for r in self.rooms:
            if r.poly.contains(p):
                return r
        best = min(self.rooms, key=lambda r: r.poly.distance(p))
        return best if best.poly.distance(p) < 0.4 else None

    # ---- colliders
    def wall_colliders(self) -> list[P.Box]:
        out, H = [], self.height
        for i, w in enumerate(self.walls_raw):
            for piece in M.polygons(w.difference(self.cuts)):
                if piece.area < 0.002:
                    continue
                rect = plan_dxf.rect_of(np.array(piece.exterior.coords))
                out.append(P.Box(f"wall{i}", (rect["c"][0], rect["c"][1], H / 2), (rect["w"] / 2, max(rect["d"], 0.02) / 2, H / 2), rect["yaw"], "wall"))
        for k, o in enumerate(self.openings):
            thick = max(o.rect["d"], 0.06)
            base = {"c": o.rect["c"], "w": o.rect["w"], "d": thick, "yaw": o.rect["yaw"]}
            cx, cy = o.rect["c"]
            if o.z1 < H:
                out.append(P.Box(f"lintel{k}", (cx, cy, (o.z1 + H) / 2), (base["w"] / 2, thick / 2, (H - o.z1) / 2), o.rect["yaw"], "wall"))
            if o.z0 > 0:
                out.append(P.Box(f"sill{k}", (cx, cy, o.z0 / 2), (base["w"] / 2, thick / 2, o.z0 / 2), o.rect["yaw"], "wall"))
                out.append(P.Box(f"window{k}", (cx, cy, (o.z0 + o.z1) / 2), (base["w"] / 2, 0.02, (o.z1 - o.z0) / 2), o.rect["yaw"], "window"))
            elif o.exterior:
                out.append(P.Box(f"closed_door{k}", (cx, cy, o.z1 / 2), (base["w"] / 2, 0.02, o.z1 / 2), o.rect["yaw"], "door"))
        return out

    # ---- what's drawn
    def draw(self, vis: M.Visual, floor_materials: dict):
        H = self.height
        wall = P.mat(vis, "wall")
        wall.add(M.extrude(self.solid_cut, 0, H, top=True))
        for o in self.openings:
            piece = plan_dxf.rect_polygon({"c": o.rect["c"], "w": o.rect["w"], "d": max(o.rect["d"], 0.06), "yaw": o.rect["yaw"]})
            piece = piece.intersection(self.solid).buffer(0)
            if o.z1 < H:
                wall.add(M.extrude(piece, o.z1, H, top=True, bottom=True))
            if o.z0 > 0:
                wall.add(M.extrude(piece, 0, o.z0, top=True))
            if o.kind == "window":
                self._window(vis, o)
            elif o.kind == "door":
                self._door_frame(vis, o)
        # floors, each room's own material, up under the walls
        for r in self.rooms:
            mat = floor_materials[r.kind if r.kind in floor_materials else "default"]
            mat.add(M.flat(r.poly.buffer(0.052, join_style=2), 0.0, True))
        # ceilings
        ceil = vis.material("ceiling", "ceiling", P.Palette.MATERIALS["ceiling"][1], 0.92)
        if self.roof:
            self._draw_roof(ceil)
        else:
            for r in self.rooms:
                for p in M.polygons(r.poly.buffer(0.052, join_style=2)):
                    ceil.add(M.flat(p, r.height, False))
            self._soffits(vis)
        self._skirting(vis)
        self._wet_walls(vis)

    def _draw_roof(self, ceil: M.Bucket, within=None, lower: float = 0.0, slopes_only: bool = False):
        """The floor's outline cut along the roof's fold lines: each piece is one plane, its height from the gable. Walls run on above it, where nobody sees them."""
        whole = self.footprint.buffer(0.06, join_style=2) if within is None else within
        x0, y0, x1, y1 = whole.bounds
        roof = self.roof
        flat_half = roof.half_flat
        foot = (roof.top - KNEE) / roof.tan + flat_half
        marks = [-1e3, -foot, -flat_half, flat_half, foot, 1e3]
        for a, b, slope in zip(marks[:-1], marks[1:], (0.0, 1.0, 0.0, -1.0, 0.0)):
            if slopes_only and slope == 0.0:
                continue
            t0, t1 = roof.ridge + a, roof.ridge + b
            band = sbox(t0, y0 - 1, t1, y1 + 1) if roof.axis == 0 else sbox(x0 - 1, t0, x1 + 1, t1)
            for piece in M.polygons(whole.intersection(band)):
                v, n, f = M.flat(piece, 0.0, False)
                if not len(v):
                    continue
                v = v.copy()
                v[:, 2] = roof.at(v[:, 0], v[:, 1]) - lower
                # down the slope: the normal leans towards the eaves
                lean = np.zeros(3)
                lean[roof.axis] = roof.tan * slope
                nrm = np.array([0.0, 0.0, -1.0]) + lean
                nrm = nrm / np.linalg.norm(nrm)
                ceil.add((v, np.tile(nrm, (len(v), 1)), f))

    def roof_colliders(self) -> list[P.Box]:
        """Where the slope is too low for the robot to stand: a bar at head height over the whole strip, so it stops there. Not the slope itself: nothing the robot does reaches higher."""
        if not self.roof:
            return []
        roof = self.roof
        reach = (roof.top - HEAD) / roof.tan + roof.half_flat
        x0, y0, x1, y1 = self.footprint.bounds
        low, high = (x0, x1) if roof.axis == 0 else (y0, y1)
        out = []
        for a, b in ((low - 0.2, roof.ridge - reach), (roof.ridge + reach, high + 0.2)):
            if b - a < 0.02:
                continue
            c = (a + b) / 2
            if roof.axis == 0:
                centre, half = (c, (y0 + y1) / 2, HEAD + 0.1), ((b - a) / 2, (y1 - y0) / 2 + 0.2, 0.1)
            else:
                centre, half = ((x0 + x1) / 2, c, HEAD + 0.1), ((x1 - x0) / 2 + 0.2, (b - a) / 2, 0.1)
            out.append(P.Box("wall_roof", centre, half, 0.0, "roof"))
        return out

    def _ceiling_over(self, o: Opening) -> float:
        if self.roof:
            ends = [o.centre + s * o.u * o.width / 2 for s in (-1, 1)]
            return min(float(self.roof.at(*p)) for p in ends)
        hs = [r.height for r in self.rooms if r.poly.buffer(0.1).contains(Point(*o.centre)) or r.poly.distance(Point(*o.centre)) < 0.12]
        return min(hs) if hs else self.height

    def _soffits(self, vis: M.Visual):
        """Between two rooms open to each other with ceilings at different heights: the step down."""
        ceil = vis.material("ceiling", "ceiling", P.Palette.MATERIALS["ceiling"][1], 0.92)
        for i, a in enumerate(self.rooms):
            for b in self.rooms[i + 1:]:
                if abs(a.height - b.height) < 0.01:
                    continue
                shared = a.poly.boundary.intersection(b.poly.boundary)
                shared = shared.difference(self.solid.buffer(0.01)) if not shared.is_empty else shared
                segs = list(shared.geoms) if hasattr(shared, "geoms") else ([shared] if not shared.is_empty else [])
                z0, z1 = sorted((a.height, b.height))
                for s in segs:
                    if s.geom_type != "LineString" or s.length < 0.05:
                        continue
                    ceil.add(M.extrude(s.buffer(0.015, cap_style=2), z0, z1, top=False))

    def _skirting(self, vis: M.Visual):
        """A strip along every wall at floor level, stopping at doors: the room's edge minus itself shrunk by the strip's thickness."""
        full = unary_union([self.solid.difference(unary_union([o.cut for o in self.openings if o.kind != "window"] or [Polygon()]))]).buffer(0)
        free = self.footprint.difference(full).buffer(0)
        strip = free.difference(free.buffer(-SKIRT_T, join_style=2)).buffer(0)
        P.mat(vis, "trim").add(M.extrude(strip, 0, SKIRT_H, top=True))

    def _wet_walls(self, vis: M.Visual):
        """Wet-room panels to door height: a thin skin on the wall's face, stopping at openings. The plan doesn't say what the walls are: noted."""
        tiled = P.style("bath") == "tile"
        skin = P.mat(vis, "bath_tile" if tiled else "tile_wall")
        any_wet = False
        for r in self.rooms:
            if r.kind not in ("bathroom", "laundry") or not r.label:
                continue
            free = r.interior
            ring = free.difference(free.buffer(-TILE_SKIN, join_style=2)).buffer(0)
            ring = ring.difference(self.cuts.buffer(0.01)).buffer(0)
            up = r.height - 0.01 if tiled else min(2.1, r.height - 0.02)
            if self.roof:
                up = min(up, KNEE + 0.3)
            skin.add(M.extrude(ring, 0.0 if tiled else SKIRT_H, up, top=True))       # tile goes to the floor, and to the ceiling
            any_wet = True
        if any_wet and not tiled:
            self.notes.append("panelled walls in wet rooms are assumed: the plan doesn't say what they are")
        self._paint_rooms(vis)

    def _paint_rooms(self, vis: M.Visual):
        """A room the photos show in its own colour: a skin of paint on its walls, above the skirting, short of the openings."""
        for rid, rgb in self.opts.get("look", {}).get("rooms", {}).items():
            r = next((q for q in self.rooms if q.id == rid or q.label == rid), None)
            if r is None or r.interior.is_empty:
                continue
            free = r.interior
            ring = free.difference(free.buffer(-PAINT_SKIN, join_style=2)).buffer(0)
            ring = ring.difference(self.cuts.buffer(0.01)).buffer(0)
            name = f"paint_{rid}"
            b = vis.material(name, "wall", list(rgb) + ([1.0] if len(rgb) == 3 else []), 0.92)
            b.made_of = "paint"
            b.add(M.extrude(ring, SKIRT_H, r.height - 0.004, top=False))
            if self.roof:       # under a slope the slope is wall: painted like the walls, as in the photos
                self._draw_roof(b, within=r.interior.buffer(-0.001), lower=0.003, slopes_only=True)

    def _window(self, vis: M.Visual, o: Opening):
        f = P.Frame(o.centre[0], o.centre[1], math.atan2(o.u[1], o.u[0]))
        w, z0, z1 = o.width, o.z0, o.z1
        depth = max(o.rect["d"], 0.06) / 2 + 0.008
        trim = P.mat(vis, "window_frame")
        rail = 0.05
        trim.add(f.m(M.z_box(w / 2, 0.03, z0, z0 + rail)))
        trim.add(f.m(M.z_box(w / 2, 0.03, z1 - rail, z1)))
        trim.add(f.m(M.z_box(rail / 2, 0.03, z0, z1, -w / 2 + rail / 2)))
        trim.add(f.m(M.z_box(rail / 2, 0.03, z0, z1, w / 2 - rail / 2)))
        if w > 1.1:        # a real window this wide has a mullion
            trim.add(f.m(M.z_box(0.022, 0.028, z0 + rail, z1 - rail)))
        # the reveal: architrave on the inside, and a sill you could set a mug on. Which side is inside: towards the room
        P.glass(vis).add(f.m(M.z_box(w / 2 - rail, 0.004, z0 + rail, z1 - rail)))
        inside = self._inside_sign(o)
        trim.add(f.m(M.z_box(w / 2 + 0.05, 0.045 + depth / 2, z0 - 0.025, z0, 0, inside * (depth / 2 + 0.01))))

    def _inside_sign(self, o: Opening) -> float:
        rooms = unary_union([r.poly for r in self.rooms])
        a = rooms.contains(Point(*(o.centre + 0.3 * o.v)))
        b = rooms.contains(Point(*(o.centre - 0.3 * o.v)))
        return 1.0 if a and not b else (-1.0 if b and not a else 1.0)

    def _door_frame(self, vis: M.Visual, o: Opening):
        f = P.Frame(o.centre[0], o.centre[1], math.atan2(o.u[1], o.u[0]))
        w, z = o.width, o.z1
        t = max(o.rect["d"], 0.06) / 2 + 0.015
        trim = P.mat(vis, "trim")
        band = 0.055
        for s in (-1, 1):
            trim.add(f.m(M.z_box(band / 2, t, 0, z + band, s * (w / 2 + band / 2 - 0.012))))
        trim.add(f.m(M.z_box(w / 2 + band - 0.012, t, z - 0.004, z + band)))

    def draw_leaf(self, vis: M.Visual, o: Opening, hinge_side: float, swing: float, angle: float):
        """A leaf hinged at one jamb. Open at `angle` from the wall's line: 0 closed. The hinge is on the swing side's wall face."""
        hx = o.u * (hinge_side * (o.width / 2 - 0.012))
        fy = o.v * (swing * (max(o.rect["d"], 0.06) / 2 + 0.002))
        base = math.atan2(o.u[1], o.u[0]) + (0 if hinge_side < 0 else math.pi)
        turn = base + (swing * angle if hinge_side < 0 else -swing * angle)
        f = P.Frame(o.centre[0] + hx[0] + fy[0], o.centre[1] + hx[1] + fy[1], turn)
        w = o.width - 0.03
        P.mat(vis, "door").add(f.m(M.z_box(w / 2, LEAF_T / 2, 0.008, o.z1 - 0.006, w / 2, 0)))
        h = P.mat(vis, "chrome")
        for s in (-1, 1):
            h.add(f.m(M.z_box(0.055, 0.008, 1.0, 1.016, w - 0.08, s * (LEAF_T / 2 + 0.028))))
            h.add(f.m(M.z_box(0.008, 0.015, 1.0, 1.016, w - 0.035, s * (LEAF_T / 2 + 0.012))))
        return P.Box("door_leaf", tuple(f.point((w / 2, 0, o.z1 / 2))), (w / 2, LEAF_T / 2, o.z1 / 2), f.yaw, "door")

    def wall_rects(self) -> list[list[float]]:
        """The app's Plan is axis-aligned rectangles: straight walls are one each, a diagonal becomes small squares along it."""
        out = []
        for piece in M.polygons(self.solid_cut):
            x0, y0, x1, y1 = piece.bounds
            step = 0.12
            for ax in np.arange(x0, x1, step):
                for ay in np.arange(y0, y1, step):
                    cell = piece.intersection(sbox(ax, ay, min(ax + step, x1), min(ay + step, y1)))
                    if cell.area > 0.25 * step * step:
                        a, b, c, d = cell.bounds
                        out.append([a, c, b, d])
        # merge neighbours in a row, or a straight wall is hundreds of boxes
        out = sorted(out, key=lambda r: (round(r[2], 2), r[0]))
        merged: list[list[float]] = []
        for r in out:
            if merged and abs(merged[-1][2] - r[2]) < 0.01 and abs(merged[-1][3] - r[3]) < 0.01 and abs(merged[-1][1] - r[0]) < 0.01:
                merged[-1][1] = r[1]
            else:
                merged.append(list(r))
        return [[round(v, 3) for v in r] for r in merged]
