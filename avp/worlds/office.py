"""A scan already reduced to a simulator scene (src/r1ai/simworld/scenes/, tools/scan_scene/build_scene.py) as a world package.

Its walls and objects keep the scan's positions. It has no rooms with names: one open floor, so one room. What the scene's voxels call `box` are the scan's furniture cells, 10 cm columns with
the points' colour: they stay what they are, because an office's shelves and kitchen came out of the scan that way, and read at a distance rather than close up.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import deps

deps.ready()

import numpy as np  # noqa: E402
from shapely.geometry import LineString, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import furnish as F  # noqa: E402
import mesh as M  # noqa: E402
import pieces as P  # noqa: E402
import shell as S  # noqa: E402

WALL_T = 0.1
ENOUGH_OF_BOUNDS = 0.55 # the walls enclose at least this much of the scan's bounding box, once closed: the building, not one room of it
CELLS_TOUCH = 0.06      # m
ON_THE_FLOOR = 0.3      # m
DOORLESS = 1.3          # m: a wall starting above this is a beam, nothing you walk into


def _colour(o: dict) -> list[float]:
    mat = o.get("mat", "rgb:0.7,0.7,0.7")
    return [float(v) for v in mat[4:].split(",")] if mat.startswith("rgb:") else [0.7, 0.7, 0.7]


def _bounds(group: list[dict]) -> tuple:
    def side(o, axis):
        return o.get("size", [0.1, 0.1])[axis] / 2
    return (min(o["pos"][0] - side(o, 0) for o in group), min(o["pos"][1] - side(o, 1) for o in group), max(o["pos"][0] + side(o, 0) for o in group), max(o["pos"][1] + side(o, 1) for o in group),
            min(o.get("z", [0, 1])[0] for o in group), max(o.get("z", [0, 1])[1] for o in group))


def _touching(cells: list[dict]) -> list[list[dict]]:
    """Cells in groups: side by side within a hair, in plan."""
    parent = list(range(len(cells)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, a in enumerate(cells):
        for j, b in enumerate(cells[:i]):
            gx = abs(a["pos"][0] - b["pos"][0]) - (a.get("size", [0.1, 0.1])[0] + b.get("size", [0.1, 0.1])[0]) / 2
            gy = abs(a["pos"][1] - b["pos"][1]) - (a.get("size", [0.1, 0.1])[1] + b.get("size", [0.1, 0.1])[1]) / 2
            if gx < CELLS_TOUCH and gy < CELLS_TOUCH:
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i, c in enumerate(cells):
        groups.setdefault(find(i), []).append(c)
    return list(groups.values())


class OfficeShell(S.Shell):
    """Shell's surface for the rest of the build (footprint, rooms, colliders, drawing), filled from a scene's walls instead of a plan's polygons."""

    def __init__(self, scene: dict):
        self.scene, self.plan, self.opts, self.notes = scene, {"objects": []}, {}, []
        self.roof = None
        self.door_h, self.sill, self.head = 2.1, 0.0, scene["ceiling_h"]
        self.height = self.common_height = float(scene["ceiling_h"])
        self.walls = scene["walls"]
        stand = [LineString([w["from"], w["to"]]).buffer(WALL_T / 2, cap_style=2) for w in self.walls if w["z"][0] < DOORLESS]
        self.solid = unary_union(stand).buffer(0)
        # The scan's bounds aren't the building: its walls are. Closed over the gaps a scan leaves (doors nobody scanned through, stretches of wall it missed), and filled in.
        x0, x1, y0, y1 = scene["bounds"]
        bounds_area = (x1 - x0) * (y1 - y0)
        for radius in np.arange(0.4, 3.0, 0.2):
            closed = self.solid.buffer(radius, join_style=2).buffer(-radius, join_style=2)
            big = max(M.polygons(closed), key=lambda p: Polygon(p.exterior).area)
            if Polygon(big.exterior).area > ENOUGH_OF_BOUNDS * bounds_area:
                break
        self.outline = Polygon(big.exterior).buffer(0)
        gaps = self.outline.boundary.difference(self.solid.buffer(0.03))
        pieces = [g for g in (gaps.geoms if hasattr(gaps, "geoms") else [gaps]) if g.length > 0.1]
        segments = [(a, b) for g in pieces for a, b in zip(list(g.coords)[:-1], list(g.coords)[1:]) if np.hypot(a[0] - b[0], a[1] - b[1]) > 0.02]
        if segments:
            self.notes.append(f"{sum(g.length for g in pieces):.1f} m of outside wall added where the scan left gaps wider than a door: closing them took a radius of {radius:.1f} m")
            added = [LineString([a, b]).buffer(WALL_T / 2, cap_style=2) for a, b in segments]
            stand += added
            self.solid = unary_union([self.solid] + added).buffer(0)
            self.walls = list(self.walls) + [{"from": list(a), "to": list(b), "z": [0.0, self.height], "mat": "painted", "name": "added"} for a, b in segments]
        self.solid_cut = self.solid
        self.walls_raw = stand
        self.openings = []
        self.cuts = None
        self.footprint = self.outline
        room = S.Room(0, "Office", self.outline, self.height, self.height, None, kind="other", id="office")
        room.interior = self.outline.difference(self.solid).buffer(0)
        room.objects = []
        self.rooms = [room]
        self.colliders = []

    def wall_colliders(self) -> list[P.Box]:
        out = []
        for i, w in enumerate(self.walls):
            a, b = np.array(w["from"], float), np.array(w["to"], float)
            length = float(np.linalg.norm(b - a))
            if length < 0.01:
                continue
            c = (a + b) / 2
            z0, z1 = w["z"]
            out.append(P.Box(f"wall{i}", (c[0], c[1], (z0 + z1) / 2), (length / 2, WALL_T / 2, (z1 - z0) / 2), math.atan2(*(b - a)[::-1]), "wall"))
        return out

    def draw(self, vis: M.Visual, floor_materials: dict):
        for i, w in enumerate(self.walls):
            a, b = np.array(w["from"], float), np.array(w["to"], float)
            length = float(np.linalg.norm(b - a))
            if length < 0.01:
                continue
            yaw = math.atan2(*(b - a)[::-1])
            f = P.Frame((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, yaw)
            z0, z1 = w["z"]
            mat = w.get("mat", "painted")
            if mat == "window":
                self._glass_wall(vis, f, length, z0, z1)
            elif mat == "dark_wood":
                P.mat(vis, "walnut").add(f.m(M.z_box(length / 2, WALL_T / 2, z0, z1)))
            elif mat == "elevator_door":
                P.mat(vis, "steel").add(f.m(M.z_box(length / 2, WALL_T / 2, z0, z1)))
                P.mat(vis, "seam").add(f.m(M.z_box(0.004, WALL_T / 2 + 0.002, z0, min(z1, 2.1))))
            else:
                P.mat(vis, "wall").add(f.m(M.z_box(length / 2, WALL_T / 2, z0, z1)))
        floor_materials["default"].add(M.flat(self.outline, 0.0, True))
        vis.material("ceiling", "ceiling", P.Palette.MATERIALS["ceiling"][1], 0.92).add(M.flat(self.outline, self.height, False))

    def _glass_wall(self, vis: M.Visual, f: P.Frame, length: float, z0: float, z1: float):
        """A window band as the scan's lines give it: floor to ceiling, with mullions a metre or so apart."""
        P.glass(vis).add(f.m(M.z_box(length / 2, 0.006, z0, z1)))
        panes = max(1, round(length / 1.2))
        frame = P.mat(vis, "black")
        for k in range(panes + 1):
            x = -length / 2 + k * length / panes
            frame.add(f.m(M.z_box(0.022, 0.035, z0, z1, x)))
        for z in (z0 + 0.02, z1 - 0.02):
            frame.add(f.m(M.z_box(length / 2, 0.035, z - 0.02, z + 0.02)))

    def wall_rects(self) -> list[list[float]]:
        return [[round(r.bounds[0], 3), round(r.bounds[2], 3), round(r.bounds[1], 3), round(r.bounds[3], 3)] for r in self.walls_raw]


class OfficeFurnisher(F.Furnisher):
    """The scene's own objects where it put them."""

    def __init__(self, shell: OfficeShell, vis: M.Visual, seed: int):
        super().__init__(shell, vis, seed)

    def run(self):
        room = self.shell.rooms[0]
        cells: list[dict] = []
        for o in self.shell.scene["objects"]:
            t = o["type"]
            x, y = o["pos"]
            yaw = math.radians(o.get("yaw_deg", 0.0))
            f = P.Frame(x, y, yaw)
            if t == "office_desk":
                w, d = o["size"]
                h = o.get("h", 0.74)
                self.boxes += P.desk(self.vis, f, w, d, h)
                self.surfaces.append(F.Surface("counter", f, w, d, h, room))
            elif t == "office_chair":
                self.boxes += P.office_chair(self.vis, f)
            elif t == "monitor":
                P.monitor(self.vis, f, o.get("width", 0.6), o.get("height", 0.36), o.get("h", 0.74))
            elif t == "box":
                cells.append(o)
            else:
                self.notes.append(f"a scene object of type {t} isn't drawn")
        self._furniture_from_cells(cells, room)
        self.notes.append("walls, desks, chairs and monitors as the scan's reduction placed them; the scan has no ceiling lights, doors or floor plan of rooms")

    def _furniture_from_cells(self, cells: list[dict], room: S.Room):
        """The scan's furniture came out as 10 cm columns with the points' colour. Up close that's a pile of bricks. What touches and stands on the floor is one piece of furniture of the same size, in the scan's place; what floats is ceiling fixtures and scan noise, and goes."""
        groups = _touching(cells)
        kept, dropped = 0, 0
        for group in groups:
            x0, y0, x1, y1, z0, z1 = _bounds(group)
            area = sum(o.get("size", [0.1, 0.1])[0] * o.get("size", [0.1, 0.1])[1] for o in group)
            if z0 > ON_THE_FLOOR or (len(group) < 2 and area < 0.03) or z1 < 0.15:
                dropped += 1
                continue
            dx, dy = x1 - x0, y1 - y0
            tops = sorted(o.get("z", [0, 1])[1] for o in group)
            height = min(tops[int(0.8 * (len(tops) - 1))], self.shell.height - 0.25)
            o = {"rect": {"c": [(x0 + x1) / 2, (y0 + y1) / 2], "w": max(dx, dy), "d": max(min(dx, dy), 0.12), "yaw": 0.0 if dx >= dy else math.pi / 2}, "_room": room}
            yaw, w, d = F.orient(self.shell, o)
            f = F.frame_of(o, yaw)
            rgb = np.mean([_colour(c) for c in group], axis=0)
            wood = "cabinet" if rgb.mean() > 0.55 else ("walnut" if rgb.mean() < 0.3 else "oak")
            w, d = max(w, 0.2), max(d, 0.14)
            if height > 1.3:
                self.boxes += P.wardrobe(self.vis, f, w, d, height, wood)
            elif w * d > 0.05:
                self.boxes += P.sideboard(self.vis, f, w, d, height, wood, 0.45)
            else:
                P.mat(self.vis, wood).add(f.m(M.rounded_box((w / 2, d / 2, height / 2), 0.012, 1, (0, 0, height / 2))))
                self.boxes.append(P.Box("cell", tuple(f.point((0, 0, height / 2))), (w / 2, d / 2, height / 2), f.yaw))
            kept += 1
        self.notes.append(f"the scan's furniture cells are replaced: {kept} generated cabinets and sideboards at their places and sizes, whatever they really are; {dropped} floating bits (ceiling fixtures, noise) dropped")


def build(world_id: str, source: dict, physics: bool = True, render: bool = True) -> dict:
    import build_world as B

    t0 = time.time()
    scene = json.loads((deps.ROOT / source["scene"]).read_text())
    shell = OfficeShell(scene)
    vis = M.Visual()
    furn = OfficeFurnisher(shell, vis, B.fnv(world_id) % 97)
    furn.run()
    return B.package(world_id, source, shell, vis, furn, physics, render, t0)
