"""A venue scene described as data (JSON), expanded into what the renderer and the physics need.

Primitives (all vertical extrusions, which is what a ground robot's world mostly is):
- walls: vertical segments with a material ("wood_wall", "glass", "glass_door", "dark_door", "curtain",
  "stone_wall", indoors also "painted", "dark_wood" and "window" (a window in a painted wall), outdoors "stone_clad", "office_facade", "shopfront", "bar_front"; "clear_glass" is
  see-through, "door_open" is an open doorway with only its frame above 2.25 m); `z` = [z0, z1] limits a
  wall's height (default: floor to sky), so upper floors can overhang an arcade; a wall entry can repeat a
  `pattern` of materials along its length;
- regions: rectangles with their own ceiling (a height with downlights, an arcade soffit, or none = sky),
  floor ("marble", "granite", "wood") and light ("indoor", "shade", "sun"); the scene's `default_region` covers
  the rest. Daylight is several times brighter than the lobby, so the camera's auto exposure has to adapt
  at the door, as on the robot;
- solids: a circle or rotated rectangle footprint extruded from z0 to z1 (pillars, table tops, posts,
  counters, bags, banner panels); furniture macros ("high_table", "stool", "chair", "banner", "bag",
  "bin", "desk", "screen", "pillar", and for offices "office_desk", "office_chair", "round_table", "monitor")
  expand into several solids;
- people: standing (pos + facing) or walking (a loop of waypoints, speed, pauses); drawn as billboards;
- animals: a dog on a leash, walking with its holder (a person id); a low obstacle the person checks miss;
- buttons: push buttons on a wall (an elevator call button): the face centre `pos` + `z`, the way the face
  points (`facing_deg`), the button and light-ring radii, how long the ring stays lit after a press, and the
  plate around it (`panel` width/height, `panel_dz` its centre above the button). Not obstacles: the wall
  behind them is. The renderer draws them and the sim lights the ring when the robot's hand touches the face.

A scene can `include` others (lists are joined, the first scene's start/bounds kept, bounds widened) and
`replace` walls of an included scene by name: `venue` = `lobby` + `plaza`, joined through the facade doors.

To add a reconstructed lobby later, write the same JSON (walls from the floor plan, solids from the
detected furniture). Coordinates: metres, x east, y north, heading 0 = +x, counter-clockwise positive.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

SCENES = Path(__file__).parent / "scenes"


TRANSPARENT = {"clear_glass"}
SKY = 1000.0  # m: "up to the sky"


@dataclass
class Wall:
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    mat: str
    u0: float = 0.0  # texture offset along the wall, so patterns continue across sub-segments
    name: str = ""
    z0: float = 0.0
    z1: float = SKY

    @property
    def transparent(self) -> bool:
        return self.mat in TRANSPARENT


@dataclass
class Region:
    name: str
    rect: Optional[Tuple[float, float, float, float]]  # x0, x1, y0, y1; None for the default region
    ceiling: Optional[float]  # m; None = open sky
    floor: str = "marble"
    light: str = "indoor"  # indoor | shade | sun
    lights: Optional[Tuple[float, float]] = (2.4, 2.4)  # downlight spacing, or None

    def contains(self, x: float, y: float) -> bool:
        if self.rect is None:
            return True
        x0, x1, y0, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1


@dataclass
class Animal:
    id: str
    kind: str  # "dog"
    look: str  # sprite id
    holder: str  # person id holding the leash
    length: float = 0.6  # m, nose to tail
    height: float = 0.45  # m, to the top of the head
    leash: float = 1.6  # m


@dataclass
class Solid:
    kind: str  # "circle" or "rect"
    cx: float
    cy: float
    z0: float
    z1: float
    mat: str
    r: float = 0.0  # circle
    hw: float = 0.0  # rect half width (local x) / half depth (local y), yaw in radians
    hd: float = 0.0
    yaw: float = 0.0
    cap: str = ""  # material of the top/bottom faces ("" = same as the sides, a little lighter)
    front: str = ""  # rect only: material of the local +y face (a banner print, a screen)
    name: str = ""
    obstacle: bool = True

    def bound_r(self) -> float:
        return self.r if self.kind == "circle" else math.hypot(self.hw, self.hd)


@dataclass
class Person:
    id: str
    look: str  # sprite id (people.py)
    pos: Tuple[float, float]
    facing: float  # radians
    height: float = 1.72
    path: List[Tuple[float, float]] = field(default_factory=list)  # walking loop; empty = standing
    speed: float = 0.7
    pause_s: float = 2.0
    waves: bool = False  # waves now and then when the robot comes close and looks at them


@dataclass
class Button:
    name: str
    label: str
    x: float  # centre of the button's face, metres
    y: float
    z: float
    facing: float  # radians: the direction the face points (its outward normal), toward whoever presses it
    radius: float = 0.025  # the button itself
    ring: float = 0.04  # outer radius of the light ring around it
    lit_s: float = 15.0  # how long the ring stays lit after a press
    panel: Tuple[float, float] = (0.12, 0.30)  # plate width, height
    panel_dz: float = 0.0  # plate centre above the button centre

    @property
    def normal(self) -> Tuple[float, float]:
        return math.cos(self.facing), math.sin(self.facing)

    def local(self, px: float, py: float, pz: float) -> Tuple[float, float, float]:
        """A world point in the button's frame: (depth in front of the face, sideways to the face's left, up)."""
        nx, ny = self.normal
        dx, dy = px - self.x, py - self.y
        return nx * dx + ny * dy, -ny * dx + nx * dy, pz - self.z


@dataclass
class Scene:
    name: str
    bounds: Tuple[float, float, float, float]
    ceiling_h: float
    light_spacing: Tuple[float, float]
    walls: List[Wall]
    solids: List[Solid]
    people: List[Person]
    start: Tuple[float, float, float]
    door: Dict[str, Any]
    regions: List[Region] = field(default_factory=list)
    default_region: Region = field(default_factory=lambda: Region("default", None, 3.6))
    animals: List[Animal] = field(default_factory=list)
    buttons: List[Button] = field(default_factory=list)
    sun: Tuple[float, float] = (math.radians(300.0), math.radians(32.0))  # azimuth toward the sun, elevation

    def region_at(self, x: float, y: float) -> Region:
        for r in self.regions:
            if r.contains(x, y):
                return r
        return self.default_region

    def world(self) -> Dict[str, object]:
        """The map for the viewer: the old keys (room, pillars, door) plus walls, boxes and people."""
        rounds = [s for s in self.solids if s.kind == "circle" and s.obstacle and s.z1 > 0.3]
        return {
            "name": self.name,
            "room": list(self.bounds),
            "pillars": [{"name": s.name or s.mat, "pos": [s.cx, s.cy], "r": s.r, "rgb": _map_rgb(s.mat)} for s in rounds if s.r >= 0.1],
            "door": self.door,
            "walls": [{"a": list(w.p1), "b": list(w.p2), "mat": w.mat, "z": [w.z0, min(w.z1, 99.0)]} for w in self.walls],
            "regions": [{"name": r.name, "rect": list(r.rect), "ceiling": r.ceiling, "floor": r.floor, "light": r.light}
                        for r in self.regions if r.rect is not None],
            "boxes": [
                {"name": s.name or s.mat, "pos": [s.cx, s.cy], "size": [2 * s.hw, 2 * s.hd], "yaw_deg": round(math.degrees(s.yaw), 1),
                 "h": s.z1, "rgb": _map_rgb(s.mat)}
                for s in self.solids if s.kind == "rect" and s.obstacle and s.z1 > 0.05 and s.z0 < 1.25  # what the robot can touch
            ],
            "buttons": [{"name": b.name, "label": b.label, "pos": [b.x, b.y], "z": b.z, "facing_deg": round(math.degrees(b.facing), 1)}
                        for b in self.buttons],
        }


def _map_rgb(mat: str) -> List[int]:
    table = {"wood": [150, 80, 40], "steel": [170, 170, 175], "chrome": [190, 190, 195], "white": [235, 235, 230],
             "black": [40, 40, 45], "cloth_black": [30, 30, 35], "stone": [190, 185, 175], "bag": [60, 50, 45]}
    for k, v in table.items():
        if mat.startswith(k):
            return v
    if mat.startswith("rgb:"):
        return [int(float(c) * 255) for c in mat[4:].split(",")]
    return [120, 120, 120]


# -- furniture macros -------------------------------------------------------------
def _expand(o: Dict[str, Any], n: int) -> List[Solid]:
    t = o["type"]
    x, y = o["pos"]
    yaw = math.radians(o.get("yaw_deg", 0.0))
    name = o.get("name", t)
    c, s = math.cos(yaw), math.sin(yaw)

    def at(lx: float, ly: float) -> Tuple[float, float]:
        return x + c * lx - s * ly, y + s * lx + c * ly

    if t == "pillar":  # wood-clad square pillar with a stone base, floor to ceiling
        w = o.get("size", 0.7) / 2
        return [Solid("rect", x, y, 0.0, 9.0, "wood_pillar", hw=w, hd=w, yaw=yaw, name=name)]
    if t == "round_pillar":
        return [Solid("circle", x, y, 0.0, 9.0, "wood_pillar", r=o.get("r", 0.35), name=name)]
    if t == "high_table":  # cocktail table: white top at 1.1 m, chrome post and foot
        r = o.get("r", 0.35)
        return [
            Solid("circle", x, y, 1.06, 1.1, o.get("top", "white"), r=r, name=name),
            Solid("circle", x, y, 0.03, 1.06, "chrome", r=0.03, name=name, obstacle=False),
            Solid("circle", x, y, 0.0, 0.03, "chrome", r=0.24, name=name, obstacle=False),
        ]
    if t == "stool":  # bar stool, black seat at 0.78 m
        return [
            Solid("circle", x, y, 0.74, 0.8, o.get("seat", "black"), r=0.19, name=name),
            Solid("circle", x, y, 0.0, 0.74, "chrome", r=0.025, name=name, obstacle=False),
            Solid("circle", x, y, 0.28, 0.3, "chrome", r=0.16, name=name, obstacle=False),
        ]
    if t == "chair":  # black conference chair, seat facing local +x
        mat = o.get("mat", "black")
        bx, by = at(-0.21, 0.0)
        out = [Solid("rect", x, y, 0.42, 0.47, mat, hw=0.23, hd=0.23, yaw=yaw, name=name),
               Solid("rect", bx, by, 0.47, 0.88, mat, hw=0.025, hd=0.23, yaw=yaw, name=name, obstacle=False)]
        for lx, ly in ((-0.2, -0.2), (-0.2, 0.2), (0.2, -0.2), (0.2, 0.2)):
            px, py = at(lx, ly)
            out.append(Solid("circle", px, py, 0.0, 0.42, "chrome", r=0.012, name=name, obstacle=False))
        return out
    if t == "banner":  # roll-up banner, print facing local +y
        w = o.get("width", 0.85)
        px, py = at(0.0, 0.0)
        return [Solid("rect", x, y, 0.0, 0.09, "steel", hw=w / 2 + 0.02, hd=0.1, yaw=yaw, name=name),
                Solid("rect", px, py, 0.09, o.get("height", 2.0), "white", hw=w / 2, hd=0.012, yaw=yaw,
                      front="banner:%d" % o.get("design", n), name=name)]
    if t == "desk":  # exhibitor / registration table with a black cloth to the floor
        sx, sy = o.get("size", [1.8, 0.75])
        return [Solid("rect", x, y, 0.0, 0.75, o.get("mat", "cloth_black"), hw=sx / 2, hd=sy / 2, yaw=yaw, name=name)]
    if t == "bag":
        sx, sy, sz = o.get("size", [0.32, 0.2, 0.42])
        return [Solid("rect", x, y, 0.0, sz, o.get("mat", "bag"), hw=sx / 2, hd=sy / 2, yaw=yaw, name=name)]
    if t == "bin":  # stainless steel waste bin
        return [Solid("circle", x, y, 0.0, o.get("h", 0.65), "steel", r=o.get("r", 0.13), name=name)]
    if t == "screen":  # TV on a black stand, screen facing local +y
        sx, sy = at(0.0, -0.05)
        return [Solid("rect", x, y, 0.0, 0.05, "black", hw=0.35, hd=0.3, yaw=yaw, name=name),
                Solid("rect", sx, sy, 0.05, 1.0, "black", hw=0.04, hd=0.04, yaw=yaw, name=name, obstacle=False),
                Solid("rect", x, y, 1.0, 1.75, "black", hw=0.62, hd=0.04, yaw=yaw, front="screen", name=name)]
    if t == "stone_pillar":  # outdoor arcade pillar: beige cladding; optional dark-blue sign on its local +y face
        w = o.get("size", 1.0) / 2
        out = [Solid("rect", x, y, 0.0, o.get("h", 5.0), "stone_pillar", hw=w, hd=w, yaw=yaw, name=name)]
        if o.get("sign"):
            sx, sy = at(0.0, w + 0.012)
            out.append(Solid("rect", sx, sy, 1.0, 3.6, "rgb:0.08,0.12,0.3", hw=0.3, hd=0.012, yaw=yaw, front="sign_blue",
                             name="sign", obstacle=False))
        return out
    if t == "cafe_table":  # small round terrace table, dark top
        return [Solid("circle", x, y, 0.72, 0.75, "dark_grey", r=o.get("r", 0.35), name=name),
                Solid("circle", x, y, 0.03, 0.72, "dark_grey", r=0.03, name=name, obstacle=False),
                Solid("circle", x, y, 0.0, 0.03, "dark_grey", r=0.22, name=name, obstacle=False)]
    if t == "cafe_chair":  # white terrace chair with dark green legs, seat facing local +x
        bx, by = at(-0.2, 0.0)
        out = [Solid("rect", x, y, 0.42, 0.47, "chair_white", hw=0.22, hd=0.22, yaw=yaw, name=name),
               Solid("rect", bx, by, 0.47, 0.8, "chair_white", hw=0.03, hd=0.23, yaw=yaw, name=name, obstacle=False)]
        for lx, ly in ((-0.18, -0.18), (-0.18, 0.18), (0.18, -0.18), (0.18, 0.18)):
            px, py = at(lx, ly)
            out.append(Solid("circle", px, py, 0.0, 0.42, "dark_green", r=0.012, name=name, obstacle=False))
        return out
    if t == "planter":  # long planter with a clipped hedge, along local x
        L, wd = o.get("length", 4.0), o.get("width", 0.7)
        return [Solid("rect", x, y, 0.0, 0.45, "planter", hw=L / 2, hd=wd / 2, yaw=yaw, name=name),
                Solid("rect", x, y, 0.45, o.get("h", 1.05), "hedge", hw=L / 2 - 0.05, hd=wd / 2 - 0.05, yaw=yaw, cap="hedge", name="hedge")]
    if t == "bollard":  # dark grey steel bollard
        return [Solid("circle", x, y, 0.0, 0.75, "bollard", r=0.085, name=name),
                Solid("circle", x, y, 0.0, 0.04, "bollard", r=0.16, name=name, obstacle=False)]
    if t == "office_desk":  # sit-stand desk: a white top on two T-legs (a column and a foot at each end)
        sx, sy = o.get("size", [1.6, 0.8])
        h = o.get("h", 0.74)
        out = [Solid("rect", x, y, h - 0.03, h, o.get("top", "desk_white"), hw=sx / 2, hd=sy / 2, yaw=yaw, name=name)]
        if sx >= 0.5 and sy >= 0.4:
            for lx in (-sx / 2 + 0.12, sx / 2 - 0.12):
                px, py = at(lx, 0.0)
                out.append(Solid("rect", px, py, 0.04, h - 0.03, o.get("legs", "steel"), hw=0.04, hd=0.035, yaw=yaw, name=name, obstacle=False))
                out.append(Solid("rect", px, py, 0.0, 0.04, o.get("legs", "steel"), hw=0.035, hd=sy / 2 - 0.06, yaw=yaw, name=name, obstacle=False))
        return out
    if t == "office_chair":  # swivel chair, seat facing local +x: chrome star base, white frame, mesh seat and back
        mesh, frame = o.get("mesh", "chair_mesh"), o.get("frame", "chair_white")
        bx, by = at(-0.22, 0.0)
        out = [Solid("circle", x, y, 0.03, 0.42, "chrome", r=0.03, name=name, obstacle=False)]
        for k in range(5):  # the star base: five spokes with a castor at each end
            a5 = yaw + k * 2 * math.pi / 5
            out.append(Solid("rect", x + 0.15 * math.cos(a5), y + 0.15 * math.sin(a5), 0.04, 0.08, "chrome", hw=0.15, hd=0.018,
                             yaw=a5, name=name, obstacle=False))
            out.append(Solid("circle", x + 0.3 * math.cos(a5), y + 0.3 * math.sin(a5), 0.0, 0.05, "black", r=0.025, name=name,
                             obstacle=False))
        out += [Solid("rect", x, y, 0.42, 0.5, mesh, hw=0.24, hd=0.24, yaw=yaw, cap=mesh, name=name),
                Solid("rect", bx, by, 0.52, 1.02, mesh, hw=0.025, hd=0.21, yaw=yaw, name=name, obstacle=False)]
        for ly in (-0.235, 0.235):  # the white frame around the back, and the armrests
            px, py = at(-0.22, ly)
            out.append(Solid("rect", px, py, 0.45, 1.04, frame, hw=0.035, hd=0.025, yaw=yaw, name=name, obstacle=False))
            px, py = at(-0.02, ly + (0.03 if ly > 0 else -0.03))
            out.append(Solid("rect", px, py, 0.62, 0.66, frame, hw=0.17, hd=0.03, yaw=yaw, name=name, obstacle=False))
        return out
    if t == "round_table":  # white round table on a chrome column and a round foot
        r, h = o.get("r", 0.5), o.get("h", 0.74)
        return [Solid("circle", x, y, h - 0.03, h, o.get("top", "desk_white"), r=r, name=name),
                Solid("circle", x, y, 0.03, h - 0.03, "chrome", r=0.04, name=name, obstacle=False),
                Solid("circle", x, y, 0.0, 0.03, "chrome", r=min(0.3, r * 0.6), name=name, obstacle=False)]
    if t == "monitor":  # computer screen on a desk at height h, screen facing local +y
        w = o.get("width", 0.6)
        h = o.get("h", 0.74)
        sx, sy = at(0.0, -0.06)
        return [Solid("rect", sx, sy, h, h + 0.02, "steel", hw=0.11, hd=0.09, yaw=yaw, name=name, obstacle=False),
                Solid("rect", sx, sy, h + 0.02, h + 0.2, "steel", hw=0.025, hd=0.015, yaw=yaw, name=name, obstacle=False),
                Solid("rect", x, y, h + 0.12, h + 0.12 + o.get("height", 0.36), "monitor_back", hw=w / 2, hd=0.015, yaw=yaw,
                      front="monitor", name=name)]
    if t == "box":
        sx, sy = o.get("size", [1.0, 1.0])
        z = o.get("z", [0.0, 1.0])
        return [Solid("rect", x, y, z[0], z[1], o.get("mat", "white"), hw=sx / 2, hd=sy / 2, yaw=yaw,
                      front=o.get("front", ""), name=name)]
    if t == "cylinder":
        z = o.get("z", [0.0, 1.0])
        return [Solid("circle", x, y, z[0], z[1], o.get("mat", "white"), r=o.get("r", 0.3), name=name)]
    raise ValueError("unknown object type %r" % t)


def _wall(a, b, mat: str, e: Dict[str, Any]) -> Wall:
    z0, z1 = e.get("z", [0.0, SKY])
    if mat == "door_open":  # an open doorway: walk through below the transom
        return Wall(a, b, "door_frame", name=e.get("name", ""), z0=max(z0, 2.25), z1=z1)
    return Wall(a, b, mat, name=e.get("name", ""), z0=z0, z1=z1)


def _walls(entries: List[Dict[str, Any]]) -> List[Wall]:
    out: List[Wall] = []
    for e in entries:
        (x1, y1), (x2, y2) = e["from"], e["to"]
        length = math.hypot(x2 - x1, y2 - y1)
        pattern = e.get("pattern")
        if not pattern:
            out.append(_wall((x1, y1), (x2, y2), e.get("mat", "wood_wall"), e))
            continue
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        pos, k = 0.0, 0
        while pos < length - 1e-6:
            mat, w = pattern[k % len(pattern)]
            w = min(float(w), length - pos)
            a = (x1 + ux * pos, y1 + uy * pos)
            b = (x1 + ux * (pos + w), y1 + uy * (pos + w))
            out.append(_wall(a, b, mat, e))
            pos += w
            k += 1
    return out


def _raw(source: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """The scene dict with its includes merged in."""
    if isinstance(source, dict):
        d = dict(source)
    else:
        p = Path(source)
        if not p.suffix:
            p = SCENES / ("%s.json" % source)
        d = json.loads(p.read_text())
    incs = d.pop("include", [])
    if not incs:
        return d
    merged: Dict[str, Any] = {}
    for inc in incs + [d]:
        sub = _raw(inc) if inc is not d else d
        for k, v in sub.items():
            if k == "walls":
                gone = {w.get("replace") for w in v if w.get("replace")}
                merged["walls"] = [w for w in merged.get("walls", []) if w.get("name") not in gone] + v
            elif isinstance(v, list) and k in ("objects", "people", "animals", "regions", "buttons"):
                merged[k] = merged.get(k, []) + v
            elif k == "bounds" and "bounds" in merged:
                b0 = merged["bounds"]
                merged["bounds"] = [min(b0[0], v[0]), max(b0[1], v[1]), min(b0[2], v[2]), max(b0[3], v[3])]
            elif k not in merged or sub is d:
                merged[k] = v
    return merged


def _region(r: Dict[str, Any], name: str = "default") -> Region:
    lights = r.get("lights", [2.4, 2.4])
    return Region(r.get("name", name), tuple(r["rect"]) if r.get("rect") else None, r.get("ceiling"),  # type: ignore[arg-type]
                  r.get("floor", "marble"), r.get("light", "indoor"), tuple(lights) if lights else None)  # type: ignore[arg-type]


def _button(b: Dict[str, Any], i: int) -> Button:
    x, y = b["pos"]
    panel = b.get("panel", [0.12, 0.30])
    return Button(b.get("name", "button %d" % (i + 1)), b.get("label", ""), float(x), float(y), float(b.get("z", 1.0)),
                  math.radians(float(b.get("facing_deg", 0.0))), float(b.get("radius", 0.025)), float(b.get("ring", 0.04)),
                  float(b.get("lit_s", 15.0)), (float(panel[0]), float(panel[1])), float(b.get("panel_dz", 0.0)))


def look_height(look: str) -> float:
    from .people import LOOKS

    return float(LOOKS.get(look, {}).get("h", 1.72))  # type: ignore[arg-type]


def load(source: Union[str, Path, Dict[str, Any], None] = None) -> Scene:
    """A scene from a JSON file, a dict, or the name of a built-in scene (default: the venue, lobby + plaza)."""
    d = _raw("venue" if source is None else source)
    solids: List[Solid] = []
    for i, o in enumerate(d.get("objects", [])):
        solids.extend(_expand(o, i))
    people = []
    for i, p in enumerate(d.get("people", [])):
        path = [tuple(q) for q in p.get("path", [])]
        pos = tuple(p.get("pos", path[0] if path else (0.0, 0.0)))
        look = p.get("look", "p%02d" % (i % 12 + 1))
        people.append(Person(p.get("id", "p%d" % i), look, pos,  # type: ignore[arg-type]
                             math.radians(p.get("facing_deg", 0.0)), p.get("height", look_height(look)), path,  # type: ignore[arg-type]
                             p.get("speed", 0.7), p.get("pause_s", 2.0), bool(p.get("waves", False))))
    st = d.get("robot_start", {"x": 0.0, "y": 0.0, "heading_deg": 0.0})
    walls = _walls(d["walls"])
    doors = [w for w in walls if w.mat in ("glass_door", "dark_door", "door_frame")]
    doors.sort(key=lambda w: abs(w.p1[0] - w.p2[0]) > 1e-6)  # the viewer draws the door on a wall along y: prefer one
    door = {"name": "door", "x": 0.0, "y0": 0.0, "y1": 0.0, "h": 2.2, "rgb": [110, 70, 40]}
    if doors:  # the viewer's map draws one door as a vertical line at x between y0 and y1
        w = doors[0]
        door = {"name": "door", "x": w.p1[0], "y0": min(w.p1[1], w.p2[1]), "y1": max(w.p1[1], w.p2[1]), "h": 2.2,
                "rgb": [110, 70, 40], "a": list(w.p1), "b": list(w.p2)}
    return Scene(
        name=d.get("name", "scene"),
        bounds=tuple(d["bounds"]),  # type: ignore[arg-type]
        ceiling_h=float(d.get("ceiling_h", 3.6)),
        light_spacing=tuple(d.get("light_spacing", [2.4, 2.4])),  # type: ignore[arg-type]
        walls=walls,
        solids=solids,
        people=people,
        start=(float(st["x"]), float(st["y"]), math.radians(float(st.get("heading_deg", 0.0)))),
        door=door,
        regions=[_region(r) for r in d.get("regions", [])],
        default_region=_region(d.get("default_region", {"ceiling": float(d.get("ceiling_h", 3.6)),
                                                         "lights": d.get("light_spacing", [2.4, 2.4])})),
        animals=[Animal(a.get("id", "a%d" % i), a.get("kind", "dog"), a.get("look", "dog1"), a["holder"], a.get("length", 0.6),
                        a.get("height", 0.45), a.get("leash", 1.6)) for i, a in enumerate(d.get("animals", []))],
        buttons=[_button(b, i) for i, b in enumerate(d.get("buttons", []))],
        sun=(math.radians(d.get("sun", {}).get("azimuth_deg", 300.0)), math.radians(d.get("sun", {}).get("elevation_deg", 32.0))),
    )


# -- collision ----------------------------------------------------------------------
def _seg_dist(px: float, py: float, a: Tuple[float, float], b: Tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    ex, ey = bx - ax, by - ay
    L2 = ex * ex + ey * ey
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / L2))
    return math.hypot(px - (ax + t * ex), py - (ay + t * ey))


def solid_dist(s: Solid, px: float, py: float) -> float:
    """Distance from a point to the solid's footprint (0 inside)."""
    if s.kind == "circle":
        return max(0.0, math.hypot(px - s.cx, py - s.cy) - s.r)
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    lx = c * (px - s.cx) + sn * (py - s.cy)
    ly = -sn * (px - s.cx) + c * (py - s.cy)
    qx, qy = max(abs(lx) - s.hw, 0.0), max(abs(ly) - s.hd, 0.0)
    return math.hypot(qx, qy)


def collides(scene: Scene, x: float, y: float, radius: float, people_xy: Optional[List[Tuple[float, ...]]] = None,
             body_h: float = 1.25, animals_xy: Optional[List[Tuple[float, ...]]] = None) -> Optional[str]:
    """What a body of `radius` at (x, y) would touch, or None. Only solids below `body_h` count.
    People are 0.22 m round; animals are (x, y, radius)."""
    for w in scene.walls:
        if w.z0 < body_h and _seg_dist(x, y, w.p1, w.p2) < radius:
            return "glass" if w.transparent else "wall"
    for s in scene.solids:
        if s.obstacle and s.z0 < body_h and solid_dist(s, x, y) < radius:
            return s.name or s.mat
    for q in people_xy or []:
        if math.hypot(x - q[0], y - q[1]) < radius + 0.22:
            return "person"
    for q in animals_xy or []:
        if math.hypot(x - q[0], y - q[1]) < radius + q[2]:
            return "dog"
    return None
