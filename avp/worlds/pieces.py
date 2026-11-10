"""Furniture and fittings, each drawn and collided from a footprint on the plan, generated with the proportions of the real thing. SimReady's models were tried first: decimated, its chairs, toilets, wash-stands, appliances and sofas came out torn.

A piece works in a local frame: x across its width, y towards its front, z up, origin at the middle of its footprint on the floor. Frame turns that into the world and collects
box colliders, which are all physics needs of it and keep a tick short.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import deps

deps.ready()

import numpy as np  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import Point, box as sbox  # noqa: E402

import mesh as M  # noqa: E402


@dataclass
class Box:
    """A collider: centre, half sizes, yaw. friction None = MuJoCo's default for the geom."""
    name: str
    c: tuple
    h: tuple
    yaw: float = 0.0
    surface: str = ""       # a name for what a task's region can refer to


class Frame:
    def __init__(self, x: float, y: float, yaw: float, z: float = 0.0):
        self.t, self.yaw, self.R = np.array([x, y, z], float), yaw, M.rz(yaw)

    def m(self, mesh):
        return M.moved(mesh, self.R, self.t)

    def point(self, p) -> np.ndarray:
        return self.R @ np.asarray(p, float) + self.t


class Palette:
    """Colours of a real Norwegian flat: white walls, oak, grey textiles. One draw call per material, so a limited set on purpose. rough/metal as PBR."""

    MATERIALS = {
        "sofa": ("static", [0.42, 0.42, 0.44, 1], 0.95), "sofa_cushion": ("static", [0.47, 0.47, 0.49, 1], 0.95), "wall": ("wall", [0.99, 0.985, 0.97, 1], 0.92), "ceiling": ("ceiling", [0.98, 0.98, 0.96, 1], 0.92),
        "trim": ("static", [0.97, 0.97, 0.95, 1], 0.5), "door": ("static", [0.95, 0.95, 0.93, 1], 0.45),
        "wet_wall": ("wall", [0.90, 0.92, 0.92, 1], 0.35), "seam": ("static", [0.72, 0.72, 0.70, 1], 0.9),
        "oak": ("static", [0.72, 0.56, 0.40, 1], 0.6), "walnut": ("static", [0.36, 0.25, 0.17, 1], 0.55), "birch": ("static", [0.84, 0.74, 0.60, 1], 0.6),
        "white_gloss": ("static", [0.96, 0.96, 0.95, 1], 0.28), "cabinet": ("static", [0.93, 0.93, 0.90, 1], 0.45), "worktop": ("static", [0.30, 0.28, 0.26, 1], 0.32),
        "wood_worktop": ("static", [0.70, 0.52, 0.34, 1], 0.45), "steel": ("static", [0.74, 0.75, 0.77, 1], 0.32),
        "black": ("static", [0.05, 0.05, 0.06, 1], 0.3), "black_glass": ("static", [0.02, 0.02, 0.025, 1], 0.12), "chrome": ("static", [0.82, 0.83, 0.85, 1], 0.2),
        "sheet": ("static", [0.95, 0.95, 0.94, 1], 0.9), "duvet": ("static", [0.82, 0.84, 0.86, 1], 0.92), "duvet_warm": ("static", [0.84, 0.76, 0.68, 1], 0.92),
        "throw": ("static", [0.34, 0.42, 0.46, 1], 0.95), "pillow": ("static", [0.96, 0.96, 0.95, 1], 0.92), "cushion_rust": ("static", [0.66, 0.36, 0.22, 1], 0.95),
        "cushion_teal": ("static", [0.22, 0.42, 0.46, 1], 0.95), "rug": ("static", [0.62, 0.60, 0.55, 1], 0.98), "rug_dark": ("static", [0.30, 0.33, 0.36, 1], 0.98),
        "curtain": ("static", [0.88, 0.85, 0.78, 1], 0.95), "plant": ("static", [0.20, 0.38, 0.18, 1], 0.7), "pot": ("static", [0.78, 0.70, 0.60, 1], 0.7),
        "lamp": ("static", [0.95, 0.92, 0.82, 1], 0.6), "tile_wall": ("static", [0.93, 0.94, 0.94, 1], 0.25), "towel": ("static", [0.76, 0.82, 0.84, 1], 0.95),
        "basket": ("static", [0.75, 0.60, 0.40, 1], 0.9), "art_a": ("static", [0.30, 0.42, 0.52, 1], 0.7), "art_b": ("static", [0.80, 0.62, 0.44, 1], 0.7),
        "book_a": ("static", [0.55, 0.20, 0.18, 1], 0.8), "book_b": ("static", [0.18, 0.28, 0.42, 1], 0.8), "book_c": ("static", [0.80, 0.74, 0.60, 1], 0.8),
        "radiator": ("static", [0.92, 0.92, 0.90, 1], 0.5), "cushion_bed": ("static", [0.45, 0.33, 0.30, 1], 0.95), "leather": ("static", [0.36, 0.25, 0.18, 1], 0.55), "tread": ("static", [0.66, 0.50, 0.35, 1], 0.55), "shower_tray": ("static", [0.95, 0.95, 0.96, 1], 0.2),
    }
    GLASS = ("glass", [0.72, 0.84, 0.90, 0.16], 0.1)
    # what a colour is made of, for the light bake's finishes (avp/house_app/bake/Surface.swift): grain, weave, tile joints
    MADE_OF = {"wall": "paint", "ceiling": "paint", "wet_wall": "paint", "trim": "paint", "door": "paint", "seam": "plastic", "oak": "wood", "walnut": "wood", "birch": "wood", "tread": "wood", "basket": "wood",
               "white_gloss": "ceramic", "cabinet": "plastic", "worktop": "stone", "wood_worktop": "wood", "steel": "metal", "chrome": "metal", "black": "paint", "black_glass": "gloss", "sheet": "fabric", "sofa": "fabric", "sofa_cushion": "fabric",
               "duvet": "fabric", "duvet_warm": "fabric", "throw": "fabric", "pillow": "fabric", "cushion_rust": "fabric", "cushion_teal": "fabric", "rug": "rug", "rug_dark": "rug", "curtain": "fabric",
               "plant": "leaf", "pot": "ceramic", "lamp": "fabric", "tile_wall": "tile", "towel": "fabric", "art_a": "art", "art_b": "art", "book_a": "fabric", "book_b": "fabric", "book_c": "fabric",
               "radiator": "paint", "shower_tray": "ceramic", "kitchen_front": "plastic", "handle": "fabric", "vanity": "wood", "vanity_top": "stone", "bath_tile": "tile", "bedspread": "fabric",
               "bed_frame": "fabric", "chair_seat": "fabric", "chair_frame": "paint", "leather": "fabric", "sink": "metal", "tap": "metal", "heater": "paint", "frame": "wood", "dining_top": "wood", "coffee_top": "wood", "mirror": "paint",
               "toilet": "ceramic", "cushion_bed": "fabric"}
    METAL = {"steel", "chrome"}
    # parts that a world's look can colour on their own, and what they are without one
    ALIAS = {"kitchen_front": "cabinet", "kitchen_carcass": "seam", "handle": "steel", "sink": "steel", "tap": "chrome", "hob": "black_glass", "bath_tile": "tile_wall",
             "vanity": "oak", "vanity_top": "white_gloss", "mirror": "chrome", "mirror_glass": "chrome", "shower_frame": "chrome", "heater": "radiator", "frame": "walnut", "chair_frame": "oak",
             "chair_seat": "throw", "bed_frame": "oak", "bedspread": "duvet", "dining_top": "oak", "coffee_top": "walnut", "appliance": "steel", "wardrobe": "cabinet", "window_frame": "trim", "toilet": "white_gloss"}


LOOK: dict = {}         # a world's own colours: material name -> [r, g, b] or [r, g, b, a] (sRGB), from sources.json's "look"
STYLE: dict = {}        # and its shapes: handle (bar | leather), chair (spindle | cantilever), bed (wood | upholstered), bath (panels | tile), mirror (rect | round), ...


def set_look(look: dict | None):
    """A world's look for this build: colours by material, and `style`. Everything not named keeps the defaults."""
    look = dict(look or {})
    STYLE.clear()
    STYLE.update(look.pop("style", {}))
    look.pop("rooms", None)
    look.pop("from", None)
    LOOK.clear()
    LOOK.update(look)


def style(key: str, default: str = "") -> str:
    return str(STYLE.get(key, default))


def mat(vis: M.Visual, name: str) -> M.Bucket:
    base = Palette.ALIAS.get(name, name)
    kind, rgba, rough = Palette.MATERIALS[base]
    if name in LOOK:
        c = list(LOOK[name])
        rgba = c + [1.0] if len(c) == 3 else c
    elif base in LOOK and name == base:
        c = list(LOOK[base])
        rgba = c + [1.0] if len(c) == 3 else c
    metal = name in Palette.METAL or base in Palette.METAL and name not in ("vanity", "mirror_glass")
    if name in LOOK and name in ("sink", "tap", "handle", "mirror", "shower_frame") and max(rgba[:3]) < 0.2:
        metal = False       # black fittings: matt black, not polished metal
    b = vis.material(name, kind, rgba, rough, 1.0 if metal else 0.0)
    b.made_of = Palette.MADE_OF.get(name, Palette.MADE_OF.get(base))
    return b


def glass(vis: M.Visual) -> M.Bucket:
    kind, rgba, rough = Palette.GLASS
    return vis.material("glass", kind, rgba, rough)


def bed(vis: M.Visual, f: Frame, w: float, d: float, seed: int, top: float = 0.52) -> list[Box]:
    """Head at -y, foot at +y: frame, legs, headboard, mattress, a slept-under duvet, pillows, a throw across the foot."""
    d = max(d, 1.6)
    head = -d / 2
    looked = "bed_frame" in LOOK or "bedspread" in LOOK
    frame_mat = mat(vis, "bed_frame") if looked else mat(vis, "walnut" if seed % 2 else "oak")
    cover = mat(vis, "bedspread") if looked else mat(vis, "duvet_warm" if seed % 3 == 0 else "duvet")
    base_top = top - 0.2
    if style("bed") == "upholstered":        # a continental bed: a fabric base nearly to the floor, short black feet, no wooden frame
        frame_mat.add(f.m(M.rounded_box((w / 2, d / 2 - 0.03, (base_top - 0.06) / 2), 0.03, 2, (0, 0.03, (base_top + 0.06) / 2))))
        for sx in (-1, 1):
            for sy in (-1, 1):
                mat(vis, "black").add(f.m(M.moved(M.cylinder(0.02, 0, 0.065, 10), t=(sx * (w / 2 - 0.1), sy * (d / 2 - 0.12) + 0.03, 0))))
    else:
        frame_mat.add(f.m(M.rounded_box((w / 2, d / 2 - 0.03, (base_top - 0.12) / 2), 0.012, 1, (0, 0.03, (base_top + 0.12) / 2))))
        for sx in (-1, 1):
            for sy in (-1, 1):
                frame_mat.add(f.m(M.moved(M.cylinder(0.022, 0, 0.13, 10, 0.03), t=(sx * (w / 2 - 0.07), sy * (d / 2 - 0.1) + 0.03, 0))))
    if style("headboard", "yes") != "no":
        frame_mat.add(f.m(M.rounded_box((w / 2 + 0.02, 0.03, 0.47), 0.012 if style("bed") != "upholstered" else 0.025, 2, (0, head + 0.02, 0.47))))
    mat(vis, "sheet").add(f.m(M.rounded_box((w / 2 - 0.01, d / 2 - 0.07, 0.1), 0.05, 4, (0, 0.03, base_top + 0.1))))
    hang = 0.32 if style("pillows") == "piled" else 0.2      # a bedspread that falls to near the floor at the sides
    cover.add(f.m(M.moved(M.soft_slab(w, d - 0.54, top - 0.015, 0.06, hang, seed), t=(0, 0.26, 0))))
    pillows = max(1, int(w // 0.68))
    for i in range(pillows):
        x = (i - (pillows - 1) / 2) * (w / pillows)
        hw = min(w / pillows / 2 - 0.025, 0.36)
        mat(vis, "pillow").add(f.m(M.moved(M.pillow((hw, 0.23, 0.085), 40, 20), M.rz(0.03 * (i - 0.5)), (x, head + 0.3, top + 0.1))))
    if style("pillows") == "piled":         # the photos' beds: square cushions leaning on the pillows, a folded towel pair at the foot
        for i in range(pillows):
            x = (i - (pillows - 1) / 2) * (w / pillows)
            c, sn = math.cos(1.1), math.sin(1.1)
            R = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])
            mat(vis, "cushion_bed").add(f.m(M.moved(M.pillow((min(w / pillows / 2 - 0.06, 0.26), 0.26, 0.07), 30, 16), R, (x, head + 0.48, top + 0.2))))
        for k, dx in enumerate((-0.12, 0.12)):
            mat(vis, "towel").add(f.m(M.rounded_box((0.16, 0.11, 0.035), 0.03, 2, (dx, d / 2 - 0.45, top + 0.035 + 0.0))))
    if style("throw", "yes") != "no":
        mat(vis, "throw").add(f.m(M.moved(M.soft_slab(w, 0.42, top + 0.05, 0.015, 0.22, seed + 5, (48, 16), 0.05), t=(0, d / 2 - 0.34, 0))))
    return [Box("bed", tuple(f.point((0, 0.03, top / 2))), (w / 2, d / 2 - 0.03, top / 2), f.yaw, "bed"), Box("headboard", tuple(f.point((0, head + 0.02, 0.47))), (w / 2 + 0.02, 0.03, 0.47), f.yaw)]


def table(vis: M.Visual, f: Frame, w: float, d: float, height: float, wood: str = "oak", round_: bool = False, base: str = "") -> list[Box]:
    """base: "" a column on a foot, "pedestal" a ribbed wooden drum, "cross" black crossed legs."""
    top = mat(vis, wood)
    t = 0.028
    if round_:
        scale = (w / 2, d / 2, 1)
        top.add(f.m(M.moved(M.cylinder(1.0, height - t, height, 48), scale=scale)))
        r = min(w, d) / 2
        if base == "pedestal":
            ribs = 28
            for k in range(ribs):
                a = 2 * math.pi * k / ribs
                rr = r * 0.32
                top.add(f.m(M.moved(M.box((0.012, 0.02, (height - t) / 2)), M.rz(a), (rr * math.cos(a), rr * math.sin(a), (height - t) / 2))))
        elif base == "cross":
            leg = mat(vis, "black")
            for a in (0.0, math.pi / 2):
                leg.add(f.m(M.moved(M.box((r * 0.7, 0.012, 0.012)), M.rz(a), (0, 0, 0.012))))
            leg.add(f.m(M.cylinder(0.025, 0.02, height - t, 12)))
        else:
            leg = mat(vis, "black" if wood != "oak" else wood)
            leg.add(f.m(M.cylinder(0.04, 0.01, height - t, 16)))
            leg.add(f.m(M.moved(M.cylinder(1.0, 0, 0.018, 28), scale=(min(w, d) * 0.3, min(w, d) * 0.3, 1))))
        # a circle in three boxes: what's on the table near its edge has to stay on it
        top_z = tuple(f.point((0, 0, height - t / 2)))
        return [Box("table_top", top_z, (w * 0.46, d * 0.19, t / 2), f.yaw, "table"), Box("table_top", top_z, (w * 0.19, d * 0.46, t / 2), f.yaw, "table"), Box("table_top", top_z, (w * 0.35, d * 0.35, t / 2), f.yaw, "table"),
                Box("table_leg", tuple(f.point((0, 0, (height - t) / 2))), (0.05, 0.05, (height - t) / 2), f.yaw)]
    top.add(f.m(M.rounded_box((w / 2, d / 2, t / 2), 0.008, 1, (0, 0, height - t / 2))))
    boxes = [Box("table_top", tuple(f.point((0, 0, height - t / 2))), (w / 2, d / 2, t / 2), f.yaw, "table")]
    apron = height - t - 0.05
    top.add(f.m(M.z_box(w / 2 - 0.06, 0.01, apron, height - t, 0, d / 2 - 0.05)))
    top.add(f.m(M.z_box(w / 2 - 0.06, 0.01, apron, height - t, 0, -d / 2 + 0.05)))
    top.add(f.m(M.z_box(0.01, d / 2 - 0.06, apron, height - t, w / 2 - 0.05, 0)))
    top.add(f.m(M.z_box(0.01, d / 2 - 0.06, apron, height - t, -w / 2 + 0.05, 0)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (w / 2 - 0.05), sy * (d / 2 - 0.05)
            top.add(f.m(M.moved(M.cylinder(0.018, 0, height - t, 10, 0.026), t=(x, y, 0))))
            boxes.append(Box("table_leg", tuple(f.point((x, y, (height - t) / 2))), (0.026, 0.026, (height - t) / 2), f.yaw))
    return boxes


def _doors(vis: M.Visual, f: Frame, w: float, y: float, z0: float, z1: float, door_w: float, handle: str = "steel", body: str = "cabinet", vertical_handle: bool = True, leather: bool = False):
    """Door fronts along x at y, each a slightly proud panel with a handle, with dark gaps between them where the carcass shows. leather: a folded leather tab at the top corner, as the units' kitchens have."""
    n = max(1, round(w / door_w))
    dw = w / n
    for i in range(n):
        x = -w / 2 + (i + 0.5) * dw
        mat(vis, body).add(f.m(M.rounded_box((dw / 2 - 0.003, 0.009, (z1 - z0) / 2 - 0.003), 0.004, 1, (x, y + 0.009, (z0 + z1) / 2))))
        side = -1 if i % 2 == 0 else 1
        if leather:
            zc = z1 - 0.05 if z1 < 1.2 else z0 + 0.06
            tab = mat(vis, "handle")
            tab.add(f.m(M.rounded_box((0.014, 0.004, 0.032), 0.003, 1, (x + side * (dw / 2 - 0.05), y + 0.022, zc))))
            tab.add(f.m(M.rounded_box((0.014, 0.012, 0.004), 0.003, 1, (x + side * (dw / 2 - 0.05), y + 0.012, zc + (0.03 if z1 < 1.2 else -0.03)))))
        elif vertical_handle:
            hz = min((z1 - z0) * 0.22, 0.14)
            zc = z1 - 0.06 - hz if z1 < 1.2 else (z0 + z1) / 2
            mat(vis, handle).add(f.m(M.rounded_box((0.006, 0.012, hz), 0.004, 1, (x + side * (dw / 2 - 0.035), y + 0.028, zc))))
        else:
            mat(vis, handle).add(f.m(M.rounded_box((min(dw * 0.22, 0.09), 0.012, 0.006), 0.004, 1, (x, y + 0.028, z1 - 0.045))))


def wardrobe(vis: M.Visual, f: Frame, w: float, d: float, height: float = 2.05, body: str = "cabinet") -> list[Box]:
    mat(vis, "seam").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.02, 0.08, height, 0, -0.01)))
    mat(vis, body).add(f.m(M.z_box(w / 2, d / 2 - 0.018, height - 0.02, height, 0, -0.018)))
    mat(vis, body).add(f.m(M.z_box(w / 2, d / 2 - 0.05, 0, 0.08, 0, -0.05)))
    _doors(vis, f, w, d / 2 - 0.022, 0.085, height - 0.025, 0.5, body=body)
    return [Box("wardrobe", tuple(f.point((0, 0, height / 2))), (w / 2, d / 2, height / 2), f.yaw)]


def sideboard(vis: M.Visual, f: Frame, w: float, d: float, height: float = 0.78, body: str = "oak", door_w: float = 0.55) -> list[Box]:
    mat(vis, "seam").add(f.m(M.z_box(w / 2 - 0.01, d / 2 - 0.02, 0.12, height - 0.025, 0, 0)))
    mat(vis, body).add(f.m(M.rounded_box((w / 2, d / 2, 0.012), 0.004, 1, (0, 0, height - 0.012))))
    _doors(vis, f, w - 0.02, d / 2 - 0.022, 0.125, height - 0.028, door_w, body=body, vertical_handle=False)
    for sx in (-1, 1):
        for sy in (-1, 1):
            mat(vis, "black").add(f.m(M.moved(M.cylinder(0.014, 0, 0.125, 8), t=(sx * (w / 2 - 0.04), sy * (d / 2 - 0.04), 0))))
    return [Box("sideboard", tuple(f.point((0, 0, height / 2))), (w / 2, d / 2, height / 2), f.yaw, "sideboard")]


def counter(vis: M.Visual, f: Frame, w: float, d: float, height: float = 0.9, thick: float = 0.035, doors: bool = True, top: str = "worktop", overhang: float = 0.02) -> list[Box]:
    """A kitchen base run: carcass, plinth, door fronts, worktop. Local +y is the room."""
    body = height - thick
    mat(vis, "kitchen_carcass" if top == "worktop" else "seam").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.05, 0.1, body, 0, -0.02)))
    mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.09, 0, 0.1, 0, -0.04)))
    if doors:
        kitchen = top == "worktop"
        _doors(vis, f, w, d / 2 - 0.03, 0.105, body - 0.004, 0.6 if kitchen else 0.5, handle="handle" if kitchen else "steel", body="kitchen_front" if kitchen else "cabinet", vertical_handle=False, leather=kitchen and style("handle") == "leather")
    mat(vis, top).add(f.m(M.z_box(w / 2 + 0.002, d / 2 + overhang / 2, body, height, 0, overhang / 2)))
    return [Box("counter", tuple(f.point((0, 0, height / 2))), (w / 2, d / 2, height / 2), f.yaw, "counter")]


def wall_cabinet(vis: M.Visual, f: Frame, w: float, d: float = 0.33, z0: float = 1.45, z1: float = 2.15) -> list[Box]:
    mat(vis, "seam").add(f.m(M.z_box(w / 2 - 0.002, d / 2 - 0.02, z0, z1, 0, -0.02)))
    _doors(vis, f, w, d / 2 - 0.02, z0 + 0.002, z1 - 0.002, 0.6, handle="handle", body="kitchen_front", vertical_handle=False, leather=style("handle") == "leather")
    if style("cabinet_light") == "yes":
        mat(vis, "lamp").add(f.m(M.z_box(w / 2 - 0.05, 0.02, z0 - 0.012, z0, 0, d / 2 - 0.06)))
    return [Box("wall_cabinet", tuple(f.point((0, 0, (z0 + z1) / 2))), (w / 2, d / 2, (z1 - z0) / 2), f.yaw)]


def hob(vis: M.Visual, f: Frame, w: float, d: float, z: float):
    """Black glass with four rings, flush on the worktop."""
    mat(vis, "hob").add(f.m(M.z_box(w / 2 - 0.01, d / 2 - 0.02, z, z + 0.006)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            r = 0.095 if sy > 0 else 0.075
            mat(vis, "steel").add(f.m(M.moved(M.lathe([(r - 0.006, z + 0.0062, 0, 1), (r, z + 0.0062, 0, 1)], 24), t=(sx * w * 0.23, sy * d * 0.22, 0))))


def hood(vis: M.Visual, f: Frame, w: float, z: float, d: float):
    """Against the wall behind the cooker, whose depth d says where that wall is."""
    if style("hood") == "under_cabinet":     # built into the wall cabinet over it: only its underside shows
        return
    back = -d / 2
    mat(vis, "steel").add(f.m(M.z_box(w / 2, 0.22, z, z + 0.05, 0, back + 0.22)))
    mat(vis, "steel").add(f.m(M.z_box(0.13, 0.1, z + 0.05, 2.25, 0, back + 0.1)))


def shower(vis: M.Visual, f: Frame, w: float, d: float) -> list[Box]:
    mat(vis, "shower_tray").add(f.m(M.z_box(w / 2, d / 2, 0, 0.05)))
    g = glass(vis)
    for s in (1,):
        g.add(f.m(M.z_box(w / 2, 0.004, 0.05, 2.0, 0, s * d / 2 - 0.01)))
    g.add(f.m(M.z_box(0.004, d / 2, 0.05, 2.0, w / 2 - 0.01, 0)))
    c = mat(vis, "shower_frame")
    c.add(f.m(M.z_box(0.012, 0.012, 1.0, 2.0, -w / 2 + 0.05, -d / 2 + 0.05)))
    if style("shower") == "black_frame":     # a black profile round each glass edge
        c.add(f.m(M.z_box(w / 2, 0.01, 2.0, 2.02, 0, d / 2 - 0.01)))
        c.add(f.m(M.z_box(0.01, d / 2, 2.0, 2.02, w / 2 - 0.01, 0)))
        c.add(f.m(M.z_box(0.012, 0.012, 0.05, 2.02, w / 2 - 0.01, d / 2 - 0.01)))
    c.add(f.m(M.moved(M.cylinder(0.11, 1.98, 2.0, 18), t=(-w / 2 + 0.2, -d / 2 + 0.2, 0))))
    return [Box("shower_screen", tuple(f.point((0, d / 2 - 0.01, 1.0))), (w / 2, 0.01, 1.0), f.yaw), Box("shower_screen", tuple(f.point((w / 2 - 0.01, 0, 1.0))), (0.01, d / 2, 1.0), f.yaw),
            Box("shower_tray", tuple(f.point((0, 0, 0.025))), (w / 2, d / 2, 0.025), f.yaw)]


def bathtub(vis: M.Visual, f: Frame, w: float, d: float) -> list[Box]:
    mat(vis, "white_gloss").add(f.m(M.rounded_box((w / 2, d / 2, 0.28), 0.04, 2, (0, 0, 0.28))))
    mat(vis, "shower_tray").add(f.m(M.z_box(w / 2 - 0.07, d / 2 - 0.07, 0.3, 0.565)))
    return [Box("bathtub", tuple(f.point((0, 0, 0.28))), (w / 2, d / 2, 0.28), f.yaw)]


def stairs(vis: M.Visual, f: Frame, w: float, d: float, rise: float = 0.19, run: float = 0.24) -> list[Box]:
    """A flight rising towards +y, `d` long: the plan shows only this much of it. Ends in a landing wall: where it goes isn't in the scan (recorded in the notes)."""
    n = max(2, int(d // run))
    run = d / n
    out = []
    for i in range(n):
        z = rise * (i + 1)
        y = -d / 2 + run * (i + 0.5)
        mat(vis, "trim").add(f.m(M.z_box(w / 2, run / 2, 0, z - 0.03, 0, y)))
        mat(vis, "tread").add(f.m(M.z_box(w / 2 + 0.005, run / 2 + 0.02, z - 0.03, z, 0, y + 0.01)))
        out.append(Box(f"tread{i}", tuple(f.point((0, y, z / 2))), (w / 2, run / 2, z / 2), f.yaw, "tread"))
    return out


def rug(vis: M.Visual, f: Frame, w: float, d: float, name: str = "rug"):
    mat(vis, name).add(f.m(M.rounded_box((w / 2, d / 2, 0.006), 0.005, 1, (0, 0, 0.0065))))


def cushion(vis: M.Visual, f: Frame, at, size=0.2, name: str = "cushion_rust", tilt: float = 0.5):
    p = M.pillow((size, size, 0.07), 30, 16)
    c, s = math.cos(tilt), math.sin(tilt)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    mat(vis, name).add(f.m(M.moved(p, R, at)))


def faucet(vis: M.Visual, f: Frame, z: float, small: bool = False):
    """A gooseneck: a straight riser and an arc of short pipes over the basin, local +y."""
    c = mat(vis, "tap")
    c.add(f.m(M.moved(M.cylinder(0.024, 0, 0.05, 14), t=(0, 0, z))))
    rise = 0.1 if small else 0.26
    c.add(f.m(M.moved(M.cylinder(0.012, 0, rise, 10), t=(0, 0, z + 0.04))))
    r = 0.05 if small else 0.075
    for k in range(9):
        a0, a1 = math.pi * k / 9, math.pi * (k + 1) / 9
        p0 = np.array([0, r - r * math.cos(a0), r * math.sin(a0)])
        p1 = np.array([0, r - r * math.cos(a1), r * math.sin(a1)])
        mid, d = (p0 + p1) / 2, p1 - p0
        tilt = math.atan2(d[1], d[2])
        co, si = math.cos(tilt), math.sin(tilt)
        R = np.array([[1, 0, 0], [0, co, si], [0, -si, co]])
        c.add(f.m(M.moved(M.cylinder(0.011, -np.linalg.norm(d) / 2 - 0.002, np.linalg.norm(d) / 2 + 0.002, 8), R, (0, mid[1], z + rise + 0.04 + mid[2]))))
    c.add(f.m(M.moved(M.box((0.008, 0.03, 0.006)), t=(0.03, -0.0, z + 0.075))))


def plant(vis: M.Visual, f: Frame, seed: int = 3, height: float = 1.15) -> list[Box]:
    """A pot, a stem and arching leaves: thin ellipsoids that droop outwards. It gives a corner something that isn't a right angle."""
    rng = np.random.default_rng(seed)
    mat(vis, "pot").add(f.m(M.cylinder(0.11, 0, 0.26, 20, 0.15)))
    mat(vis, "black").add(f.m(M.moved(M.cylinder(0.14, 0, 0.004, 20), t=(0, 0, 0.255))))
    leaves = mat(vis, "plant")
    for k in range(34):
        a = k * 2.399 + rng.uniform(-0.2, 0.2)              # the golden angle, so they don't line up
        t = rng.uniform(0, 1)
        z = 0.3 + (height - 0.3) * t ** 0.8
        reach = 0.08 + 0.2 * (1 - t) ** 0.7 + rng.uniform(0, 0.05)
        length = rng.uniform(0.11, 0.17)
        droop = rng.uniform(0.25, 0.8)
        co, si = math.cos(droop), math.sin(droop)
        R = M.rz(a) @ np.array([[co, 0, si], [0, 1, 0], [-si, 0, co]])
        leaf = M.ellipsoid((length, rng.uniform(0.03, 0.045), 0.008), 14, 8)
        leaves.add(f.m(M.moved(leaf, R, (reach * math.cos(a), reach * math.sin(a), z))))
    leaves.add(f.m(M.cylinder(0.012, 0.26, height * 0.95, 6, 0.005)))
    return [Box("plant", tuple(f.point((0, 0, 0.13))), (0.16, 0.16, 0.13), f.yaw)]


def picture(vis: M.Visual, f: Frame, w: float, h: float, z: float, name: str = "art_a"):
    """On a wall: local +y is out of the wall."""
    mat(vis, "frame").add(f.m(M.box((w / 2 + 0.018, 0.012, h / 2 + 0.018), (0, 0.012, z))))
    mat(vis, "sheet").add(f.m(M.box((w / 2 - 0.0, 0.002, h / 2 - 0.0), (0, 0.026, z))))
    mat(vis, name).add(f.m(M.box((w * 0.34, 0.002, h * 0.34), (0, 0.029, z))))


def side_lamp(vis: M.Visual, f: Frame, z: float):
    mat(vis, "black").add(f.m(M.moved(M.cylinder(0.055, 0, 0.012, 16), t=(0, 0, z))))
    mat(vis, "black").add(f.m(M.moved(M.cylinder(0.007, 0, 0.26, 8), t=(0, 0, z))))
    mat(vis, "lamp").add(f.m(M.moved(M.cylinder(0.11, 0, 0.16, 20, 0.07), t=(0, 0, z + 0.24))))


def books(vis: M.Visual, f: Frame, z: float, n: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = 0.0
    names = ["book_a", "book_b", "book_c"]
    for i in range(n):
        t = rng.uniform(0.02, 0.04)
        mat(vis, names[i % 3]).add(f.m(M.box((0.11 - 0.01 * (i % 2), 0.08, t / 2), (0, 0, z + y + t / 2))))
        y += t


def towel_on_rail(vis: M.Visual, f: Frame, w: float, z: float):
    """A rail on a wall with a towel hanging over it: local +y is out of the wall."""
    mat(vis, "chrome").add(f.m(M.z_box(w / 2, 0.008, z - 0.008, z + 0.008, 0, 0.05)))
    for sx in (-1, 1):
        mat(vis, "chrome").add(f.m(M.z_box(0.008, 0.03, z - 0.008, z + 0.008, sx * (w / 2 - 0.02), 0.025)))
    mat(vis, "towel").add(f.m(M.moved(M.curtain(w * 0.62, 0.48, 3, 0.012, 16), t=(0, 0.06, z - 0.48))))


def _appliance_body(vis: M.Visual, f: Frame, w: float, d: float, h: float, name: str = "white_gloss"):
    """The carcass, a shade darker than its door, so a door's edge is visible."""
    mat(vis, name).add(f.m(M.rounded_box((w / 2, d / 2 - 0.012, h / 2), 0.006, 1, (0, -0.012, h / 2))))


def fridge(vis: M.Visual, f: Frame, w: float, d: float, height: float = 1.85) -> list[Box]:
    """A fridge over a freezer: two doors with a gap, a long bar handle on each. A world's look can say it's built in: a tall unit in the kitchen's fronts."""
    if style("fridge") == "integrated":
        height = 2.1
        mat(vis, "kitchen_carcass").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.05, 0.1, height, 0, -0.02)))
        mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.09, 0, 0.1, 0, -0.04)))
        _doors(vis, f, w, d / 2 - 0.03, 0.105, height * 0.42, 0.7, handle="handle", body="kitchen_front", vertical_handle=False, leather=style("handle") == "leather")
        _doors(vis, f, w, d / 2 - 0.03, height * 0.42 + 0.006, height - 0.004, 0.7, handle="handle", body="kitchen_front", vertical_handle=False, leather=style("handle") == "leather")
        return [Box("fridge", tuple(f.point((0, 0, height / 2))), (w / 2, d / 2, height / 2), f.yaw)]
    mat(vis, "appliance").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.05, 0.04, height - 0.003, 0, -0.05)))
    mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.02, d / 2 - 0.08, 0, 0.04, 0, -0.06)))
    split = height * 0.36
    door = mat(vis, "appliance")
    for z0, z1 in ((0.05, split - 0.008), (split + 0.008, height)):
        door.add(f.m(M.rounded_box((w / 2, 0.03, (z1 - z0) / 2), 0.008, 2, (0, d / 2 - 0.03, (z0 + z1) / 2))))
    h = mat(vis, "chrome")
    x = w / 2 - 0.06
    h.add(f.m(M.rounded_box((0.011, 0.015, 0.23), 0.008, 1, (x, d / 2 + 0.018, split + 0.3))))
    h.add(f.m(M.rounded_box((0.011, 0.015, 0.13), 0.008, 1, (x, d / 2 + 0.018, split - 0.2))))
    mat(vis, "seam").add(f.m(M.z_box(w / 2 - 0.002, 0.03, split - 0.008, split + 0.008, 0, d / 2 - 0.03)))
    return [Box("fridge", tuple(f.point((0, 0, height / 2))), (w / 2, d / 2, height / 2), f.yaw)]


def stove(vis: M.Visual, f: Frame, w: float, d: float, top: float = 0.91) -> list[Box]:
    if style("stove") == "builtin":         # an oven under the worktop, a hob in it: the kitchen's own fronts either side
        body = top - 0.035
        mat(vis, "kitchen_carcass").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.05, 0.1, body, 0, -0.02)))
        mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.09, 0, 0.1, 0, -0.04)))
        mat(vis, "black_glass").add(f.m(M.rounded_box((w / 2 - 0.01, 0.012, (body - 0.13) / 2 - 0.01), 0.004, 1, (0, d / 2 - 0.03, (body + 0.12) / 2))))
        mat(vis, "steel").add(f.m(M.rounded_box((w / 2 - 0.08, 0.01, 0.008), 0.006, 1, (0, d / 2 - 0.0, body - 0.07))))
        mat(vis, "worktop").add(f.m(M.z_box(w / 2 + 0.002, d / 2 + 0.01, body, top - 0.002, 0, 0.01)))
        hob(vis, f, min(w, 0.6), min(d, 0.52), top - 0.002)
        return [Box("stove", tuple(f.point((0, 0, top / 2))), (w / 2, d / 2, top / 2), f.yaw, "counter")]
    """A freestanding cooker: steel body, a black glass oven door with a window and a bar, knobs along the front, four rings on a black top."""
    door_h = top - 0.2
    mat(vis, "steel").add(f.m(M.z_box(w / 2, d / 2 - 0.02, 0.08, top - 0.012, 0, -0.02)))
    mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.02, d / 2 - 0.06, 0, 0.08, 0, -0.04)))
    mat(vis, "steel").add(f.m(M.z_box(w / 2, 0.012, door_h + 0.09, top - 0.012, 0, d / 2 - 0.012)))
    glass_door = mat(vis, "black_glass")
    glass_door.add(f.m(M.rounded_box((w / 2 - 0.012, 0.012, (door_h - 0.09) / 2), 0.004, 1, (0, d / 2 - 0.012, (door_h + 0.09) / 2 + 0.0))))
    mat(vis, "chrome").add(f.m(M.rounded_box((w / 2 - 0.06, 0.011, 0.011), 0.009, 2, (0, d / 2 + 0.03, door_h + 0.05))))
    for s in (-1, 1):
        mat(vis, "chrome").add(f.m(M.z_box(0.012, 0.022, door_h + 0.04, door_h + 0.06, s * (w / 2 - 0.09), d / 2 + 0.008)))
    for i in range(5):
        x = (i - 2) * (w - 0.14) / 5
        mat(vis, "chrome").add(f.m(M.moved(M.cylinder(0.016, 0, 0.022, 14), np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float), (x, d / 2 - 0.002, top - 0.05))))
    mat(vis, "black_glass").add(f.m(M.z_box(w / 2, d / 2, top - 0.012, top)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            r = 0.095 if sy > 0 else 0.07
            mat(vis, "steel").add(f.m(M.moved(M.lathe([(r - 0.006, top + 0.0005, 0, 1), (r, top + 0.0005, 0, 1)], 26), t=(sx * w * 0.24, sy * d * 0.22, 0))))
    return [Box("stove", tuple(f.point((0, 0, top / 2))), (w / 2, d / 2, top / 2), f.yaw, "stove")]


def dishwasher(vis: M.Visual, f: Frame, w: float, d: float, top: float = 0.9) -> list[Box]:
    body = top - 0.035
    mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.005, d / 2 - 0.09, 0, 0.1, 0, -0.04)))
    mat(vis, "seam").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.05, 0.1, body, 0, -0.02)))
    if style("handle") == "leather":       # integrated behind a kitchen front
        _doors(vis, f, w, d / 2 - 0.03, 0.105, body - 0.004, 0.7, handle="handle", body="kitchen_front", vertical_handle=False, leather=True)
    else:
        mat(vis, "white_gloss").add(f.m(M.rounded_box((w / 2 - 0.003, 0.012, (body - 0.105) / 2), 0.004, 1, (0, d / 2 - 0.018, (body + 0.105) / 2))))
        mat(vis, "steel").add(f.m(M.rounded_box((w * 0.34, 0.012, 0.009), 0.006, 1, (0, d / 2 + 0.008, body - 0.06))))
    mat(vis, "black_glass").add(f.m(M.z_box(w * 0.2, 0.0012, 0.012, body - 0.03 + 0, 0, d / 2 - 0.0045) if False else M.z_box(w * 0.2, 0.002, body - 0.038, body - 0.016, 0, d / 2 - 0.005)))
    mat(vis, "worktop").add(f.m(M.z_box(w / 2, d / 2 + 0.01, body, top, 0, 0.01)))
    return [Box("dishwasher", tuple(f.point((0, 0, top / 2))), (w / 2, d / 2, top / 2), f.yaw, "counter")]


def washer(vis: M.Visual, f: Frame, w: float, d: float, height: float = 0.86) -> list[Box]:
    """A front loader: white cabinet, control panel, round glass door in a chrome ring."""
    white = mat(vis, "white_gloss")
    white.add(f.m(M.rounded_box((w / 2, d / 2, height / 2), 0.012, 2, (0, 0, height / 2))))
    panel_h = 0.13
    mat(vis, "seam").add(f.m(M.z_box(w / 2 - 0.012, 0.001, height - panel_h - 0.002, height - panel_h, 0, d / 2 + 0.0005)))
    mat(vis, "black_glass").add(f.m(M.z_box(w * 0.14, 0.002, height - panel_h * 0.8, height - panel_h * 0.3, w * 0.08, d / 2 + 0.001)))
    mat(vis, "chrome").add(f.m(M.moved(M.cylinder(0.028, 0, 0.022, 18), np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float), (-w * 0.28, d / 2 - 0.002, height - panel_h * 0.55))))
    r = min(w, height - panel_h) * 0.36
    zc = (height - panel_h) * 0.52
    up = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    mat(vis, "chrome").add(f.m(M.moved(M.lathe([(r * 0.82, 0.0, -0.3, 0.95), (r, 0.018, 0.2, 0.98), (r * 1.06, 0.0, 0.8, 0.5)], 40), up, (0, d / 2, zc))))
    mat(vis, "black_glass").add(f.m(M.moved(M.lathe([(0, 0.016, 0, 1), (r * 0.82, 0.006, 0.1, 1)], 40), up, (0, d / 2, zc))))
    return [Box("washer", tuple(f.point((0, 0, height / 2))), (w / 2, d / 2, height / 2), f.yaw)]


def desk(vis: M.Visual, f: Frame, w: float, d: float, h: float) -> list[Box]:
    """A sit-stand office desk: a white top on two T-legs, as the scene describes it."""
    mat(vis, "white_gloss").add(f.m(M.rounded_box((w / 2, d / 2, 0.014), 0.004, 1, (0, 0, h - 0.014))))
    legs = mat(vis, "steel")
    out = [Box("desk", tuple(f.point((0, 0, h - 0.014))), (w / 2, d / 2, 0.014), f.yaw, "desk")]
    for s in (-1, 1):
        x = s * (w / 2 - 0.12)
        legs.add(f.m(M.z_box(0.035, 0.03, 0.03, h - 0.028, x)))
        legs.add(f.m(M.z_box(0.03, d / 2 - 0.05, 0, 0.03, x)))
        out.append(Box("desk_leg", tuple(f.point((x, 0, h / 2))), (0.04, 0.04, h / 2), f.yaw))
    return out


def office_chair(vis: M.Visual, f: Frame) -> list[Box]:
    """A swivel chair facing local +x as the scene has them: five spokes on castors, column, seat and mesh back."""
    chrome, black = mat(vis, "chrome"), mat(vis, "black")
    for k in range(5):
        a = k * 2 * math.pi / 5
        chrome.add(f.m(M.moved(M.box((0.15, 0.016, 0.014)), M.rz(a), (0.15 * math.cos(a), 0.15 * math.sin(a), 0.06))))
        black.add(f.m(M.moved(M.ellipsoid((0.025, 0.025, 0.025), 10, 6), t=(0.29 * math.cos(a), 0.29 * math.sin(a), 0.026))))
    chrome.add(f.m(M.cylinder(0.024, 0.06, 0.44, 12)))
    seat = mat(vis, "throw")
    seat.add(f.m(M.rounded_box((0.235, 0.235, 0.04), 0.03, 2, (0, 0, 0.47))))
    seat.add(f.m(M.rounded_box((0.025, 0.21, 0.26), 0.02, 2, (-0.23, 0, 0.8))))
    black.add(f.m(M.z_box(0.012, 0.02, 0.45, 0.6, -0.22, 0)))
    return [Box("chair", tuple(f.point((0, 0, 0.26))), (0.24, 0.24, 0.26), f.yaw), Box("chair_back", tuple(f.point((-0.23, 0, 0.8))), (0.03, 0.21, 0.26), f.yaw)]


def monitor(vis: M.Visual, f: Frame, w: float, h: float, z: float):
    """A screen on a desk at height z, facing local +y."""
    steel, black = mat(vis, "steel"), mat(vis, "black_glass")
    steel.add(f.m(M.z_box(0.1, 0.08, z, z + 0.012, 0, -0.06)))
    steel.add(f.m(M.z_box(0.022, 0.012, z, z + 0.2, 0, -0.06)))
    mat(vis, "black").add(f.m(M.z_box(w / 2, 0.016, z + 0.12, z + 0.12 + h, 0, -0.02)))
    black.add(f.m(M.z_box(w / 2 - 0.006, 0.001, z + 0.126, z + 0.114 + h, 0, -0.003)))


def shell_chair(vis: M.Visual, f: Frame, w: float, d: float) -> list[Box]:
    """A moulded shell chair: one curved upholstered shell over four thin black legs. Front towards local +y."""
    w, d = min(w, 0.5), min(d, 0.52)
    cloth, legs = mat(vis, "chair_seat"), mat(vis, "chair_frame")
    seat_z, top = 0.46, 0.80
    for sx in (-1, 1):
        for sy in (-1, 1):
            legs.add(f.m(M.moved(M.cylinder(0.009, 0, seat_z - 0.02, 8), np.array([[1, 0, 0.12 * sx], [0, 1, 0.1 * sy], [0, 0, 1]]), (sx * 0.17, sy * 0.17, 0))))
    cloth.add(f.m(M.rounded_box((w / 2 - 0.03, d / 2 - 0.04, 0.035), 0.03, 3, (0, 0.01, seat_z))))
    ring = M.lathe([(0.20, 0.0, 1, 0), (0.22, 0.12, 1, 0.1), (0.23, 0.30, 1, 0.1), (0.2, 0.34, 0.2, 1)], 28)
    v, n, ff = ring
    back = (v[:, 1] < 0.07) | (np.abs(v[:, 0]) > 0.12)      # the back half of a short tub: the arms and back
    keep = back[ff].all(axis=1)
    cloth.add(f.m(M.moved((v, n, ff[keep]), np.diag([w / 0.46, d / 0.5, 1.0]), (0, 0.0, seat_z))))
    return [Box("chair", tuple(f.point((0, 0, seat_z / 2))), (w / 2, d / 2, seat_z / 2), f.yaw), Box("chair_back", tuple(f.point((0, -d / 2 + 0.05, (seat_z + top) / 2))), (w / 2, 0.05, (top - seat_z) / 2), f.yaw)]


def cantilever_chair(vis: M.Visual, f: Frame, w: float, d: float) -> list[Box]:
    """A sled-base dining chair with armrests: a black tube loop on the floor, an upholstered seat and back. Front towards local +y."""
    w, d = min(w, 0.5), min(d, 0.52)
    tube, cloth = mat(vis, "chair_frame"), mat(vis, "chair_seat")
    hw, hd = w / 2 - 0.02, d / 2 - 0.02
    seat_z, top = 0.47, 0.88
    for sx in (-1, 1):
        x = sx * (hw - 0.01)
        tube.add(f.m(M.z_box(0.009, hd, 0.0, 0.016, x, 0)))
        tube.add(f.m(M.moved(M.box((0.009, 0.009, seat_z / 2 - 0.02)), np.array([[1, 0, 0], [0, 0.94, -0.34], [0, 0.34, 0.94]]), (x, hd - 0.07, seat_z / 2))))
        tube.add(f.m(M.z_box(0.009, hd * 0.7, 0.66, 0.678, x, 0.02)))
        tube.add(f.m(M.z_box(0.009, 0.009, seat_z, 0.67, x, hd * 0.7 + 0.01)))
    cloth.add(f.m(M.rounded_box((hw, hd - 0.02, 0.04), 0.03, 3, (0, 0.0, seat_z))))
    back = M.rounded_box((hw, 0.035, (top - seat_z) / 2), 0.03, 3)
    lean = np.array([[1, 0, 0], [0, 0.985, 0.17], [0, -0.17, 0.985]])
    cloth.add(f.m(M.moved(back, lean, (0, -hd + 0.04, (seat_z + top) / 2 + 0.02))))
    for k in range(5):     # channel stitching across the back
        mat(vis, "chair_frame").add(f.m(M.moved(M.box((hw - 0.02, 0.002, 0.003)), lean, (0, -hd + 0.004, seat_z + 0.08 + k * 0.065))))
    return [Box("chair", tuple(f.point((0, 0, seat_z / 2))), (w / 2, d / 2, seat_z / 2), f.yaw), Box("chair_back", tuple(f.point((0, -hd + 0.04, (seat_z + top) / 2))), (w / 2, 0.04, (top - seat_z) / 2), f.yaw)]


def dining_chair(vis: M.Visual, f: Frame, w: float, d: float, wood: str = "oak", seat: str = "") -> list[Box]:
    """A spindle-back chair: seat, tapered legs, stretchers, back posts, a top rail and spindles. Front towards local +y. SimReady's chair decimated into a shattered seat, so this is generated, like the appliances."""
    w, d = min(w, 0.48), min(d, 0.5)
    timber = mat(vis, wood)
    seat_z, top = 0.45, 0.86
    hw, hd = w / 2 - 0.015, d / 2 - 0.015
    timber.add(f.m(M.rounded_box((hw, hd, 0.016), 0.012, 2, (0, 0, seat_z - 0.016))))
    if seat:
        mat(vis, seat).add(f.m(M.rounded_box((hw - 0.025, hd - 0.03, 0.018), 0.016, 3, (0, 0.005, seat_z + 0.012))))
    for sx in (-1, 1):
        lean = sx * 0.012
        timber.add(f.m(M.moved(M.cylinder(0.014, 0, seat_z - 0.03, 12, 0.019), t=(sx * (hw - 0.03) + lean, hd - 0.03, 0))))
        timber.add(f.m(M.moved(M.cylinder(0.014, 0, top - 0.02, 12, 0.012), t=(sx * (hw - 0.03) + lean, -hd + 0.025, 0))))
    # stretchers: two across, one each side
    timber.add(f.m(M.z_box(hw - 0.05, 0.007, 0.2, 0.214, 0, hd - 0.03)))
    timber.add(f.m(M.z_box(hw - 0.05, 0.007, 0.2, 0.214, 0, -hd + 0.025)))
    for sx in (-1, 1):
        timber.add(f.m(M.z_box(0.007, hd - 0.05, 0.26, 0.274, sx * (hw - 0.03), 0)))
    # the back: a curved top rail over spindles
    timber.add(f.m(M.rounded_box((hw - 0.005, 0.014, 0.032), 0.01, 2, (0, -hd + 0.025, top - 0.03))))
    for i in range(-3, 4):
        x = i * (hw - 0.03) / 3.6
        if i:
            timber.add(f.m(M.moved(M.cylinder(0.0065, seat_z, top - 0.05, 8), t=(x, -hd + 0.025, 0))))
    return [Box("chair", tuple(f.point((0, 0, seat_z / 2))), (w / 2, d / 2, seat_z / 2), f.yaw), Box("chair_back", tuple(f.point((0, -hd + 0.025, (seat_z + top) / 2))), (w / 2, 0.025, (top - seat_z) / 2), f.yaw)]


def toilet(vis: M.Visual, f: Frame, w: float, d: float) -> list[Box]:
    """Floor-standing, white, lid down: pedestal, bowl, seat, cistern against the wall behind (-y). SimReady's decimated into something torn."""
    w, d = min(max(w, 0.34), 0.42), min(max(d, 0.5), 0.72)
    white = mat(vis, "toilet")
    tank_d = 0.17
    a, b = w / 2 - 0.005, (d - tank_d) / 2 + 0.02
    yc = -d / 2 + tank_d + b - 0.04
    white.add(f.m(M.rounded_box((w / 2 - 0.01, tank_d / 2, 0.19), 0.02, 2, (0, -d / 2 + tank_d / 2, 0.61))))
    white.add(f.m(M.rounded_box((w / 2 - 0.005, tank_d / 2 + 0.004, 0.012), 0.008, 1, (0, -d / 2 + tank_d / 2, 0.805))))
    white.add(f.m(M.moved(M.lathe([(0.0, 0.0, 0, -1), (0.62, 0.0, 0, -1), (0.62, 0.0, 1, 0), (0.56, 0.12, 0.95, -0.2), (0.72, 0.26, 0.8, -0.5), (0.98, 0.37, 0.7, -0.5), (1.0, 0.395, 1, 0), (0.0, 0.395, 0, 1)], 36), scale=(a, b, 1.0), t=(0, yc, 0))))
    white.add(f.m(M.moved(M.lathe([(0.0, 0.397, 0, -1), (0.97, 0.397, 0, -1), (0.99, 0.41, 1, 0.1), (0.94, 0.425, 0.5, 0.9), (0.0, 0.432, 0, 1)], 36), scale=(a, b, 1.0), t=(0, yc, 0))))
    mat(vis, "chrome").add(f.m(M.moved(M.cylinder(0.022, 0.817, 0.822, 16), t=(0, -d / 2 + tank_d / 2, 0))))
    return [Box("toilet", tuple(f.point((0, yc, 0.21))), (a, b, 0.21), f.yaw), Box("toilet_tank", tuple(f.point((0, -d / 2 + tank_d / 2, 0.61))), (w / 2, tank_d / 2, 0.2), f.yaw)]


def vanity(vis: M.Visual, f: Frame, w: float, d: float, top: float = 0.85) -> list[Box]:
    """A wash-stand: a cabinet with doors, a white top with a real oval basin sunk in it, a tap behind. SimReady's showed its drain's plumbing through the bowl."""
    body = top - 0.03
    if style("vanity") != "wall_hung":
        mat(vis, "seam").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.04, 0.1, body, 0, -0.01)))
        mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.02, d / 2 - 0.07, 0, 0.1, 0, -0.02)))
    if style("vanity") == "wall_hung":       # a floating cabinet, gap underneath, push-to-open fronts
        mat(vis, "vanity").add(f.m(M.rounded_box((w / 2, d / 2 - 0.02, 0.22), 0.008, 1, (0, -0.02, body - 0.22))))
        mat(vis, "kitchen_carcass").add(f.m(M.z_box(w / 2 - 0.02, 0.002, body - 0.24, body - 0.235, 0, d / 2 - 0.0)))
    else:
        _doors(vis, f, w, d / 2 - 0.022, 0.105, body - 0.004, 0.45, body="vanity", vertical_handle=False)
    a, b = min(w * 0.36, 0.27), min(d * 0.32, 0.17)
    if d < 0.3:        # shallow: a basin on the wall, no cupboard to speak of
        b = d * 0.3
    oval = affinity.scale(Point(0, 0).buffer(1.0, 24), a, b, origin=(0, 0))
    oval = affinity.translate(oval, 0, 0.02)
    slab = sbox(-w / 2, -d / 2, w / 2, d / 2 + 0.015).difference(oval)
    white = mat(vis, "vanity_top")
    white.add(f.m(M.extrude(slab, body, top, top=False, bottom=False)))
    white.add(f.m(M.flat_fine(slab, top)))
    white.add(f.m(M.moved(M.lathe([(0.0, top - 0.13, 0, 1), (0.55, top - 0.13, 0.05, 1), (0.85, top - 0.1, -0.6, 0.8), (1.0, top - 0.005, -1, 0.1)], 28), scale=(a, b, 1.0), t=(0, 0.02, 0))))
    mat(vis, "tap").add(f.m(M.moved(M.cylinder(0.018, 0, 0.004, 14), t=(0, 0.02, top - 0.128))))
    faucet(vis, Frame(*f.point((0, -d / 2 + 0.05, 0))[:2], f.yaw), top, small=True)
    return [Box("vanity", tuple(f.point((0, 0, top / 2))), (w / 2, d / 2, top / 2), f.yaw, "vanity")]


def kettle(vis: M.Visual, f: Frame, z: float):
    steel = mat(vis, "steel")
    mat(vis, "black").add(f.m(M.moved(M.cylinder(0.085, 0, 0.018, 24), t=(0, 0, z))))
    steel.add(f.m(M.moved(M.lathe([(0.0, 0.018, 0, -1), (0.08, 0.018, 0, -1), (0.08, 0.018, 1, 0.05), (0.066, 0.18, 1, 0.2), (0.05, 0.195, 0.5, 0.9), (0.0, 0.2, 0, 1)], 24), t=(0, 0, z))))
    mat(vis, "black").add(f.m(M.moved(M.cylinder(0.012, 0.198, 0.215, 10), t=(0, 0, z))))
    mat(vis, "black").add(f.m(M.z_box(0.012, 0.012, z + 0.05, z + 0.17, 0, -0.1)))
    mat(vis, "black").add(f.m(M.z_box(0.01, 0.03, z + 0.15, z + 0.17, 0, -0.075)))
    mat(vis, "black").add(f.m(M.z_box(0.01, 0.03, z + 0.05, z + 0.07, 0, -0.075)))
    steel.add(f.m(M.z_box(0.012, 0.03, z + 0.16, z + 0.185, 0, 0.078)))


def toaster(vis: M.Visual, f: Frame, z: float):
    mat(vis, "steel").add(f.m(M.rounded_box((0.14, 0.085, 0.09), 0.025, 3, (0, 0, z + 0.092))))
    for dy in (-0.025, 0.025):
        mat(vis, "black").add(f.m(M.z_box(0.105, 0.012, z + 0.179, z + 0.1825, 0, dy)))
    mat(vis, "black").add(f.m(M.z_box(0.012, 0.012, z + 0.09, z + 0.12, 0.14, 0)))
    mat(vis, "black").add(f.m(M.z_box(0.1, 0.05, z, z + 0.006)))


def tv(vis: M.Visual, f: Frame, w: float, z: float, stand: bool) -> float:
    """A flat screen facing local +y. On a small foot when it stands on something, against the wall otherwise. Returns its height."""
    h = w * 9 / 16
    bottom = z + (0.07 if stand else 0.0)
    mat(vis, "black").add(f.m(M.rounded_box((w / 2, 0.018, h / 2), 0.006, 1, (0, 0, bottom + h / 2))))
    mat(vis, "black_glass").add(f.m(M.z_box(w / 2 - 0.008, 0.001, bottom + 0.008, bottom + h - 0.008, 0, 0.0185)))
    if stand:
        mat(vis, "black").add(f.m(M.z_box(0.035, 0.012, z, bottom + 0.03)))
        mat(vis, "steel").add(f.m(M.z_box(w * 0.16, 0.09, z, z + 0.008)))
    return h + (bottom - z)


def sofa(vis: M.Visual, f: Frame, w: float, d: float) -> list[Box]:
    """Seat cushions on a low frame, back cushions, arms, thin legs. Back towards -y."""
    d = max(d, 0.75)
    cloth = mat(vis, "sofa")
    arm, back = 0.11, 0.17
    if style("sofa") == "leather":     # one material, a deeper seat and rolled arms
        arm = 0.14
    seats = max(2, min(3, round((w - 2 * arm) / 0.75)))
    inner = w - 2 * arm
    cloth.add(f.m(M.rounded_box((w / 2, d / 2, 0.075), 0.02, 2, (0, 0, 0.225))))
    cloth.add(f.m(M.rounded_box((w / 2, back / 2, 0.29), 0.035, 2, (0, -d / 2 + back / 2, 0.45))))
    for s in (-1, 1):
        cloth.add(f.m(M.rounded_box((arm / 2, d / 2 - 0.005, 0.16), 0.04, 3, (s * (w / 2 - arm / 2), 0, 0.42))))
    cw = inner / seats
    depth = d - back
    soft = mat(vis, "sofa_cushion")
    for i in range(seats):
        x = -inner / 2 + cw * (i + 0.5)
        soft.add(f.m(M.rounded_box((cw / 2 - 0.006, depth / 2 - 0.004, 0.075), 0.045, 3, (x, -d / 2 + back + depth / 2 + 0.015, 0.37))))
        soft.add(f.m(M.moved(M.rounded_box((cw / 2 - 0.012, 0.07, 0.19), 0.06, 3), np.array([[1, 0, 0], [0, 0.97, -0.24], [0, 0.24, 0.97]]), (x, -d / 2 + back + 0.075, 0.62))))
    legs = mat(vis, "black")
    for sx in (-1, 1):
        for sy in (-1, 1):
            legs.add(f.m(M.moved(M.cylinder(0.013, 0, 0.16, 8, 0.018), t=(sx * (w / 2 - 0.06), sy * (d / 2 - 0.07), 0))))
    return [Box("sofa_seat", tuple(f.point((0, 0, 0.22))), (w / 2, d / 2, 0.22), f.yaw), Box("sofa_back", tuple(f.point((0, -d / 2 + back / 2, 0.5))), (w / 2, back / 2, 0.32), f.yaw)]
