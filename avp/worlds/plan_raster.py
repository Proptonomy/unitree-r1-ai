"""A floor plan that exists only as a picture: walls from their colour, everything else from a small hand-traced file next to it, in the picture's pixels.

    <src>/plan.png     a Polycam floor plan image
    <src>/hand.json    {"px_per_m": 100, "wall_rgb": [[r, g, b], ...], "ceiling": 2.5, "rooms": [{"label", "area", "seed": [px, py]}],
                        "windows": [[x0, y0, x1, y1]], "doors": [...], "gaps": [...], "dividers": [...], "notes": ["what the tracer decided"], "objects": [{"type", "px": [x0, y0, x1, y1], "front": "n|s|e|w"}]}

Same result as plan_dxf.parse. The file is private like the plan, and a world made this way says it was traced (world.json's notes and `kind`). Room polygons are grown from their seeds through free floor, so where two rooms are open to each other `dividers` draws the line between them, for the rooms only: the printed areas are what scale_check holds them to.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import deps

deps.ready()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402
from shapely.geometry import box as sbox  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

COLOUR_TOL = 26         # sRGB distance from the wall colour
TICK_PX = 3             # door ticks and dimension lines are this thin or thinner: walls are about 10 px
MIN_PIECE_PX = 60       # short stretches of wall between two openings are real; less than this is lettering
LEAK_PX = 6
GROW_STEP = 2           # px per cell when growing rooms
FRONTS = {"n": (0.0, 1.0), "s": (0.0, -1.0), "e": (1.0, 0.0), "w": (-1.0, 0.0)}


def _wall_mask(png: Path, rgb) -> np.ndarray:
    a = np.asarray(Image.open(png).convert("RGB"), float)
    colours = [rgb] if np.ndim(rgb) == 1 else rgb       # Polycam draws some wall stretches over others, in a darker shade
    mask = np.any([np.linalg.norm(a - np.array(c, float), axis=2) < COLOUR_TOL for c in colours], axis=0)
    mask = ndimage.binary_opening(mask, structure=np.ones((TICK_PX + 1, TICK_PX + 1)))
    labels, n = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    keep = np.flatnonzero(sizes > MIN_PIECE_PX)
    keep = keep[keep != 0]
    return np.isin(labels, keep)


def _rectangles(mask: np.ndarray, step: int = 2) -> list[tuple[int, int, int, int]]:
    """A mask as rectangles (x0, y0, x1, y1, exclusive): runs along each row merged with the same run on the row above."""
    H, W = mask.shape
    done, active = [], {}
    for y in range(0, H, step):
        row = mask[y]
        runs = {}
        edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 3:
                runs[(int(a) // step * step, int(b) // step * step)] = True
        for k in list(active):
            if k not in runs:
                x0, x1 = k
                done.append((x0, active[k], x1, y))
                del active[k]
        for k in runs:
            active.setdefault(k, y)
    for (x0, x1), y0 in active.items():
        done.append((x0, y0, x1, H))
    return [r for r in done if (r[2] - r[0]) >= 4 and (r[3] - r[1]) >= 4]


def parse(src: Path) -> dict:
    hand = json.loads((src / "hand.json").read_text())
    png = src / "plan.png"
    k = 1.0 / float(hand["px_per_m"])
    mask = _wall_mask(png, hand["wall_rgb"])
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    x_lo, y_hi = xs.min(), ys.max()

    def P(px, py):
        return (px - x_lo) * k, (y_hi - py) * k

    def rect(px) -> dict:
        x0, y0 = P(px[0], px[3])
        x1, y1 = P(px[2], px[1])
        a, b = x1 - x0, y1 - y0
        return {"c": [(x0 + x1) / 2, (y0 + y1) / 2], "w": float(max(a, b)), "d": float(min(a, b)), "yaw": 0.0 if a >= b else math.pi / 2}

    walls = []
    for x0, y0, x1, y1 in _rectangles(mask):
        a, b = P(x0, y1)
        c, d = P(x1, y0)
        walls.append([[a, b], [c, b], [c, d], [a, d]])
    openings = [{"kind": "window", "rect": rect(p)} for p in hand.get("windows", [])] + [{"kind": "door", "rect": rect(p)} for p in hand.get("doors", [])] + [{"kind": "opening", "rect": rect(p)} for p in hand.get("gaps", [])]
    # rooms: seeds grown through free floor, with openings shut. A cell belongs to the seed it reaches first
    barrier = mask.copy()
    for group in ("windows", "doors", "gaps"):
        for p in hand.get(group, []):
            barrier[p[1]:p[3], p[0]:p[2]] = True
    barrier = ndimage.binary_dilation(barrier, iterations=LEAK_PX)       # the picture's corners don't quite meet
    for p in hand.get("dividers", []):
        barrier[p[1]:p[3], p[0]:p[2]] = True
    small = barrier[::GROW_STEP, ::GROW_STEP]
    seeds = np.zeros(small.shape, np.int32)
    for i, r in enumerate(hand["rooms"]):
        for x, y in (r["seed"] if np.ndim(r["seed"]) == 2 else [r["seed"]]):      # a room cut in two by an inner door has a seed each side
            seeds[y // GROW_STEP, x // GROW_STEP] = i + 1
    grown = seeds.copy()
    frontier = np.argwhere(seeds > 0).tolist()
    while frontier:
        next_frontier = []
        for y, x in frontier:
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = y + dy, x + dx
                if 0 <= a < small.shape[0] and 0 <= b < small.shape[1] and not small[a, b] and grown[a, b] == 0:
                    grown[a, b] = grown[y, x]
                    next_frontier.append((a, b))
        frontier = next_frontier
    grown_polys = []
    for i, r in enumerate(hand["rooms"]):
        cells = grown == i + 1
        if not cells.any():
            raise SystemExit(f"{src}: room {r['label']}: its seed is in a wall")
        boxes = []
        for x0, y0, x1, y1 in _rectangles(np.kron(cells, np.ones((GROW_STEP, GROW_STEP), bool))[:H, :W], GROW_STEP):
            a, b = P(x0, y1)
            c, d = P(x1, y0)
            boxes.append(sbox(a, b, c, d))
        grown_polys.append(unary_union(boxes).buffer(0))
    rooms = []
    for i, r in enumerate(hand["rooms"]):
        # back out to the wall's middle, but not into the next room: where there's no wall between two rooms, the divider is the line
        others = unary_union([g for j, g in enumerate(grown_polys) if j != i])
        poly = grown_polys[i].buffer(LEAK_PX * k + 0.055, join_style=2).difference(others).buffer(0)
        if poly.geom_type != "Polygon":      # across an inner door
            poly = poly.buffer(0.12, join_style=2).buffer(-0.12, join_style=2)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda q: q.area)
        poly = poly.simplify(0.02)
        rooms.append({"label": r["label"], "polygon": [[round(x, 4), round(y, 4)] for x, y in list(poly.exterior.coords)[:-1]], "area": r.get("area"), "height": hand.get("ceiling")})
    objects = []
    for o in hand.get("objects", []):
        entry = {"type": o["type"], "layer": "hand", "rect": rect(o["px"]), "lines": 0, "round": bool(o.get("round"))}
        if o.get("front"):
            entry["front"] = list(FRONTS[o["front"]])
        if o.get("height"):
            entry["height"] = o["height"]
        objects.append(entry)
    return {"origin": [0.0, 0.0], "walls": walls, "rooms": rooms, "openings": openings, "objects": objects, "total": {"livable_m2": None, "exterior_m2": None, "volume_m3": None}, "traced": True, "notes": hand.get("notes", [])}
