"""What's beyond the windows: a daylight sky, the ground below the floor the flat is on, and a ridge of hills. None of it is from the plan: it is there so a window shows something.

Kind "sky" is unlit in the app (HouseBuilder), which is why each band of the gradient is its own group: a group has one colour.
"""

from __future__ import annotations

import math

import deps

deps.ready()

import numpy as np  # noqa: E402

import mesh as M  # noqa: E402
import shell as S  # noqa: E402

RADIUS = 240.0          # far enough that walking across a flat doesn't move the horizon
BANDS = [(0.0, 0.05, (0.86, 0.90, 0.93)), (0.05, 0.11, (0.78, 0.85, 0.92)), (0.11, 0.2, (0.67, 0.79, 0.91)), (0.2, 0.34, (0.56, 0.72, 0.89)), (0.34, 0.55, (0.47, 0.65, 0.87)), (0.55, 1.0, (0.40, 0.59, 0.84))]
STOREY = 2.7


def _dome_band(cx: float, cy: float, a0: float, a1: float, z0: float, segments: int = 48):
    """A ring of a sphere between elevations, seen from inside, around (cx, cy, z0)."""
    v, n, f = [], [], []
    for k, e in enumerate((a0, a1)):
        el = e * math.pi / 2
        for i in range(segments):
            th = 2 * math.pi * i / segments
            d = np.array([math.cos(el) * math.cos(th), math.cos(el) * math.sin(th), math.sin(el)])
            v.append(np.array([cx, cy, z0]) + RADIUS * d)
            n.append(-d)
    for i in range(segments):
        j = (i + 1) % segments
        a, b, c, d = i, j, segments + j, segments + i
        f += [[a, c, b], [a, d, c]]
    return np.array(v), np.array(n), np.array(f)


def _ridge(cx: float, cy: float, z0: float, seed: int, radius: float, height: float, segments: int = 240):
    """Jagged hills round the horizon: a closed strip seen from inside."""
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * math.pi, 5)
    v, n, f = [], [], []
    for i in range(segments):
        th = 2 * math.pi * i / segments
        h = height * (0.55 + 0.25 * math.sin(2 * th + phases[0]) + 0.13 * math.sin(5 * th + phases[1]) + 0.07 * math.sin(11 * th + phases[2]) + 0.04 * math.sin(23 * th + phases[3]) + 0.018 * math.sin(53 * th + phases[4]))
        d = np.array([math.cos(th), math.sin(th), 0.0])
        v.append(np.array([cx, cy, z0]) + radius * d)
        v.append(np.array([cx, cy, z0 + h]) + radius * d)
        n += [-d, -d]
    for i in range(segments):
        j = (i + 1) % segments
        a, b, c, d = 2 * i, 2 * j, 2 * j + 1, 2 * i + 1
        f += [[a, c, b], [a, d, c]]
    return np.array(v), np.array(n), np.array(f)


def draw(vis: M.Visual, shell: S.Shell, options: dict):
    x0, y0, x1, y1 = shell.footprint.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ground_z = -STOREY * float(options.get("storey", 1)) - 0.3
    for i, (a0, a1, rgb) in enumerate(BANDS):
        vis.material(f"sky{i}", "sky", [*rgb, 1], 1.0).add(_dome_band(cx, cy, a0, a1, ground_z))
    view = options.get("look", {}).get("outside", "")
    if view == "fjord_mountains":       # a narrow valley, steep green mountainsides close by, snow on the tops beyond
        # the far side of the valley, high, and the near slopes low and further off than a window's width: sky above them both, haze between
        vis.material("hills_far", "sky", [0.62, 0.68, 0.74, 1], 1.0).add(_ridge(cx, cy, ground_z, 5, RADIUS, 135.0))
        vis.material("hills_near", "sky", [0.33, 0.44, 0.32, 1], 1.0).add(_ridge(cx, cy, ground_z, 11, RADIUS * 0.8, 38.0))
    else:
        vis.material("hills_far", "sky", [0.58, 0.67, 0.74, 1], 1.0).add(_ridge(cx, cy, ground_z, 5, RADIUS, 75.0))
        vis.material("hills_near", "sky", [0.36, 0.47, 0.42, 1], 1.0).add(_ridge(cx, cy, ground_z, 11, RADIUS * 0.55, 18.0))
    if options.get("look", {}).get("neighbours"):     # the photos show a neighbour's house and garden close by, before the valley
        _houses(vis, shell, ground_z, near=True)
    if view == "city":                  # a town street: the houses across it, a few storeys, in the facade colours of the neighbourhood
        _houses(vis, shell, ground_z)
    disc = np.array([[cx + 320 * math.cos(t), cy + 320 * math.sin(t), ground_z] for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)])
    v = np.vstack([[cx, cy, ground_z], disc])
    f = np.array([[0, 1 + i, 1 + (i + 1) % 40] for i in range(40)])
    vis.material("ground", "sky", [0.47, 0.56, 0.42, 1], 1.0).add((v, np.tile([0, 0, 1.0], (len(v), 1)), f))


def _houses(vis: M.Visual, shell: S.Shell, ground_z: float, near: bool = False):
    """Blocks round the building at a street's distance: not any real house, only what a window onto a street shows."""
    x0, y0, x1, y1 = shell.footprint.bounds
    rng = np.random.default_rng(4)
    colours = [[0.93, 0.90, 0.80], [0.85, 0.78, 0.62], [0.80, 0.82, 0.80], [0.90, 0.88, 0.85], [0.72, 0.62, 0.52]]
    if near:        # timber houses in white, cream and ochre, two storeys, a garden's width away, a hedge in front
        colours = [[0.94, 0.93, 0.90], [0.88, 0.84, 0.72], [0.80, 0.70, 0.52], [0.86, 0.86, 0.84], [0.74, 0.46, 0.36]]
    for side in range(4):
        for k in range(7):
            t = (k + 0.5) / 7
            w = rng.uniform(6, 10)
            h = rng.uniform(6, 8) if near else rng.uniform(10, 16)
            dist = rng.uniform(9, 13) if near else rng.uniform(13, 18)
            if near and rng.uniform() < 0.35:       # gaps between the houses: the valley shows through
                continue
            if side in (0, 1):
                x = x0 - 10 + t * (x1 - x0 + 20)
                y = (y1 + dist) if side == 0 else (y0 - dist)
                half = (w / 2, 4.0)
            else:
                y = y0 - 10 + t * (y1 - y0 + 20)
                x = (x1 + dist) if side == 2 else (x0 - dist)
                half = (4.0, w / 2)
            i = int(rng.integers(len(colours)))
            vis.material(f"houses{i}", "sky", colours[i] + [1], 1.0).add(M.box((half[0], half[1], h / 2), (x, y, ground_z + h / 2)))
            if near:        # a pitched roof and a hedge
                roof = M.moved(M.box((half[0] + 0.3, half[1] + 0.3, 0.9)), t=(x, y, ground_z + h + 0.9))
                vis.material("houses_roof", "sky", [0.30, 0.28, 0.27, 1], 1.0).add(roof)
                hx, hy = (half[0], 0.4) if side in (0, 1) else (0.4, half[1])
                hedge_y = y - (half[1] + 2.0) * (1 if side == 0 else -1) if side in (0, 1) else y
                hedge_x = x if side in (0, 1) else x - (half[0] + 2.0) * (1 if side == 2 else -1)
                vis.material("hedge", "sky", [0.25, 0.36, 0.22, 1], 1.0).add(M.box((hx, hy, 0.8), (hedge_x, hedge_y, ground_z + 0.8)))
