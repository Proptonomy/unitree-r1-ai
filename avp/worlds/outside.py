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
    vis.material("hills_far", "sky", [0.58, 0.67, 0.74, 1], 1.0).add(_ridge(cx, cy, ground_z, 5, RADIUS, 75.0))
    vis.material("hills_near", "sky", [0.36, 0.47, 0.42, 1], 1.0).add(_ridge(cx, cy, ground_z, 11, RADIUS * 0.55, 18.0))
    disc = np.array([[cx + 320 * math.cos(t), cy + 320 * math.sin(t), ground_z] for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)])
    v = np.vstack([[cx, cy, ground_z], disc])
    f = np.array([[0, 1 + i, 1 + (i + 1) % 40] for i in range(40)])
    vis.material("ground", "sky", [0.47, 0.56, 0.42, 1], 1.0).add((v, np.tile([0, 0, 1.0], (len(v), 1)), f))
