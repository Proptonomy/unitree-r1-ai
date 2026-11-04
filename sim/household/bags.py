"""Cloth bags for the household simulation: pillowcases and duvet covers as MuJoCo cloth, open at one end.

A bag is two cloth layers (top and bottom grids) that share their vertices along three edges (both long sides and the
closed end), so they form a sleeve with an opening at the fourth edge. Built as a flexcomp of type "direct" (explicit
points and triangles). Shared edge vertices sit at mid-height, the inner vertices `gap` above and below, so a pillow
or a duvet of that thickness fits inside.

    bag_xml("case1", center=(x, y, z), size=(0.52, 0.78), gap=0.07, count=(7, 9), mass=0.12)

The opening is at the -y end of the bag's own frame; `yaw` turns it (yaw -90 deg puts the opening at -x).
"""

from __future__ import annotations

import numpy as np


def bag_points(size, count, gap):
    """Points (N, 3) in the bag frame and triangles (M, 3); also the vertex index grids of the two layers."""
    (sx, sy), (nx, ny) = size, count
    xs = np.linspace(-sx / 2, sx / 2, nx)
    ys = np.linspace(-sy / 2, sy / 2, ny)
    pts, top, bot = [], np.zeros((nx, ny), int), np.zeros((nx, ny), int)
    for i in range(nx):
        for j in range(ny):
            seam = i == 0 or i == nx - 1 or j == ny - 1
            top[i, j] = len(pts)
            pts.append((xs[i], ys[j], 0.0 if seam else gap))
            if seam:
                bot[i, j] = top[i, j]
            else:
                bot[i, j] = len(pts)
                pts.append((xs[i], ys[j], -gap))
    tris = []
    for grid, flip in ((top, False), (bot, True)):
        for i in range(nx - 1):
            for j in range(ny - 1):
                a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
                t1, t2 = (a, b, c), (a, c, d)
                if flip:
                    t1, t2 = (a, c, b), (a, d, c)
                tris += [t1, t2]
    return np.array(pts), np.array(tris), top, bot


# A cotton cover slides over a duvet (or a pillow) much more easily than the duvet slides on the bed: that is why a
# cover can be pulled on at all. With the same friction (0.8) for both, every pull dragged the duvet along with the
# cover (0.12-0.17 m of a 0.2 m stroke, measured) and the cover never gained on it. Covers get 0.35 and contact
# priority, so the cover's friction is the one used between cover and duvet (MuJoCo otherwise takes the larger).
BAG_FRICTION = 0.35
# The bags' edge constraints' time constant (MuJoCo's default is 0.02 s): at 0.02 a case stretched 20-35 % under 10-20 N
# (0.80 -> 0.98-1.07 m, measured on the pillow bench), which cotton does not. Must stay >= 2 timesteps (8 ms).
EDGE_SOLREF = 0.008


def bag_xml(name, center, size, count, gap, mass, yaw=0.0, rgba=(0.9, 0.92, 1.0, 1.0), radius=0.006,
            friction=BAG_FRICTION, solref=0.01, selfcollide="none", priority=1) -> str:
    """solref: the contact's time constant (s, >= 2 timesteps); selfcollide: MuJoCo's flex self-collision ("none",
    "auto", ...), so the bag's two layers cannot pass through each other."""
    P, T, _, _ = bag_points(size, count, gap)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    W = P @ R.T + np.asarray(center)
    pts = " ".join(f"{v:.4f}" for v in W.ravel())
    els = " ".join(str(int(v)) for v in T.ravel())
    return f"""<flexcomp name="{name}" type="direct" dim="2" point="{pts}" element="{els}" radius="{radius}"
  mass="{mass}" rgba="{' '.join(str(v) for v in rgba)}">
 <contact condim="3" solref="{solref} 1" selfcollide="{selfcollide}" friction="{friction} 0.01 0.001" contype="2" conaffinity="3"
  priority="{priority}"/>
 <edge equality="true" damping="0.02" solref="{EDGE_SOLREF} 1"/>
</flexcomp>"""


def opening(count) -> list[int]:
    """Vertex indices along the open edge (top layer then bottom layer), corner seams included once."""
    _, _, top, bot = bag_points((1.0, 1.0), count, 0.01)
    nx = count[0]
    return [int(top[i, 0]) for i in range(nx)] + [int(bot[i, 0]) for i in range(1, nx - 1)]


def closed_end(count) -> list[int]:
    """Vertex indices along the closed end (the seam opposite the opening)."""
    _, _, top, _ = bag_points((1.0, 1.0), count, 0.01)
    return [int(top[i, -1]) for i in range(count[0])]


def covered(P: np.ndarray, count, center, yaw: float, half_len: float) -> float:
    """Share of the inner object's length that is inside the bag: the overlap of the bag's span (opening to closed
    end, along the bag's own y) with the object's span. P: all of the bag's vertices."""
    def along(ks):
        d = P[ks, :2] - np.asarray(center)[:2]
        return float(np.median(-np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]))
    lo, hi = along(opening(count)), along(closed_end(count))
    return float(np.clip((min(hi, half_len) - max(lo, -half_len)) / (2 * half_len), 0.0, 1.0))


def covered_axis(P: np.ndarray, count, center, axis, half_len: float) -> float:
    """covered() for an object in any orientation: positions measured along the object's own length axis (3D unit
    vector from its opening end toward its closed end)."""
    a = np.asarray(axis) / np.linalg.norm(axis)
    def along(ks):
        return float(np.median((P[ks] - np.asarray(center)) @ a))
    lo, hi = along(opening(count)), along(closed_end(count))
    return float(np.clip((min(hi, half_len) - max(lo, -half_len)) / (2 * half_len), 0.0, 1.0))


def enclosed(P: np.ndarray, center, R, half, slices: int = 12) -> float:
    """Share of an inner object's length the bag encloses: the object (a box, `half` its half sizes, length along its
    own y) cut into slices along that axis; a slice counts when the bag has points both above and below the object
    there, within its width. Measured in the object's frame (R: its 3x3 rotation), so a bag that turns is still seen.
    (covered(), which compares the opening and closed end along a fixed axis, read 97 % for a pillow on the floor
    beside its case and 4 % for a case turned 90 degrees still wrapped round the pillow: both measured.)"""
    hx, hy, hz = half
    Q = (np.asarray(P) - np.asarray(center)) @ np.asarray(R).reshape(3, 3)
    Q = Q[np.abs(Q[:, 0]) < hx + 0.04]
    s = np.linspace(-hy + 0.04, hy - 0.04, slices)
    near = np.abs(Q[:, 1][None, :] - s[:, None]) < 0.07     # (slice, point): a case's grid is ~0.1 m along it
    up = (near & (Q[:, 2] > hz - 0.04)[None, :]).any(axis=1)
    down = (near & (Q[:, 2] < -hz + 0.04)[None, :]).any(axis=1)
    return round(float((up & down).mean()), 3)


def inside_share(P: np.ndarray, center, size_xy, yaw: float, half_len: float) -> float:
    """Share of an inner object's length covered by the bag: how far the bag's open edge has come along the object.
    P: the bag's vertices on its open edge; the object is centred at `center`, `half_len` long along the bag's y."""
    d = P[:, :2] - np.asarray(center)[:2]
    y = -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]   # along the bag's own +y (opening -> closed end)
    edge = float(np.median(y))                       # the opening's position along the object (object frame)
    return float(np.clip((half_len - edge) / (2 * half_len), 0.0, 1.0))


def area_enclosed(P: np.ndarray, center, R, half, nx: int = 5, ny: int = 12) -> float:
    """The stricter cover measure: the share of a grid of nx x ny cells over the inner box's top (in its frame) that
    have bag points both above and below them. enclosed() counts a slice along the length when any point is above
    and below anywhere across the width, so a case pulled sideways read 100 % with 6 cm of the pillow's width bare
    (docs/teleop-trials/20261103-1950-case_on_started.md)."""
    hx, hy, hz = half
    Q = (np.asarray(P) - np.asarray(center)) @ np.asarray(R).reshape(3, 3)
    ok = 0
    for x in np.linspace(-hx + 0.03, hx - 0.03, nx):
        for y in np.linspace(-hy + 0.04, hy - 0.04, ny):
            n = (np.abs(Q[:, 0] - x) < 0.07) & (np.abs(Q[:, 1] - y) < 0.07)
            ok += bool((n & (Q[:, 2] > hz - 0.04)).any() and (n & (Q[:, 2] < -hz + 0.04)).any())
    return round(ok / (nx * ny), 3)
