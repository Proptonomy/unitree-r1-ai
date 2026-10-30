"""Straight walls for the floor plan, from the live map's obstacle cells (live.FusedMap.topdown: depth only).

walls() turns the obstacle cells into straight segments. Almost every wall is straight and most meet at right angles, so it
first finds the room's main direction (the angle whose projections stack the hit cells into the sharpest lines, folded
at 90 degrees), then gives each cell the local direction of the structure around it and keeps the cells that run along
the main direction, across it, or at 45 degrees. Those are cut into segments along their line; what runs no straight
way (chairs, plants, people) stays as clutter, drawn as cells.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

def _box_blur(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over a (2k+1) x (2k+1) window, edges padded with zeros; cumulative sums, so cost does not grow with k."""
    p = np.pad(a, k + 1)
    c = p.cumsum(0).cumsum(1)
    n = 2 * k + 1
    s = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return s[:a.shape[0], :a.shape[1]] / (n * n)


def main_direction(xy: np.ndarray, bin_m: float = 0.05) -> float:
    """The room's main wall direction in radians, in [0, pi/2): the angle at which projecting the wall cells along it
    and across it stacks them into the sharpest peaks."""
    if len(xy) < 10:
        return 0.0

    def score(a: float) -> float:
        c, s = math.cos(a), math.sin(a)
        out = 0.0
        for proj in (xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c):
            b = np.floor((proj - proj.min()) / bin_m).astype(np.int64)
            out += float((np.bincount(b).astype(np.float64) ** 2).sum())
        return out

    coarse = max(np.arange(0.0, 90.0, 5.0), key=lambda d: score(math.radians(d)))  # every 5 degrees, then 1 around the best
    return math.radians(max(np.arange(coarse - 4.0, coarse + 5.0, 1.0), key=lambda d: score(math.radians(d))) % 90.0)


def walls(occ: np.ndarray, vox: float, origin_xy: Tuple[float, float], min_len: float = 0.4, min_len_diagonal: float = 0.8,
          max_gap: float = 0.5, tol_deg: float = 15.0) -> Tuple[List[List[float]], np.ndarray, float]:
    """Straight walls from an occupancy mask (cells of `vox` m, cell [0, 0] centred at origin_xy + vox/2).

    Returns (segments [[x1, y1, x2, y2], ...] in map metres, clutter mask: occupied cells on no wall, main direction in
    degrees). Directions allowed: the main one and +90 degrees, and +45 and +135 degrees for longer runs (diagonal walls are
    rare; short diagonal runs are mostly furniture corners)."""
    ix, iy = np.nonzero(occ)
    if len(ix) < 5:
        return [], occ.copy(), 0.0
    xy = np.c_[(ix + 0.5) * vox + origin_xy[0], (iy + 0.5) * vox + origin_xy[1]]
    a0 = main_direction(xy, vox)
    # local direction of the structure around each cell (structure tensor of the smoothed mask)
    f = _box_blur(_box_blur(occ.astype(np.float32), 1), 1)
    gx, gy = np.gradient(f)
    jxx, jxy, jyy = (_box_blur(v, 2) for v in (gx * gx, gx * gy, gy * gy))
    jxx, jxy, jyy = jxx[ix, iy], jxy[ix, iy], jyy[ix, iy]
    normal = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # direction of the strongest change: across the wall
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-9)
    along = normal + math.pi / 2
    dirs = a0 + np.radians([0.0, 45.0, 90.0, 135.0])
    diff = np.abs(((along[:, None] - dirs[None, :]) + math.pi / 2) % math.pi - math.pi / 2)  # undirected angle difference
    k = diff.argmin(1)
    ok = (diff[np.arange(len(k)), k] < math.radians(tol_deg)) & (coherence > 0.3)
    used = np.zeros(len(xy), bool)
    segs: List[List[float]] = []
    for j, phi in enumerate(dirs):
        sel = np.nonzero(ok & (k == j))[0]
        if len(sel) < 3:
            continue
        d = np.array([math.cos(phi), math.sin(phi)])
        nrm = np.array([-d[1], d[0]])
        rho, s = xy[sel] @ nrm, xy[sel] @ d
        order = np.argsort(rho)
        # lines: cells whose offsets across the direction are within 1.5 cells of each other
        cut = np.nonzero(np.diff(rho[order]) > 1.5 * vox)[0] + 1
        for line in np.split(order, cut):
            if len(line) < 3:
                continue
            r0 = float(np.median(rho[line]))
            so = line[np.argsort(s[line])]
            gaps = np.nonzero(np.diff(s[so]) > max_gap)[0] + 1
            for run in np.split(so, gaps):
                s0, s1 = float(s[run[0]]) - vox / 2, float(s[run[-1]]) + vox / 2
                if s1 - s0 < (min_len_diagonal if j % 2 else min_len) or len(run) < 0.4 * (s1 - s0) / vox:
                    continue
                p0, p1 = r0 * nrm + s0 * d, r0 * nrm + s1 * d
                segs.append([round(float(p0[0]), 3), round(float(p0[1]), 3), round(float(p1[0]), 3), round(float(p1[1]), 3)])
                used[sel[run]] = True
    clutter = np.zeros_like(occ)
    clutter[ix[~used], iy[~used]] = True
    return join_corners(segs), clutter, round(math.degrees(a0), 1)


def join_corners(segs: List[List[float]], reach: float = 0.5) -> List[List[float]]:
    """Walls that nearly meet at an angle are extended (or trimmed) to the point where their lines cross, so rooms close
    instead of leaving the gap the corner cells (no clear direction) left. Only ends within `reach` of that point move."""
    out = [list(s) for s in segs]
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            a, b = out[i], out[j]
            da, db = np.subtract(a[2:], a[:2]), np.subtract(b[2:], b[:2])
            den = da[0] * db[1] - da[1] * db[0]
            if abs(den) < 1e-6 * np.linalg.norm(da) * np.linalg.norm(db) + 1e-12 or abs(den) / (np.linalg.norm(da) * np.linalg.norm(db)) < 0.5:
                continue  # parallel, or meeting at under 30 degrees
            t = ((b[0] - a[0]) * db[1] - (b[1] - a[1]) * db[0]) / den
            px, py = a[0] + t * da[0], a[1] + t * da[1]
            ends = []
            for seg in (a, b):
                d0, d1 = math.hypot(seg[0] - px, seg[1] - py), math.hypot(seg[2] - px, seg[3] - py)
                ends.append((0 if d0 < d1 else 2, min(d0, d1)))
            if all(dist <= reach for _, dist in ends):
                for seg, (k, _) in zip((a, b), ends):
                    seg[k], seg[k + 1] = round(float(px), 3), round(float(py), 3)
    return out
