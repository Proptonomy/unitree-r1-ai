"""A LiDAR scan (Proptonomy Scan `robot/points.ply` + `trajectory.json`) -> an r1ai simulator scene that looks and
collides like the real rooms.

    uv run --with scipy python tools/scan_scene/build_scene.py SCAN/robot OUT.json --name "Framdrift 3. etasje" \
        [--debug DIR]

SCAN/robot is the output folder of the scan pipeline's scan_to_robot.py (map frame: metres, z up, floor near
z = 0, walls along x/y). Unlike that script's sim scene (every tall blob a full-height wall, every obstacle a box
from the floor to its top), this one reads the point cloud as a stack of 5 cm voxels:

- floor: a local floor height map (ARKit drifts 10-15 cm over a floor), every height is measured from it;
- walls: lines of cells occupied both low (0.1-0.8 m) and high (2.0-2.6 m) above the floor, so people, chairs,
  desks with monitors and shelves don't become walls; along each wall, a band that is empty at 1.0-2.0 m is a
  window; the wall's own colour picks painted plaster or dark wood;
- beams: lines occupied only near the ceiling (headers over doorways, soffits) become walls with a z range;
- desks and tables: flat tops at 0.6-0.85 m become office desks (white tops on T-legs, an island split into
  modules) or round tables; what stands 10-65 cm on them a divider (long, thin) or a monitor facing the outer edge;
- chairs: seat-to-back-height clusters in the open, one office chair per ~0.3 m2, facing the nearest desk;
- the rest: each 10 cm cell's vertical runs of points as boxes with the points' colours, kept only against the
  walls (sideboards, shelves, the kitchen) or when big and tall (phone booths); bags and the people who were in the
  office during the scan go;
- people: walking back and forth along stretches of the scanner's own route that a person clears.

The floor is the renderer's dark oak (`wood`), the ceiling plain (no downlight grid): what the Framdrift office has.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage

VOX = 0.05  # m, voxel size (xy and z)
CELL = 0.10  # m, furniture cell
ZQ = 0.10  # m, furniture heights are rounded to this
Z_LO, Z_HI = 0.08, 2.60  # m above the local floor: what is read (floor drift below, ceiling fixtures above)


def read_points(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    head_end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:head_end].decode("ascii", "replace").split("\n")
    props = [ln.split()[1:] for ln in head if ln.startswith("property")]
    types = {"double": "<f8", "float": "<f4", "uchar": "u1"}
    dt = np.dtype([(name, types[t]) for t, name in props])
    a = np.frombuffer(raw[head_end:], dtype=dt)
    P = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32)
    C = np.stack([a["red"], a["green"], a["blue"]], 1).astype(np.float32) / 255.0
    return P, C


def local_floor(P: np.ndarray, res: float = 0.25) -> Tuple[np.ndarray, float]:
    """Floor height per res cell: the densest 2 cm layer between -0.3 and +0.35 m, outliers replaced by neighbours."""
    nx, ny = int(P[:, 0].max() / res) + 2, int(P[:, 1].max() / res) + 2
    sel = (P[:, 2] > -0.3) & (P[:, 2] < 0.35)
    i, j = (P[sel, 0] / res).astype(int), (P[sel, 1] / res).astype(int)
    b = np.clip(((P[sel, 2] + 0.3) / 0.02).astype(int), 0, 32)
    H = np.zeros((ny, nx, 33), np.int32)
    np.add.at(H, (j, i, b), 1)
    fl = -0.3 + 0.02 * H.argmax(2) + 0.01
    valid = H.max(2) >= 15
    med = ndimage.median_filter(np.where(valid, fl, np.nan), size=5, mode="nearest")
    med = np.where(np.isnan(med), fl, med)
    valid &= np.abs(fl - med) < 0.06  # a low table top or a step of the drift: take the neighbours' floor
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return ndimage.gaussian_filter(fl[tuple(idx)], 1.0), res


def runs_1d(mask: np.ndarray, max_gap: int) -> List[Tuple[int, int]]:
    """[start, end) runs of True, joining gaps of up to max_gap False cells."""
    out: List[Tuple[int, int]] = []
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return out
    s = p = idx[0]
    for k in idx[1:]:
        if k - p - 1 > max_gap:
            out.append((s, p + 1))
            s = k
        p = k
    out.append((s, p + 1))
    return out


def line_segments(mask: np.ndarray, min_len: int, max_gap: int, merge: int) -> List[Tuple[str, float, int, int]]:
    """Axis lines through a cell mask: ('h', row, c0, c1) and ('v', col, r0, r1), in cells. Parallel lines within
    `merge` cells of each other are one wall (a wall's two faces, voxel jitter); the line sits on the stronger one."""
    out: List[Tuple[str, float, int, int]] = []
    for axis, m in (("h", mask), ("v", mask.T)):
        found = []  # (row, c0, c1, weight)
        for r in range(m.shape[0]):
            for c0, c1 in runs_1d(m[r], max_gap):
                if c1 - c0 >= min_len:
                    found.append([r, c0, c1, int(m[r, c0:c1].sum())])
        found.sort(key=lambda f: -f[3])
        kept: List[List[int]] = []
        for f in found:
            clash = None
            for k in kept:
                if abs(k[0] - f[0]) <= merge and f[1] < k[2] + max_gap and f[2] > k[1] - max_gap:
                    clash = k
                    break
            if clash is None:
                kept.append(f)
            elif f[1] < clash[1] or f[2] > clash[2]:  # extend the stronger line along the weaker one
                clash[1], clash[2] = min(clash[1], f[1]), max(clash[2], f[2])
        out += [(axis, float(k[0]), k[1], k[2]) for k in kept]
    return out


def max_rects(mask: np.ndarray, min_cells: int = 1) -> List[Tuple[int, int, int, int]]:
    """Greedy cover of a mask by its largest rectangles: (x, y, w, h) in cells."""
    m = mask.copy()
    out = []
    while m.any():
        best = None
        hgt = np.zeros(m.shape[1], int)
        for r in range(m.shape[0]):
            hgt = np.where(m[r], hgt + 1, 0)
            st: List[Tuple[int, int]] = []
            for c in range(len(hgt) + 1):
                hv = hgt[c] if c < len(hgt) else 0
                start = c
                while st and st[-1][1] >= hv:
                    s0, h0 = st.pop()
                    area = h0 * (c - s0)
                    if best is None or area > best[0]:
                        best = (area, s0, r - h0 + 1, c - s0, h0)
                    start = s0
                st.append((start, hv))
        if best is None or best[0] < min_cells:
            break
        _, x, y, w, h = best
        out.append((x, y, w, h))
        m[y:y + h, x:x + w] = False
    return out


def walkers(scene: Dict, traj: List[Dict], n: int) -> List[Dict]:
    """People walking back and forth along stretches of the scanner's own route (it is walkable), kept where a
    person 0.35 m wide clears every wall and piece of furniture; the longest stretches, in different places."""
    from r1ai.simworld import scene as sc

    s = sc.load(dict(scene, people=[]))
    pts: List[Tuple[float, float]] = []
    for kf in traj:
        x, y = kf["position"][:2]
        if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) >= 0.6:
            pts.append((x, y))

    def clear(p: Tuple[float, float], q: Tuple[float, float]) -> bool:
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        for t in np.linspace(0, 1, max(2, int(L / 0.1) + 1)):
            if sc.collides(s, p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), 0.35, body_h=1.7):
                return False
        return True

    stretches: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    for p in pts:
        if cur and clear(cur[-1], p):
            cur.append(p)
        else:
            if len(cur) >= 2:
                stretches.append(cur)
            cur = [p] if clear(p, p) else []
    if len(cur) >= 2:
        stretches.append(cur)

    def length(r: List[Tuple[float, float]]) -> float:
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(r, r[1:]))

    out: List[Dict] = []
    looks = ["p07", "p02", "p05", "p04"]
    for r in sorted(stretches, key=length, reverse=True):
        r = r[:20]  # ~12 m, then back
        mid = np.mean(r, 0)
        start = (scene["robot_start"]["x"], scene["robot_start"]["y"])
        r = [q for q in r if math.hypot(q[0] - start[0], q[1] - start[1]) >= 1.5]  # not on top of the robot at start
        if len(r) < 2 or length(r) < 4.0 or any(math.hypot(mid[0] - o["_mid"][0], mid[1] - o["_mid"][1]) < 4.0 for o in out):
            continue
        out.append({"id": "w%d" % (len(out) + 1), "look": looks[len(out) % len(looks)], "path": [[round(x, 2), round(y, 2)] for x, y in r + r[-2:0:-1]],
                    "speed": 0.8, "pause_s": 3.0, "_mid": mid})
        if len(out) == n:
            break
    for o in out:
        del o["_mid"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("robot_dir", type=Path, help="scan output folder with points.ply, trajectory.json, summary.json")
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="scan")
    ap.add_argument("--start", default="", help="x,y,heading_deg (default: summary.json's robot_start)")
    ap.add_argument("--people", type=int, default=2, help="people walking around")
    ap.add_argument("--debug", type=Path, default=None, help="write top-down pictures here")
    a = ap.parse_args()

    P, C = read_points(a.robot_dir / "points.ply")
    summary = json.loads((a.robot_dir / "summary.json").read_text())
    ceiling = float(summary.get("ceiling_m", 2.7))
    fl, fres = local_floor(P)
    fi = np.clip((P[:, 0] / fres).astype(int), 0, fl.shape[1] - 1)
    fj = np.clip((P[:, 1] / fres).astype(int), 0, fl.shape[0] - 1)
    h = P[:, 2] - fl[fj, fi]
    print("local floor %.2f..%.2f m; ceiling %.2f m" % (fl.min(), fl.max(), ceiling))

    # -- voxels -------------------------------------------------------------------------------------------
    nx, ny = int(P[:, 0].max() / VOX) + 3, int(P[:, 1].max() / VOX) + 3
    nz = int(math.ceil((Z_HI - Z_LO) / VOX))
    ix, iy = (P[:, 0] / VOX).astype(int), (P[:, 1] / VOX).astype(int)
    iz = np.floor((h - Z_LO) / VOX).astype(int)
    inb = (iz >= 0) & (iz < nz) & (ix >= 0) & (iy >= 0)
    cnt = np.zeros((ny, nx, nz), np.int32)
    np.add.at(cnt, (iy[inb], ix[inb], iz[inb]), 1)
    col = np.zeros((ny, nx, nz, 3), np.float32)
    np.add.at(col, (iy[inb], ix[inb], iz[inb]), C[inb])
    occ = cnt >= 2
    floor_seen = np.zeros((ny, nx), np.int32)
    fs = np.abs(h) < 0.04
    np.add.at(floor_seen, (iy[fs], ix[fs]), 1)
    zc = Z_LO + (np.arange(nz) + 0.5) * VOX  # voxel centre heights
    # the rooms: where floor was seen or the scanner walked, closed and filled; what lies beyond is seen through windows
    walked = np.zeros((ny, nx), bool)
    traj = json.loads((a.robot_dir / "trajectory.json").read_text())["keyframes"]
    for kf in traj:
        x, y = kf["position"][:2]
        walked[min(max(int(y / VOX), 0), ny - 1), min(max(int(x / VOX), 0), nx - 1)] = True
    inside = ndimage.binary_closing((floor_seen > 0) | ndimage.binary_dilation(walked, iterations=4), np.ones((3, 3)), iterations=4)
    inside = ndimage.binary_fill_holes(inside)
    lab_in, n_in = ndimage.label(inside)
    if n_in > 1:
        inside = lab_in == 1 + int(np.argmax(ndimage.sum(inside, lab_in, range(1, n_in + 1))))

    def band(z0: float, z1: float) -> np.ndarray:
        return (zc >= z0) & (zc < min(z1, ceiling - 0.12))

    # -- walls: occupied low AND high (dilated by one voxel: a wall face sits on a cell border) ----------------
    occ_d = ndimage.binary_dilation(occ, np.ones((3, 3, 1), bool))
    low = occ_d[:, :, band(0.1, 0.8)].mean(2)
    mid = occ_d[:, :, band(1.0, 2.0)].mean(2)
    high = occ_d[:, :, band(2.0, 2.6)].mean(2)
    tall = occ_d[:, :, band(0.1, 2.6)].mean(2)
    wall_cells = ((low >= 0.4) & (high >= 0.4)) | (tall >= 0.6)
    beam_cells = (high >= 0.6) & (occ_d[:, :, band(0.1, 1.9)].mean(2) < 0.15)
    lines = line_segments(wall_cells, min_len=int(0.6 / VOX), max_gap=int(0.25 / VOX), merge=3)
    beams = line_segments(beam_cells, min_len=int(0.5 / VOX), max_gap=int(0.15 / VOX), merge=3)

    walls: List[Dict] = []
    wall_mask = np.zeros((ny, nx), bool)  # cells a wall explains (no furniture there)

    def wall_colour(cells_y: np.ndarray, cells_x: np.ndarray, zsel: np.ndarray) -> np.ndarray:
        c = col[cells_y, cells_x][:, zsel].reshape(-1, 3).sum(0)
        n = cnt[cells_y, cells_x][:, zsel].sum()
        return c / max(n, 1)

    def material(rgb: np.ndarray) -> str:
        lum = float(rgb @ np.array([0.3, 0.55, 0.15]))
        return "dark_wood" if lum < 0.33 and rgb[0] > rgb[2] else "painted"

    for kind, (axis, pos, c0, c1) in [("wall", ln) for ln in lines] + [("beam", ln) for ln in beams]:
        cells = np.arange(c0, c1)
        rows = np.clip(np.array([int(pos) - 2, int(pos) - 1, int(pos), int(pos) + 1, int(pos) + 2]), 0, (ny if axis == "h" else nx) - 1)
        if axis == "h":
            yy, xx = np.meshgrid(rows, cells, indexing="ij")
        else:
            xx, yy = np.meshgrid(rows, cells, indexing="ij")
        side = []
        for off in (-7, 7):  # what lies 35 cm to either side: rooms or outdoors
            q = np.clip(int(pos) + off, 0, (ny if axis == "h" else nx) - 1)
            side.append(inside[q, cells].mean() if axis == "h" else inside[cells, q].mean())
        if max(side) < 0.3:
            continue  # a facade across the street, seen through a window
        wall_mask[yy, xx] = True
        p = (pos + 0.5) * VOX

        def pt(c: float) -> List[float]:
            return [round(c * VOX, 3), round(p, 3)] if axis == "h" else [round(p, 3), round(c * VOX, 3)]

        if kind == "beam":
            zs = np.nonzero(occ_d[yy, xx].reshape(-1, nz).mean(0) > 0.3)[0]
            zb = float(zc[zs.min()] - VOX / 2) if len(zs) else 2.2
            rgb = wall_colour(yy.ravel(), xx.ravel(), band(zb, 2.6))
            walls.append({"name": "beam", "from": pt(c0), "to": pt(c1), "z": [round(max(zb, 1.9), 2), ceiling], "mat": material(rgb)})
            continue
        # windows: stretches (>= 0.4 m) of an outside wall that are empty at 1.0-2.0 m, or that the LiDAR saw through
        midc = mid[yy, xx].max(0)
        outer = min(side) < 0.3
        win = np.zeros(len(cells), bool)
        if outer:
            out_dir = -1 if side[0] < side[1] else 1
            beyond = np.zeros(len(cells), np.int32)
            for off in range(4, 40):  # 20 cm to 2 m outside
                q = int(pos) + out_dir * off
                if not 0 <= q < (ny if axis == "h" else nx):
                    break
                v = cnt[q, cells][:, band(0.9, 2.2)] if axis == "h" else cnt[cells, q][:, band(0.9, 2.2)]
                beyond += v.sum(1)
            win = (midc < 0.25) | (ndimage.uniform_filter1d(beyond.astype(float), 3) >= 4)
        win = ndimage.binary_opening(win, np.ones(int(0.4 / VOX), bool))
        edges = [c0] + [c0 + k for k in range(1, len(cells)) if win[k] != win[k - 1]] + [c1]
        for s, e in zip(edges[:-1], edges[1:]):
            k = slice(s - c0, e - c0)
            if win[s - c0]:
                walls.append({"name": "window", "from": pt(s), "to": pt(e), "z": [0.0, ceiling], "mat": "window"})
            else:
                rgb = wall_colour(yy[:, k].ravel(), xx[:, k].ravel(), band(0.3, 2.4))
                walls.append({"name": "wall", "from": pt(s), "to": pt(e), "z": [0.0, ceiling], "mat": material(rgb)})
    counts: Dict[str, int] = {}
    for w in walls:
        counts[w["name"]] = counts.get(w["name"], 0) + 1
        w["name"] = "%s %d" % (w["name"], counts[w["name"]])

    # -- furniture: vertical runs per 10 cm cell -------------------------------------------------------------
    k = int(round(CELL / VOX))
    cy, cx = ny // k, nx // k

    def pool(x: np.ndarray, how: str) -> np.ndarray:
        x = x[: cy * k, : cx * k]
        x = x.reshape(cy, k, cx, k, *x.shape[2:])
        return x.any((1, 3)) if how == "any" else x.sum((1, 3))

    wall_free = ~pool(ndimage.binary_dilation(wall_mask, iterations=1), "any")
    occ_c = pool(occ, "any") & wall_free[:, :, None]
    cnt_c = pool(cnt, "sum")
    col_c = pool(col, "sum")
    seen_c = pool(floor_seen, "sum") >= 3
    zmax = int((min(Z_HI, ceiling - 0.15) - Z_LO) / VOX)
    occ_c[:, :, zmax:] = False
    inside_c = pool(ndimage.binary_erosion(inside, iterations=1), "any")
    occ_c &= inside_c[:, :, None]
    # desks and tables: one dense horizontal layer of points at 0.6-0.85 m (a flat top), denser than the layers next to it
    dz = np.nonzero(band(0.6, 0.85))[0]
    lay = cnt_c[:, :, dz[0] - 1: dz[-1] + 2]
    peak = lay[:, :, 1:-1].argmax(2) + 1
    pk = np.take_along_axis(lay, peak[..., None], 2)[..., 0]
    nb = np.maximum(np.take_along_axis(lay, (peak - 1)[..., None], 2), np.take_along_axis(lay, (peak + 1)[..., None], 2))[..., 0]
    flat = (pk >= 18) & (pk >= 2 * nb) & inside_c
    flat = ndimage.binary_fill_holes(ndimage.binary_closing(flat, np.ones((3, 3)), iterations=2))
    lab_d, n_d = ndimage.label(flat)
    desk_top = np.full((cy, cx), np.nan, np.float32)
    desks = []  # (mask, top) per desk island or table
    for L in range(1, n_d + 1):
        m = lab_d == L
        if m.sum() * CELL * CELL < 0.4:
            continue
        top = float(np.median(zc[dz[0] - 1 + peak[m & (pk >= 18)]] if (m & (pk >= 18)).any() else 0.72)) + VOX / 2
        top = round(top / 0.02) * 0.02
        desks.append((m, top))
        desk_top[m] = top
    under_desk = ~np.isnan(desk_top)
    for j, i in zip(*np.nonzero(under_desk)):  # the top itself is the slab; what is on it and under it stays
        t = desk_top[j, i]
        occ_c[j, i, (zc > t - 0.1) & (zc < t + 0.04)] = False
    # a run is a vertical stretch of occupied voxels (gaps up to 10 cm); thin specks with few points are noise
    runs = {}  # (cy, cx) -> [(z0, z1, points)]
    for j, i in zip(*np.nonzero(occ_c.any(2))):
        rr = []
        for s, e in runs_1d(occ_c[j, i], 2):
            n = int(cnt_c[j, i, s:e].sum())
            z0, z1 = Z_LO + s * VOX, Z_LO + e * VOX
            if n < 15 or (e - s <= 2 and n < 30) or (under_desk[j, i] and z1 < desk_top[j, i] and n < 40):
                continue
            rr.append([z0, z1, n])
        if not rr:
            continue
        if rr[0][0] < 0.2 or not (seen_c[j, i] or under_desk[j, i]):
            rr[0][0] = 0.0  # stands on the floor (or its foot is hidden: the LiDAR saw only its top)
        runs[(j, i)] = rr
    # quantize: bottoms and tops to 5 cm; drop runs that only float under 0.3 m with open floor around (chair bases)
    layers: Dict[Tuple[float, float], np.ndarray] = {}
    for (j, i), rr in runs.items():
        for z0, z1, _ in rr:
            q = (round(z0 / ZQ) * ZQ, round(max(z1, z0 + ZQ) / ZQ) * ZQ)
            if q[1] - q[0] < ZQ:
                continue
            layers.setdefault(q, np.zeros((cy, cx), bool))[j, i] = True
    # merge near-equal layers: a cell's top within 5 cm of a bigger layer's top joins it (desk tops, cabinet tops)
    keys = sorted(layers, key=lambda q: -layers[q].sum())
    merged: Dict[Tuple[float, float], np.ndarray] = {}
    for q in keys:
        tgt = None
        for m in merged:
            if abs(m[0] - q[0]) <= ZQ + 0.01 and abs(m[1] - q[1]) <= ZQ + 0.01:
                near = ndimage.binary_dilation(merged[m], iterations=1)
                if (layers[q] & near).any():
                    tgt = m
                    break
        if tgt is None:
            merged[q] = layers[q].copy()
        else:
            merged[tgt] |= layers[q]
    boxes = []
    for (z0, z1), m in merged.items():
        m = ndimage.binary_closing(m, np.ones((2, 2), bool)) & ~(~wall_free)
        for x, y, w, hh in max_rects(m):
            if w * hh < 3 and z1 - z0 < 0.4:
                continue  # a 10x10 cm speck
            s0, s1 = int((max(z0, Z_LO) - Z_LO) / VOX), max(int((z1 - Z_LO) / VOX), int((max(z0, Z_LO) - Z_LO) / VOX) + 1)
            n = cnt_c[y:y + hh, x:x + w, s0:s1].sum()
            rgb = col_c[y:y + hh, x:x + w, s0:s1].reshape(-1, 3).sum(0) / max(n, 1)
            boxes.append(dict(x=x, y=y, w=w, h=hh, z0=round(z0, 2), z1=round(z1, 2), rgb=rgb, n=int(n)))

    # -- office furniture: desks and tables, what stands on them, the chairs around them ---------------------
    objects: List[Dict] = []
    per_kind: Dict[str, int] = {}

    def named(kind: str) -> str:
        per_kind[kind] = per_kind.get(kind, 0) + 1
        return "%s %d" % (kind, per_kind[kind])

    def cxy(j: float, i: float) -> List[float]:
        return [round((i + 0.5) * CELL, 3), round((j + 0.5) * CELL, 3)]

    desk_any = ~np.isnan(desk_top)
    desk_near = ndimage.binary_dilation(desk_any, iterations=2)
    near_wall = ~ndimage.binary_erosion(wall_free, iterations=3)
    above = np.zeros((cy, cx, nz), bool)  # what stands on a desk: 10-65 cm above its top
    for j, i in zip(*np.nonzero(ndimage.binary_dilation(desk_any, iterations=1))):
        t = desk_top[j, i] if desk_any[j, i] else np.nanmax(desk_top[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2])
        above[j, i] = occ_c[j, i] & (zc > t + 0.1) & (zc < t + 0.65) & (cnt_c[j, i] >= 3)
    for m, top in desks:
        ys, xs = np.nonzero(m)
        ext_y, ext_x = (np.ptp(ys) + 1) * CELL, (np.ptp(xs) + 1) * CELL
        fill = m.sum() * CELL * CELL / (ext_x * ext_y)
        if max(ext_x, ext_y) <= 1.6 and 0.6 <= fill <= 0.9 and max(ext_x, ext_y) / min(ext_x, ext_y) < 1.3:
            objects.append({"type": "round_table", "name": named("table"), "pos": cxy(ys.mean(), xs.mean()),
                            "r": round(math.sqrt(m.sum() / math.pi) * CELL, 2), "h": top})
            continue
        # desk tops are rectangles; the LiDAR misses parts of them under laptops and papers, so a mostly filled
        # component is its bounding box
        if fill >= 0.5:
            rects = [(int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)]
        else:
            rects = max_rects(ndimage.binary_opening(m, np.ones((3, 3))), min_cells=16)
        for x, y, w, hh in rects:
            if min(w, hh) < 4:
                continue
            along_x = w >= hh  # the desks' long side
            L, D = (w, hh) if along_x else (hh, w)
            L, D = L * CELL, D * CELL
            rows = 2 if D >= 1.25 else 1  # an island of two rows facing each other
            n = max(1, int(round(L / 1.6)))
            for r in range(rows):
                for k in range(n):
                    a0 = (k + 0.5) * L / n - L / 2
                    b0 = (r + 0.5) * D / rows - D / 2
                    gx, gy = (x + w / 2) * CELL, (y + hh / 2) * CELL
                    px, py = (gx + a0, gy + b0) if along_x else (gx + b0, gy + a0)
                    objects.append({"type": "office_desk", "name": named("desk"), "pos": [round(px, 3), round(py, 3)],
                                    "size": [round(L / n - 0.02, 2), round(D / rows - 0.02, 2)], "h": top,
                                    "yaw_deg": 0 if along_x else 90})
            # what stands on it: a long thin run along the middle is a divider, short ones are screens
            sub = np.zeros((cy, cx), bool)
            sub[max(y - 1, 0):y + hh + 1, max(x - 1, 0):x + w + 1] = True
            on = above.any(2) & sub
            lab_o, n_o = ndimage.label(ndimage.binary_closing(on, np.ones((2, 2))), np.ones((3, 3)))
            ccx, ccy = (x + w / 2) * CELL, (y + hh / 2) * CELL
            for o in range(1, n_o + 1):
                om = lab_o == o
                if om.sum() < 3:
                    continue
                oy, ox = np.nonzero(om)
                lo = ((np.ptp(ox) if along_x else np.ptp(oy)) + 1) * CELL
                th = ((np.ptp(oy) if along_x else np.ptp(ox)) + 1) * CELL
                px, py = (ox.mean() + 0.5) * CELL, (oy.mean() + 0.5) * CELL
                ztop = float(zc[np.nonzero(above[om].any(0))[0].max()]) + VOX / 2
                if lo >= 1.0 and th <= 0.35:
                    objects.append({"type": "box", "name": named("divider"), "pos": [round(px, 3), round(py, 3)],
                                    "size": [round(lo, 2), 0.04] if along_x else [0.04, round(lo, 2)], "z": [top, round(ztop, 2)],
                                    "mat": "rgb:0.80,0.80,0.78"})
                    continue
                # a screen faces the person at the desk's outer edge, away from the island's middle
                out_sign = (py > ccy) if along_x else (px > ccx)
                yaw = (0 if out_sign else 180) if along_x else (-90 if out_sign else 90)
                objects.append({"type": "monitor", "name": named("monitor"), "pos": [round(px, 3), round(py, 3)],
                                "width": round(min(max(lo, 0.45), 0.7), 2), "height": round(min(max(ztop - top - 0.12, 0.25), 0.42), 2),
                                "h": top, "yaw_deg": yaw})
    # chairs: seat-and-back height stuff in the open next to the desks (people sat in them during the scan)
    seat = (cnt_c[:, :, band(0.35, 1.1)].sum(2) >= 8) & occ_c[:, :, band(0.7, 1.2)].any(2)
    cand = seat & inside_c & ~ndimage.binary_dilation(desk_any, iterations=1) & ~near_wall
    cand = ndimage.binary_closing(cand, np.ones((2, 2)))
    dist_desk, (dj, di) = ndimage.distance_transform_edt(~desk_any, return_indices=True)
    lab_c, n_c = ndimage.label(cand, np.ones((3, 3)))
    chairs: List[Tuple[float, float]] = []
    for c in range(1, n_c + 1):
        cm_ = lab_c == c
        A = cm_.sum() * CELL * CELL
        if A < 0.06:
            continue
        pts = np.stack(np.nonzero(cm_), 1).astype(float)
        k = int(np.clip(round(A / 0.3), 1, 8))
        cent = [pts[0]]
        for _ in range(k - 1):  # farthest-point seeds, then a few k-means steps
            dd = np.min([np.hypot(*(pts - q).T) for q in cent], 0)
            cent.append(pts[int(np.argmax(dd))])
        cent = np.array(cent)
        for _ in range(8):
            lbl = np.argmin([np.hypot(*(pts - q).T) for q in cent], 0)
            cent = np.array([pts[lbl == q].mean(0) if (lbl == q).any() else cent[q] for q in range(len(cent))])
        for j, i in cent:
            px, py = (i + 0.5) * CELL, (j + 0.5) * CELL
            if any(math.hypot(px - qx, py - qy) < 0.5 for qx, qy in chairs):
                continue
            chairs.append((px, py))
            jj, ii = int(round(j)), int(round(i))
            if dist_desk[jj, ii] * CELL <= 1.5:  # face the nearest desk
                yaw = math.degrees(math.atan2(dj[jj, ii] - j, di[jj, ii] - i))
            else:
                yaw = 0.0
            objects.append({"type": "office_chair", "name": named("chair"), "pos": [round(px, 3), round(py, 3)],
                            "yaw_deg": round(yaw / 15) * 15})
    # everything else from the voxel runs: keep what stands against the walls (sideboards, shelves, the kitchen) and
    # big tall things (phone booths); clutter in the open (bags, people) goes
    foot = np.zeros((cy, cx), bool)
    for b in boxes:
        foot[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]] = True
    lab, nlab = ndimage.label(foot & ~desk_near, np.ones((3, 3)))
    for L in range(1, nlab + 1):
        sl = lab == L
        bs = [b for b in boxes if sl[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]].any()]
        if not bs:
            continue
        area = sl.sum() * CELL * CELL
        top = max(b["z1"] for b in bs)
        if not ((sl & near_wall).any() and top >= 0.3) and not (area >= 0.5 and top >= 1.5):
            continue
        kind = "cabinet" if top >= 0.6 and sum(b["z0"] == 0.0 for b in bs) >= 0.5 * len(bs) else "obstacle"
        nm = named(kind)
        for b in sorted(bs, key=lambda b: b["z0"]):
            m2 = sl[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]]
            if m2.mean() < 0.5:
                continue
            objects.append({"type": "box", "name": nm, "pos": [round((b["x"] + b["w"] / 2) * CELL, 3), round((b["y"] + b["h"] / 2) * CELL, 3)],
                            "size": [round(b["w"] * CELL, 2), round(b["h"] * CELL, 2)], "z": [b["z0"], b["z1"]],
                            "mat": "rgb:%.2f,%.2f,%.2f" % tuple(np.clip(b["rgb"], 0, 1))})

    # -- start, bounds, scene ---------------------------------------------------------------------------------
    st = summary.get("robot_start", {"x": 1.0, "y": 1.0, "heading_deg": 0.0})
    if a.start:
        x, y, hd = (float(v) for v in a.start.split(","))
        st = {"x": x, "y": y, "heading_deg": hd}
    bounds = [0.0, round(nx * VOX, 2), 0.0, round(ny * VOX, 2)]
    region = {"name": "office", "rect": bounds, "ceiling": ceiling, "floor": "wood", "light": "indoor", "lights": None}
    scene = {
        "name": a.name,
        "comment": ("Built from the Proptonomy Scan LiDAR point cloud by tools/scan_scene/build_scene.py (%s): walls are lines "
                    "occupied both low and near the ceiling, windows the stretches of them empty at 1-2 m, beams the lines "
                    "only near the ceiling; desks and tables are the flat tops at 0.6-0.85 m (screens and dividers what "
                    "stands on them), chairs the seat-height clusters next to them, cabinets the voxel runs against the "
                    "walls with the points' colours; people walk the scanner's own route. Glass the LiDAR saw through is "
                    "missing. Metres, map frame of the scan, floor at 0."
                    % os.path.basename(os.path.normpath(a.robot_dir.parent))),
        "bounds": bounds, "ceiling_h": ceiling, "light_spacing": [0, 0],
        "regions": [region], "default_region": dict(region, name="indoors", rect=None),
        "robot_start": st, "walls": walls, "objects": objects, "people": [],
    }
    del scene["default_region"]["rect"]
    scene["people"] = walkers(scene, traj, a.people)
    a.out.write_text(json.dumps(scene, indent=1) + "\n")
    print("%d walls (%d windows, %d beams), %d objects %s, %d people walking" % (
        len(walls), counts.get("window", 0), counts.get("beam", 0), len(objects), per_kind, len(scene["people"])))

    if a.debug:
        from PIL import Image, ImageDraw

        a.debug.mkdir(parents=True, exist_ok=True)
        s = 4  # px per 5 cm
        img = Image.new("RGB", (nx * s, ny * s), (235, 235, 235))
        dr = ImageDraw.Draw(img)
        Y = lambda v: (ny * VOX - v) / VOX * s  # noqa: E731
        from r1ai.simworld import scene as sc

        for o in sorted(sc.load(scene).solids, key=lambda q: q.z1):
            fill = tuple(int(c * 255) for c in ([float(v) for v in o.mat[4:].split(",")] if o.mat.startswith("rgb:") else
                                                 {"desk_white": (0.95, 0.95, 0.92), "chair_mesh": (0.5, 0.3, 0.25)}.get(o.mat, (0.5, 0.5, 0.5))))
            if o.kind == "circle":
                dr.ellipse([(o.cx - o.r) / VOX * s, Y(o.cy + o.r), (o.cx + o.r) / VOX * s, Y(o.cy - o.r)], fill=fill, outline=(0, 0, 0))
                continue
            c_, s_ = math.cos(o.yaw), math.sin(o.yaw)
            pts = [(o.cx + c_ * u - s_ * v, o.cy + s_ * u + c_ * v) for u, v in ((-o.hw, -o.hd), (o.hw, -o.hd), (o.hw, o.hd), (-o.hw, o.hd))]
            dr.polygon([(px / VOX * s, Y(py)) for px, py in pts], fill=fill, outline=(0, 0, 0))
        for p_ in scene["people"]:
            dr.line([(q[0] / VOX * s, Y(q[1])) for q in p_["path"]], fill=(0, 160, 0), width=3)
        colours = {"painted": (40, 90, 220), "dark_wood": (110, 60, 20), "window": (0, 200, 230)}
        for w in walls:
            (x1, y1), (x2, y2) = w["from"], w["to"]
            c = (230, 120, 0) if w["name"].startswith("beam") else colours.get(w["mat"], (200, 0, 200))
            dr.line([x1 / VOX * s, Y(y1), x2 / VOX * s, Y(y2)], fill=c, width=3 if w["name"].startswith("beam") else 5)
        x, y = st["x"], st["y"]
        dr.ellipse([x / VOX * s - 8, Y(y) - 8, x / VOX * s + 8, Y(y) + 8], fill=(220, 0, 0))
        img.save(a.debug / "topdown.png")
        for name, m in (("wall_cells", wall_cells), ("beam_cells", beam_cells)):
            Image.fromarray(np.flipud(m).astype(np.uint8) * 255).save(a.debug / ("%s.png" % name))


if __name__ == "__main__":
    main()
