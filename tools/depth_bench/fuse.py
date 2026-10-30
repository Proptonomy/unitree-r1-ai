"""Tesla-style occupancy from one camera: depth per keyframe -> rays in the map frame -> log-odds voxels -> 2D costmap.

Each ray adds evidence that its end voxel is occupied and that the voxels it passed through are free, so a wrong depth
in one frame is outvoted by the others (unlike "first point in a voxel wins"). Poses: the session's aligned
MapAnything cameras (map frame, z up, floor at 0).

usage: fuse.py <depth source> [...]   sources: mapanything | <bench model name, uses out/<name>_<file>.npy> | <name>+floor
"""
import json, math, os, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from r1ai.recon.geometry import make_pinhole, r1_fisheye  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

SESSION = Path.home() / ".r1ai/sessions/autowalk-20261024-171834"
OUT = Path(__file__).parent / "out"
VOX = 0.05
L_OCC, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -2.0, 3.5
BODY = (0.10, 1.60)  # heights the robot can hit
MAX_RANGE = 5.0


def load():
    cams = json.loads((SESSION / "recon/cameras.json").read_text())["cameras"]
    raw = np.load(SESSION / "recon/raw/raw.npz")
    meta = json.loads((SESSION / "recon/meta.json").read_text())
    pin = make_pinhole(518, 336, 110.0, r1_fisheye(800, 450))
    return cams, raw, float(meta["alignment"]["scale"]), pin


def depth_for(src, i, name, raw, scale, pin):
    if src == "mapanything":
        return raw["depth"][i].astype(np.float32) * scale, raw["conf_keep"][i]
    base, _, mode = src.partition("+")
    d = np.load(OUT / f"{base}_{name}.npy").astype(np.float32)
    ok = np.isfinite(d) & (d > 0)
    if mode == "gs":  # one global scale per model, fitted to the reference over all frames (a one-time calibration)
        d = d * global_scale(base, raw, scale)
    if mode == "floor":  # rescale so the floor sits 1.05 m below the camera (the live layer's method)
        kind = "relative" if base.startswith("da2_rel") else "metric"
        d2, info = floor_scale(np.where(ok, d, np.nan), ok, pin, kind)
        if d2 is None:
            return None, None
        d = d2.astype(np.float32)
    return d, ok & np.isfinite(d)


TOL = range(-int(os.environ.get('TOL', '2')), int(os.environ.get('TOL', '2')) + 1)
FLOOR_RELATIVE = os.environ.get("FLOOR_RELATIVE", "1") == "1"


def fit_floor(d, ok, pin, stride, rng=np.random.default_rng(0)):
    """RANSAC floor plane in camera coordinates on the lower image (subsampled grid): unit normal pointing down, offset h."""
    from r1ai.recon.geometry import body_from_camera, floor_depth
    fd = floor_depth(pin)[::stride, ::stride]
    rows = (np.arange(pin.height)[::stride] >= pin.height * 0.6)[:, None]
    v, u = np.mgrid[0:pin.height:stride, 0:pin.width:stride]
    rays = np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones_like(u, float)], -1)
    m = ok & rows & np.isfinite(fd) & (fd < 4.0)
    P = rays[m] * d[m][:, None]
    if len(P) < 100:
        return None
    n_true = body_from_camera(pin.pitch_deg).T @ np.array([0.0, 0.0, -1.0])
    best = None
    for _ in range(200):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        n = n if n @ n_true > 0 else -n
        if n @ n_true < math.cos(math.radians(25)):  # the floor can't be steeper than that
            continue
        inl = np.abs(P @ n - n @ a) < 0.03 * max(n @ a, 0.1)
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.mean() < 0.3:
        return None
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.eigh(np.cov((Q - c).T))[1][:, 0]
    n = n if n @ n_true > 0 else -n
    return n, float(n @ c)


_GS = {}


def global_scale(base, raw, scale):
    if base not in _GS:
        r = []
        for i, f in enumerate(raw["files"]):
            d = np.load(OUT / f"{base}_{f}.npy").astype(np.float32)
            ref = raw["depth"][i].astype(np.float32) * scale
            m = raw["conf_keep"][i] & np.isfinite(d) & (d > 0) & (ref > 0.3) & (ref < 6)
            r.append(ref[m] / d[m])
        _GS[base] = float(np.median(np.concatenate(r)))
        print(f"  {base}: global scale to reference {_GS[base]:.3f}", flush=True)
    return _GS[base]


class DenseGrid:
    """Log-odds voxels in one NumPy array (20 x 20 x 4 m at 5 cm = 51 MB); an update is a few vectorised ops."""

    def __init__(self, lo=(-10.0, -10.0, -1.0), size_m=(20.0, 20.0, 4.0)):
        self.lo = np.floor(np.array(lo) / VOX).astype(np.int64)
        self.shape = tuple(int(round(v / VOX)) for v in size_m)
        self.a = np.zeros(self.shape, np.float32)

    def update(self, keys, lv):
        k = keys - self.lo
        ok = np.all((k >= 0) & (k < self.shape), axis=1)
        flat = np.unique(np.ravel_multi_index(tuple(k[ok].T), self.shape))
        f = self.a.reshape(-1)
        f[flat] = np.clip(f[flat] + lv, L_MIN, L_MAX)

    def items(self):
        nz = np.nonzero(self.a)
        keys = np.stack(nz, 1) + self.lo
        return zip(map(tuple, keys), self.a[nz])

    def __len__(self):
        return int(np.count_nonzero(self.a))


def fuse(src, stride=3):
    cams, raw, scale, pin = load()
    files = [str(f) for f in raw["files"]]
    grid = DenseGrid() if os.environ.get("FUSE_IMPL", "dense") == "dense" else {}
    v, u = np.mgrid[0:pin.height:stride, 0:pin.width:stride]
    rays = np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones_like(u, float)], -1)
    used = 0
    for i, cam in enumerate(cams):
        name = Path(cam["file"]).name
        if name not in files:
            continue
        k = files.index(name)
        d, ok = depth_for(src, k, name, raw, scale, pin)
        if d is None:
            continue
        d, ok = d[::stride, ::stride], ok[::stride, ::stride] & (d[::stride, ::stride] < MAX_RANGE) & (d[::stride, ::stride] > 0.3)
        T = np.array(cam["c2w"])
        Pc = rays[ok] * d[ok][:, None]  # camera frame
        dist = np.linalg.norm(Pc, axis=1)
        t = np.arange(int(np.ceil(dist.max() / VOX)))[None, :] * VOX
        mask = t < (dist[:, None] - 1.5 * VOX)  # free space: every voxel along the ray up to 1.5 voxels before the hit
        Fc = ((Pc / dist[:, None])[:, None, :] * t[..., None])[mask]
        if FLOOR_RELATIVE:  # height above this frame's own fitted floor, so scale/tilt errors don't lift the floor
            plane = fit_floor(d * 1.0, ok, pin, stride)
            if plane is None:
                continue
            nrm, h = plane
            to_map = lambda X: np.c_[(X @ T[:3, :3].T + T[:3, 3])[:, :2], h - X @ nrm]
        else:
            to_map = lambda X: X @ T[:3, :3].T + T[:3, 3]
        hits = np.floor(to_map(Pc) / VOX).astype(np.int64)
        free = np.floor(to_map(Fc) / VOX).astype(np.int64)
        if isinstance(grid, DenseGrid):
            grid.update(free, L_FREE)
            grid.update(hits, L_OCC)
        else:
            for keys, lv in ((np.unique(free, axis=0), L_FREE), (np.unique(hits, axis=0), L_OCC)):
                for kk in map(tuple, keys):
                    grid[kk] = min(L_MAX, max(L_MIN, grid.get(kk, 0.0) + lv))
        used += 1
    return grid, used


def costmap(grid):
    """2D cells: 1 = obstacle in the body height band, 0 = seen free (floor), -1 = unknown."""
    occ = [(x, y) for (x, y, z), l in grid.items() if l > 0.5 and BODY[0] <= (z + 0.5) * VOX <= BODY[1]]
    free = [(x, y) for (x, y, z), l in grid.items() if l < -0.5 and (z + 0.5) * VOX <= BODY[1]]
    xs = [c[0] for c in occ + free]; ys = [c[1] for c in occ + free]
    x0, y0 = min(xs), min(ys)
    m = -np.ones((max(ys) - y0 + 1, max(xs) - x0 + 1), np.int8)
    for x, y in free:
        m[y - y0, x - x0] = 0
    for x, y in occ:
        m[y - y0, x - x0] = 1
    return m, (x0, y0)


def save_png(m, path, cams, origin):
    img = np.full(m.shape + (3,), 128, np.uint8)
    img[m == 0] = (235, 235, 235)
    img[m == 1] = (20, 20, 20)
    for c in cams:  # camera path in red
        x, y = c["c2w"][0][3], c["c2w"][1][3]
        cx, cy = int(x / VOX) - origin[0], int(y / VOX) - origin[1]
        if 0 <= cy < m.shape[0] and 0 <= cx < m.shape[1]:
            img[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = (220, 30, 30)
    Image.fromarray(img[::-1]).resize((img.shape[1] * 4, img.shape[0] * 4), Image.NEAREST).save(path)


if __name__ == "__main__":
    cams = json.loads((SESSION / "recon/cameras.json").read_text())["cameras"]
    maps = {}
    for src in sys.argv[1:]:
        grid, used = fuse(src)
        m, origin = costmap(grid)
        maps[src] = (m, origin)
        save_png(m, OUT / f"costmap_{src.replace('+', '_')}.png", cams, origin)
        print(src, f"frames {used}, voxels {len(grid)}, obstacle cells {(m == 1).sum()}, free cells {(m == 0).sum()}", flush=True)
    if "mapanything" in maps:  # agreement of obstacle cells with the reference (within one cell)
        ref, ro = maps["mapanything"]
        occ = {"mapanything": {"obstacle_cells": int((ref == 1).sum()), "free_cells": int((ref == 0).sum())}}
        R = {(x + ro[0], y + ro[1]) for y, x in zip(*np.nonzero(ref == 1))}
        for src, (m, o) in maps.items():
            if src == "mapanything":
                continue
            S = {(x + o[0], y + o[1]) for y, x in zip(*np.nonzero(m == 1))}
            near = lambda a, B: any((a[0] + dx, a[1] + dy) in B for dx in TOL for dy in TOL)
            prec = np.mean([near(s, R) for s in S]) if S else 0
            rec = np.mean([near(r, S) for r in R]) if R else 0
            print(f"{src}: obstacle precision vs MapAnything {prec:.2f}, recall {rec:.2f}")
            occ[src] = {"precision": round(float(prec), 2), "recall": round(float(rec), 2), "obstacle_cells": int((m == 1).sum()), "free_cells": int((m == 0).sum())}
        p = OUT / "occupancy.json"
        old = json.loads(p.read_text()) if p.exists() else {}
        old.update(occ)
        p.write_text(json.dumps(old, indent=1))
