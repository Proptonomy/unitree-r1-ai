"""SimReady models (sim/household/simready.py, CC-BY-4.0 per item) as drawable parts: welded, decimated to a budget, with crease normals, cached.

Only the visual meshes: colliders are boxes from the plan's footprint, which keep a physics tick short. The cache holds third-party geometry and stays outside git.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import deps

deps.ready()
sys.path.insert(0, str(deps.ROOT / "sim/household"))

import fast_simplification  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import simready  # noqa: E402

CACHE = deps.CACHE / "_cache/simready"
WELD = 0.002
CREASE_DEG = 40.0
INSIDE = 0.03             # m
# which way each model's front points before any rotation, in degrees (0 = +x, -90 = -y, 180 = -x): apartment.FRONT, checked there by rendering each from four sides
FRONT = {"fridge": 0, "stove": 0, "dishwasher": 0, "laundry_wm4000hwa": 0, "couch": 0, "tv": 0, "bedside_table": 0, "microwave": -90, "stovetop": -90, "toaster": -90, "kettle": -90,
         "air_fryer": -90, "pedal_trash_can": -90, "dining_chair": -90, "chest_of_drawers": -90, "toilet": -90, "vanity_sink_faucet": -90, "washbasin": -90, "towel_rail": -90, "faucet": 180, "coffee_table": 0}


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
                F.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))
    return np.array(V, float).reshape(-1, 3), np.array(F, dtype=np.int64).reshape(-1, 3)


def _weld(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SimReady's meshes are loose triangles, every edge a border the decimator won't touch."""
    if not len(f):
        return v, f
    _, first, inverse = np.unique(np.round(v / WELD).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inverse.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return v[first], f


def crease_normals(v: np.ndarray, f: np.ndarray, deg: float = CREASE_DEG) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth across shallow edges, hard across sharp ones: each corner gets the mean of its vertex's faces within the angle of its own face."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-14)
    unit = fn / area
    limit = np.cos(np.radians(deg))
    faces_at: list[list[int]] = [[] for _ in range(len(v))]
    for i, tri in enumerate(f):
        for a in tri:
            faces_at[a].append(i)
    out_v, out_n, out_f, index = [], [], [], {}
    for i, tri in enumerate(f):
        new = []
        for a in tri:
            near = [j for j in faces_at[a] if unit[j] @ unit[i] > limit]
            m = fn[near].sum(axis=0)
            m /= max(np.linalg.norm(m), 1e-12)
            key = (int(a), tuple(np.round(m, 3)))
            k = index.get(key)
            if k is None:
                k = len(out_v)
                index[key] = k
                out_v.append(v[a])
                out_n.append(m)
            new.append(k)
        out_f.append(new)
    return np.array(out_v), np.array(out_n), np.array(out_f, dtype=np.int64)


def parts(item: str, budget: int) -> list[dict]:
    """The model's visual parts in its own frame (footprint centred, floor at z = 0): v, n, f, rgba, in at most about `budget` triangles."""
    out = CACHE / f"{item}_{budget}.npz"
    if out.exists():
        z = np.load(out, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return [{"v": z[f"v{i}"], "n": z[f"n{i}"], "f": z[f"f{i}"], **meta[i]} for i in range(len(meta))]
    spec = mujoco.MjSpec.from_file(str(simready.to_mjcf(item)))
    raw = []
    for g in spec.geoms:
        if g.type != mujoco.mjtGeom.mjGEOM_MESH or g.contype or g.conaffinity:
            continue
        mesh = spec.mesh(g.meshname)
        if mesh is None or "_v" not in mesh.name:
            continue
        mat = spec.material(g.material)
        rgba = list(mat.rgba) if mat is not None else list(g.rgba)
        v, f = _read_obj(simready._lite_obj(Path(mesh.file)))
        v, f = _weld(v, f)
        if not len(f):
            continue
        q = np.array(g.quat, float)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        v = v @ R.reshape(3, 3).T + np.array(g.pos, float)
        raw.append((v, f, [float(c) for c in rgba]))
    if not raw:
        raise SystemExit(f"{item}: no visual meshes in its MJCF")
    # what's strictly inside the outer box is a closed fridge's racks and a stove's insides: most of their triangles, and nobody opens anything here
    every = np.vstack([v[np.unique(f)] for v, f, _ in raw])
    lo, hi = every.min(axis=0), every.max(axis=0)
    shown = [r for r in raw if not ((r[0][np.unique(r[1])].min(axis=0) > lo + INSIDE).all() and (r[0][np.unique(r[1])].max(axis=0) < hi - INSIDE).all())]
    raw = shown or raw
    total = sum(len(f) for _, f, _ in raw)
    made = []
    for v, f, rgba in raw:
        keep = max(int(budget * len(f) / total), 40)
        if len(f) > keep:
            v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - keep / len(f), agg=8)
            v, f = np.asarray(v, float), np.asarray(f, dtype=np.int64)
        vv, nn, ff = crease_normals(v, f)
        made.append({"v": vv, "n": nn, "f": ff, "rgba": rgba})
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = [{"rgba": m["rgba"]} for m in made]
    arrays = {"meta": json.dumps(meta)}
    for i, m in enumerate(made):
        arrays.update({f"v{i}": m["v"].astype(np.float32), f"n{i}": m["n"].astype(np.float32), f"f{i}": m["f"].astype(np.int32)})
    np.savez_compressed(out, **arrays)
    return made


def bounds(ps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    v = np.vstack([p["v"] for p in ps])
    return v.min(axis=0), v.max(axis=0)
