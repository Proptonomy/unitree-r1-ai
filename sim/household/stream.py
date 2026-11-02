"""What a simulation worker sends to the browser: the scene once, then frames. JSON lines, so the worker can run
anywhere (this Mac, a cloud machine) and the backend only relays text (server.py).

    {"type": "scene", "geoms": [...], "meshes": {...}, "flex": [...], "bodies": [...]}   once, first line
    {"type": "frame", "t": 1.24, "b": [x, y, z, qw, qx, qy, qz, ...], "f": {"sheet": [x, y, z, ...]}, "c": "caption"}
    {"type": "event", "t": 3.1, "event": "pinch", ...}                                   from Sim.event
    {"type": "summary", ...}                                                             last line

Scene: every visible geom with its body index, local pose, shape and colour; meshes thinned for the browser (vertex
clustering) and sent once as base64 float32 / uint32; cloth as triangle lists. Frames carry only the bodies that move
and have something visible, and the cloth's vertex positions.
"""

from __future__ import annotations

import base64

import mujoco
import numpy as np

MESH_CELL = 0.006          # m: vertex clustering grid for the browser copy of each mesh, coarsened per mesh until
MESH_MAX_FACES = 6000      # it has at most this many triangles (the furnished apartment was 805k triangles, 19 MB)
GT = mujoco.mjtGeom


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def thin_mesh(v: np.ndarray, f: np.ndarray, cell: float = MESH_CELL) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: snap vertices to a grid, merge, drop collapsed and duplicate triangles."""
    if len(f) < 400:
        return v.astype(np.float32), f.astype(np.uint32)
    key = np.round(v / cell).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    nv = v[first]
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[ok]
    _, keep = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)
    nf = nf[np.sort(keep)]
    return nv.astype(np.float32), nf.astype(np.uint32)


def _colour(m: mujoco.MjModel, g: int) -> np.ndarray:
    """The geom's colour; for a textured material, the texture's mean colour times the material's (the browser
    copy has no textures yet)."""
    mid = m.geom_matid[g]
    if mid < 0:
        return m.geom_rgba[g]
    rgba = m.mat_rgba[mid].copy()
    tex = [t for t in np.atleast_1d(m.mat_texid[mid]).ravel() if t >= 0]
    if tex:
        t = tex[0]
        a, w, h, c = m.tex_adr[t], m.tex_width[t], m.tex_height[t], m.tex_nchannel[t]
        px = m.tex_data[a:a + w * h * c].reshape(-1, c)[:, :3]
        rgba[:3] *= px.mean(axis=0) / 255.0
    return rgba


def simplify(v: np.ndarray, f: np.ndarray, max_faces: int = MESH_MAX_FACES) -> tuple[np.ndarray, np.ndarray]:
    """The browser copy of a mesh: welded on a fine grid, then quadric decimation down to max_faces (shape-keeping;
    a coarse grid alone turned a washing machine into a block)."""
    v, f = thin_mesh(v, f)
    if len(f) <= max_faces:
        return v, f
    try:
        import fast_simplification
        v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int64),
                                             target_reduction=1.0 - max_faces / len(f))
        return v2.astype(np.float32), f2.astype(np.uint32)
    except Exception:  # noqa: BLE001 - fall back to a coarser grid
        cell = MESH_CELL
        while len(f) > max_faces and cell < 0.05:
            cell *= 1.5
            v, f = thin_mesh(v, f, cell)
        return v, f


def _visible(m: mujoco.MjModel) -> list[int]:
    """Visual geoms (no contacts) everywhere; colliding geoms only on bodies with no visual geom (furniture boxes,
    props); never group 3 (the robots' collision meshes)."""
    visual = (m.geom_contype == 0) & (m.geom_conaffinity == 0)
    has_visual = set(m.geom_bodyid[visual].tolist())
    out = []
    for g in range(m.ngeom):
        if m.geom_group[g] >= 3 or m.geom_rgba[g, 3] == 0 and m.geom_matid[g] < 0:
            continue
        if visual[g] or m.geom_bodyid[g] not in has_visual:
            out.append(g)
    return out


def scene(m: mujoco.MjModel, d: mujoco.MjData, title: str = "") -> dict:
    geoms, meshes = [], {}
    flexbody = set()
    for f in range(m.nflex):
        a, n = m.flex_vertadr[f], m.flex_vertnum[f]
        flexbody.update(m.flex_vertbodyid[a:a + n].tolist())
    moving = []
    for g in _visible(m):
        b = int(m.geom_bodyid[g])
        if b in flexbody:
            continue
        rgba = _colour(m, g)
        t = int(m.geom_type[g])
        static = m.body_weldid[b] == 0
        if static:
            pos, quat = d.geom_xpos[g], np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
        else:
            pos, quat = m.geom_pos[g], m.geom_quat[g]
            if b not in moving:
                moving.append(b)
        e = {"type": {GT.mjGEOM_PLANE: "plane", GT.mjGEOM_BOX: "box", GT.mjGEOM_SPHERE: "sphere",
                      GT.mjGEOM_CAPSULE: "capsule", GT.mjGEOM_CYLINDER: "cylinder", GT.mjGEOM_ELLIPSOID: "ellipsoid",
                      GT.mjGEOM_MESH: "mesh"}.get(t), "body": -1 if static else moving.index(b),
             "pos": np.round(pos, 5).tolist(), "quat": np.round(quat, 6).tolist(),
             "size": np.round(m.geom_size[g], 5).tolist(), "rgba": np.round(rgba, 3).tolist()}
        if e["type"] is None:
            continue
        if t == GT.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            if str(mid) not in meshes:
                va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
                v, f = simplify(m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn])
                meshes[str(mid)] = {"v": _b64(v), "f": _b64(f), "nf": int(len(f))}
            e["mesh"] = str(mid)
        geoms.append(e)
    flex = []
    for f in range(m.nflex):
        if m.flex_dim[f] != 2:
            continue
        a, n = m.flex_elemadr[f], m.flex_elemnum[f]
        tri = m.flex_elem[m.flex_elemdataadr[f]:m.flex_elemdataadr[f] + 3 * n] if hasattr(m, "flex_elemdataadr") \
            else m.flex_elem[3 * a:3 * (a + n)]
        flex.append({"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f), "tri": _b64(tri.astype(np.uint32)),
                     "rgba": np.round(m.flex_rgba[f], 3).tolist()})
    return {"type": "scene", "title": title, "geoms": geoms, "meshes": meshes, "flex": flex,
            "bodies": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in moving],
            "_moving": moving}


def frame(m: mujoco.MjModel, d: mujoco.MjData, moving: list[int], t: float, caption: str = "") -> dict:
    b = np.concatenate([d.xpos[moving], d.xquat[moving]], axis=1).ravel()
    fl = {}
    for f in range(m.nflex):
        if m.flex_dim[f] == 2:
            a, n = m.flex_vertadr[f], m.flex_vertnum[f]
            fl[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f)] = np.round(d.flexvert_xpos[a:a + n], 4).ravel().tolist()
    return {"type": "frame", "t": round(t, 3), "b": np.round(b, 4).tolist(), "f": fl, "c": caption}
