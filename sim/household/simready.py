"""NVIDIA SimReady assets (OpenUSD, Hugging Face) as MuJoCo bodies for the household simulation.

    .venv/bin/python simready.py fetch-all          # download + convert everything in simready_catalog.json
    .venv/bin/python simready.py preview fridge     # out/simready/fridge.png
    .venv/bin/python simready.py sheet              # out/simready/contact_sheet.png (every item)

    import simready
    xml = simready.to_mjcf("fridge")                # path to an MJCF with one body named "sr_fridge"
    simready.attach(spec, "fridge", pos=(1, 2, 0), yaw=1.57, name="fridge")   # into an MjSpec at a pose

Downloads go to ~/.cache/r1ai/household/simready/<dataset>/<asset>/ (anonymous Hugging Face access, only the USD,
physics and material files: textures are fetched one at a time only to take an albedo's mean colour). Nothing
downloaded is committed. Licences are per asset (simready_catalog.json); all picked ones are CC-BY-4.0.

Conversion: the stage is opened with the MuJoCo physics variant selected where the package has one, units go to
metres (metersPerUnit) and Z up. Render meshes become visual geoms (group 2, no contact), one mesh per material;
collision comes from the prims with UsdPhysics.CollisionAPI: USD cubes/spheres/capsules/cylinders become MuJoCo
primitives, meshes become MuJoCo mesh geoms (MuJoCo collides a mesh as its convex hull, so a mesh with several
disconnected pieces is split into one geom per piece, and a convex-decomposition mesh keeps its parts). Without any
collision prim the visual meshes' pieces are used. Mass comes from UsdPhysics.MassAPI when authored, friction from
the bound physics material. The body's origin is the centre of its footprint on the floor (x, y centre, z = lowest
point), so placing it is a pos and a yaw. Moving joints (doors, drawers) are not converted: each asset is one rigid
body. Catalog entries marked "dynamic" get a free joint (cups, sponges); furniture and appliances are fixed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CATALOG = HERE / "simready_catalog.json"
CACHE = Path(os.environ.get("R1AI_HOUSEHOLD_CACHE", Path.home() / ".cache/r1ai/household")) / "simready"
HF = "https://huggingface.co"
SKIP_EXT = (".png", ".jpg", ".jpeg", ".exr", ".hdr", ".tif", ".tiff", ".tga", ".bmp", ".webp", ".mp4", ".mov",
            ".gif", ".ktx", ".dds")
SKIP_NAMES = ("_benchmark.json",)
MAX_FACES = 200_000          # per asset, visual + collision; above this the visual meshes are decimated
MAX_COLLISION_PARTS = 64     # collision geoms per asset kept (largest first)
COACD_RUNS = 3               # convex decompositions per collision mesh (each takes ~10 s)


# ---- catalog -------------------------------------------------------------------------------------------------------
def catalog() -> dict:
    return json.loads(CATALOG.read_text())["items"]


def entry(item: str) -> dict:
    items = catalog()
    if item not in items:
        raise KeyError(f"{item!r} is not in {CATALOG.name}: {', '.join(sorted(items))}")
    e = items[item]
    if not e.get("asset"):
        raise LookupError(f"{item!r} has no SimReady asset ({e.get('note', '')})")
    return e


# ---- download ------------------------------------------------------------------------------------------------------
def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "r1ai-household/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _tree(dataset: str, path: str) -> list[dict]:
    out, url = [], f"{HF}/api/datasets/{dataset}/tree/main/{urllib.parse.quote(path)}?recursive=true"
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "r1ai-household/1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out += json.load(r)
            m = re.search(r'<([^>]+)>; rel="next"', r.headers.get("link") or "")
            url = m.group(1) if m else None
    return [x for x in out if x["type"] == "file"]


def _resolve(dataset: str, path: str) -> str:
    return f"{HF}/datasets/{dataset}/resolve/main/{urllib.parse.quote(path)}"


def folder(item_or_entry) -> Path:
    e = entry(item_or_entry) if isinstance(item_or_entry, str) else item_or_entry
    return CACHE / e["dataset"].replace("/", "__") / e["asset"]


def fetch(item: str, force: bool = False) -> Path:
    """Download an asset's USD, physics, material and licence files (no textures). Returns the local folder."""
    e = entry(item)
    dst = folder(e)
    done = dst / ".fetched.json"
    if done.exists() and not force:
        return dst
    files = _tree(e["dataset"], e["asset"])
    keep = [f for f in files if not f["path"].lower().endswith(SKIP_EXT) and not f["path"].endswith(SKIP_NAMES)]
    for f in keep:
        rel = f["path"][len(e["asset"]) + 1:]
        p = dst / rel
        if p.exists() and p.stat().st_size == f.get("size", -1):
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(_get(_resolve(e["dataset"], f["path"])))
    textures = {f["path"][len(e["asset"]) + 1:]: f.get("size", 0) for f in files
                if f["path"].lower().endswith(SKIP_EXT[:7])}
    done.write_text(json.dumps({"files": len(keep), "bytes": sum(f.get("size", 0) for f in keep),
                                "textures": textures}, indent=1))
    return dst


def _texture_mean(e: dict, local: Path, tex_rel: str) -> list[float] | None:
    """Mean colour of an albedo texture, fetched once and cached as a number (the image is not kept)."""
    cache = local / ".colours.json"
    colours = json.loads(cache.read_text()) if cache.exists() else {}
    if tex_rel in colours:
        return colours[tex_rel]
    info = json.loads((local / ".fetched.json").read_text()).get("textures", {})
    # find the texture among the package's files (the USD path may be relative to a sub-folder)
    name = Path(tex_rel).name.lower()
    hits = [k for k in info if Path(k).name.lower() == name]
    if not hits or info[hits[0]] > 60e6:
        colours[tex_rel] = None
    else:
        try:
            from PIL import Image
            import io
            raw = _get(_resolve(e["dataset"], f"{e['asset']}/{hits[0]}"))
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.thumbnail((64, 64))
            a = np.asarray(im, dtype=float) / 255.0
            colours[tex_rel] = [round(float(v), 3) for v in a.reshape(-1, 3).mean(0)]
        except Exception:  # noqa: BLE001 - a colour is cosmetic
            colours[tex_rel] = None
    cache.write_text(json.dumps(colours, indent=1))
    return colours[tex_rel]


# ---- USD -----------------------------------------------------------------------------------------------------------
def root_usd(local: Path) -> Path:
    meta = local / ".metadata/com.nvidia.simready.root_usds.json"
    if meta.exists():
        roots = json.loads(meta.read_text())
        roots = roots.get("root_usds", roots) if isinstance(roots, dict) else roots
        for r in roots if isinstance(roots, list) else []:
            p = local / (r if isinstance(r, str) else r.get("path", ""))
            if p.exists():
                return p
    pk = local / "com.nvidia.simready.packaging.json"
    if pk.exists():
        j = json.loads(pk.read_text())
        for k in ("root_usd", "rootUsd", "root", "entry"):
            v = j.get(k)
            if isinstance(v, str) and (local / v).exists():
                return local / v
    cands = sorted((local / "simready_usd").glob("*.usd*"))
    if not cands:
        raise FileNotFoundError(f"no root USD in {local}")
    return min(cands, key=lambda p: (p.suffix == ".usdc", len(p.name)))


def open_stage(path: Path):
    """The stage with the MuJoCo physics variant on (NVIDIA's packages carry PhysX / Newton / MuJoCo variant sets,
    each Enabled/Disabled; ForgeCAD's have physics = physics and an animation set we keep static)."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    prim = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    vsets = prim.GetVariantSets()
    names = vsets.GetNames()
    for name in names:
        vs = vsets.GetVariantSet(name)
        choices = vs.GetVariantNames()
        if name in ("MuJoCo", "Newton", "PhysX") and "Enabled" in choices:
            vs.SetVariantSelection("Enabled" if name == "MuJoCo" else "Disabled")
        elif name.lower() == "physics" and "physics" in choices:
            vs.SetVariantSelection("physics")
        elif name.lower() == "animation" and "static" in choices:
            vs.SetVariantSelection("static")
    if "MuJoCo" in names and "Enabled" not in vsets.GetVariantSet("MuJoCo").GetVariantNames():
        pass
    return stage


def _prims(stage):
    from pxr import Usd

    return stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))


def _up_matrix(stage) -> np.ndarray:
    """Stage units and up axis to metres, Z up (applied to column vectors)."""
    from pxr import UsdGeom

    s = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
        return s * np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    return s * np.eye(3)


def _world(xf_cache, prim, C: np.ndarray):
    """(A, t): world point = A @ p_local + t, in metres, Z up."""
    M = np.array(xf_cache.GetLocalToWorldTransform(prim), dtype=float)   # row vectors: p_w = p_l @ M[:3,:3] + M[3,:3]
    return C @ M[:3, :3].T, C @ M[3, :3]


def _triangles(counts, idx) -> np.ndarray:
    counts = np.asarray(counts, dtype=int)
    idx = np.asarray(idx, dtype=int)
    if counts.size and np.all(counts == 3):
        return idx.reshape(-1, 3), np.arange(counts.size)
    tris, owner, o = [], [], 0
    for f, c in enumerate(counts):
        for k in range(1, c - 1):
            tris.append((idx[o], idx[o + k], idx[o + k + 1]))
            owner.append(f)
        o += c
    return np.array(tris, dtype=int).reshape(-1, 3), np.array(owner, dtype=int)


def _shader_colour(material, e: dict | None, local: Path | None) -> list[float] | None:
    """A flat RGB for a material: UsdPreviewSurface diffuseColor / OmniPBR diffuse_color_constant, or the mean of
    the albedo texture (times its tint)."""
    if not material:
        return None
    from pxr import UsdShade

    colour, colour_from, tex = None, None, None
    prims = list(_descendants(material.GetPrim()))
    for prim in prims:
        sh = UsdShade.Shader(prim)
        if not sh:
            continue
        for inp in sh.GetInputs():
            n = inp.GetBaseName()
            v = inp.Get()
            if n in ("diffuseColor", "diffuse_color_constant", "base_color", "baseColor", "albedo_color",
                     "diffuse_tint") and v is not None and colour is None:
                try:
                    colour, colour_from = [float(v[0]), float(v[1]), float(v[2])], n
                except (TypeError, IndexError):
                    pass
            if n in ("diffuse_texture", "albedo_texture", "base_color_texture", "file") and v is not None and tex is None:
                p = str(getattr(v, "path", v))
                if p and (n != "file" or re.search(r"(?i)(alb|diff|base|col)", Path(p).name)):
                    tex = p
    if tex and e is not None and local is not None:
        m = _texture_mean(e, local, tex)
        if m is not None:
            # OmniPBR multiplies the texture by diffuse_tint; diffuse_color_constant only applies without a texture
            if colour and colour_from == "diffuse_tint" and 0.05 < min(colour) and max(colour) <= 1.0:
                return [a * b for a, b in zip(m, colour)]
            return m
    return colour


def _descendants(prim):
    for c in prim.GetChildren():
        yield c
        yield from _descendants(c)


def _purpose(prim) -> str:
    from pxr import UsdGeom

    return UsdGeom.Imageable(prim).ComputePurpose() if prim.IsA(UsdGeom.Imageable) else "default"


def _visible(prim) -> bool:
    from pxr import UsdGeom

    return not prim.IsA(UsdGeom.Imageable) or UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible


def extract(item: str) -> dict:
    """Everything the MJCF needs, in metres, Z up, world frame of the stage."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    e = entry(item)
    local = fetch(item)
    stage = open_stage(root_usd(local))
    C = _up_matrix(stage)
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    visual, collision, masses, frictions = [], [], [], []
    for prim in _prims(stage):
        if prim.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            if m and m > 0 and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                masses.append(float(m))
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            f = UsdPhysics.MaterialAPI(prim).GetDynamicFrictionAttr().Get()
            if f and f > 0:
                frictions.append(float(f))
        visible = _visible(prim)
        is_col = prim.HasAPI(UsdPhysics.CollisionAPI)
        if is_col and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            is_col = False
        purpose = _purpose(prim)
        A, t = _world(xc, prim, C)
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            counts, idx = mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not counts:
                continue
            V = np.asarray(pts, dtype=float) @ A.T + t
            F, owner = _triangles(counts, idx)
            if purpose in ("default", "render") and visible:
                subsets = UsdGeom.Subset.GetAllGeomSubsets(mesh)
                subsets = [s for s in subsets if s.GetFamilyNameAttr().Get() in ("materialBind", None, "")]
                used = np.zeros(len(counts), dtype=bool)
                for sub in subsets:
                    faces = np.asarray(sub.GetIndicesAttr().Get() or [], dtype=int)
                    faces = faces[faces < len(counts)]
                    if not faces.size:
                        continue
                    used[faces] = True
                    sel = np.isin(owner, faces)
                    mat = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()[0]
                    visual.append({"V": V, "F": F[sel], "rgb": _shader_colour(mat, e, local), "path": str(prim.GetPath())})
                rest = ~used[owner] if subsets else np.ones(len(F), dtype=bool)
                if rest.any():
                    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                    rgb = _shader_colour(mat, e, local)
                    if rgb is None:
                        dc = mesh.GetDisplayColorAttr().Get()
                        rgb = [float(c) for c in dc[0]] if dc else None
                    visual.append({"V": V, "F": F[rest], "rgb": rgb, "path": str(prim.GetPath())})
            if is_col:
                approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() \
                    if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else "none"
                collision.append({"type": "mesh", "V": V, "F": F, "approx": str(approx or "none"),
                                  "path": str(prim.GetPath())})
        elif is_col and prim.GetTypeName() in ("Cube", "Sphere", "Capsule", "Cylinder"):
            collision.append(_primitive(prim, A, t))
    if not visual:
        raise RuntimeError(f"{item}: no render meshes found")
    return {"item": item, "entry": e, "visual": visual, "collision": collision,
            "mass": sum(masses) if masses else None, "friction": float(np.median(frictions)) if frictions else None}


def _primitive(prim, A: np.ndarray, t: np.ndarray) -> dict:
    from pxr import UsdGeom

    scale = np.linalg.norm(A, axis=0)                       # per local axis
    R = A / np.where(scale > 0, scale, 1)
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    kind = prim.GetTypeName()
    if kind == "Cube":
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
        return {"type": "box", "pos": t, "R": R, "size": 0.5 * s * scale}
    if kind == "Sphere":
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
        return {"type": "sphere", "pos": t, "R": R, "size": np.array([r * scale.max(), 0, 0])}
    g = UsdGeom.Capsule(prim) if kind == "Capsule" else UsdGeom.Cylinder(prim)
    r = float(g.GetRadiusAttr().Get() or 0.5)
    h = float(g.GetHeightAttr().Get() or 1.0)
    axis = str(g.GetAxisAttr().Get() or "Z")
    ax = "XYZ".index(axis)
    # MuJoCo capsules/cylinders run along local z: rotate the frame so z is the USD axis
    perm = {0: [1, 2, 0], 1: [2, 0, 1], 2: [0, 1, 2]}[ax]
    R2 = R[:, perm]
    rs = scale[[i for i in range(3) if i != ax]].max()
    return {"type": "capsule" if kind == "Capsule" else "cylinder", "pos": t, "R": R2,
            "size": np.array([r * rs, 0.5 * h * scale[ax], 0])}


# ---- collision -----------------------------------------------------------------------------------------------------
def _weld(V: np.ndarray, F: np.ndarray, tol: float = 1e-5):
    """Merge vertices at the same position (USD meshes split them at UV and normal seams)."""
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return V[first], inv.reshape(-1)[F]


def _components(F: np.ndarray, nv: int) -> list[np.ndarray]:
    """Face index arrays, one per connected piece."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a = np.concatenate([F[:, 0], F[:, 1]])
    b = np.concatenate([F[:, 1], F[:, 2]])
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(nv, nv))
    _, lab = connected_components(g, directed=False)
    face_lab = lab[F[:, 0]]
    order = np.argsort(face_lab, kind="stable")
    cuts = np.flatnonzero(np.diff(face_lab[order])) + 1
    return np.split(order, cuts)


def _hull_volume(P: np.ndarray) -> float:
    try:
        from scipy.spatial import ConvexHull
        return float(ConvexHull(P).volume)
    except Exception:  # noqa: BLE001 - flat or degenerate
        return 0.0


def _mesh_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def _decimate(V: np.ndarray, F: np.ndarray, target: int):
    if len(F) <= target:
        return V, F
    try:
        import fast_simplification
        V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32),
                                              target_reduction=1.0 - target / len(F))
        if len(F2):
            return np.asarray(V2, float), np.asarray(F2, int)
    except Exception:  # noqa: BLE001
        pass
    keep = np.linspace(0, len(F) - 1, target).astype(int)
    return V, F[keep]


def _decompose(V: np.ndarray, F: np.ndarray, fine: bool = False) -> list[np.ndarray]:
    """Convex pieces (point sets) for a concave mesh: CoACD on a decimated copy. About 10 s per piece on an M1 Max
    (the default settings took 54 s for a sink basin); `fine` (catalog "collision": "decompose") spends ~3x that to
    keep cavities like sink basins open."""
    try:
        import coacd
        coacd.set_log_level("error")
        Vd, Fd = _decimate(V, F, 3000)
        kw = (dict(threshold=0.04, max_convex_hull=24, resolution=500, mcts_iterations=60, mcts_max_depth=3,
                   mcts_nodes=15) if fine else
              dict(threshold=0.1, max_convex_hull=10, resolution=300, mcts_iterations=40, mcts_max_depth=2,
                   mcts_nodes=10))
        parts = coacd.run_coacd(coacd.Mesh(Vd, Fd), preprocess_mode="auto", seed=1, **kw)
        return [np.asarray(p[0], float) for p in parts if len(p[0]) >= 4]
    except Exception:  # noqa: BLE001 - fall back to one hull
        return [V]


def collision_parts(x: dict) -> list[dict]:
    """MuJoCo collision geoms: primitives as they are, meshes as convex point sets (MuJoCo hulls each)."""
    out = []
    for c in x["collision"]:
        if c["type"] != "mesh":
            out.append(c)
            continue
        V, F, approx = c["V"], c["F"], c["approx"]
        if approx in ("boundingCube",):
            lo, hi = V.min(0), V.max(0)
            out.append({"type": "box", "pos": (lo + hi) / 2, "R": np.eye(3), "size": (hi - lo) / 2})
            continue
        if approx == "boundingSphere":
            ctr = V.mean(0)
            out.append({"type": "sphere", "pos": ctr, "R": np.eye(3),
                        "size": np.array([np.linalg.norm(V - ctr, axis=1).max(), 0, 0])})
            continue
        if approx == "convexHull" and not x.get("decompose"):
            out.append({"type": "hull", "P": V})
            continue
        # convexDecomposition / sdf / meshSimplification / none: the connected pieces as hulls, and CoACD for the
        # few biggest pieces that are clearly concave (a sink basin, a chair, a drying rack)
        Vw, Fw = _weld(V, F)
        pieces = []
        for comp in _components(Fw, len(Vw)):
            Fc = Fw[comp]
            used = np.unique(Fc)
            if len(used) < 4:
                continue
            remap = -np.ones(len(Vw), int)
            remap[used] = np.arange(len(used))
            pieces.append((Vw[used], remap[Fc], _hull_volume(Vw[used])))
        pieces.sort(key=lambda p: -p[2])
        total = sum(p[2] for p in pieces) or 1.0
        runs = 0
        for P, Fc, hv in pieces:
            mv = _mesh_volume(P, Fc)
            concave = hv > 0.02 * total and hv > 1e-5 and len(Fc) > 60 and mv / hv < 0.6
            if concave and runs < COACD_RUNS:
                runs += 1
                out += [{"type": "hull", "P": p} for p in _decompose(P, Fc, fine=bool(x.get("decompose")))]
            else:
                out.append({"type": "hull", "P": P})
    return out


def _hull_ok(P: np.ndarray) -> bool:
    if len(P) < 4:
        return False
    ext = np.linalg.svd(P - P.mean(0), compute_uv=False)
    return ext[-1] > 1e-4 * max(1.0, np.sqrt(len(P)))


def _obb(P: np.ndarray) -> dict:
    """An oriented box around flat or tiny point sets that MuJoCo's hull builder rejects."""
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    R = Vt.T
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    L = (P - c) @ R
    lo, hi = L.min(0), L.max(0)
    return {"type": "box", "pos": c + R @ ((lo + hi) / 2), "R": R, "size": np.maximum((hi - lo) / 2, 0.002)}


# ---- MJCF ----------------------------------------------------------------------------------------------------------
def _quat(R: np.ndarray) -> list[float]:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).reshape(-1))
    return q.tolist()


def _write_obj(path: Path, V: np.ndarray, F: np.ndarray | None = None):
    lines = ["v %.5f %.5f %.5f" % tuple(v) for v in V]
    if F is not None:
        lines += ["f %d %d %d" % tuple(f + 1) for f in F]
    path.write_text("\n".join(lines) + "\n")


def body_name(item: str) -> str:
    return "sr_" + item


def mjcf_dir(item: str) -> Path:
    return folder(item) / "mjcf" / item


def to_mjcf(item: str, force: bool = False) -> Path:
    """Convert (once) and return the MJCF path. The model holds one body, `sr_<item>`, origin at the centre of its
    footprint on the floor; a free joint if the catalog marks the item dynamic."""
    out = mjcf_dir(item)
    xml_path = out / "model.xml"
    if xml_path.exists() and not force:
        _absolutize(xml_path)
        return xml_path
    import mujoco

    x = extract(item)
    e = x["entry"]
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.obj"):
        f.unlink()
    Vall = np.vstack([v["V"][np.unique(v["F"])] for v in x["visual"] if len(v["F"])])
    lo, hi = Vall.min(0), Vall.max(0)
    origin = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    name = body_name(item)
    # visual: merge per colour, decimate to the face budget
    groups: dict[tuple, list] = {}
    for v in x["visual"]:
        if not len(v["F"]):
            continue
        rgb = tuple(round(c, 2) for c in (v["rgb"] or e.get("rgb") or [0.7, 0.7, 0.7]))
        used = np.unique(v["F"])
        remap = -np.ones(len(v["V"]), int)
        remap[used] = np.arange(len(used))
        groups.setdefault(rgb, []).append((v["V"][used] - origin, remap[v["F"]]))
    total = sum(len(F) for parts in groups.values() for _, F in parts)
    budget = MAX_FACES * 0.9
    asset, geoms = [], []
    faces_out = 0
    for gi, (rgb, parts) in enumerate(groups.items()):
        V = np.vstack([p[0] for p in parts])
        offs = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        F = np.vstack([p[1] + o for p, o in zip(parts, offs)])
        if total > budget:
            V, F = _weld(V, F)
            V, F = _decimate(V, F, max(200, int(len(F) * budget / total)))
        # MuJoCo caps a mesh at a few million faces and wants >= 4 vertices
        if len(V) < 4 or len(F) < 1:
            continue
        faces_out += len(F)
        fn = f"v{gi}.obj"
        _write_obj(out / fn, V, F)
        asset.append(f'<mesh name="{name}_v{gi}" file="{fn}" inertia="shell"/>')
        asset.append(f'<material name="{name}_m{gi}" rgba="{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} 1" '
                     f'specular="0.2" shininess="0.3"/>')
        geoms.append(f'<geom name="{name}_v{gi}" type="mesh" mesh="{name}_v{gi}" material="{name}_m{gi}" '
                     f'group="2" contype="0" conaffinity="0" density="0"/>')
    # collision
    x["decompose"] = e.get("collision") == "decompose"
    parts = collision_parts(x) if x["collision"] else []
    if not parts:   # no collision prims: hulls of the visual pieces
        parts = collision_parts({"decompose": True, "collision": [{"type": "mesh", "V": v["V"], "F": v["F"], "approx": "none"}
                                               for v in x["visual"] if len(v["F"])]})
    hulls = [p for p in parts if p["type"] == "hull"]
    if len(hulls) > MAX_COLLISION_PARTS:
        hulls.sort(key=lambda p: -_hull_volume(p["P"]))
        parts = [p for p in parts if p["type"] != "hull"] + hulls[:MAX_COLLISION_PARTS]
    mu = x["friction"] or e.get("friction") or 0.8
    ncol = 0
    for p in parts:
        if p["type"] == "hull" and not _hull_ok(p["P"]):
            p = _obb(p["P"])
        if p["type"] == "hull":
            fn = f"c{ncol}.obj"
            _write_obj(out / fn, p["P"] - origin)
            asset.append(f'<mesh name="{name}_c{ncol}" file="{out / fn}"/>')
            geoms.append(f'<geom name="{name}_c{ncol}" type="mesh" mesh="{name}_c{ncol}" group="3" '
                         f'friction="{mu:.2f} 0.01 0.001" rgba="0.9 0.3 0.3 0.25"/>')
        else:
            pos = np.asarray(p["pos"]) - origin
            size = " ".join(f"{s:.5f}" for s in p["size"] if s > 0)
            geoms.append(f'<geom name="{name}_c{ncol}" type="{p["type"]}" size="{size}" '
                         f'pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
                         f'quat="{" ".join(f"{q:.6f}" for q in _quat(p["R"]))}" group="3" '
                         f'friction="{mu:.2f} 0.01 0.001" rgba="0.9 0.3 0.3 0.25"/>')
        ncol += 1
    joint = "<freejoint/>" if e.get("dynamic") else ""
    xml = (f'<mujoco model="{name}">\n<compiler angle="radian"/>\n<asset>\n  '
           + "\n  ".join(asset) + f'\n</asset>\n<worldbody>\n<body name="{name}">{joint}\n  '
           + "\n  ".join(geoms) + "\n</body>\n</worldbody>\n</mujoco>\n")
    xml_path.write_text(xml)
    # scale the collision density so the body weighs what the package says (or the catalog's mass)
    mass = e.get("mass") or x["mass"]       # the catalog wins: some packages carry no mass or a wrong one
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m0 = float(m.body_mass[1])
    if mass and m0 > 0:
        dens = 1000.0 * mass / m0
        xml = xml.replace('group="3" friction', f'group="3" density="{dens:.4g}" friction')
        xml_path.write_text(xml)
        m = mujoco.MjModel.from_xml_path(str(xml_path))
    info = {"item": item, "dataset": e["dataset"], "asset": e["asset"], "bbox_m": [round(float(v), 3) for v in hi - lo],
            "faces_in": int(total), "faces_out": int(faces_out), "visual_geoms": len(groups),
            "collision_geoms": ncol, "collision_kinds": sorted({p["type"] for p in parts}),
            "mass_kg": round(float(m.body_mass[1]), 3), "friction": round(float(mu), 3),
            "dynamic": bool(e.get("dynamic"))}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    return xml_path


def _absolutize(xml_path: Path):
    """Mesh files by absolute path, so the model survives MjSpec.to_xml()/from_string round trips (apartment.py)."""
    xml = xml_path.read_text()
    fixed = re.sub(r'file="([^"/][^"]*)"', lambda m: f'file="{xml_path.parent / m.group(1)}"', xml)
    if fixed != xml:
        xml_path.write_text(fixed.replace('<compiler meshdir="." ', "<compiler "))


def info(item: str) -> dict:
    to_mjcf(item)
    return json.loads((mjcf_dir(item) / "info.json").read_text())


def attach(spec, item: str, pos=(0.0, 0.0, 0.0), yaw: float = 0.0, name: str | None = None):
    """Add a converted asset to an MjSpec at (x, y, z) with a yaw (radians). Its body is named `name` (default
    sr_<item>); geoms, meshes and materials get `name/` as prefix, so one item can be placed several times."""
    import mujoco

    child = mujoco.MjSpec.from_file(str(to_mjcf(item)))
    if os.environ.get("R1AI_LITE_VISUAL", "1") != "0":
        for mesh in child.meshes:
            if mesh.file and Path(mesh.file).name.startswith("v"):     # visual meshes v<n>.obj (collision: c<n>)
                mesh.file = str(_lite_obj(Path(mesh.file)))
            elif mesh.file and Path(mesh.file).name.startswith("c"):
                mesh.file = str(_lite_obj(Path(mesh.file), hull=True))
    name = name or body_name(item)
    frame = spec.worldbody.add_frame(pos=list(pos), quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    body = frame.attach_body(child.body(body_name(item)), name + "/", "")
    body.name = name
    return body


LITE_FACES = 4000


def _lite_obj(path: Path, max_faces: int = LITE_FACES, hull: bool = False) -> Path:
    """A decimated copy of a visual mesh (cached next to it as <name>.lite.obj). The full SimReady meshes are 4.6 M
    vertices for the apartment, a 1 GB model and 2.7-4.5 GB per worker (measured); the browser only ever gets them
    decimated to 6000 faces (stream.py), and physics never sees them (visual geoms do not collide)."""
    out = path.with_name(path.stem + (".hull.obj" if hull else ".lite.obj"))
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    V, F = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(x.split("/")[0]) for x in line.split()[1:]]
                F.extend([idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1))
    V = np.asarray(V, dtype=np.float32)
    F = np.asarray(F, dtype=np.int64) - 1
    if hull:     # collision: MuJoCo collides with the mesh's convex hull, so the hull alone is the same shape
        from scipy.spatial import ConvexHull
        try:
            h = ConvexHull(V.astype(np.float64))
            keep = np.unique(h.simplices)
            remap = -np.ones(len(V), dtype=np.int64)
            remap[keep] = np.arange(len(keep))
            V, F = V[keep], remap[h.simplices]
        except Exception:  # noqa: BLE001 - a flat or degenerate piece: keep it as it is
            pass
    elif len(F) > max_faces:
        import fast_simplification
        V, F = fast_simplification.simplify(V, F.astype(np.int32), target_reduction=1 - max_faces / len(F))
    tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write("".join(f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
    os.replace(tmp, out)                     # atomic: parallel workers may make the same file
    return out


# ---- preview, checks, CLI ------------------------------------------------------------------------------------------
def _scene(items: list[str], spacing: float | None = None, drop: float = 0.0):
    import mujoco

    s = mujoco.MjSpec()
    s.visual.headlight.ambient = [0.45, 0.45, 0.45]
    s.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960
    s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.82, 0.8, 0.76, 1])
    s.worldbody.add_light(pos=[0, -2, 4], dir=[0, 0.4, -1], diffuse=[0.5, 0.5, 0.5], castshadow=True)
    x = 0.0
    for it in items:
        bb = info(it)["bbox_m"]
        attach(s, it, pos=(x + bb[0] / 2 if spacing else 0.0, 0.0, drop))
        x += (bb[0] + (spacing or 0))
    return s


def render(items: list[str], path: Path, size=(640, 480), azimuth: float = 135, elevation: float = -25,
           settle: float = 0.0) -> Path:
    import mujoco
    from PIL import Image

    s = _scene(items)
    m = s.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(int(settle / m.opt.timestep)):
        mujoco.mj_step(m, d)
    bb = np.array(info(items[0])["bbox_m"])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, bb[2] / 2]
    cam.distance = 1.6 * float(np.linalg.norm(bb)) + 0.15
    cam.azimuth, cam.elevation = azimuth, elevation
    r = mujoco.Renderer(m, size[1], size[0])
    r.update_scene(d, cam)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(r.render()).save(path)
    r.close()
    return path


def drop_test(item: str, sec: float = 1.0) -> dict:
    """Drop a dynamic item from 5 cm onto the floor: it must not explode and should rest (tilt reported)."""
    import mujoco

    s = _scene([item], drop=0.05)
    m = s.compile()
    d = mujoco.MjData(m)
    for _ in range(int(sec / m.opt.timestep)):
        mujoco.mj_step(m, d)
    q = d.qpos[3:7] if m.nq >= 7 else np.array([1.0, 0, 0, 0])
    tilt = math.degrees(2 * math.acos(min(1.0, abs(float(q[0])))))
    v = float(np.linalg.norm(d.qvel[:3])) if m.nv >= 6 else 0.0
    return {"ok": bool(np.isfinite(d.qpos).all() and v < 0.2 and abs(d.qpos[2]) < 0.2 if m.nq >= 7 else True),
            "z": round(float(d.qpos[2]), 3) if m.nq >= 7 else 0.0, "tilt_deg": round(tilt, 1), "speed": round(v, 3)}


def contact_sheet(items: list[str], path: Path, cell=(320, 260)) -> Path:
    from PIL import Image, ImageDraw

    cols = 6
    rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (cols * cell[0], rows * cell[1]), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    tmp = HERE / "out/simready"
    for i, it in enumerate(items):
        p = render([it], tmp / f"{it}.png", size=cell)
        im = Image.open(p)
        x, y = (i % cols) * cell[0], (i // cols) * cell[1]
        sheet.paste(im, (x, y))
        bb = info(it)["bbox_m"]
        dr.rectangle([x, y, x + cell[0], y + 18], fill=(0, 0, 0))
        dr.text((x + 4, y + 3), f"{it}  {bb[0]:.2f}x{bb[1]:.2f}x{bb[2]:.2f} m", fill=(255, 255, 255))
    sheet.save(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-all", help="download and convert every catalog item with an asset")
    f.add_argument("--force", action="store_true")
    pv = sub.add_parser("preview", help="render out/simready/<item>.png")
    pv.add_argument("item")
    sub.add_parser("sheet", help="out/simready/contact_sheet.png of every converted item")
    sub.add_parser("list", help="catalog with licences and conversion info")
    a = ap.parse_args(argv)
    items = [k for k, v in catalog().items() if v.get("asset")]
    if a.cmd == "fetch-all":
        for it in items:
            try:
                fetch(it, force=a.force)
                to_mjcf(it, force=a.force)
                inf = info(it)
                extra = drop_test(it) if inf["dynamic"] else {}
                print(json.dumps({**inf, **({"drop": extra} if extra else {})}), flush=True)
            except Exception as ex:  # noqa: BLE001 - report and go on
                print(json.dumps({"item": it, "error": f"{type(ex).__name__}: {ex}"}), flush=True)
    elif a.cmd == "preview":
        print(render([a.item], HERE / f"out/simready/{a.item}.png"))
    elif a.cmd == "sheet":
        ok = [it for it in items if (mjcf_dir(it) / "model.xml").exists()]
        print(contact_sheet(ok, HERE / "out/simready/contact_sheet.png"))
    elif a.cmd == "list":
        for k, v in catalog().items():
            print(f"{k:24s} {v.get('dataset', '-'):40s} {v.get('asset') or '(none)':28s} {v.get('licence', '')}")


if __name__ == "__main__":
    main()
