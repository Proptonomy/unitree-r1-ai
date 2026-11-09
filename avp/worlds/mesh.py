"""Small mesh tools, in MuJoCo's axes (z up): boxes with rounded edges, extruded polygons, lathes; and the visual as it collects them into groups.

A mesh is (v, n, f): positions, normals, triangles counter-clockwise from outside. visual.g1h's format is avp/house_app/export_house.py's, written here
rather than imported: that module builds the whole simulator on import.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import deps

deps.ready()

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

COLOUR_MERGE = 0.05     # as export_house: colours this close (sRGB) are one material, and one material is one draw call


def rz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def moved(mesh, R: np.ndarray | None = None, t=(0, 0, 0), scale=None):
    """Scale, then rotate, then move. Normals follow the inverse transpose, and a mirror would flip the winding: none of ours mirrors."""
    v, n, f = mesh
    v = np.asarray(v, float)
    n = np.asarray(n, float)
    if scale is not None:
        s = np.asarray(scale, float)
        v = v * s
        n = n / s
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if R is not None:
        v = v @ R.T
        n = n @ R.T
    return v + np.asarray(t, float), n, f


def join(meshes: list):
    meshes = [m for m in meshes if m is not None and len(m[0])]
    if not meshes:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    k, fs = 0, []
    for m in meshes:
        fs.append(np.asarray(m[2], dtype=np.int64) + k)
        k += len(m[0])
    return np.vstack([m[0] for m in meshes]), np.vstack([m[1] for m in meshes]), np.vstack(fs)


def box(half, center=(0, 0, 0)):
    hx, hy, hz = half
    sides = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
             ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]
    v, n, f = [], [], []
    h = np.array([hx, hy, hz])
    for normal, a, b in sides:
        normal, a, b = np.array(normal, float), np.array(a, float), np.array(b, float)
        k = len(v)
        for s, t in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            v.append((normal + s * a + t * b) * h + np.asarray(center, float))
            n.append(normal)
        f += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    return np.array(v), np.array(n), np.array(f)


def z_box(hx, hy, z0, z1, x=0.0, y=0.0):
    return box((hx, hy, (z1 - z0) / 2), (x, y, (z0 + z1) / 2))


def rounded_box(half, r: float, steps: int = 2, center=(0, 0, 0)):
    """A box with rounded edges and smooth normals: most of what makes a sofa cushion or a mattress look soft rather than cut from a block."""
    half = np.asarray(half, float)
    r = float(min(r, half.min() * 0.999))
    inner = half - r
    # one coordinate grid per axis: flat middle, then the corner's rings
    def grid(a: int) -> np.ndarray:
        ring = np.sin(np.linspace(0, np.pi / 2, steps + 1)[1:]) * r
        return np.concatenate([-(inner[a] + ring[::-1]), [-inner[a], inner[a]], inner[a] + ring])

    gx, gy, gz = grid(0), grid(1), grid(2)
    v, n, f = [], [], []

    def sheet(u, w, fixed, axis, sign):
        k0 = len(v)
        nu, nw = len(u), len(w)
        for a in u:
            for b in w:
                p = [0.0, 0.0, 0.0]
                if axis == 0:
                    p = [fixed, a, b]
                elif axis == 1:
                    p = [b, fixed, a]
                else:
                    p = [a, b, fixed]
                q = np.array(p)
                c = np.clip(q, -inner, inner)
                d = q - c
                length = np.linalg.norm(d)
                nrm = d / length if length > 1e-9 else np.eye(3)[axis] * sign
                v.append(c + nrm * r)
                n.append(nrm)
        for i in range(nu - 1):
            for j in range(nw - 1):
                a, b, c, d = k0 + i * nw + j, k0 + (i + 1) * nw + j, k0 + (i + 1) * nw + j + 1, k0 + i * nw + j + 1
                f.extend([[a, b, c], [a, c, d]] if sign > 0 else [[a, c, b], [a, d, c]])

    for sign in (1, -1):
        sheet(gy, gz, sign * half[0], 0, sign)
        sheet(gz, gx, sign * half[1], 1, sign)
        sheet(gx, gy, sign * half[2], 2, sign)
    return moved((np.array(v), np.array(n), np.array(f)), t=center)


def lathe(profile: list, segments: int = 20):
    """A shape round z, from (radius, z, normal radial, normal z) rings, bottom to top: export_house's."""
    v, n, f = [], [], []
    for r, z, nr, nz in profile:
        for i in range(segments):
            a = 2 * np.pi * i / segments
            v.append((r * np.cos(a), r * np.sin(a), z))
            n.append((nr * np.cos(a), nr * np.sin(a), nz))
    for j in range(len(profile) - 1):
        for i in range(segments):
            p, q = j * segments + i, j * segments + (i + 1) % segments
            f += [[p, q, q + segments], [p, q + segments, p + segments]]
    return np.array(v, float), np.array(n, float), np.array(f, int)


def cylinder(r: float, z0: float, z1: float, segments: int = 20, r_top: float | None = None):
    rt = r if r_top is None else r_top
    return lathe([(0, z0, 0, -1), (r, z0, 0, -1), (r, z0, 1, 0), (rt, z1, 1, 0), (rt, z1, 0, 1), (0, z1, 0, 1)], segments)


def pillow(half=(0.33, 0.2, 0.085), segments: int = 24, rings: int = 12):
    """A plump pillow: a superellipsoid, flatter at the rim than a box and softer than a sphere (export_house's)."""
    e1, e2 = 0.7, 0.45

    def spow(c, e):
        return np.sign(c) * np.abs(c) ** e

    v, n, f = [], [], []
    for j in range(rings + 1):
        phi = -np.pi / 2 + np.pi * j / rings
        for i in range(segments):
            th = 2 * np.pi * i / segments
            v.append((half[0] * spow(np.cos(phi), e1) * spow(np.cos(th), e2), half[1] * spow(np.cos(phi), e1) * spow(np.sin(th), e2), half[2] * spow(np.sin(phi), e1)))
            nx = spow(np.cos(phi), 2 - e1) * spow(np.cos(th), 2 - e2) / half[0]
            ny = spow(np.cos(phi), 2 - e1) * spow(np.sin(th), 2 - e2) / half[1]
            nz = spow(np.sin(phi), 2 - e1) / half[2]
            length = max(math.sqrt(nx * nx + ny * ny + nz * nz), 1e-9)
            n.append((nx / length, ny / length, nz / length))
    for j in range(rings):
        for i in range(segments):
            a, b = j * segments + i, j * segments + (i + 1) % segments
            f += [[a, b, b + segments], [a, b + segments, a + segments]]
    return np.array(v), np.array(n), np.array(f)


def ellipsoid(half, segments: int = 10, rings: int = 6):
    v, n, f = [], [], []
    for j in range(rings + 1):
        phi = -np.pi / 2 + np.pi * j / rings
        for i in range(segments):
            th = 2 * np.pi * i / segments
            d = np.array([np.cos(phi) * np.cos(th), np.cos(phi) * np.sin(th), np.sin(phi)])
            v.append(np.array(half) * d)
            m = d / np.array(half)
            n.append(m / np.linalg.norm(m))
    for j in range(rings):
        for i in range(segments):
            a, b = j * segments + i, j * segments + (i + 1) % segments
            f += [[a, b, b + segments], [a, b + segments, a + segments]]
    return np.array(v), np.array(n), np.array(f)


def soft_slab(width: float, length: float, z: float, thick: float, drop: float, seed: int = 1, grid=(48, 56), over: float = 0.04):
    """A duvet: a loose cloth surface draped over a bed `width` x `length` (centred, x and y), its top at z with soft lumps, and hanging `drop` over the sides and the foot (-y is the head, where it stops)."""
    rng = np.random.default_rng(seed)
    nx, ny = grid
    xs, ys = np.linspace(-width / 2 - over, width / 2 + over, nx), np.linspace(-length / 2, length / 2 + over, ny)
    lumps = [(rng.uniform(-width / 2, width / 2), rng.uniform(-length / 2, length / 2), rng.uniform(0.12, 0.3), rng.uniform(-0.012, 0.018)) for _ in range(14)]
    v = np.zeros((nx, ny, 3))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            h = z + thick
            for lx, ly, lr, la in lumps:
                h += la * math.exp(-((x - lx) ** 2 + (y - ly) ** 2) / (lr * lr))
            # hangs down past the mattress's edge, and rounds over it
            ex = max(abs(x) - width / 2 + 0.05, 0.0) / (over + 0.05)
            ey = max(y - length / 2 + 0.05, 0.0) / (over + 0.05)
            e = max(ex, ey)
            v[i, j] = (x, y, h - e * e * drop)
    return _grid_mesh(v)


def _grid_mesh(v: np.ndarray):
    """A smooth surface from a grid of points, seen from above; a thin thing drawn from both sides by the static kind's no-culling."""
    nx, ny = v.shape[:2]
    gx = np.gradient(v, axis=0)
    gy = np.gradient(v, axis=1)
    n = np.cross(gx, gy)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    if n[nx // 2, ny // 2, 2] < 0:
        n = -n
    f = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            f += [[a, b, c], [a, c, d]]
    return v.reshape(-1, 3), n.reshape(-1, 3), np.array(f)


def curtain(width: float, height: float, folds: int = 7, depth: float = 0.035, x_steps: int = 56):
    """A hanging curtain's cloth, along x, from z = 0 up, fold ridges along z: the surface is a sine in y."""
    xs = np.linspace(-width / 2, width / 2, x_steps)
    y = depth * np.sin(xs / width * folds * 2 * np.pi)
    dy = depth * folds * 2 * np.pi / width * np.cos(xs / width * folds * 2 * np.pi)
    zs = [0.0, height]
    v, n, f = [], [], []
    for z in zs:
        for x, yy, g in zip(xs, y, dy):
            v.append((x, yy, z))
            m = np.array([-g, 1.0, 0.0])
            n.append(m / np.linalg.norm(m))
    for i in range(x_steps - 1):
        a, b, c, d = i, i + 1, x_steps + i + 1, x_steps + i
        f += [[a, c, b], [a, d, c]]
    return np.array(v), np.array(n), np.array(f)


def _triangles(p: Polygon) -> np.ndarray:
    """Triangles of a polygon with holes, as a (k, 3, 2) array."""
    if p.is_empty or p.area < 1e-9:
        return np.zeros((0, 3, 2))
    tris = shapely.constrained_delaunay_triangles(p)
    return np.array([np.array(t.exterior.coords)[:3] for t in tris.geoms], float)


def flat(p: Polygon, z: float, up: bool = True):
    """A polygon as a horizontal face."""
    t = _triangles(p)
    if not len(t):
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    a = t[:, 1] - t[:, 0]
    b = t[:, 2] - t[:, 0]
    ccw = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 0
    t = t.copy()
    flip = ccw != up
    t[flip] = t[flip][:, [0, 2, 1]]
    v = np.concatenate([t.reshape(-1, 2), np.full((t.size // 2, 1), z)], axis=1)
    n = np.tile([0, 0, 1.0 if up else -1.0], (len(v), 1))
    return v, n, np.arange(len(v)).reshape(-1, 3)


def flat_fine(p: Polygon, z: float, step: float = 0.05):
    """A horizontal face in small triangles: light is baked per vertex on anything small, and the long slivers round a hole show as a star."""
    x0, y0, x1, y1 = p.bounds
    out = []
    for x in np.arange(x0, x1, step):
        for y in np.arange(y0, y1, step):
            cell = p.intersection(shapely.box(x, y, x + step, y + step))
            for q in polygons(cell):
                out.append(flat(q, z, True))
    return join(out)


def _rings(p: Polygon) -> list:
    """Each boundary with the polygon's inside on its left: shapely's orient gives that."""
    p = shapely.geometry.polygon.orient(p, 1.0)
    return [np.array(p.exterior.coords)] + [np.array(r.coords) for r in p.interiors]


def sides(p: Polygon, z0: float, z1: float):
    """The vertical faces round a polygon, normals out of it, hard edges."""
    v, n, f = [], [], []
    for ring in _rings(p):
        for a, b in zip(ring[:-1], ring[1:]):
            e = b - a
            length = np.linalg.norm(e)
            if length < 1e-6:
                continue
            nrm = np.array([e[1], -e[0], 0.0]) / length       # the inside is on the left, so out is on the right
            k = len(v)
            v += [(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)]
            n += [nrm] * 4
            f += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    if not v:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.array(v, float), np.array(n, float), np.array(f)


def polygons(g) -> list:
    """A shapely result as its polygons, whatever it came back as."""
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    return [q for q in getattr(g, "geoms", []) for q in polygons(q)] if hasattr(g, "geoms") else []


def extrude(g, z0: float, z1: float, top: bool = True, bottom: bool = False):
    out = []
    for p in polygons(g):
        out.append(sides(p, z0, z1))
        if top:
            out.append(flat(p, z1, True))
        if bottom:
            out.append(flat(p, z0, False))
    return join(out)


def rk(p: np.ndarray) -> np.ndarray:
    """MuJoCo's axes to RealityKit's: x, z, -y. A rotation, so windings and normals keep their sense."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def _outward(mesh):
    """Every triangle wound the way its normals point: a lathe's ring or a generated piece can come out inside out, which culling and the light bake both care about."""
    v, n, f = mesh
    f = np.asarray(f, dtype=np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    backwards = (fn * np.asarray(n)[f].sum(axis=1)).sum(axis=1) < 0
    if backwards.any():
        f = f.copy()
        f[backwards] = f[backwards][:, [0, 2, 1]]
    return v, n, f


class Bucket:
    def __init__(self, name: str, kind: str, rgba, roughness: float, metallic: float = 0.0):
        self.name, self.kind, self.rgba, self.roughness, self.metallic = name, kind, list(rgba), roughness, metallic
        self.parts: list = []
        self.triangles = 0
        self.made_of: str | None = None

    def add(self, mesh):
        if len(mesh[0]):
            self.parts.append(_outward(mesh))
            self.triangles += len(mesh[2])

    def arrays(self):
        v, n, f = join(self.parts)
        return rk(v).astype("<f4"), rk(n).astype("<f4"), f.astype("<u4")


class Visual:
    """What's drawn. Named materials are fixed groups; a SimReady part's own colour joins the nearest one in the palette."""

    def __init__(self):
        self.named: dict[str, Bucket] = {}
        self.palette: list[Bucket] = []

    def material(self, name: str, kind: str, rgba, roughness: float = 0.8, metallic: float = 0.0) -> Bucket:
        if name not in self.named:
            self.named[name] = Bucket(name, kind, rgba, roughness, metallic)
        return self.named[name]

    def colour(self, rgba, roughness: float, metallic: float) -> Bucket:
        rgba = list(rgba)
        for b in self.palette:
            if b.rgba[3] == rgba[3] and (metallic > 0.5) == (b.metallic > 0.5) and np.linalg.norm(np.array(b.rgba[:3]) - np.array(rgba[:3])) < COLOUR_MERGE:
                return b
        b = Bucket(f"c{len(self.palette)}", "static", rgba, roughness, metallic)
        self.palette.append(b)
        return b

    def buckets(self) -> list[Bucket]:
        return [b for b in list(self.named.values()) + self.palette if b.triangles]

    def triangles(self) -> int:
        return sum(b.triangles for b in self.buckets())

    def write(self, out: Path, header: dict):
        """export_house.py's format, version 1. The header gets the groups, the totals and the rest of what the app reads."""
        groups, blobs, total = [], [], 0
        for b in self.buckets():
            v, n, f = b.arrays()
            if not (np.isfinite(v).all() and np.isfinite(n).all()) or (len(f) and f.max() >= len(v)):
                raise SystemExit(f"bad geometry in group {b.name}")
            total += len(f)
            groups.append({"name": b.name, "kind": b.kind, "rgba": [round(float(c), 4) for c in b.rgba], "roughness": round(float(b.roughness), 3), "metallic": round(float(b.metallic), 3),
                           "vertices": int(len(v)), "triangles": int(len(f)), "lo": np.round(v.min(axis=0), 4).tolist(), "hi": np.round(v.max(axis=0), 4).tolist()})
            if b.made_of:
                groups[-1]["material"] = b.made_of
            blobs.append((v, n, f))
        header = {"version": 1, "groups": groups, "triangles": total, "robotTriangles": 0, **header}
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        with tmp.open("wb") as fh:
            fh.write(b"G1HS" + struct.pack("<II", 1, len(text)) + text)
            for v, n, f in blobs:
                fh.write(v.tobytes())
                fh.write(n.tobytes())
                fh.write(f.tobytes())
        tmp.replace(out)
        return header
