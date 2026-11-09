"""The simulator's apartment, with the G1 standing still beside the bed, as one file the G1 House app loads on the headset.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/house_app/export_house.py

Nothing runs at the other end: the sheet is draped and the robot balanced here, then every visible geom is written in world space. The
output (house.g1h, gitignored: it holds Unitree's and SimReady's geometry) is a binary of our own, not USDZ: its parser is one small Swift
file that the Mac's tests run on the real output, and it has no material conversion to go wrong in a place nobody can see.

    "G1HS" | u32 version | u32 header bytes | JSON header, space padded to 4 bytes | for each group: f32 xyz positions, f32 xyz normals, u32 triangles

RealityKit's axes: metres, y up, the apartment's plan unrolled as x = east, z = -north (MuJoCo x, y, z -> x, z, -y). Geometry that shares a
colour shares a group, and a group is one draw call. stream.py is wrapped, not edited: scene() itself is the browser's, with its bodies moving.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household"), str(ROOT / "avp/native/tools")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import apartment as A  # noqa: E402
import dex5  # noqa: E402
import g1 as G1M  # noqa: E402
import house  # noqa: E402
import stream  # noqa: E402

VERSION = 1
OUT = Path.home() / ".cache/g1house/house_raw.g1h"     # before the bake (bake/build.sh, build.sh): what goes in the app is G1House/Generated/house.g1h
ROBOT_AT = (3.0, 5.2, -np.pi / 2)       # beside the bed on its east side, facing the bedroom door. Clear of the hanging sheet and the chest
SETTLE_S = 3.0                          # the sheet takes its time to drape (xr_server.py)
ALL_ROOMS = ("bedroom", "kitchen", "living", "hall", "bathroom")
SKIP_BODIES = ("dirt",)                 # physics props for a floor-cleaning task nobody does here
COLOUR_MERGE = 0.05                     # sRGB distance below which two colours are one material: 193 colours were 193 draw calls
WELD_M = 0.002                          # 0.5 mm left 430k: a loose edge is a border the decimator won't touch. Well under stream.py's 6 mm, which folded thin walls. (Small round things look crumpled at any weld: SimReady's converted meshes are already down to 4000 faces.)
VIEW_STEP = 0.4                         # m between the places on the plan a person's eye could be, looking for what can ever be seen
VIEW_HEIGHTS = (1.0, 1.65)
VIEW_PIXELS = 160
WALK_MIN_TOP, WALK_MAX_BOTTOM = 0.2, 1.9     # what stands in a person's way on the plan: reaches above the shins and starts below the head
BLOCK_MIN_AREA = 0.03                   # m2: a mug on a table is not furniture
ROOM_RECTS = [("hall", 2.6, 4.0, 0.0, 2.2), ("bathroom", 0.0, 2.6, 0.0, 2.2), ("bedroom", 0.0, 4.0, 2.2, 7.0),
              ("kitchen", 4.0, 9.6, 4.4, 7.0), ("living", 4.0, 9.6, 0.0, 4.4)]
# Where a person stands when they jump to a room, and which way they look. Not house.STATIONS: those are where the robot reaches from, 13 cm
# from the bed. Yaw is MuJoCo's: 0 east, pi/2 north.
PLACES = [
    ("hall", "Hall", 3.3, 0.9, np.pi / 2),
    ("bedroom", "Bedroom", 1.7, 3.9, np.pi / 2),
    ("bathroom", "Bathroom", 1.45, 1.1, np.pi),
    ("kitchen", "Kitchen", 5.0, 5.95, np.pi / 2 - 0.6),
    ("living", "Living room", 5.0, 2.2, -0.1),
    ("stairs", "Foot of the stairs", 8.85, 1.55, np.pi / 2),
    ("landing", "Top of the stairs", 8.95, 5.42, -np.pi / 2),
]
SHAFT_H = 2.5        # m above the ceiling: where the floor above would be. There's no floor up there, and the app says so.
LAMPS = [("bedroom", 2.0, 4.6), ("kitchen", 6.8, 5.7), ("living", 6.8, 2.1), ("hall", 3.3, 1.1), ("bathroom", 1.3, 1.1)]


def prop_name(body: str) -> str | None:
    """What moves when the robot is live, and so is drawn from the simulation there, not from the static house."""
    if body in ("sponge", "laundry", "pillow"):
        return body
    return "crumbs" if body.startswith("crumb") else None


def rk(p: np.ndarray) -> np.ndarray:
    """MuJoCo's axes to RealityKit's. A rotation, so triangles keep their winding and normals go the same way."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def box_mesh(half) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hx, hy, hz = half
    sides = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
             ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]
    v, n, f = [], [], []
    h = np.array([hx, hy, hz])
    for normal, a, b in sides:
        normal, a, b = np.array(normal, float), np.array(a, float), np.array(b, float)
        k = len(v)
        for s, t in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            v.append((normal + s * a + t * b) * h)
            n.append(normal)
        f += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
    return np.array(v), np.array(n), np.array(f)


def lathe(profile: list[tuple[float, float, float, float]], segments: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A shape round z, from (radius, z, normal radial, normal z) rings, bottom to top. Rings at the same place with other normals make a hard edge."""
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


def primitive(kind: int, size: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    GT = mujoco.mjtGeom
    if kind == GT.mjGEOM_BOX:
        return box_mesh(size[:3])
    if kind == GT.mjGEOM_CYLINDER:
        r, h = size[0], size[1]
        return lathe([(0, -h, 0, -1), (r, -h, 0, -1), (r, -h, 1, 0), (r, h, 1, 0), (r, h, 0, 1), (0, h, 0, 1)], 20)
    if kind in (GT.mjGEOM_SPHERE, GT.mjGEOM_ELLIPSOID, GT.mjGEOM_CAPSULE):
        r, half = size[0], (size[1] if kind == GT.mjGEOM_CAPSULE else 0.0)
        low = [(r * np.sin(a), -half - r * np.cos(a), np.sin(a), -np.cos(a)) for a in np.linspace(0, np.pi / 2, 6)]
        high = [(r * np.cos(a), half + r * np.sin(a), np.cos(a), np.sin(a)) for a in np.linspace(0, np.pi / 2, 6)]
        v, n, f = lathe(low + high, 20)
        if kind == GT.mjGEOM_ELLIPSOID:
            s = np.array(size[:3]) / r
            v = v * s
            n = n / s
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return v, n, f
    return None


def decode_fine(mesh: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """stream.fine_mesh's packed result back to arrays."""
    q = np.frombuffer(base64.b64decode(mesh["v"]), dtype=np.uint16).reshape(-1, 3).astype(np.float64)
    pts = np.array(mesh["q"][:3]) + q * mesh["q"][3]
    n = np.frombuffer(base64.b64decode(mesh["n"]), dtype=np.int8).reshape(-1, 3).astype(np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    f = np.frombuffer(base64.b64decode(mesh["f"]), dtype=np.uint16).reshape(-1, 3).astype(np.int64)
    return pts, n, f


def mesh_arrays(m: mujoco.MjModel, mid: int) -> tuple[np.ndarray, np.ndarray]:
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    return m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn]


SMALL_KEEP = 1800        # triangles, at least, for anything under 70 cm across


def furniture_faces(n: int, diagonal: float, density: float) -> int:
    """A big appliance's many panels keep more than a fork's. Weighting by size is why a 4000-triangle mug doesn't cost what a fridge door does."""
    by_size = int(60 + density * np.sqrt(n) * np.clip(diagonal / 0.5, 0.3, 1.5))
    # Small things are looked at from close: a tap, a bottle, a chair's back. They keep enough to stay round.
    near = SMALL_KEEP if diagonal < 0.7 else 0
    return min(n, max(by_size, near))


def robot_faces(n: int, layered: bool, density: float) -> int:
    """stream.fine_faces with its density as a dial. A shell needs more than the core it wraps (stream.py)."""
    return min(n, int((stream.FINE_LAYERED if layered else 1) * (300 + density * np.sqrt(n))))


def repaired_normals(v: np.ndarray, n: np.ndarray, f: np.ndarray) -> np.ndarray:
    """A zero normal (a sliver the original mesh couldn't give one) shades black. Its own triangles', or up."""
    n = np.array(n, dtype=np.float64)
    bad = np.linalg.norm(n, axis=1) < 0.5
    if bad.any():
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        total = np.zeros_like(n)
        for k in range(3):
            np.add.at(total, f[:, k], fn)
        length = np.linalg.norm(total, axis=1, keepdims=True)
        fixed = np.where(length > 1e-12, total / np.maximum(length, 1e-12), np.array([0.0, 0.0, 1.0]))
        n[bad] = fixed[bad]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def fit_density(counts: list, budget: int, faces) -> float:
    lo, hi = 0.0, 200.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if sum(faces(*c, mid) for c in counts) > budget:
            hi = mid
        else:
            lo = mid
    return lo


def fine(v: np.ndarray, f: np.ndarray, keep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """stream.fine_mesh (no clustering holes, normals from the original, hard edges kept) to exactly the budget this file worked out."""
    original = stream.fine_faces
    stream.fine_faces = lambda n, layered=False: min(n, keep)
    try:
        pts, n, tris = decode_fine(stream.fine_mesh(v, f))
        return pts, repaired_normals(pts, n, tris), tris
    finally:
        stream.fine_faces = original


class Bucket:
    def __init__(self, name: str, kind: str, rgba, roughness: float, metallic: float, material: str | None = None):
        self.name, self.kind, self.rgba, self.roughness, self.metallic, self.material = name, kind, rgba, roughness, metallic, material
        self.v, self.n, self.f = [], [], []
        self.count = 0

    def add(self, v: np.ndarray, n: np.ndarray, f: np.ndarray):
        self.v.append(np.asarray(v, dtype=np.float32))
        self.n.append(np.asarray(n, dtype=np.float32))
        self.f.append(np.asarray(f, dtype=np.int64) + self.count)
        self.count += len(v)

    def arrays(self):
        return np.concatenate(self.v), np.concatenate(self.n), np.concatenate(self.f).astype(np.uint32)


def quad(a, b, c, d, normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four corners in MuJoCo's axes, counter-clockwise seen from the side `normal` points to."""
    v = np.array([a, b, c, d], float)
    n = np.tile(np.array(normal, float), (4, 1))
    return v, n, np.array([[0, 1, 2], [0, 2, 3]])


def pillow_mesh(half=(0.33, 0.2, 0.085), segments: int = 28, rings: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A plump pillow: a superellipsoid, flatter at the rim than a box and softer than a sphere."""
    e1, e2 = 0.7, 0.45      # squareness across and round
    def spow(c, e):
        return np.sign(c) * np.abs(c) ** e
    v, n, f = [], [], []
    for j in range(rings + 1):
        phi = -np.pi / 2 + np.pi * j / rings
        for i in range(segments):
            th = 2 * np.pi * i / segments
            x = spow(np.cos(phi), e1) * spow(np.cos(th), e2)
            y = spow(np.cos(phi), e1) * spow(np.sin(th), e2)
            z = spow(np.sin(phi), e1)
            v.append((half[0] * x, half[1] * y, half[2] * z))
            # the gradient of the implicit surface
            nx = spow(np.cos(phi), 2 - e1) * spow(np.cos(th), 2 - e2) / half[0]
            ny = spow(np.cos(phi), 2 - e1) * spow(np.sin(th), 2 - e2) / half[1]
            nz = spow(np.sin(phi), 2 - e1) / half[2]
            l = max(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-9)
            n.append((nx / l, ny / l, nz / l))
    for j in range(rings):
        for i in range(segments):
            a, b = j * segments + i, j * segments + (i + 1) % segments
            f += [[a, b, b + segments], [a, b + segments, a + segments]]
    return np.array(v), np.array(n), np.array(f)


def smooth_cloth(p: np.ndarray, tri: np.ndarray, rounds: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint subdivision and Laplacian smoothing; then nothing below the mattress's top where the mattress is, or smoothing sinks the sheet into its edge."""
    for _ in range(rounds):
        edge_id: dict[tuple[int, int], int] = {}
        pts = list(p)

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in edge_id:
                edge_id[key] = len(pts)
                pts.append((p[a] + p[b]) / 2)
            return edge_id[key]

        out = []
        for a, b, c in tri:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        p, tri = np.array(pts), np.array(out, dtype=np.int64)
        neighbours = np.zeros_like(p)
        count = np.zeros(len(p))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            np.add.at(neighbours, tri[:, i], p[tri[:, j]])
            np.add.at(neighbours, tri[:, j], p[tri[:, i]])
            np.add.at(count, tri[:, i], 1)
            np.add.at(count, tri[:, j], 1)
        for _ in range(4):
            neighbours[:] = 0
            for i, j in ((0, 1), (1, 2), (2, 0)):
                np.add.at(neighbours, tri[:, i], p[tri[:, j]])
                np.add.at(neighbours, tri[:, j], p[tri[:, i]])
            p = 0.5 * p + 0.5 * neighbours / count[:, None]
    cx, cy = A.L.bed_center
    bw, bl = A.L.bed_size
    top = house.LAYOUT.mattress_top + 0.012
    on = (np.abs(p[:, 0] - cx) < bw / 2 + 0.012) & (np.abs(p[:, 1] - cy) < bl / 2 + 0.012)
    dx = bw / 2 + 0.012 - np.abs(p[:, 0] - cx)
    dy = bl / 2 + 0.012 - np.abs(p[:, 1] - cy)
    # nearest way out of the mattress: up unless the side is closer
    side_near = (np.minimum(dx, dy) < top - p[:, 2]) & (p[:, 2] < top)
    up = on & (p[:, 2] < top) & ~side_near
    p[up, 2] = top
    out_x = on & side_near & (dx <= dy)
    p[out_x, 0] = cx + np.sign(p[out_x, 0] - cx) * (bw / 2 + 0.012)
    out_y = on & side_near & (dy < dx)
    p[out_y, 1] = cy + np.sign(p[out_y, 1] - cy) * (bl / 2 + 0.012)
    return p, tri


# Windows, drawn only: the physics' walls stay whole, and the plan with them. (wall, from, to along it, sill, head). The apartment had none: a sim doesn't need any, a person walking through it does.
WINDOWS = {
    "wall_w": [(3.5, 5.3, 0.85, 2.15)],                         # bedroom, west
    "wall_s": [(0.85, 1.55, 1.45, 2.05), (5.15, 6.55, 0.95, 2.15), (7.05, 8.45, 0.95, 2.15)],     # bathroom, high and small; living room, over the sofa
    "wall_e": [(0.45, 1.65, 1.0, 2.15)],                        # foot of the stairs
    "wall_n": [(3.1, 3.75, 1.0, 2.15), (5.3, 6.5, 1.2, 2.1)],   # bedroom's corner; kitchen, over the sink
}
FRAME_W, FRAME_D = 0.05, 0.14       # m: how wide and how deep a frame's section is


def wall_pieces(lo: np.ndarray, hi: np.ndarray, along: int, openings: list) -> list:
    """A wall's box as boxes, with openings: (from, to, sill, head). Each result is (lo, hi)."""
    pieces = []
    at = lo[along]
    for a, b, sill, head in sorted(openings):
        if a > at:
            p0, p1 = lo.copy(), hi.copy()
            p0[along], p1[along] = at, a
            pieces.append((p0, p1))
        for z0, z1 in ((lo[2], sill), (head, hi[2])):
            if z1 > z0:
                p0, p1 = lo.copy(), hi.copy()
                p0[along], p1[along], p0[2], p1[2] = a, b, z0, z1
                pieces.append((p0, p1))
        at = b
    if at < hi[along]:
        p0, p1 = lo.copy(), hi.copy()
        p0[along] = at
        pieces.append((p0, p1))
    return pieces


def box_between(lo, hi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, n, f = box_mesh((np.asarray(hi) - np.asarray(lo)) / 2)
    return v + (np.asarray(hi) + np.asarray(lo)) / 2, n, f


def window_parts(lo: np.ndarray, hi: np.ndarray, along: int, a: float, b: float, sill: float, head: float, frame: "Bucket", glass: "Bucket", ledge: "Bucket"):
    """A frame round the opening, a mullion if it's wide, a pane in the middle of the wall, a sill on the inside."""
    across = 1 - along
    mid = (lo[across] + hi[across]) / 2
    d = FRAME_D / 2

    def add(bucket, u0, u1, z0, z1, depth=d, centre=mid):
        p0, p1 = np.zeros(3), np.zeros(3)
        p0[along], p1[along], p0[across], p1[across], p0[2], p1[2] = u0, u1, centre - depth, centre + depth, z0, z1
        v, n, f = box_between(p0, p1)
        bucket.add(rk(v), rk(n), f)

    w = FRAME_W
    add(frame, a, b, sill, sill + w)
    add(frame, a, b, head - w, head)
    add(frame, a, a + w, sill + w, head - w)
    add(frame, b - w, b, sill + w, head - w)
    if b - a > 0.9:
        c = (a + b) / 2
        add(frame, c - w / 2, c + w / 2, sill + w, head - w)
    add(glass, a + w, b - w, sill + w, head - w, depth=0.004)
    # a sill proud of the wall, inside and out
    add(ledge, a - 0.03, b + 0.03, sill - 0.03, sill, depth=(hi[across] - lo[across]) / 2 + 0.035)


def table_legs(lo, hi, bucket: "Bucket"):
    """The physics has a block under the table, for what stands in the way. A person sees legs and a rail."""
    t = 0.045
    for x in (lo[0] + 0.05, hi[0] - 0.05 - t):
        for y in (lo[1] + 0.05, hi[1] - 0.05 - t):
            v, n, f = box_between((x, y, lo[2]), (x + t, y + t, hi[2]))
            bucket.add(rk(v), rk(n), f)
    for p0, p1 in (((lo[0] + 0.05, lo[1] + 0.06, hi[2] - 0.07), (hi[0] - 0.05, lo[1] + 0.08, hi[2])), ((lo[0] + 0.05, hi[1] - 0.08, hi[2] - 0.07), (hi[0] - 0.05, hi[1] - 0.06, hi[2]))):
        v, n, f = box_between(p0, p1)
        bucket.add(rk(v), rk(n), f)


def skirting(lo, hi, along: int, bucket: "Bucket", inside_x: tuple, inside_y: tuple):
    """A board along each side of a wall piece that faces a room."""
    h, d = 0.085, 0.014
    across = 1 - along
    if hi[along] - lo[along] < 0.05 or lo[2] > 0.05:
        return
    rect = (inside_x, inside_y)
    for side, at0, at1 in ((-1, lo[across] - d, lo[across]), (1, hi[across], hi[across] + d)):
        mid = (at0 + at1) / 2
        if not (rect[across][0] <= mid <= rect[across][1]):     # the outside of the building
            continue
        p0, p1 = np.zeros(3), np.zeros(3)
        p0[along], p1[along] = lo[along], hi[along]
        p0[across], p1[across] = at0, at1
        p0[2], p1[2] = 0.0, h
        v, n, f = box_between(p0, p1)
        bucket.add(rk(v), rk(n), f)


def curtain(bucket: "Bucket", at, along: int, inward: float, a: float, b: float, z0: float, z1: float, folds: int = 6):
    """Hanging cloth with folds, drawn only: `at` is the wall's room-side face, `inward` the way into the room."""
    across = 1 - along
    cols, rows = folds * 6, 8
    v, n, f = [], [], []
    for j in range(rows + 1):
        z = z0 + (z1 - z0) * j / rows
        for i in range(cols + 1):
            s = i / cols
            th = s * folds * 2 * np.pi
            depth = 0.035 + 0.03 * np.sin(th)
            p = np.zeros(3)
            p[along], p[across], p[2] = a + (b - a) * s, at + inward * depth, z
            normal = np.zeros(3)
            normal[along] = -0.03 * folds * 2 * np.pi * np.cos(th) / (b - a) * inward
            normal[across] = inward
            v.append(p)
            n.append(normal / np.linalg.norm(normal))
    for j in range(rows):
        for i in range(cols):
            q0, q1 = j * (cols + 1) + i, j * (cols + 1) + i + 1
            q2, q3 = q1 + cols + 1, q0 + cols + 1
            f += [[q0, q1, q2], [q0, q2, q3]]
    bucket.add(rk(np.array(v)), rk(np.array(n)), np.array(f))


def dressing(rug: "Bucket", rug2: "Bucket", art: "Bucket", frames: "Bucket", linen: "Bucket", rail: "Bucket"):
    """What makes it somebody's: drawn only, on nothing's way. A rug in two rooms, two pictures, curtains on the big windows."""
    for bucket, (x0, x1, y0, y1) in ((rug, (5.45, 8.15, 0.95, 2.75)), (rug2, (0.95, 2.55, 3.0, 4.6))):
        v, n, f = box_between((x0, y0, 0.0), (x1, y1, 0.012))
        bucket.add(rk(v), rk(n), f)
    # pictures: on the living room's west wall, and the bedroom's east wall over the chest
    for (x, y0, y1, z0, z1, inward) in ((4.05, 2.75, 3.65, 1.25, 1.85, 1), (3.95, 5.15, 5.95, 1.4, 1.95, -1)):
        d = 0.025 * inward
        v, n, f = box_between((min(x, x + d), y0 - 0.025, z0 - 0.025), (max(x, x + d), y1 + 0.025, z1 + 0.025))
        frames.add(rk(v), rk(n), f)
        v, n, f = box_between((min(x + d, x + d * 1.15), y0, z0), (max(x + d, x + d * 1.15), y1, z1))
        art.add(rk(v), rk(n), f)
    W = A.L.room[0]
    # the living room's two south windows share one long rail; the bedroom's west window has its own
    curtain(linen, 0.0, 0, 1, 4.75, 5.3, 0.06, 2.3)
    curtain(linen, 0.0, 0, 1, 8.3, 8.85, 0.06, 2.3)
    v, n, f = box_between((4.7, 0.05, 2.28), (8.9, 0.07, 2.3))
    rail.add(rk(v), rk(n), f)
    curtain(linen, 0.0, 1, 1, 3.05, 3.6, 0.06, 2.3)
    curtain(linen, 0.0, 1, 1, 5.2, 5.75, 0.06, 2.3)
    v, n, f = box_between((0.05, 3.0, 2.28), (0.07, 5.8, 2.3))
    rail.add(rk(v), rk(n), f)


def door_casing(frame: "Bucket", along: int, at: float, a: float, b: float, head: float):
    """A painted frame round a door opening: both faces of a 10 cm wall, 7 cm wide, proud by a centimetre."""
    w, proud, half = 0.07, 0.012, 0.05 + 0.012
    across = 1 - along
    for side in (-1, 1):
        c0, c1 = sorted((at + side * (half - proud), at + side * half))
        pieces = [((a - w, a), (0.0, head + w)), ((b, b + w), (0.0, head + w)), ((a, b), (head, head + w))]
        for (u0, u1), (z0, z1) in pieces:
            p0, p1 = np.zeros(3), np.zeros(3)
            p0[along], p1[along], p0[across], p1[across], p0[2], p1[2] = u0, u1, c0, c1, z0, z1
            v, n, f = box_between(p0, p1)
            frame.add(rk(v), rk(n), f)


def kitchen_cabinets(body: "Bucket", top: "Bucket"):
    """Wall units over the worktop either side of the window, drawn only, above where the robot works."""
    y1 = A.L.room[1]
    for x0, x1 in ((6.62, 7.62),):
        for k in range(2):
            u0 = x0 + (x1 - x0) * k / 2 + 0.004
            u1 = x0 + (x1 - x0) * (k + 1) / 2 - 0.004
            v, n, f = box_between((u0, y1 - 0.33, 1.5), (u1, y1, 2.2))
            body.add(rk(v), rk(n), f)
    v, n, f = box_between((x0 - 0.01, y1 - 0.34, 2.2), (x1 + 0.01, y1, 2.23))
    top.add(rk(v), rk(n), f)


def wall_finish(accent: "Bucket", splash: "Bucket", wainscot: "Bucket"):
    """Paint and tile as thin layers on the walls, drawn only. A wall in another colour does more for a room than any object in it."""
    W, H = A.L.room
    T = 0.002

    def panel(bucket, along, at, inward, a, b, z0, z1):
        across = 1 - along
        p0, p1 = np.zeros(3), np.zeros(3)
        p0[along], p1[along], p0[2], p1[2] = a, b, z0, z1
        p0[across], p1[across] = sorted((at, at + inward * T))
        v, n, f = box_between(p0, p1)
        bucket.add(rk(v), rk(n), f)
    # Bedroom: the wall behind the bed, up to its door frame on the east
    panel(accent, 0, H, -1, 0.0, 3.05, 0.085, A.WALL_H - 0.001)
    # Kitchen: between worktop and wall units, along the north wall
    panel(splash, 0, H, -1, A.L.living_x + 0.05, 5.27, A.L.counter_top, 1.5)
    panel(splash, 0, H, -1, 6.53, 8.02, A.L.counter_top, 1.5)
    panel(splash, 0, H, -1, 5.27, 6.53, A.L.counter_top, 1.17)      # under the window's sill
    # Bathroom: tile to a metre twenty, broken by its door
    bx, by = A.L.bath_x, A.L.bed_wall_y
    panel(wainscot, 0, 0.0, 1, 0.0, bx - 0.05, 0.0, 1.2)
    panel(wainscot, 1, 0.0, 1, 0.0, by - 0.05, 0.0, 1.2)
    panel(wainscot, 0, by - 0.05, -1, 0.0, bx - 0.05, 0.0, 1.2)
    panel(wainscot, 1, bx - 0.05, -1, 0.0, A.L.bath_door_y[0] - 0.07, 0.0, 1.2)


def outside(buckets: list):
    """What's beyond the windows that isn't the sky: a meadow, and hills. Nothing here is a real place. The bake draws the sky itself."""
    cx, cy = A.L.room[0] / 2, A.L.room[1] / 2
    ground = Bucket("ground", "sky", [0.44, 0.52, 0.30, 1], 1.0, 0.0)
    v, n, f = quad((cx - 300, cy - 300, -0.5), (cx + 300, cy - 300, -0.5), (cx + 300, cy + 300, -0.5), (cx - 300, cy + 300, -0.5), (0, 0, 1))
    ground.add(rk(v), rk(n), f)
    buckets.append(ground)
    for name, radius, height, seed, rgba in (("hills_far", 240.0, 26.0, 3, [0.56, 0.64, 0.72, 1]), ("hills_near", 130.0, 11.0, 8, [0.42, 0.52, 0.42, 1])):
        rng = np.random.default_rng(seed)
        phases = rng.uniform(0, 2 * np.pi, 5)
        pts, normals, faces = [], [], []
        seg = 96
        for i in range(seg):
            th = 2 * np.pi * i / seg
            h = height * (0.55 + 0.25 * np.sin(2 * th + phases[0]) + 0.13 * np.sin(5 * th + phases[1]) + 0.07 * np.sin(11 * th + phases[2]) + 0.04 * np.sin(23 * th + phases[3]))
            d = np.array([np.cos(th), np.sin(th), 0.0])
            pts += [np.array([cx, cy, -0.5]) + radius * d, np.array([cx, cy, -0.5 + h]) + radius * d]
            normals += [-d, -d]
        for i in range(seg):
            j = (i + 1) % seg
            a, b, c, e = 2 * i, 2 * j, 2 * j + 1, 2 * i + 1
            faces += [[a, c, b], [a, e, c]]
        bucket = Bucket(name, "sky", rgba, 1.0, 0.0)
        bucket.add(rk(np.array(pts)), rk(np.array(normals)), np.array(faces))
        buckets.append(bucket)


# MuJoCo's material names here, as what they're made of
MATERIALS = {"wood": "wood", "wood_dark": "wood", "frame": "wood", "basket": "wood", "mattress": "fabric", "pillow": "fabric", "duvet": "fabric", "cushion": "fabric",
             "counter": "ceramic", "cabinet": "plastic", "steel": "metal", "tile": "tile"}


def rectangles_without(x0, x1, y0, y1, hx0, hx1, hy0, hy1):
    """(x0..x1, y0..y1) cut into up to four rectangles round a hole."""
    out = []
    if hx0 > x0:
        out.append((x0, hx0, y0, y1))
    if hx1 < x1:
        out.append((hx1, x1, y0, y1))
    if hy0 > y0:
        out.append((hx0, hx1, y0, hy0))
    if hy1 < y1:
        out.append((hx0, hx1, hy1, y1))
    return out


def settled_house() -> tuple[mujoco.MjModel, mujoco.MjData, G1M.G1]:
    t0 = time.time()
    spec = G1M.g1_spec()
    dex5.graft(spec, "g1")
    house.ROOMS = ALL_ROOMS      # the bathroom too: a task sim leaves it bare
    m = house.build_spec(spec).compile()
    d = mujoco.MjData(m)
    r = G1M.G1(m, hand_joints=dex5.JOINTS)
    r.place(d, *ROBOT_AT)
    d.qpos[r.qadr] = r.default
    mujoco.mj_forward(m, d)
    dec = int(round(r.step_dt / m.opt.timestep))
    for _ in range(int(SETTLE_S / r.step_dt)):
        r.policy_step(d)
        for _ in range(dec):
            r.apply_pd(d)
            mujoco.mj_step(m, d)
    # Arms at rest, set directly: nothing runs on from here. The balancer's stance holds its forearms out in front, like someone carrying a tray.
    for side, roll in (("left", 0.12), ("right", -0.12)):
        for joint, q in (("shoulder_pitch", 0.15), ("shoulder_roll", roll), ("elbow", 0.25)):
            d.qpos[m.jnt_qposadr[m.joint(f"{side}_{joint}_joint").id]] = q
    mujoco.mj_forward(m, d)
    base = d.qpos[r.root_q:r.root_q + 3]
    print(f"built and settled in {time.time() - t0:.0f} s; robot base at {np.round(base, 3).tolist()}, wanted {np.round(ROBOT_AT[:2], 3).tolist()}")
    if base[2] < 0.6 or np.linalg.norm(base[:2] - np.array(ROBOT_AT[:2])) > 0.3:
        raise SystemExit("The robot fell or wandered while settling: a statue on the floor is no use.")
    return m, d, r


def body_name(m, b: int) -> str:
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""


def world_points(v: np.ndarray, pos: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return v @ mat.T + pos


def world_normals(n: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return n @ mat.T


def surface(m, g) -> tuple[float, float]:
    mid = m.geom_matid[g]
    if mid < 0:
        return 0.7, 0.0
    # SimReady's PBR values where the conversion kept them; MuJoCo's defaults (0.5 roughness, 0 metal) read as plastic, which suits a room
    return float(np.clip(getattr(m, "mat_roughness", np.full(m.nmat, 0.7))[mid], 0.25, 1.0)), float(np.clip(getattr(m, "mat_metallic", np.zeros(m.nmat))[mid], 0, 1))


def geom_points(m, d, g) -> np.ndarray | None:
    """A geom's corners in the world, in MuJoCo's axes."""
    kind = int(m.geom_type[g])
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        v = mesh_arrays(m, int(m.geom_dataid[g]))[0].astype(np.float64)
    else:
        made = primitive(kind, m.geom_size[g])
        if made is None:
            return None
        v = made[0]
    return world_points(v, d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3))


def plan(m, d, shown: list, names: dict, is_robot: dict) -> tuple[list, list, list]:
    """What a person can't teleport into, in MuJoCo's x, y: walls with their door gaps, furniture footprints, and stair treads with their height."""
    walls, blockers, raised = [], [], []
    for g in shown:
        name = names[g]
        if is_robot[g] or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or name == "bath_floor":
            continue
        p = geom_points(m, d, g)
        if p is None:
            continue
        lo, hi = p.min(axis=0), p.max(axis=0)
        rect = [round(float(lo[0]), 3), round(float(hi[0]), 3), round(float(lo[1]), 3), round(float(hi[1]), 3)]
        if name.startswith("wall_"):
            if "lintel" not in name:
                walls.append(rect)
        elif (name.startswith("stair_") and name != "stair_table") or name == "landing":
            raised.append([*rect, round(float(hi[2]), 3)])
        elif name != "rail" and not name.startswith("post_") and hi[2] > WALK_MIN_TOP and lo[2] < WALK_MAX_BOTTOM \
                and (hi[0] - lo[0]) * (hi[1] - lo[1]) > BLOCK_MIN_AREA:
            blockers.append(rect)
    return walls, blockers, raised


def seen_geoms(m, d, walls: list, blockers: list) -> set[int]:
    """Which geoms a person walking about can ever see, from a look in six directions at every free spot on the plan. A closed fridge's racks and
    a stove's insides are most of their triangles, and nobody opens anything here."""
    W, H = A.L.room
    spots = []
    for x in np.arange(VIEW_STEP / 2, W, VIEW_STEP):
        for y in np.arange(VIEW_STEP / 2, H, VIEW_STEP):
            if not any(r[0] <= x <= r[1] and r[2] <= y <= r[3] for r in walls + blockers):
                spots.append((x, y))
    fov = m.vis.global_.fovy
    m.vis.global_.fovy = 90.0
    r = mujoco.Renderer(m, VIEW_PIXELS, VIEW_PIXELS)
    r.enable_segmentation_rendering()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.5
    seen: set[int] = set()
    looks = [(a, 0.0) for a in (0.0, 90.0, 180.0, 270.0)] + [(0.0, -89.9), (0.0, 89.9)]
    for x, y in spots:
        for z in VIEW_HEIGHTS:
            for azimuth, elevation in looks:
                cam.azimuth, cam.elevation = azimuth, elevation
                # MuJoCo's camera stands `distance` back from what it looks at
                a, e = np.radians(azimuth), np.radians(elevation)
                ahead = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
                cam.lookat[:] = np.array([x, y, z]) + cam.distance * ahead
                r.update_scene(d, cam)
                seg = r.render()
                ids = np.unique(seg[seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), 0])
                seen.update(int(i) for i in ids)
    r.close()
    m.vis.global_.fovy = fov
    print(f"looked from {len(spots)} spots: {len(seen)} geoms seen")
    return seen


def export(out: Path, furniture_budget: int, robot_budget: int):
    m, d, r = settled_house()
    GT = mujoco.mjtGeom
    flexbody = set()
    for k in range(m.nflex):
        a, n = m.flex_vertadr[k], m.flex_vertnum[k]
        flexbody.update(m.flex_vertbodyid[a:a + n].tolist())
    pelvis = r.pelvis
    shown = [g for g in stream._visible(m) if m.geom_bodyid[g] not in flexbody
             and not body_name(m, m.geom_bodyid[g]).startswith(SKIP_BODIES)]
    is_robot = {g: m.body_rootid[m.geom_bodyid[g]] == pelvis for g in shown}
    names = {g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in shown}
    walls, blockers, raised = plan(m, d, shown, names, is_robot)
    seen = seen_geoms(m, d, walls, blockers)
    hidden = [g for g in shown if not is_robot[g] and m.geom_type[g] == GT.mjGEOM_MESH and g not in seen]
    print(f"never seen: {len(hidden)} meshes, {sum(int(m.mesh_facenum[m.geom_dataid[g]]) for g in hidden)} raw triangles")
    shown = [g for g in shown if g not in set(hidden)]
    parts = {}
    for g in shown:
        if m.geom_type[g] == GT.mjGEOM_MESH:
            parts[m.geom_bodyid[g]] = parts.get(m.geom_bodyid[g], 0) + 1

    # how many triangles each mesh can keep
    unique: dict[tuple[int, bool], tuple] = {}
    instances: dict[tuple[int, bool], int] = {}
    for g in shown:
        if m.geom_type[g] != GT.mjGEOM_MESH:
            continue
        mid = int(m.geom_dataid[g])
        key = (mid, bool(is_robot[g]))
        v, f = mesh_arrays(m, mid)
        instances[key] = instances.get(key, 0) + 1
        unique[key] = (len(f), float(np.linalg.norm(v.max(axis=0) - v.min(axis=0))), parts.get(m.geom_bodyid[g], 1) > 1)
    static_counts = [(unique[k][0], unique[k][1]) for k in unique if not k[1] for _ in range(instances[k])]
    robot_counts = [(unique[k][0], unique[k][2]) for k in unique if k[1] for _ in range(instances[k])]
    static_density = fit_density(static_counts, furniture_budget, furniture_faces)
    robot_density = fit_density(robot_counts, robot_budget, robot_faces)
    print(f"raw: furniture {sum(c[0] for c in static_counts)} triangles, robot {sum(c[0] for c in robot_counts)}; density {static_density:.1f} / {robot_density:.1f}")

    t0 = time.time()
    cache: dict[tuple[int, bool], tuple] = {}
    for key, (n, diagonal, layered) in unique.items():
        v, f = mesh_arrays(m, key[0])
        if key[1]:
            keep = robot_faces(n, layered, robot_density)
        else:
            keep = furniture_faces(n, diagonal, static_density)
            v, f = stream.thin_mesh(v, f, WELD_M)     # SimReady's meshes come as loose triangles, every edge a border the decimator won't touch
        cache[key] = fine(v, f, keep)
    print(f"decimated {len(cache)} meshes in {time.time() - t0:.0f} s")

    # colours become materials: the same colour within COLOUR_MERGE is one group. Largest first, so a small part joins the big one it nearly matches
    palette: list[tuple[np.ndarray, Bucket]] = []
    robot_palette: dict[tuple, Bucket] = {}
    floor_rgba = None

    def geom_tris(g) -> int:
        return cache[(int(m.geom_dataid[g]), bool(is_robot[g]))][2].shape[0] if m.geom_type[g] == GT.mjGEOM_MESH else 12

    wall_bucket = Bucket("wall", "wall", [0.92, 0.91, 0.88, 1], 0.95, 0.0)
    props: dict[str, Bucket] = {}

    def bucket_for(g) -> Bucket:
        rgba = stream._colour(m, g).astype(float)
        rough, metal = surface(m, g)
        if names[g].startswith("wall_"):
            return wall_bucket
        moving = prop_name(body_name(m, m.geom_bodyid[g]))
        if moving:
            if moving not in props:
                props[moving] = Bucket(moving, "prop", rgba, rough, metal)
            return props[moving]
        if is_robot[g]:
            key = tuple(np.round(rgba, 2).tolist())
            if key not in robot_palette:
                robot_palette[key] = Bucket(f"robot{len(robot_palette)}", "robot", rgba, 0.42, 0.25)      # xr.html's robot, which was judged by eye
            return robot_palette[key]
        mid = m.geom_matid[g]
        material = MATERIALS.get(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, int(mid)) if mid >= 0 else "")
        for colour, b in palette:
            if rgba[3] == b.rgba[3] and (metal > 0.5) == (b.metallic > 0.5) and b.material == material and np.linalg.norm(colour[:3] - rgba[:3]) < COLOUR_MERGE:
                return b
        b = Bucket(f"c{len(palette)}", "static", rgba, rough, metal, material)
        palette.append((rgba, b))
        return b

    extra = []
    frame = Bucket("window_frame", "static", [0.93, 0.93, 0.91, 1], 0.5, 0.0, "ceramic")
    ledge = Bucket("window_sill", "static", [0.90, 0.89, 0.86, 1], 0.5, 0.0, "ceramic")
    panes = Bucket("glass", "glass", [0.85, 0.92, 0.95, 0.14], 0.05, 0.0)
    skirt = Bucket("skirting", "static", [0.91, 0.90, 0.87, 1], 0.6, 0.0, "plastic")
    cushion = Bucket("cushions", "static", [0.56, 0.36, 0.26, 1], 0.95, 0.0, "fabric")
    # A shelf under the air fryer, which the sim stands at 1.25 m on nothing
    shelf = Bucket("shelf", "static", [0.34, 0.24, 0.16, 1], 0.5, 0.0, "wood")
    sv, sn, sf = box_between((4.15, 6.56, 1.21), (4.72, 6.98, 1.25))
    shelf.add(rk(sv), rk(sn), sf)
    rug = Bucket("rug-living", "static", [0.58, 0.32, 0.20, 1], 0.95, 0.0, "rug")
    rug2 = Bucket("rug-bedroom", "static", [0.36, 0.44, 0.50, 1], 0.95, 0.0, "rug")
    art = Bucket("pictures", "static", [0.7, 0.7, 0.7, 1], 0.6, 0.0, "art")
    picture_frames = Bucket("picture_frames", "static", [0.13, 0.11, 0.10, 1], 0.5, 0.0, "wood")
    linen = Bucket("curtains", "static", [0.80, 0.76, 0.68, 1], 0.95, 0.0, "fabric")
    curtain_rail = Bucket("curtain_rails", "static", [0.2, 0.2, 0.21, 1], 0.4, 1.0, "metal")
    dressing(rug, rug2, art, picture_frames, linen, curtain_rail)
    casing = Bucket("door_frames", "static", [0.93, 0.92, 0.89, 1], 0.5, 0.0, "plastic")
    door_casing(casing, 1, A.L.bath_x, *A.L.bath_door_y, 2.0)          # bathroom
    door_casing(casing, 0, A.L.bed_wall_y, *A.L.bed_door_x, 2.0)       # bedroom
    units = Bucket("wall_units", "static", [0.90, 0.90, 0.87, 1], 0.5, 0.0, "plastic")
    unit_top = Bucket("wall_unit_top", "static", [0.46, 0.33, 0.22, 1], 0.5, 0.0, "wood")
    kitchen_cabinets(units, unit_top)
    accent = Bucket("accent_wall", "wall", [0.48, 0.56, 0.50, 1], 0.9, 0.0, "paint")
    splash = Bucket("splashback", "static", [0.88, 0.89, 0.87, 1], 0.2, 0.0, "metro")
    wainscot = Bucket("wainscot", "static", [0.82, 0.86, 0.87, 1], 0.2, 0.0, "metro")
    wall_finish(accent, splash, wainscot)
    for g in sorted(shown, key=lambda g: -geom_tris(g)):
        name, kind = names[g], int(m.geom_type[g])
        if name == "pillow":     # a physics box at the foot of the bed for the robot to reach. Drawn below: a pillow, where a pillow goes
            continue
        if kind == GT.mjGEOM_PLANE:      # the infinite floor: replaced below by rectangles that leave out the bathroom's tiles
            floor_rgba = stream._colour(m, g).astype(float)
            continue
        if name == "bath_floor":
            extra.append(("tile", g))
            continue
        pos, mat = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()
        if kind == GT.mjGEOM_MESH:
            v, n, f = cache[(int(m.geom_dataid[g]), bool(is_robot[g]))]
        else:
            made = primitive(kind, m.geom_size[g])
            if made is None:
                continue
            v, n, f = made
        p = world_points(v, pos, mat)
        if name.startswith("wall_") and "lintel" not in name:
            wlo, whi = p.min(axis=0), p.max(axis=0)
            walong = 0 if whi[0] - wlo[0] > whi[1] - wlo[1] else 1
            skirting(wlo, whi, walong, skirt, (0, A.L.room[0]), (0, A.L.room[1]))
        if name == "dining_table_legs":
            table_legs(p.min(axis=0), p.max(axis=0), bucket_for(g))
            continue
        if name.startswith("couch_pillow"):
            # a cushion, not a physics box
            cv, cn, cf = pillow_mesh(half=(0.22, 0.2, 0.09))
            lean = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)     # upright, facing into the room
            tilt = np.array([[1, 0, 0], [0, np.cos(0.25), -np.sin(0.25)], [0, np.sin(0.25), np.cos(0.25)]])
            R = tilt @ lean
            cushion.add(rk(cv @ R.T + pos), rk(cn @ R.T), cf)
            continue
        cuts = next(([w for w in WINDOWS[k]] for k in WINDOWS if name.startswith(k + "_") or name == k), None)
        if cuts and "lintel" not in name:
            lo, hi = p.min(axis=0), p.max(axis=0)
            along = 0 if hi[0] - lo[0] > hi[1] - lo[1] else 1
            cuts = [c for c in cuts if lo[along] <= c[0] and c[1] <= hi[along]]
            if cuts:
                for p0, p1 in wall_pieces(lo, hi, along, cuts):
                    pv, pn, pf = box_between(p0, p1)
                    wall_bucket.add(rk(pv), rk(pn), pf)
                for a, b, sill, head in cuts:
                    window_parts(lo, hi, along, a, b, sill, head, frame, panes, ledge)
                continue
        bucket_for(g).add(rk(p), rk(world_normals(n, mat)), f)

    W, H = A.L.room
    bx, by = A.L.bath_x, A.L.bed_wall_y
    floor = Bucket("floor", "floor", floor_rgba if floor_rgba is not None else [0.6, 0.48, 0.37, 1], 0.55, 0.0)
    for x0, x1, y0, y1 in rectangles_without(0, W, 0, H, 0, bx, 0, by):
        v, n, f = quad((x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0), (0, 0, 1))
        floor.add(rk(v), rk(n), f)
    tile = Bucket("tile", "tile", stream._colour(m, extra[0][1]).astype(float) if extra else [0.86, 0.88, 0.9, 1], 0.35, 0.0)
    v, n, f = quad((0, 0, 0), (bx, 0, 0), (bx, by, 0), (0, by, 0), (0, 0, 1))
    tile.add(rk(v), rk(n), f)
    # A plain ceiling on the walls, with the stairwell left open: a head on the landing is 1.2 m above it. It has a top side, for the same head.
    ceiling = Bucket("ceiling", "ceiling", [0.95, 0.94, 0.91, 1], 0.9, 0.0)
    roof = rectangles_without(-A.WALL_T, W + A.WALL_T, -A.WALL_T, H + A.WALL_T, house.STAIR_X[0], house.STAIR_X[1], house.STAIR_Y, house.STAIR_Y + house.STEP_RUN * house.STEPS + 0.9)
    for x0, x1, y0, y1 in roof:
        z = A.WALL_H
        v, n, f = quad((x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z), (0, 0, -1))
        ceiling.add(rk(v), rk(n), f)
        v, n, f = quad((x0, y0, z + 0.002), (x1, y0, z + 0.002), (x1, y1, z + 0.002), (x0, y1, z + 0.002), (0, 0, 1))
        ceiling.add(rk(v), rk(n), f)
    # The stairwell: a shaft up to a cap where the next floor would be, painted like the walls. Left open, the sky lit the wall beside the stairs to white and leaked into the kitchen.
    sx0, sx1 = house.STAIR_X
    sy0, sy1 = house.STAIR_Y, house.STAIR_Y + house.STEP_RUN * house.STEPS + 0.9
    top = A.WALL_H + SHAFT_H
    for lo, hi in (((sx0 - 0.1, sy0 - 0.1, A.WALL_H), (sx0, sy1 + 0.1, top)), ((sx1, sy0 - 0.1, A.WALL_H), (sx1 + 0.1, sy1 + 0.1, top)),
                   ((sx0, sy0 - 0.1, A.WALL_H), (sx1, sy0, top)), ((sx0, sy1, A.WALL_H), (sx1, sy1 + 0.1, top))):
        v, n, f = box_between(lo, hi)
        wall_bucket.add(rk(v), rk(n), f)
    v, n, f = quad((sx0, sy0, top), (sx0, sy1, top), (sx1, sy1, top), (sx1, sy0, top), (0, 0, -1))
    ceiling.add(rk(v), rk(n), f)
    # The draped sheet, smoothed: MuJoCo's 21 cm cloth grid is physics, and up close its corners read as torn paper.
    sheet = Bucket("sheet", "prop", [0.96, 0.96, 0.98, 1], 0.9, 0.0, "fabric")
    for k in range(m.nflex):
        if m.flex_dim[k] != 2:
            continue
        a, count = m.flex_vertadr[k], m.flex_vertnum[k]
        tri = (m.flex_elem[m.flex_elemdataadr[k]:m.flex_elemdataadr[k] + 3 * m.flex_elemnum[k]]).reshape(-1, 3).astype(np.int64)
        p, tri = smooth_cloth(d.flexvert_xpos[a:a + count].astype(np.float64), tri)
        pts, normals, faces = stream.crease_normals(p, tri, 180.0)      # no hard edges, and both sides: a thin thing seen from under as well
        sheet.add(rk(pts), rk(normals), faces)
        sheet.add(rk(pts), -rk(normals), faces[:, ::-1])
    pillow = Bucket("pillow", "prop", [0.97, 0.97, 0.99, 1], 0.9, 0.0, "fabric")
    cx, cy = A.L.bed_center
    for side in (-0.42, 0.42):
        v, n, f = pillow_mesh()
        at = np.array([cx + side, cy + A.L.bed_size[1] / 2 - 0.34, house.LAYOUT.mattress_top + 0.095])
        pillow.add(rk(v + at), rk(n), f)

    buckets = [b for _, b in palette if b.count] + [b for b in robot_palette.values()] + [wall_bucket, floor, tile, ceiling, pillow, frame, ledge, panes, skirt, cushion, shelf, rug, rug2, art, picture_frames, linen, curtain_rail, casing, units, unit_top, accent, splash, wainscot] + list(props.values()) + ([sheet] if sheet.count else [])
    outside(buckets)
    groups, blobs = [], []
    total = 0
    bounds_lo, bounds_hi = np.full(3, np.inf), np.full(3, -np.inf)
    for b in buckets:
        v, n, f = b.arrays()
        if not (np.isfinite(v).all() and np.isfinite(n).all()) or f.max() >= len(v):
            raise SystemExit(f"bad geometry in group {b.name}")
        total += len(f)
        bounds_lo, bounds_hi = np.minimum(bounds_lo, v.min(axis=0)), np.maximum(bounds_hi, v.max(axis=0))
        groups.append({"name": b.name, "kind": b.kind, "rgba": [round(float(c), 4) for c in b.rgba], "roughness": round(b.roughness, 3), "metallic": round(b.metallic, 3),
                       "vertices": int(len(v)), "triangles": int(len(f)), "lo": np.round(v.min(axis=0), 4).tolist(), "hi": np.round(v.max(axis=0), 4).tolist()})
        if b.material:
            groups[-1]["material"] = b.material
        blobs.append((v, n, f))
    robot_tris = sum(g["triangles"] for g in groups if g["kind"] == "robot")
    header = {
        "version": VERSION,
        "note": "The simulator's apartment. Coordinates: metres, x east, y up, z = -north. Plans in MuJoCo's: [x0, x1, y0, y1] with y north.",
        "groups": groups,
        "triangles": total,
        "robotTriangles": robot_tris,
        "wallHeight": A.WALL_H,
        "rooms": [{"name": n, "x0": x0, "x1": x1, "y0": y0, "y1": y1} for n, x0, x1, y0, y1 in ROOM_RECTS],
        "places": [{"id": i, "title": t, "x": x, "y": y, "yaw": round(float(yaw), 4)} for i, t, x, y, yaw in PLACES],
        "lamps": [{"room": n, "x": x, "y": y} for n, x, y in LAMPS] + [{"room": "stairs", "x": 8.95, "y": 4.6, "z": round(A.WALL_H + SHAFT_H, 3)}],
        "walls": walls,
        "blockers": blockers,
        "raised": raised,
        "footprint": [-A.WALL_T, W + A.WALL_T, -A.WALL_T, H + A.WALL_T],
        "start": "hall",
        "sun": {"azimuth_deg": 215, "elevation_deg": 34},
    }
    write(out, header, blobs)
    size = out.stat().st_size
    print(f"{out}: {size / 1e6:.1f} MB, {total} triangles (robot {robot_tris}), {len(groups)} groups = draw calls; "
          f"bounds {np.round(bounds_lo, 2).tolist()} to {np.round(bounds_hi, 2).tolist()}; {len(walls)} walls, {len(blockers)} blockers, {len(raised)} raised")
    if not (-0.51 <= bounds_lo[1] and bounds_hi[1] < 40.0):
        raise SystemExit("A floor that isn't at 0, or something flying: the axes are wrong.")


def write(out: Path, header: dict, blobs: list):
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as fh:
        fh.write(b"G1HS" + struct.pack("<II", VERSION, len(text)) + text)
        for v, n, f in blobs:
            fh.write(v.astype("<f4").tobytes())
            fh.write(n.astype("<f4").tobytes())
            fh.write(f.astype("<u4").tobytes())
    tmp.replace(out)


# ---- The house as physics, for the robot on the headset: the same model and engine as avp/native's G1 Sim, with the apartment round it.

ROBOT_DIR = HERE / "G1House/Generated/Robot"
ROBOT_START = (3.3, 0.9, np.pi / 2)         # apartment.Layout.start: the hall, facing north
LIVE_ROBOT_TRIANGLES = 120_000              # the arms are at arm's length here: more than the statue


def robot_spec() -> mujoco.MjSpec:
    spec = G1M.g1_spec()
    dex5.graft(spec, "g1")
    house.ROOMS = ALL_ROOMS
    built = house.build_spec(spec)
    for b in list(built.bodies):
        if b.name.startswith("dirt"):       # free bodies nobody touches: contacts every step for nothing
            built.delete(b)
    return built


def robot_physics() -> mujoco.MjModel:
    """No visual geoms, and each collision mesh only its convex hull: what the collision code uses anyway (avp/native/tools/export_assets.py), 166 MB less most of it."""
    from export_assets import hull_vertices
    first = robot_spec()
    first.compiler.discardvisual = True
    m0 = first.compile()
    spec = robot_spec()
    spec.compiler.discardvisual = True
    for mesh in spec.meshes:
        i = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_MESH, mesh.name)
        if i < 0 or m0.mesh_graphadr[i] < 0:
            continue
        mesh.uservert = hull_vertices(m0, i).flatten().tolist()
        mesh.file = ""
        mesh.scale = [1, 1, 1]
        mesh.maxhullvert = -1
    return spec.compile()


def robot_render(full: mujoco.MjModel, physics: mujoco.MjModel, budget: int) -> tuple[dict, list]:
    """Each moving body's look, in its own frame, for moving as a whole. One group per body and colour: a group is a draw call."""
    GT = mujoco.mjtGeom
    pelvis = full.body("pelvis").id
    flexbody = set()
    for k in range(full.nflex):
        a, n = full.flex_vertadr[k], full.flex_vertnum[k]
        flexbody.update(full.flex_vertbodyid[a:a + n].tolist())
    shown = []
    for g in stream._visible(full):
        b = int(full.geom_bodyid[g])
        name = body_name(full, b)
        if b in flexbody or name.startswith(SKIP_BODIES) or name == "pillow":
            continue
        if full.body_rootid[b] == pelvis or prop_name(name):
            shown.append(g)
    parts: dict[int, int] = {}
    for g in shown:
        if full.geom_type[g] == GT.mjGEOM_MESH:
            parts[int(full.geom_bodyid[g])] = parts.get(int(full.geom_bodyid[g]), 0) + 1
    counts = [(int(full.mesh_facenum[full.geom_dataid[g]]), parts[int(full.geom_bodyid[g])] > 1) for g in shown if full.geom_type[g] == GT.mjGEOM_MESH]
    density = fit_density(counts, budget, robot_faces)
    buckets: dict[tuple, Bucket] = {}
    bodies: dict[str, int] = {}
    for g in shown:
        b = int(full.geom_bodyid[g])
        name = body_name(full, b)
        pid = mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_BODY, name)
        if pid < 0:
            raise SystemExit(f"{name} isn't in the physics model")
        if full.geom_type[g] == GT.mjGEOM_MESH:
            v, f = mesh_arrays(full, int(full.geom_dataid[g]))
            keep = robot_faces(len(f), parts[b] > 1, density)
            if full.body_rootid[b] != pelvis:
                v, f = stream.thin_mesh(v, f, WELD_M)
            v, n, f = fine(v, f, keep)
        else:
            made = primitive(int(full.geom_type[g]), full.geom_size[g])
            if made is None:
                continue
            v, n, f = made
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, full.geom_quat[g])
        R = R.reshape(3, 3)
        rgba = stream._colour(full, g).astype(float)
        robot = full.body_rootid[b] == pelvis
        key = (pid, tuple(np.round(rgba, 2).tolist()))
        if key not in buckets:
            buckets[key] = Bucket(f"{name}:{len(buckets)}", "robot" if robot else "prop", rgba, 0.42 if robot else 0.7, 0.25 if robot else 0.0)
            buckets[key].body = pid
        buckets[key].add(v @ R.T + full.geom_pos[g], n @ R.T, f)
        bodies[name] = pid
    # the pillow: the physics' box, drawn as a pillow its size
    pid = physics.body("pillow").id
    v, n, f = pillow_mesh(tuple(house.TOOLS["pillow"]))
    bucket = Bucket("pillow", "prop", [0.97, 0.97, 0.99, 1], 0.9, 0.0)
    bucket.body = pid
    bucket.add(v, n, f)
    buckets[(pid, "pillow")] = bucket
    groups, blobs = [], []
    for b in buckets.values():
        v, n, f = b.arrays()
        groups.append({"name": b.name, "kind": b.kind, "body": b.body, "rgba": [round(float(c), 4) for c in b.rgba], "roughness": b.roughness, "metallic": b.metallic,
                       "vertices": int(len(v)), "triangles": int(len(f)), "lo": np.round(v.min(axis=0), 4).tolist(), "hi": np.round(v.max(axis=0), 4).tolist()})
        blobs.append((v, n, f))
    total = sum(g["triangles"] for g in groups)
    header = {"version": VERSION, "groups": groups, "triangles": total, "robotTriangles": sum(g["triangles"] for g in groups if g["kind"] == "robot"), "wallHeight": A.WALL_H,
              "rooms": [], "places": [], "lamps": [], "walls": [], "blockers": [], "raised": [], "footprint": [0, 0, 0, 0], "start": ""}
    return header, blobs


def export_robot(out_dir: Path, robot_budget: int):
    import walk as W
    t0 = time.time()
    physics = robot_physics()
    full = robot_spec().compile()
    if physics.nbody != full.nbody or physics.nq != full.nq or physics.nv != full.nv:
        raise SystemExit(f"discarding the visuals changed the model: {physics.nbody}/{physics.nq} vs {full.nbody}/{full.nq}")
    worst = float(np.abs(physics.body_mass - full.body_mass).max())
    if worst > 1e-4:        # 1.6 mg, measured: a static SimReady part whose hull rounds a little differently
        raise SystemExit(f"body masses differ by {worst} kg")
    out_dir.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(physics, str(out_dir / "house.mjb"))
    print(f"house.mjb {(out_dir / 'house.mjb').stat().st_size / 1e6:.1f} MB: nq {physics.nq}, {physics.ngeom} geoms, {physics.neq} equalities, dt {physics.opt.timestep}; {time.time() - t0:.0f} s")

    d = mujoco.MjData(physics)
    r = G1M.G1(physics, hand_joints=dex5.JOINTS)
    mujoco.mj_forward(physics, d)
    # which flex vertex sits where on the sheet's grid: the app draws it as a surface
    f = mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_FLEX, "sheet")
    a, n = physics.flex_vertadr[f], physics.flex_vertnum[f]
    rest = d.flexvert_xpos[a:a + n].copy()
    nx, ny = house.LAYOUT.sheet_count
    if n != nx * ny:
        raise SystemExit(f"{n} sheet vertices on a {nx} x {ny} grid")
    order = np.lexsort((rest[:, 1], rest[:, 0]))       # x, then y: grid[i * ny + j] is flex vertex k
    if np.abs(rest[order].reshape(nx, ny, 3)[:, :, 0].std(axis=1)).max() > 1e-6 or np.abs(rest[order].reshape(nx, ny, 3)[:, :, 1].std(axis=0)).max() > 1e-6:
        raise SystemExit("the sheet isn't a regular grid in x and y")
    bodies_of_sheet = [mujoco.mj_id2name(physics, mujoco.mjtObj.mjOBJ_BODY, int(physics.flex_vertbodyid[a + k])) for k in range(n)]
    if bodies_of_sheet != [f"sheet_{k}" for k in range(n)]:
        raise SystemExit("flex vertices aren't numbered as their bodies: Pinch's equalities would hold the wrong ones")

    r.place(d, *ROBOT_START)
    d.qpos[r.qadr] = r.default
    mujoco.mj_forward(physics, d)
    dec = int(round(r.step_dt / physics.opt.timestep))
    for _ in range(int(SETTLE_S / r.step_dt)):
        r.policy_step(d)
        for _ in range(dec):
            r.apply_pd(d)
            mujoco.mj_step(physics, d)
    (out_dir / "settled.bin").write_bytes(d.qpos.astype("<f8").tobytes())
    print(f"settled {SETTLE_S} s: base {np.round(d.qpos[r.root_q:r.root_q + 3], 3).tolist()}, {d.ncon} contacts")

    clear = W.Clearance(physics, d)
    grid = np.clip(np.round(clear.grid * 1000), 0, 65535).astype("<u2")
    with (out_dir / "clearance.bin").open("wb") as fh:
        fh.write(struct.pack("<dddII", float(clear.lo[0]), float(clear.lo[1]), W.CELL, grid.shape[0], grid.shape[1]))
        fh.write(grid.tobytes())
    print(f"clearance {grid.shape}, at the start {clear.at(np.array(ROBOT_START[:2])):.2f} m")

    L = house.LAYOUT
    bx, by = L.basket
    kx, ky = L.counter
    meta = {
        "sheetGrid": {"nx": nx, "ny": ny, "order": order.tolist()},
        "start": {"x": ROBOT_START[0], "y": ROBOT_START[1], "yaw": ROBOT_START[2]},
        "tools": {k: list(v) for k, v in house.TOOLS.items()},
        "crumbs": sum(1 for b in range(physics.nbody) if body_name(physics, b).startswith("crumb")),
        # places the chores are checked against, in MuJoCo's x, y
        "bed": [L.bed_center[0] - L.bed_size[0] / 2, L.bed_center[0] + L.bed_size[0] / 2, L.bed_center[1] - L.bed_size[1] / 2, L.bed_center[1] + L.bed_size[1] / 2],
        "basket": [bx - 0.25, bx + 0.25, by - 0.18, by + 0.18],
        "counter": [kx - L.counter_size[0] / 2 - 0.1, kx + L.counter_size[0] / 2 + 0.7, ky - L.counter_size[1] / 2, ky + L.counter_size[1] / 2],
        "counterTop": L.counter_top,
        "stairs": [house.STAIR_X[0], house.STAIR_X[1], house.STAIR_Y, house.STAIR_Y + house.STEP_RUN * house.STEPS],
        "stations": {k: {"x": s.x, "y": s.y, "yaw": float(s.yaw), "what": s.what} for k, s in house.STATIONS.items()},
    }
    (out_dir / "robot_meta.json").write_text(json.dumps(meta))
    header, blobs = robot_render(full, physics, robot_budget)
    write(out_dir / "robot_render.g1h", header, blobs)
    print(f"robot_render.g1h {(out_dir / 'robot_render.g1h').stat().st_size / 1e6:.1f} MB: {header['triangles']} triangles (robot {header['robotTriangles']}), {len(header['groups'])} groups")
    assets = ROOT / "avp/native/G1Assets"
    for name in ("policy_balance.bin", "policy_walk.bin", "LICENSES-assets.txt"):
        if not (assets / name).exists():
            raise SystemExit(f"{assets / name} is missing: run avp/native/tools/export_assets.py")
        (out_dir / name).write_bytes((assets / name).read_bytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--furniture-triangles", type=int, default=260_000, help="everything but the robot")
    ap.add_argument("--robot-triangles", type=int, default=90_000, help="the raw robot is about 600k, the browser's 171k")
    ap.add_argument("--no-robot", action="store_true", help="only the static house")
    ap.add_argument("--only-robot", action="store_true", help="only the live robot's assets")
    args = ap.parse_args()
    if not args.only_robot:
        export(args.out, args.furniture_triangles, args.robot_triangles)
    if not args.no_robot:
        export_robot(ROBOT_DIR, LIVE_ROBOT_TRIANGLES)


if __name__ == "__main__":
    main()
