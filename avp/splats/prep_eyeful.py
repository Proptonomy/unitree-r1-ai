"""A public Eyeful Tower scene (Meta's VR-NeRF captures, MIT licence since 2026-03-11) -> a Brush training set and a scan folder for the world builder.

    PY=sim/household/.venv/bin/python
    $PY avp/splats/prep_eyeful.py SRC OUT [--images images_4] [--init-voxel 0.015] [--samples 3000000]

SRC is one scene as published at s3://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15/EyefulTower/<scene>/ (fetch_public.py fetches the parts used):
`colmap/sparse/0` and `colmap/<images>` (undistorted pinhole), `splits.json`, and the scene's textured `mesh.obj` + `mesh.jpg`.
Eyeful's world frame is metric, right-handed, y up, y = 0 the floor, and the COLMAP export and the mesh share it. Everything written here is in
MuJoCo's frame instead (z up, floor at z = 0), shifted so the scene sits at positive x, y (tools/scan_scene/build_scene.py indexes from 0):

    OUT/transform.json          mj_from_eyeful (4x4) and how the floor was found
    OUT/images/, transforms.json, transforms_val.json, init.ply     Brush's set: nerfstudio cameras; the held-out photos are splits.json's test list
    OUT/robot/points.ply, trajectory.json, summary.json             the mesh as coloured points, as a Proptonomy Scan's robot/ folder: build_scene.py's input

init.ply is the mesh's surface, thinned to a voxel, as small Gaussians: the trainer starts on the true surfaces, which is the cheapest way to keep
it from inventing geometry between the capture positions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from prep_scan import isotropic_sigma, voxel_thin, write_gaussians

Image.MAX_IMAGE_PIXELS = None
MJ_FROM_YUP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)    # (x, y, z) y-up -> (x, -z, y) z-up, a rotation
GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])
MARGIN = 0.4    # m between the scene and x = 0, y = 0


# -- COLMAP binary ------------------------------------------------------------------------------------------------------
def read_cameras(p: Path) -> dict:
    nparams = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}
    out = {}
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            prm = struct.unpack("<%dd" % nparams[model], f.read(8 * nparams[model]))
            if model == 0:      # SIMPLE_PINHOLE
                fx = fy = prm[0]
                cx, cy = prm[1:3]
            elif model == 1:    # PINHOLE
                fx, fy, cx, cy = prm
            else:
                raise SystemExit(f"camera model {model} isn't pinhole: use the undistorted export")
            out[cid] = dict(w=w, h=h, fx=fx, fy=fy, cx=cx, cy=cy)
    return out


def _rot(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y], [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_images(p: Path) -> list[dict]:
    out = []
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            (npts,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * npts, 1)
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3] = _rot((qw, qx, qy, qz)), (tx, ty, tz)
            out.append(dict(name=name.decode(), cam=cid, c2w=np.linalg.inv(w2c)))
    return out


# -- the mesh -------------------------------------------------------------------------------------------------------------
def read_obj(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Positions, texture coordinates, and per triangle the position and uv indices. Metashape writes `f a/ta b/tb c/tc`."""
    V, T, F = [], [], []
    with open(p, "r") as f:
        for line in f:
            if line.startswith("v "):
                V.append(line[2:])
            elif line.startswith("vt "):
                T.append(line[3:])
            elif line.startswith("f "):
                F.append(line[2:])
    v = np.array(" ".join(V).split(), np.float64).reshape(len(V), -1)[:, :3]        # Metashape adds the vertex colour: x y z r g b
    t = np.array(" ".join(T).split(), np.float64).reshape(-1, 2) if T else np.zeros((0, 2))
    fa = np.array(re.split(r"[ /\n]+", " ".join(F).strip()), np.int64)
    per = len(fa) // len(F)
    if per == 9:        # a/ta/na
        fa = fa.reshape(-1, 9) - 1
        return v, t, fa[:, 0::3], fa[:, 1::3]
    if per == 6:
        fa = fa.reshape(-1, 6) - 1
        return v, t, fa[:, 0::2], fa[:, 1::2]
    if per == 3:
        fa = fa.reshape(-1, 3) - 1
        return v, t, fa, fa
    raise SystemExit(f"faces with {per} numbers each: only triangles with or without uv")


def sample_mesh(v: np.ndarray, t: np.ndarray, f: np.ndarray, ft: np.ndarray, tex: np.ndarray | None, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """n points on the surface, area-weighted, coloured from the texture."""
    rng = np.random.default_rng(seed)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tri = rng.choice(len(f), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
    P = w0[:, None] * a[tri] + w1[:, None] * b[tri] + w2[:, None] * c[tri]
    if tex is None or len(t) == 0:
        return P, np.full((n, 3), 0.7, np.float32)
    uv = w0[:, None] * t[ft[tri, 0]] + w1[:, None] * t[ft[tri, 1]] + w2[:, None] * t[ft[tri, 2]]
    h, w = tex.shape[:2]
    px = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
    py = np.clip((1 - uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
    return P, tex[py, px].astype(np.float32) / 255.0


def write_points(path: Path, P: np.ndarray, C: np.ndarray) -> None:
    a = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a["x"], a["y"], a["z"] = P.T
    rgb = np.clip(C * 255 + 0.5, 0, 255).astype(np.uint8)
    a["red"], a["green"], a["blue"] = rgb.T
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(P)).encode())
        a.tofile(f)


def floor_and_ceiling(P: np.ndarray) -> tuple[float, float]:
    """The densest 1 cm layer near z = 0 is the floor; the densest one above 2 m the ceiling (if there's none, 2.7 m)."""
    def densest(lo, hi):
        sel = P[(P[:, 2] > lo) & (P[:, 2] < hi), 2]
        if len(sel) < 1000:
            return None
        h, e = np.histogram(sel, bins=np.arange(lo, hi + 0.01, 0.01))
        return float(e[h.argmax()] + 0.005)
    return densest(-0.25, 0.25) or 0.0, densest(2.0, 4.5) or 2.7


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--images", default="images_4", help="which of colmap/images_N to train on")
    ap.add_argument("--init-voxel", type=float, default=0.015, help="m: the init cloud's voxel")
    ap.add_argument("--samples", type=int, default=3_000_000, help="points sampled on the mesh")
    ap.add_argument("--clip", type=float, default=0.5, help="percent of mesh points ignored at each end when placing the scene (what's seen through a window)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    v, t, f, ft = read_obj(a.src / "mesh.obj")
    tex = np.asarray(Image.open(a.src / "mesh.jpg").convert("RGB")) if (a.src / "mesh.jpg").exists() else None
    print(f"mesh: {len(v)} vertices, {len(f)} triangles, texture {None if tex is None else tex.shape[:2]}")
    P, C = sample_mesh(v, t, f, ft, tex, a.samples)
    P = P @ MJ_FROM_YUP[:3, :3].T
    floor, ceiling = floor_and_ceiling(P)
    lo = np.percentile(P[:, :2], a.clip, axis=0)
    M = np.eye(4)
    M[:3, 3] = (MARGIN - lo[0], MARGIN - lo[1], -floor)
    M = M @ MJ_FROM_YUP
    P = P + M[:3, 3]
    hi = np.percentile(P[:, :2], 100 - a.clip, axis=0)
    keep = (P[:, 0] > 0.05) & (P[:, 1] > 0.05) & (P[:, 0] < hi[0] + MARGIN) & (P[:, 1] < hi[1] + MARGIN)
    P, C = P[keep], C[keep]
    print(f"floor found at {floor * 100:+.1f} cm in Eyeful's frame, moved to z = 0; ceiling {ceiling - floor:.2f} m; extent {hi[0] + MARGIN:.2f} x {hi[1] + MARGIN:.2f} m")
    json.dump({"mj_from_eyeful": M.tolist(), "floor_eyeful_y": floor, "ceiling_m": ceiling - floor, "source": str(a.src.name)}, open(a.out / "transform.json", "w"), indent=1)

    # the world builder's scan folder
    rob = a.out / "robot"
    rob.mkdir(exist_ok=True)
    write_points(rob / "points.ply", P.astype(np.float32), C)

    # Brush's set
    sp = a.src / "colmap/sparse/0"
    cams, ims = read_cameras(sp / "cameras.bin"), read_images(sp / "images.bin")
    test = set(json.load(open(a.src / "splits.json")).get("test", []))
    (a.out / "images").mkdir(exist_ok=True)
    train, held, traj = [], [], []
    for im in sorted(ims, key=lambda q: q["name"]):
        src_img = a.src / "colmap" / a.images / im["name"]
        if not src_img.exists():
            continue
        dst = a.out / "images" / im["name"]
        if not dst.exists():
            os.symlink(src_img.resolve(), dst)
        w, h = Image.open(src_img).size
        cam = cams[im["cam"]]
        sx, sy = w / cam["w"], h / cam["h"]
        c2w = M @ im["c2w"] @ GL_FROM_CV
        frame = dict(file_path=f"images/{im['name']}", transform_matrix=c2w.tolist(), fl_x=cam["fx"] * sx, fl_y=cam["fy"] * sy, cx=cam["cx"] * sx, cy=cam["cy"] * sy, w=w, h=h)
        stem = "/".join(im["name"].split("_")[:1]) + "/" + "_".join(im["name"].split("_")[:2])     # 40_DSC0001_0.jpg -> 40/40_DSC0001
        (held if stem in test else train).append(frame)
        traj.append({"position": c2w[:3, 3].tolist()})
    common = dict(camera_model="PINHOLE", ply_file_path="init.ply")
    json.dump(dict(common, frames=train), open(a.out / "transforms.json", "w"))
    json.dump(dict(common, frames=held), open(a.out / "transforms_val.json", "w"))
    cz = np.array([q["position"][2] for q in traj])
    print(f"{len(train)} train photos, {len(held)} held out ({a.images}, {train[0]['w']} x {train[0]['h']}); cameras at {cz.min():.2f}-{cz.max():.2f} m")

    Pi, Ci = voxel_thin(P.astype(np.float32), C, a.init_voxel)
    write_gaussians(a.out / "init.ply", Pi, Ci, isotropic_sigma(Pi, 0.002, 0.03), 0.5)
    print(len(Pi), "init Gaussians from the mesh")

    json.dump({"keyframes": traj}, open(rob / "trajectory.json", "w"))
    c = np.mean([q["position"][:2] for q in traj], axis=0)
    json.dump({"ceiling_m": round(ceiling - floor, 2), "robot_start": {"x": round(float(c[0]), 2), "y": round(float(c[1]), 2), "heading_deg": 0.0}}, open(rob / "summary.json", "w"))


if __name__ == "__main__":
    main()
