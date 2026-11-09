"""A Proptonomy Scan (Polycam raw layout + its processed `robot/` folder) -> a training set for Brush (nerfstudio format).

    sim/household/.venv/bin/python avp/splats/prep_scan.py SCAN OUT [--width 1280] [--drop-blur 8] [--holdout 23] [--voxel 0.02]
    ... --check 3     instead of writing: overlay the LiDAR points on 3 photos, to see the cameras are right before training

SCAN holds `keyframes/{cameras,images}/` and `robot/{points.ply,transform.json}`. Everything is written in the scan's map
frame (metres, z up, floor at 0, walls along x/y), the frame tools/scan_scene/build_scene.py read the simulator scene from,
so a splat trained on this needs no alignment beyond the floor (see finish_splat.py).

Cameras: ARKit's camera axes (+x right, +y up, looks down -z) are what the nerfstudio format expects, so the camera matrix
goes in as it is, left-multiplied by map_from_arkit. The init cloud is written as Gaussians, because Brush starts from what
the file says, and is also what surfels.py draws as the fallback when there is no trained splat.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

SH0 = 0.28209479177387814


def read_ply_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    props = [ln.split()[1:] for ln in raw[:end].decode("ascii", "replace").split("\n") if ln.startswith("property")]
    types = {"double": "<f8", "float": "<f4", "uchar": "u1"}
    a = np.frombuffer(raw[end:], dtype=np.dtype([(n, types[t]) for t, n in props]))
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32), np.stack([a["red"], a["green"], a["blue"]], 1).astype(np.float32) / 255.0


def voxel_thin(P: np.ndarray, C: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """One point per voxel: the mean of what fell in it."""
    key = np.floor(P / voxel).astype(np.int64)
    key -= key.min(0)
    k = key[:, 0] * (1 << 40) + key[:, 1] * (1 << 20) + key[:, 2]
    _, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    out_p = np.stack([np.bincount(inv, P[:, i]) / n for i in range(3)], 1).astype(np.float32)
    out_c = np.stack([np.bincount(inv, C[:, i]) / n for i in range(3)], 1).astype(np.float32)
    return out_p, out_c


def write_gaussians(path: Path, P: np.ndarray, C: np.ndarray, sigma: np.ndarray, opacity: float) -> None:
    """A standard 3DGS PLY of isotropic Gaussians, sh degree 0. sigma is in metres."""
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    a = np.zeros(len(P), dtype=[(n, "<f4") for n in names])
    a["x"], a["y"], a["z"] = P.T
    a["f_dc_0"], a["f_dc_1"], a["f_dc_2"] = ((C - 0.5) / SH0).T
    a["opacity"] = float(np.log(opacity / (1 - opacity)))
    log_s = np.log(sigma)
    a["scale_0"], a["scale_1"], a["scale_2"] = log_s, log_s, log_s
    a["rot_0"] = 1.0
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(P)
    head += "".join("property float %s\n" % n for n in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode())
        a.tofile(f)


def isotropic_sigma(P: np.ndarray, lo: float = 0.003, hi: float = 0.05) -> np.ndarray:
    d, _ = cKDTree(P).query(P, k=4, workers=-1)
    return np.clip(d[:, 1:].mean(1), lo, hi).astype(np.float32)


def load_cameras(scan: Path) -> list[dict]:
    T = np.array(json.load(open(scan / "robot/transform.json"))["map_from_arkit"], dtype=np.float64)
    out = []
    for f in sorted(glob.glob(str(scan / "keyframes/cameras/*.json"))):
        k = Path(f).stem
        if not (scan / "keyframes/images" / f"{k}.jpg").exists():
            continue
        j = json.load(open(f))
        M = np.eye(4)
        M[:3] = [[j[f"t_{r}{q}"] for q in range(4)] for r in range(3)]
        out.append(dict(name=k, c2w=T @ M, fx=j["fx"], fy=j["fy"], cx=j["cx"], cy=j["cy"], w=j["width"], h=j["height"], blur=j["blur_score"],
                        exposure=j["exposure_duration"], ts=j["timestamp"]))
    return out


def check_overlay(scan: Path, out: Path, cams: list[dict], n: int) -> None:
    """The photo beside the LiDAR cloud drawn through that photo's camera, and the two blended: edges must line up."""
    P, C = read_ply_points(scan / "robot/points.ply")
    out.mkdir(parents=True, exist_ok=True)
    for c in cams[len(cams) // (n + 1) :: len(cams) // (n + 1)][:n]:
        w2c = np.linalg.inv(c["c2w"])
        q = P @ w2c[:3, :3].T + w2c[:3, 3]
        keep = q[:, 2] < -0.2  # ARKit camera looks down -z
        q, col = q[keep], C[keep]
        d = -q[:, 2]
        s = 0.5  # draw at half size so the cloud closes up
        u = ((c["fx"] * q[:, 0] / d + c["cx"]) * s).astype(int)
        v = ((c["fy"] * -q[:, 1] / d + c["cy"]) * s).astype(int)
        w, h = int(c["w"] * s), int(c["h"] * s)
        inside = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
        u, v, d, col = u[inside], v[inside], d[inside], col[inside]
        order = np.argsort(-d)  # far first, near overwrites
        cloud = np.zeros((h, w, 3), np.float32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            cloud[v[order] + dy, u[order] + dx] = col[order]
        im = np.asarray(Image.open(scan / "keyframes/images" / f"{c['name']}.jpg").convert("RGB").resize((w, h)), np.float32) / 255.0
        sheet = np.concatenate([im, cloud, 0.5 * im + 0.5 * cloud], 1)
        Image.fromarray((sheet * 255).astype(np.uint8)).save(out / f"overlay_{c['name']}.jpg", quality=88)
        print("overlay", c["name"], "points in frame", int(inside.sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--drop-blur", type=float, default=8.0, help="percent of blurriest keyframes left out of training")
    ap.add_argument("--holdout", type=int, default=23, help="every nth photo is never trained on, only scored")
    ap.add_argument("--voxel", type=float, default=0.02, help="init cloud voxel, metres")
    ap.add_argument("--init-opacity", type=float, default=0.3)
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()

    cams = load_cameras(a.scan)
    print(len(cams), "cameras")
    if a.check:
        check_overlay(a.scan, a.out, cams, a.check)
        return

    (a.out / "images").mkdir(parents=True, exist_ok=True)
    cut = np.percentile([c["blur"] for c in cams], a.drop_blur)  # blur_score: variance of the Laplacian, higher is sharper
    sc = a.width / cams[0]["w"]

    def one(c: dict) -> None:
        dst = a.out / "images" / f"{c['name']}.jpg"
        if not dst.exists():
            im = Image.open(a.scan / "keyframes/images" / f"{c['name']}.jpg").convert("RGB")
            im.resize((a.width, round(c["h"] * sc)), Image.LANCZOS).save(dst, quality=95)

    train, held = [], []
    for i, c in enumerate(cams):
        frame = dict(file_path=f"images/{c['name']}.jpg", transform_matrix=c["c2w"].tolist(), fl_x=c["fx"] * sc, fl_y=c["fy"] * sc, cx=c["cx"] * sc,
                     cy=c["cy"] * sc, w=a.width, h=round(c["h"] * sc))
        if i % a.holdout == 0:
            held.append(frame)
        elif c["blur"] >= cut:
            train.append(frame)
    used = {f["file_path"] for f in train + held}
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        list(ex.map(one, [c for c in cams if f"images/{c['name']}.jpg" in used]))

    P, C = read_ply_points(a.scan / "robot/points.ply")
    print(len(P), "LiDAR points")
    P, C = voxel_thin(P, C, a.voxel)
    sigma = isotropic_sigma(P)
    write_gaussians(a.out / "init.ply", P, C, sigma, a.init_opacity)
    print(len(P), "init Gaussians, median sigma %.1f mm" % (1000 * np.median(sigma)))
    common = dict(camera_model="PINHOLE", ply_file_path="init.ply")
    json.dump(dict(common, frames=train), open(a.out / "transforms.json", "w"))
    json.dump(dict(common, frames=held), open(a.out / "transforms_val.json", "w"))
    print(len(train), "train photos,", len(held), "held out, at", a.width, "px")


if __name__ == "__main__":
    main()
