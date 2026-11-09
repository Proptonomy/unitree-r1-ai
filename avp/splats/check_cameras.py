"""A Brush set's cameras against its geometry: the points of `robot/points.ply` drawn through a few of `transforms.json`'s cameras, over their photos.

    sim/household/.venv/bin/python avp/splats/check_cameras.py SET OUT.jpg [--n 3]

Each row: the photo, the points as that camera sees them (nearest wins), the two blended. Edges must line up; a slip of axes or scale shows at once.
It uses the numbers Brush will read (nerfstudio: +x right, +y up, the camera looks down -z), so what passes here trains in the right place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prep_scan import read_ply_points


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-points", type=int, default=1_500_000)
    a = ap.parse_args()
    frames = json.load(open(a.set / "transforms.json"))["frames"]
    P, C = read_ply_points(a.set / "robot/points.ply")
    if len(P) > a.max_points:
        k = np.random.default_rng(0).choice(len(P), a.max_points, replace=False)
        P, C = P[k], C[k]
    rows = []
    for fr in frames[len(frames) // (a.n + 1) :: len(frames) // (a.n + 1)][: a.n]:
        w2c = np.linalg.inv(np.array(fr["transform_matrix"]))
        q = P @ w2c[:3, :3].T + w2c[:3, 3]
        keep = q[:, 2] < -0.05
        q, col = q[keep], C[keep]
        d = -q[:, 2]
        u = (fr["fl_x"] * q[:, 0] / d + fr["cx"]).astype(int)
        v = (fr["fl_y"] * -q[:, 1] / d + fr["cy"]).astype(int)
        w, h = fr["w"], fr["h"]
        inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        u, v, d, col = u[inside], v[inside], d[inside], col[inside]
        order = np.argsort(-d)
        cloud = np.zeros((h, w, 3), np.float32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            cloud[v[order] + dy, u[order] + dx] = col[order]
        im = np.asarray(Image.open(a.set / fr["file_path"]).convert("RGB"), np.float32) / 255.0
        rows.append(np.asarray(Image.fromarray((np.concatenate([im, cloud, 0.5 * im + 0.5 * cloud], 1) * 255).astype(np.uint8)).resize((2400, round(2400 * h / (3 * w)))), np.float32) / 255.0)
        print(fr["file_path"], int(inside.sum()), "points in frame")
    sheet = np.concatenate(rows, 0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((sheet * 255).astype(np.uint8)).resize((sheet.shape[1] // 2, sheet.shape[0] // 2)).save(a.out, quality=88)


if __name__ == "__main__":
    main()
