"""Take out of a trained splat what hangs in air the LiDAR saw through, and shorten needles that reach into it.

    sim/household/.venv/bin/python avp/splats/carve.py IN.ply OUT.ply --scan SCAN [--every 3] [--min-free 6] [--ratio 6] [--tips]

A trained splat is only held to the photos, so from a new viewpoint, or from a head higher than the phone was, what fits the photos can be veils and needles in empty air. Every LiDAR
depth pixel is a ray that passed through empty space before it hit something. A Gaussian whose centre lies well in front of the measured surface in many keyframes, and on a surface in almost none,
stands in air that was seen to be empty. The idea and the thresholds are the scan pipeline's splat/prune_free.py (Proptonomy repo, branch scan-app/build). What this adds: it reads a plain PLY, and with
--tips it also tests the two ends of long Gaussians, whose centre sits on a wall while they stick out of it.

Kept: what the LiDAR can't measure (beyond 4.5 m, behind glass, in a mirror), which lies behind the surface a ray ended on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from finish_splat import read_gaussians, write_gaussians
from prep_scan import load_cameras

NEAR, FAR = 0.25, 4.5


def long_axis(g: np.ndarray, which: np.ndarray) -> np.ndarray:
    """World direction of each Gaussian's longest axis. rot_0..3 is w x y z."""
    w, x, y, z = g["rot_0"], g["rot_1"], g["rot_2"], g["rot_3"]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    cols = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1),
        np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1),
        np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1),
    ], 1)
    return cols[np.arange(len(g)), which]


class Rays:
    """Counts, per point, the keyframes that saw through it and the keyframes that ended on it."""

    def __init__(self, scan: Path, every: int):
        self.scan = scan
        self.cams = load_cameras(scan)[::every]

    def count(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        free = np.zeros(len(P), np.int32)
        surf = np.zeros(len(P), np.int32)
        for c in self.cams:
            d = np.asarray(Image.open(self.scan / "keyframes/depth" / f"{c['name']}.png"), np.float32) / 1000.0
            conf = np.asarray(Image.open(self.scan / "keyframes/confidence" / f"{c['name']}.png"))
            ok = (conf >= 54) & (d > NEAR) & (d < FAR)
            if ok.mean() < 0.1:
                continue
            dmin = ndi.minimum_filter(np.where(ok, d, np.inf), 3)
            h, w = d.shape
            s = w / c["w"]
            M = c["c2w"].astype(np.float32)
            t = M[:3, 3]
            near = np.nonzero(((P - t) ** 2).sum(1) < FAR * FAR)[0]
            q = (P[near] - t) @ M[:3, :3]  # ARKit camera: looks down -z, +y up
            z = -q[:, 2]
            m = z > NEAR
            u = np.floor(q[m, 0] / z[m] * c["fx"] * s + c["cx"] * s).astype(np.int32)
            v = np.floor(-q[m, 1] / z[m] * c["fy"] * s + c["cy"] * s).astype(np.int32)
            idx, zz = near[m], z[m]
            m = (u >= 0) & (v >= 0) & (u < w) & (v < h)
            u, v, idx, zz = u[m], v[m], idx[m], zz[m]
            m = ok[v, u]
            u, v, idx, zz = u[m], v[m], idx[m], zz[m]
            free[idx[dmin[v, u] - zz > 0.08 + 0.03 * zz]] += 1
            surf[idx[np.abs(d[v, u] - zz) < 0.04 + 0.02 * zz]] += 1
        return free, surf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--scan", type=Path, required=True)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--min-free", type=int, default=4)
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--tips", action="store_true")
    ap.add_argument("--tip-sigma", type=float, default=1.5, help="how many sigma out along the long axis is tested")
    ap.add_argument("--tip-min", type=float, default=0.03, help="metres: shorter Gaussians aren't tested")
    a = ap.parse_args()

    g, _ = read_gaussians(a.input)
    P = np.stack([g["x"], g["y"], g["z"]], 1)
    rays = Rays(a.scan, a.every)
    free, surf = rays.count(P)
    gone = (free >= a.min_free) & (free >= a.ratio * np.maximum(surf, 0.5))
    opacity = 1 / (1 + np.exp(-g["opacity"]))
    report = dict(total=len(g), in_air=int(gone.sum()), in_air_opacity_share=float(opacity[gone].sum() / opacity.sum()), never_seen=int(((free + surf) == 0).sum()))

    if a.tips:
        scales = np.exp(np.stack([g["scale_0"], g["scale_1"], g["scale_2"]], 1))
        which = scales.argmax(1)
        longest = scales[np.arange(len(g)), which]
        test = np.nonzero(~gone & (longest > a.tip_min))[0]
        axis = long_axis(g[test], which[test])
        tip_bad = np.zeros(len(g), bool)
        for sign in (1.0, -1.0):
            tip = P[test] + sign * a.tip_sigma * longest[test, None] * axis
            f, s = rays.count(tip)
            tip_bad[test] |= (f >= a.min_free) & (f >= a.ratio * np.maximum(s, 0.5))
        # shorten to the middle axis's length or a third, whichever is longer: it still covers its patch of the surface it sits on
        names = ["scale_0", "scale_1", "scale_2"]
        mid = np.sort(scales, 1)[:, 1]
        new = np.maximum(mid, longest / 3.0)
        for i, n in enumerate(names):
            sel = tip_bad & (which == i)
            g[n][sel] = np.log(new[sel])
        report["needles_shortened"] = int(tip_bad.sum())

    g = g[~gone]
    write_gaussians(a.output, g)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
