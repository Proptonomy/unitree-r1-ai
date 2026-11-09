"""A trained splat PLY -> what the world ships: floaters out, floor on the simulator's z = 0, capped for the headset.

    sim/household/.venv/bin/python avp/splats/finish_splat.py IN.ply OUT.ply --scan SCAN [--cap 1500000] [--scene scene.json]

ARKit's floor rises 10-14 cm across this scan (scan README). The simulator's scene measures everything from a local floor map, so its floor is flat at z = 0, and the splat must be
bent to match or the robot's feet sink into one side of the room and float over the other. The bend is build_scene.py's own floor map, smoothed, applied to z alone.

Prints what it dropped and the floor's height against z = 0, per 1 m cell, after the bend.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "scan_scene"))
from build_scene import local_floor, read_points  # noqa: E402


def read_gaussians(path: Path) -> tuple[np.ndarray, str]:
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode("ascii", "replace")
    names = [ln.split()[2] for ln in head.split("\n") if ln.startswith("property")]
    return np.frombuffer(raw[end:], dtype=np.dtype([(n, "<f4") for n in names])).copy(), head


def write_gaussians(path: Path, a: np.ndarray) -> None:
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(a)
    head += "".join("property float %s\n" % n for n in a.dtype.names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode())
        a.tofile(f)


class FloorMap:
    """Floor height at any (x, y), from the LiDAR, the way build_scene.py measures it."""

    def __init__(self, scan: Path, res: float = 0.25, smooth_cells: float = 2.0):
        P, _ = read_points(scan / "robot/points.ply")
        floor, used = local_floor(P, res)
        self.floor = ndimage.gaussian_filter(np.asarray(floor, np.float32), smooth_cells, mode="nearest")
        self.res = float(used)  # rows are y, columns x

    def at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(self.floor, [y / self.res - 0.5, x / self.res - 0.5], order=1, mode="nearest")


def floor_report(a: np.ndarray, bounds: tuple[float, float, float, float] | None = None) -> None:
    """Per 1 m cell, the height where visible splats are densest in the band around z = 0."""
    x, y, z = a["x"], a["y"], a["z"]
    keep = (np.abs(z) < 0.3) & (a["opacity"] > 0)
    x, y, z = x[keep], y[keep], z[keep]
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    tops = []
    for key in np.unique(ix * 1000 + iy):
        s = (ix * 1000 + iy) == key
        if s.sum() < 200:
            continue
        h, e = np.histogram(z[s], bins=np.arange(-0.3, 0.31, 0.01))
        tops.append(e[h.argmax()] + 0.005)
    tops = np.array(tops)
    if not len(tops):
        print("floor against z = 0: no 1 m cell has 200 opaque splats near z = 0 (a faint training?)")
        return
    print(f"floor against z = 0, {len(tops)} cells of 1 m: median {100 * np.median(tops):+.1f} cm, 5-95 % {100 * np.percentile(tops, 5):+.1f} to {100 * np.percentile(tops, 95):+.1f} cm")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--scan", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=1_500_000)
    ap.add_argument("--min-opacity", type=float, default=0.02)
    ap.add_argument("--max-sigma", type=float, default=1.5, help="metres: anything wider is a fog that blocks the view when walked through")
    ap.add_argument("--flat-floor", action="store_true", help="no bend: the source's floor is already flat at z = 0 (a photogrammetry mesh, prep_eyeful.py)")
    ap.add_argument("--crop", type=float, default=None, help="metres: drop splats further than this outside the scan's points in x, y, or above its ceiling")
    a = ap.parse_args()

    g, _ = read_gaussians(a.input)
    n0 = len(g)
    opacity = 1 / (1 + np.exp(-g["opacity"]))
    sigmas = np.exp(np.stack([g["scale_0"], g["scale_1"], g["scale_2"]], 1))
    ok = (opacity >= a.min_opacity) & (sigmas.max(1) <= a.max_sigma) & np.isfinite(g["x"])
    print(f"{n0} splats: {int((opacity < a.min_opacity).sum())} nearly clear, {int((sigmas.max(1) > a.max_sigma).sum())} wider than {a.max_sigma} m")
    g, opacity, sigmas = g[ok], opacity[ok], sigmas[ok]

    if a.crop is not None:
        P, _ = read_points(a.scan / "robot/points.ply")
        lo, hi = np.percentile(P, 0.2, axis=0) - a.crop, np.percentile(P, 99.8, axis=0) + a.crop
        inside = (g["x"] > lo[0]) & (g["x"] < hi[0]) & (g["y"] > lo[1]) & (g["y"] < hi[1]) & (g["z"] > lo[2]) & (g["z"] < hi[2])
        print(f"{int((~inside).sum())} splats more than {a.crop} m outside the scan's points")
        g, opacity, sigmas = g[inside], opacity[inside], sigmas[inside]
    print("before the bend:" if not a.flat_floor else "floor (no bend):")
    floor_report(g)
    if not a.flat_floor:
        fm = FloorMap(a.scan)
        g["z"] -= fm.at(g["x"], g["y"])
        print("after the bend:")
        floor_report(g)

    if len(g) > a.cap:
        # what a splat adds to the picture: its opacity times its visible area, the two largest axes
        s = np.sort(sigmas, 1)
        importance = opacity * s[:, 2] * s[:, 1]
        keep = np.argpartition(-importance, a.cap)[: a.cap]
        g = g[keep]
    print(f"{len(g)} splats kept of {n0}")
    write_gaussians(a.output, g)


if __name__ == "__main__":
    main()
