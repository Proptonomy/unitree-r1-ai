"""Every collider over the splat, from above: overlay.py's top view without its filter on flat boxes, cropped to the world, the box colour by height.

    sim/household/.venv/bin/python avp/splats/overlay_top.py SPLAT.ply WORLD/scene.xml OUT.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from finish_splat import read_gaussians
from overlay import boxes, corners

ap = argparse.ArgumentParser()
ap.add_argument("splat", type=Path)
ap.add_argument("scene", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--ppm", type=int, default=120)
a = ap.parse_args()
g, _ = read_gaussians(a.splat)
geoms = [b for b in boxes(a.scene)]
lo = np.min([corners(p, h, R)[:, :2].min(0) for _, p, h, R in geoms], 0) - 0.3
hi = np.max([corners(p, h, R)[:, :2].max(0) for _, p, h, R in geoms], 0) + 0.3
op = 1 / (1 + np.exp(-g["opacity"]))
keep = (g["z"] > 0.05) & (g["z"] < 2.0)
w, h = (np.ceil((hi - lo) * a.ppm)).astype(int)
img, _, _ = np.histogram2d(g["y"][keep], g["x"][keep], bins=[h, w], range=[[lo[1], hi[1]], [lo[0], hi[0]]], weights=op[keep])
img = np.flipud(np.clip(img / np.percentile(img[img > 0], 98), 0, 1) ** 0.6)
pic = Image.fromarray((255 * (1 - img)).astype(np.uint8)).convert("RGB")
d = ImageDraw.Draw(pic)
for _, pos, half, R in geoms:
    top = pos[2] + half[2]
    col = (220, 30, 30) if top > 1.2 else ((230, 140, 0) if top > 0.6 else (30, 120, 230))
    c = corners(pos, half, R)[[0, 2, 6, 4, 0], :2]
    d.line([((x - lo[0]) * a.ppm, h - (y - lo[1]) * a.ppm) for x, y in c], fill=col, width=1)
pic.save(a.out)
print(len(geoms), "boxes; red over 1.2 m, orange over 0.6 m, blue lower")
