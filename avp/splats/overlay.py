"""Does the splat stand where the colliders stand? Two pictures, for a person to look at.

    sim/household/.venv/bin/python avp/splats/overlay.py SPLAT.ply WORLD/scene.xml VIEWS.json RENDERS_DIR OUT_DIR [--names route_2,route_5]

top.png:      the splat from above (what stands 0.2-2.4 m over the floor, by opacity), the collider boxes drawn over it in red.
<view>.png:   the renderer's picture of a view from VIEWS.json with the collider boxes as wireframes in the same camera. Boxes aren't occluded: it's a check of lines, not of a scene.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from finish_splat import read_gaussians


def boxes(scene: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for g in ET.parse(scene).getroot().iter("geom"):
        if g.get("type") != "box" or "pos" not in g.attrib:
            continue
        pos = np.array([float(x) for x in g.get("pos").split()])
        half = np.array([float(x) for x in g.get("size").split()])
        w, x, y, z = [float(v) for v in g.get("quat", "1 0 0 0").split()]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        out.append((g.get("name", ""), pos, half, R))
    return out


def corners(pos, half, R):
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    return pos + (signs * half) @ R.T


EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def top(splat: Path, geoms, out: Path, ppm: int = 60) -> None:
    g, _ = read_gaussians(splat)
    op = 1 / (1 + np.exp(-g["opacity"]))
    keep = (g["z"] > 0.2) & (g["z"] < 2.4)
    w, h = int(17 * ppm), int(17 * ppm)
    img, _, _ = np.histogram2d(g["y"][keep], g["x"][keep], bins=[h, w], range=[[0, 17], [0, 17]], weights=op[keep])
    img = np.flipud(np.clip(img / np.percentile(img[img > 0], 98), 0, 1) ** 0.6)
    pic = Image.fromarray((255 * (1 - img)).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(pic)
    for _, pos, half, R in geoms:
        if half[2] < 0.3:  # flat things (desk tops) only clutter the walls
            continue
        c = corners(pos, half, R)[[0, 2, 6, 4, 0], :2]
        d.line([(x * ppm, h - y * ppm) for x, y in c], fill=(220, 30, 30), width=2)
    pic.save(out)


def wire(render: Path, view: dict, geoms, out: Path) -> None:
    pic = Image.open(render).convert("RGB")
    W, H = pic.size
    f = 0.5 * H / np.tan(view["fov_y"] / 2)
    yaw, pitch = view["yaw"], view["pitch"]
    fwd = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    eye = np.array(view["eye"])
    d = ImageDraw.Draw(pic)
    for _, pos, half, R in geoms:
        c = corners(pos, half, R) - eye
        x, y, z = c @ right, c @ up, c @ fwd
        for a, b in EDGES:
            if z[a] < 0.15 or z[b] < 0.15:
                continue
            d.line([(W / 2 + f * x[a] / z[a], H / 2 - f * y[a] / z[a]), (W / 2 + f * x[b] / z[b], H / 2 - f * y[b] / z[b])], fill=(255, 60, 40), width=1)
    pic.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("splat", type=Path)
    ap.add_argument("scene", type=Path)
    ap.add_argument("views", type=Path)
    ap.add_argument("renders", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--names", default="")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    geoms = boxes(a.scene)
    print(len(geoms), "boxes")
    top(a.splat, geoms, a.out / "top.png")
    wanted = set(a.names.split(",")) if a.names else None
    for v in json.load(open(a.views)):
        if wanted is not None and v["name"] not in wanted:
            continue
        r = a.renders / f"{v['name']}.png"
        if r.exists():
            wire(r, v, geoms, a.out / f"wire_{v['name']}.png")


if __name__ == "__main__":
    main()
