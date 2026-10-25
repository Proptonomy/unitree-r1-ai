"""Render the actual exported upper-body paths locally; never contacts a robot.

Usage: PYTHONPATH=src python scripts/preview_custom_motions.py <output-folder>
Produces a real-time looping GIF and a pose contact sheet using the repo's FK.
The capsule drawing is a geometric preview, not a dynamics/balance simulation.
"""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from r1ai.custom_motions import PROPTONOMY_MOTIONS, YAML_JOINTS
from r1ai.kinematics import keypoints

W, H = 360, 310
BG = "#101923"
INK = "#e9eef3"
LEFT, RIGHT = "#ffb45c", "#48cbbb"
TRAJECTORIES = {spec["label"]: np.asarray(spec["q"]) for spec in PROPTONOMY_MOTIONS.values()}


def font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def points(spec, t):
    rows = TRAJECTORIES[spec["label"]]
    q = {name: float(np.interp(t, spec["time"], rows[:, idx])) for idx, name in YAML_JOINTS.items()}
    return keypoints(q)


def project(p):
    x, y, z = p
    return (W / 2 + 280 * (-0.94 * y + 0.34 * x), 234 - 280 * (z + 0.15 * x))


def panel(spec, t):
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw.text((18, 12), spec["label"], fill=INK, font=font(19))
    draw.text((18, 38), f"{min(t, spec['time'][-1]):.1f} / {spec['time'][-1]:g} s", fill="#9dacbc", font=font(13))
    kp = points(spec, t)
    torso = [(-0.04, 0.10, 0.21), (-0.04, -0.10, 0.21),
             (-0.04, -0.09, -0.16), (-0.04, 0.09, -0.16)]
    draw.polygon([project(p) for p in torso], fill="#354453", outline="#617487")
    cx, cy = project(kp["head"])
    draw.rounded_rectangle((cx-15, cy-17, cx+15, cy+17), radius=9, fill="#bccbd6")
    draw.line((cx-7, cy, cx+7, cy), fill=BG, width=4)
    for side, color in (("left", LEFT), ("right", RIGHT)):
        trail = [project(points(spec, max(0, t - age))[side + "_hand"]) for age in np.linspace(0.5, 0, 9)]
        draw.line(trail, fill="#56606b", width=2)
        arm = [project(kp[side + "_" + part]) for part in ("shoulder", "elbow", "wrist", "hand")]
        draw.line(arm, fill=color, width=10, joint="curve")
        for px, py in arm[:2]:
            draw.ellipse((px-6, py-6, px+6, py+6), fill=INK)
        px, py = arm[-1]
        draw.ellipse((px-8, py-8, px+8, py+8), fill=color)
    draw.text((18, H-22), "Upper body · geometric preview", fill="#9dacbc", font=font(12))
    return im


def render(folder):
    folder.mkdir(parents=True, exist_ok=True)
    specs = list(PROPTONOMY_MOTIONS.values())
    sheet = Image.new("RGB", (W * 5, H * 6), BG)
    for row, spec in enumerate(specs):
        for col, phase in enumerate((0.18, 0.35, 0.50, 0.65, 0.82)):
            sheet.paste(panel(spec, phase * spec["time"][-1]), (col * W, row * H))
    sheet.save(folder / "poses.png")
    frames = []
    # 10 fps preview at real time. The YAML itself remains 100 Hz.
    for tick in range(math.ceil(max(s["time"][-1] for s in specs) * 10) + 1):
        frame = Image.new("RGB", (W * 3, H * 2), BG)
        for i, spec in enumerate(specs):
            frame.paste(panel(spec, tick / 10), ((i % 3) * W, (i // 3) * H))
        frames.append(frame)
    frames[0].save(folder / "motions.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
