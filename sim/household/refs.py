"""Reference images: what the bed should look like after each step of the bed change, staged (placed directly, not
done by a robot), so a run can be compared with its goal (the web app's goal strip, and judge.py).

    .venv/bin/python refs.py        # -> web/ref/phase0.png ... phase6.png + web/ref/phases.json

Old linen is grey, fresh linen blue; duvets cream, pillows white. Phases (the checklist):
  0 the bed as found: sheet, two duvets in their old covers, two pillows in old cases at the head
  1 duvet covers off both duvets
  2 pillowcases off both pillows
  3 bottom sheet off: bare mattress (duvets and pillows put aside)
  4 fresh sheet on
  5 fresh covers on both duvets
  6 fresh cases on both pillows, at the head of the bed
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import apartment as A
import linen as L

OUT = Path(__file__).parent / "web" / "ref"
OLD = (0.62, 0.62, 0.64, 1.0)
NEW = (0.45, 0.62, 0.86, 1.0)
PHASES = [
    ("0", "As found", "sheet on, both duvets in their old covers, pillows in old cases"),
    ("1", "Duvet covers off", "both duvets bare on the bed, old covers removed"),
    ("2", "Pillowcases off", "both pillows bare"),
    ("3", "Sheet off", "bare mattress; duvets and pillows put aside"),
    ("4", "Fresh sheet on", "the fresh bottom sheet covers the mattress"),
    ("5", "Fresh duvet covers on", "both duvets fully inside their fresh covers"),
    ("6", "Fresh pillowcases on", "both pillows fully in their fresh cases, at the head of the bed"),
]
TASK_PHASE = {"strip_bed": "3", "make_bed": "4", "duvet_cover": "5", "pillowcase": "6", "change_bed": "6"}


def pillow_places(layout):
    cx, cy = layout.bed_center
    head = cy + layout.bed_size[1] / 2
    z = layout.mattress_top + L.SHEET_T + 0.2
    return [(cx - 0.4, head - 0.32, z), (cx + 0.4, head - 0.32, z)]


def scene(phase: int) -> mujoco.MjSpec:
    lay = A.L
    sheet = phase not in (3,)
    s = A.build(lay, sheet=False, dirt=False, linen=("staged",))   # linen given: no default pillow
    flex = []
    if sheet:
        flex.append(A.sheet_xml(lay))
    if phase != 3:
        # the duvets: in old covers (0), bare (1-4), in fresh covers (5-6); a little higher so pillows lie on top later
        for k, c in zip(L.DUVETS, L.cover_places(lay)):
            flex.append(L.duvet_xml(L.S, c, f"duvet{k}"))
            if phase == 0:
                flex.append(L.cover_xml(L.S, c, name=f"cover{k}", rgba=OLD))
            elif phase >= 5:
                flex.append(L.cover_xml(L.S, c, name=f"cover{k}", rgba=NEW))
        for k, c in enumerate(pillow_places(lay)):
            # pillows lie across the bed at the head (length along x)
            L.add_pillow(s, L.S, f"pillow{k + 1}", c, yaw=np.pi / 2)
            if phase == 0 or phase == 6:
                flex.append(L.case_xml(L.S, f"case{k + 1}", c, yaw=np.pi / 2) .replace(
                    " ".join(str(v) for v in (0.45, 0.62, 0.86, 1.0)),
                    " ".join(str(v) for v in (OLD if phase == 0 else NEW))))
    if flex:
        s = A.with_cloth(s, flex)
    return s


def render(phase: int, size=(560, 420)) -> Image.Image:
    lay = A.L
    m = scene(phase).compile()
    d = mujoco.MjData(m)
    for _ in range(int(1.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    r = mujoco.Renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cx, cy = lay.bed_center
    ims = []
    for dist, el, az in ((3.0, -89.0, 90.0), (2.8, -38.0, 90.0)):
        cam.lookat[:] = [cx, cy - (0.0 if el < -80 else 0.2), lay.mattress_top]
        cam.distance, cam.elevation, cam.azimuth = dist, el, az
        r.update_scene(d, cam)
        ims.append(r.render())
    r.close()
    img = Image.fromarray(np.hstack(ims))
    num, title, about = PHASES[phase]
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    dr.rectangle([0, 0, img.width, 30], fill=(0, 0, 0))
    dr.text((10, 5), f"Goal {num}: {title} (staged reference, not a robot run)", fill=(255, 255, 255), font=font)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, (num, title, about) in enumerate(PHASES):
        img = render(i)
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        (OUT / f"phase{num}.png").write_bytes(buf.getvalue())
        meta.append({"phase": num, "title": title, "about": about, "image": f"ref/phase{num}.png"})
        print(num, title, len(buf.getvalue()) // 1024, "KB", flush=True)
    (OUT / "phases.json").write_text(json.dumps({"phases": meta, "task_phase": TASK_PHASE}, indent=1))


if __name__ == "__main__":
    main()
