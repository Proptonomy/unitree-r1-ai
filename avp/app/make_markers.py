"""Printed markers for the pillow and case: ARKit image tracking finds these and gives each a pose (no entitlement).

    sim/household/.venv/bin/python avp/app/make_markers.py

Writes AVPCapture/marker_0..3.png (bundled in the app) and markers_print.pdf: A4 at 100 %, each marker 8 cm. Check with a ruler
after printing: a wrong size gives a wrong distance. They are irregular blocks because ARKit tracks features, and a plain ArUco
square has few of them. Glue to the foam pillow or a stiff card: a marker that bends loses tracking. NOT YET TESTED ON A HEADSET.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PX = 512
SIZE_CM = 8.0


def marker(i: int) -> Image.Image:
    rng = np.random.default_rng(1000 + i)
    im = Image.new("L", (PX, PX), 255)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, PX - 1, PX - 1], outline=0, width=14)
    for _ in range(46):
        x, y = rng.integers(20, PX - 60, 2)
        w, h = rng.integers(14, 90, 2)
        v = int(rng.choice([0, 0, 40, 255]))
        if rng.random() < 0.5:
            d.rectangle([x, y, x + w, y + h], fill=v)
        else:
            d.ellipse([x, y, x + w, y + h], fill=v)
    return im.convert("RGB")


def main():
    ims = [marker(i) for i in range(4)]
    for i, im in enumerate(ims):
        im.save(HERE / "AVPCapture" / f"marker_{i}.png")
    dpi = PX / (SIZE_CM / 2.54)                         # 512 px over 8 cm
    page = Image.new("RGB", (int(21.0 / 2.54 * dpi), int(29.7 / 2.54 * dpi)), "white")
    d = ImageDraw.Draw(page)
    gap = int(1.5 / 2.54 * dpi)
    for i, im in enumerate(ims):
        x, y = gap + (i % 2) * (PX + gap), gap + (i // 2) * (PX + gap + 60)
        page.paste(im, (x, y))
        d.text((x, y + PX + 8), f"marker {i}: must measure {SIZE_CM:.0f} cm. Print at 100 %.", fill="black")
    page.save(HERE / "markers_print.pdf", resolution=dpi)
    print(f"{HERE / 'markers_print.pdf'}, at {dpi:.0f} dpi")


if __name__ == "__main__":
    main()
