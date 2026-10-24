#!/usr/bin/env python3
"""Sample the plaza's surface colours from a reference photo into the simulator's asset cache.

    uv run python scripts/sim_outdoor_palette.py PHOTO paving:20,1180,330,1500 stone:700,60,940,480 ...

Each box (x0,y0,x1,y1 in photo pixels) must cover an EMPTY surface only: paving, stone, hedge, glass.
Never a person, an animal or the robot. The result (mean colour and spread per surface, 0..1) goes to
~/.cache/r1ai/sim-assets/outdoor/palette.json, out of git; without it the simulator uses its own
default colours (simworld/textures.py OUTDOOR_DEFAULTS).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from r1ai.simworld.textures import OUTDOOR_CACHE  # noqa: E402


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    img = np.asarray(Image.open(sys.argv[1]).convert("RGB"), np.float32) / 255.0
    out = {}
    for spec in sys.argv[2:]:
        name, _, box = spec.partition(":")
        x0, y0, x1, y1 = (int(v) for v in box.split(","))
        patch = img[y0:y1, x0:x1].reshape(-1, 3)
        out[name] = {"mean": [round(float(v), 3) for v in patch.mean(0)], "std": [round(float(v), 3) for v in patch.std(0)]}
        print(name, out[name])
    OUTDOOR_CACHE.mkdir(parents=True, exist_ok=True)
    (OUTDOOR_CACHE / "palette.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUTDOOR_CACHE / "palette.json")


if __name__ == "__main__":
    main()
