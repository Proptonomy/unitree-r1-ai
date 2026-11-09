"""Make needles into blobs: cap how long a Gaussian may be against its middle axis, and in metres.

    sim/household/.venv/bin/python avp/splats/clamp_shapes.py IN.ply OUT.ply [--ratio 3] [--max-sigma 0.12]

A photo-only trainer has no reason to keep Gaussians compact: long needles that fit the photos smear across the room from anywhere else, and from a head higher than the phone was.
Followed by a short fine-tune with a small scale learning rate (Brush, no growth), which refits colours and opacity to the blobs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from finish_splat import read_gaussians, write_gaussians

ap = argparse.ArgumentParser()
ap.add_argument("input", type=Path)
ap.add_argument("output", type=Path)
ap.add_argument("--ratio", type=float, default=3.0)
ap.add_argument("--max-sigma", type=float, default=0.12)
a = ap.parse_args()
g, _ = read_gaussians(a.input)
names = ["scale_0", "scale_1", "scale_2"]
s = np.exp(np.stack([g[n] for n in names], 1))
mid = np.sort(s, 1)[:, 1]
cap = np.minimum(mid * a.ratio, a.max_sigma)
out = np.minimum(s, cap[:, None])
print(f"{int((s.max(1) > cap).sum())} of {len(g)} shortened; longest sigma was {100 * s.max():.0f} cm, now {100 * out.max():.0f} cm")
for i, n in enumerate(names):
    g[n] = np.log(out[:, i])
write_gaussians(a.output, g)
