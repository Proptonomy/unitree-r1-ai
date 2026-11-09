"""How a splat is built, in numbers that go with smear: how many Gaussians, how big, how many needles. For comparing two trainings of one scene.

    sim/household/.venv/bin/python avp/splats/shape_stats.py A.ply [B.ply ...]

needle: longest axis over 6x the middle one and over 5 cm; veil: longest axis over 20 cm at under 30 % opacity. Both fit the photos from where they were taken and smear from anywhere else.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from finish_splat import read_gaussians

for f in sys.argv[1:]:
    g, _ = read_gaussians(Path(f))
    s = np.sort(np.exp(np.stack([g["scale_0"], g["scale_1"], g["scale_2"]], 1)), 1)
    op = 1 / (1 + np.exp(-g["opacity"]))
    vis = op > 0.02
    needle = vis & (s[:, 2] > 6 * s[:, 1]) & (s[:, 2] > 0.05)
    veil = vis & (s[:, 2] > 0.2) & (op < 0.3)
    w = op * s[:, 2] * s[:, 1]      # what a splat covers, roughly
    print(f"{Path(f).name}: {len(g)} splats, {int(vis.sum())} visible; longest axis median {100 * np.median(s[vis, 2]):.1f} cm, p99 {100 * np.percentile(s[vis, 2], 99):.0f} cm; "
          f"needles {100 * needle.mean():.1f} % ({100 * w[needle].sum() / w.sum():.0f} % of coverage), veils {100 * veil.mean():.1f} % ({100 * w[veil].sum() / w.sum():.0f} % of coverage)")
