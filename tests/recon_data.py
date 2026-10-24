"""Shared helpers for the 3D tests: small rotations, similarity transforms and a fake recorded session."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from r1ai.recon.session import Session


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (0, 2), (0, 1)][axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def similarity(s, R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, t
    return T


def make_session(root: Path, name="20261024-120000", n=4, size=(800, 450), backend="webrtc", step=0.3):
    s = root / name
    (s / "frames").mkdir(parents=True)
    lines = []
    for i in range(1, n + 1):
        Image.new("RGB", size, (120, 110, 100)).save(s / "frames" / ("%06d.jpg" % i))
        lines.append(json.dumps({"i": i, "t": 1000.0 + i, "file": "frames/%06d.jpg" % i, "x": step * (i - 1), "y": 0.0,
                                 "yaw": 0.0, "moving": True}))
    (s / "poses.jsonl").write_text("\n".join(lines) + '\n{"i": 99, "t": 1')  # a half-written last line
    (s / "landmarks.json").write_text(json.dumps([{"id": 1, "label": "door", "x": 2.0, "y": -1.0, "seen": 2}]))
    if backend:
        (s / "session.json").write_text(json.dumps({"backend": backend}))
    return Session(s)
