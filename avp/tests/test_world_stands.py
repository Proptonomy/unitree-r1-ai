"""Does the robot stay up where each task in each world puts it, with a person's hands at rest, and with them held out over the work? Run on this Mac only; prints world and task ids and numbers,
which say nothing of a place. With the simulator's Python:

    sim/household/.venv/bin/python avp/tests/test_world_stands.py [world ...]
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "avp/mac"), str(ROOT / "avp/tests"), str(ROOT / "avp/training"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import numpy as np  # noqa: E402
import test_xr_server as T  # noqa: E402
import xr_server as X  # noqa: E402
import xr_worlds as XW  # noqa: E402

# Hands relative to the eyes, XR's axes: at the sides, and out in front over a counter or table. An IWER hand, as the headset test uses, is the second.
POSES = {"rest": (0.24, -0.72, -0.1), "out": (0.26, -0.45, -0.38)}


def stand(s, pose: str, seconds: float = 12.0) -> dict:
    sx, dy, dz = POSES[pose]
    head = [0, 1.6, 0, 0, 0, 0, 1]
    tilt = 0.0
    for i in range(int(seconds / 0.02)):
        a = i * 0.02 / 0.8
        hand = lambda side, sign: T.relaxed_hand(side, np.array([sign * (sx + 0.04 * np.cos(a)), 1.6 + dy + 0.05 * np.sin(a), dz]))[0][:25].round(4).reshape(-1).tolist()  # noqa: E731
        s.receive({"head": head, "left": hand("left", -1), "right": hand("right", 1), "who": "desktop"})
        s.tick()
        tilt = max(tilt, float(s.mirror.max_tilt))
        if s.resets:
            return {"fell_at": round(i * 0.02, 1), "tilt": round(tilt, 1)}
    return {"fell_at": None, "tilt": round(tilt, 1)}


def main(ids=None):
    worlds = XW.catalog()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for wid, world in worlds.items():
            if not world.physics("g1") or (ids and wid not in ids):
                continue
            s = X.Session(None, world=wid, recordings=tmp, worlds=worlds)
            for task in [t for t in s.tasks.values() if not t.get("library")]:
                for pose in POSES:
                    s.resets = 0
                    try:
                        s._enter(s.world, "g1", task)
                        out = stand(s, pose)
                    except Exception as e:  # noqa: BLE001 - a world mid-rebuild, or a real fault: on with the others, and said
                        out = {"fell_at": None, "tilt": None, "error": f"{type(e).__name__}: {str(e)[:120]}"}
                    rows.append({"world": wid, "task": task["id"], "pose": pose, **out})
                    print(json.dumps(rows[-1]), flush=True)
    falls = [r for r in rows if r["fell_at"] is not None]
    errors = [r for r in rows if r.get("error")]
    print(f"{len(rows)} stands, {len(falls)} falls: rest {sum(r['pose'] == 'rest' for r in falls)}, out {sum(r['pose'] == 'out' for r in falls)}; {len(errors)} wouldn't load")
    return rows


if __name__ == "__main__":
    t0 = time.time()
    main(sys.argv[1:] or None)
    print(f"{time.time() - t0:.0f} s")
