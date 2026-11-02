"""Task: wipe the kitchen counter. The G1 walks from the bedroom through the door to the counter, picks up the
sponge by the sink, wipes the crumbs along the counter into the sink in three strokes, puts the sponge back.

    .venv/bin/python wipe_counter.py --video out/wipe_counter.mp4 --summary out/wipe_counter.json

Success is counted on the crumbs: how many ended in the sink or off the counter top.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sim import Fell, Sim


def crumbs(sim: Sim) -> dict:
    lay = sim.layout
    kx, ky = lay.counter
    out = {"on_counter": 0, "in_sink": 0, "elsewhere": 0}
    for i in range(12):
        p = sim.body_pos(f"crumb{i}")
        if p[2] > lay.counter_top - 0.01:
            out["on_counter"] += 1
        elif abs(p[0] - kx) < 0.3 and abs(p[1] - ky) < lay.counter_size[1] / 2:
            out["in_sink"] += 1
        else:
            out["elsewhere"] += 1
    return out


def run(video: str | None, summary: str | None) -> dict:
    sim = Sim(video=video, start=(2.7, 0.55, 0.0), cloths=())
    lay = sim.layout
    kx, ky = lay.counter
    front = ky - lay.counter_size[1] / 2
    top = lay.counter_top
    result = {"task": "wipe_counter", "robot": "Unitree G1 29-dof + 3-finger hands", "crumbs_start": None}
    try:
        sim.hold(0.6)
        result["crumbs_start"] = crumbs(sim)
        sim.caption = "walk through the door to the kitchen"
        sim.walk_to(3.6, 1.3, tol=0.15)
        sim.walk_to(4.6, 1.3, tol=0.15)
        sim.walk_to(5.25, front - 0.25, heading=np.pi / 2)

        sim.caption = "pick up the sponge"
        sp = sim.body_pos("sponge")
        sim.reach_over({"right": sp + [0, 0, 0.035]}, 2.5)
        sim.grip("sponge", "right")
        lift = sim.grasp_point("right") + [0, 0, 0.08]
        sim.reach({"right": lift}, 0.6)
        z_wipe = sim.grasp_point("right")[2] - 0.08 - 0.012   # the sponge's height when it was picked up, pressed 1 cm

        sim.caption = "wipe the crumbs toward the sink"
        for row in (front + 0.12, front + 0.27, front + 0.42):
            x0, x1 = kx - lay.counter_size[0] / 2 + 0.08, kx - 0.22
            sim.reach_over({"right": np.array([x0, row, z_wipe + 0.06])}, 1.5, clear=0.02)
            sim.reach({"right": np.array([x0, row, z_wipe])}, 0.4)
            for x in np.linspace(x0, x1, 7)[1:]:
                sim.reach({"right": np.array([x, row, z_wipe])}, 0.35)
            sim.reach({"right": np.array([x1 + 0.06, row, z_wipe + 0.08])}, 0.4)
            result.setdefault("crumbs_after_stroke", []).append(crumbs(sim))

        sim.caption = "put the sponge back"
        sim.reach_over({"right": np.array([kx - 0.42, front + 0.12, top + 0.10])}, 1.5, clear=0.02)
        sim.reach({"right": np.array([kx - 0.42, front + 0.12, top + 0.06])}, 0.5)
        sim.grip("sponge", "right", on=False)
        sim.hold(0.5)
        sim.arms_home()
        sim.hold(1.0)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    result["crumbs_end"] = crumbs(sim)
    out = sim.close(summary, **result)
    print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--summary")
    a = ap.parse_args()
    for p in (a.video, a.summary):
        if p:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
    sys.exit(0 if not run(a.video, a.summary).get("fell") else 1)
