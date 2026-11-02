"""Task: strip the bed. The G1 walks from the bedroom door to the foot of the bed, takes the hanging end of the flat
sheet in both hands, walks backwards to pull it off the mattress, carries it to the laundry basket and lets go.

    .venv/bin/python strip_bed.py --video out/strip_bed.mp4 --summary out/strip_bed.json

Prints one JSON line per event and a summary: whether it fell, how much of the sheet is still on the bed and how
much is in the basket. Nothing is scripted in joint space: the walking is Unitree's policy driven by velocity
commands, the arms are inverse kinematics to points on the cloth found in the simulation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sim import Fell, Sim


def foot_points(sim: Sim, xs=(-0.25, 0.25), band=(0.03, 0.25)) -> dict:
    """Points on the sheet lying on the mattress just behind its foot edge, one per hand (left = -x facing +y).

    The first try took the part hanging over the foot (0.33-0.5 m high): the G1 had to bend so far that it tipped
    onto the bed. On top of the mattress (0.55 m) is where its hands hang anyway."""
    p = sim.cloth_xyz()
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    top = sim.layout.mattress_top
    on = p[(p[:, 1] > foot + band[0]) & (p[:, 1] < foot + band[1]) & (p[:, 2] > top - 0.02)]
    out = {}
    for side, dx in zip(("left", "right"), xs):
        k = int(np.argmin(np.abs(on[:, 0] - (cx + dx)) + 0.5 * (on[:, 1] - foot)))
        out[side] = on[k]
    return out


def run(video: str | None, summary: str | None) -> dict:
    sim = Sim(video=video, start=(0.7, 0.9, np.pi / 2))
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    result = {"task": "strip_bed", "robot": "Unitree G1 29-dof + 3-finger hands", "policy": "unitree_rl_lab velocity v0"}
    try:
        sim.caption = "G1 settles; the sheet drapes over the bed"
        sim.hold(1.0)
        result["sheet_on_bed_start"] = sim.cloth_on_bed()

        sim.caption = "walk to the foot of the bed"
        sim.walk_to(cx, foot - 0.30, heading=np.pi / 2)

        sim.caption = "reach for the hanging end of the sheet"
        pts = foot_points(sim)
        result["grasp_targets"] = {s: [round(float(v), 3) for v in p] for s, p in pts.items()}
        sim.reach_over({s: p + np.array([0, 0.0, 0.01]) for s, p in pts.items()}, 2.5, waist=True)
        sim.caption = "pinch"
        got = {s: sim.grab(s) for s in ("left", "right")}
        result["pinched_vertices"] = got
        if not any(got.values()):
            raise RuntimeError("nothing within reach to pinch")

        sim.caption = "lift and pull: walk backwards"
        lift = {s: sim.grasp_point(s) + np.array([0, -0.20, 0.25]) for s in ("left", "right")}
        sim.reach(lift, 1.2, waist=False)
        sim.walk_to(cx, foot - 2.6, tol=0.12, timeout=40, backwards=True)
        result["sheet_on_bed_after_pull"] = sim.cloth_on_bed()

        sim.caption = "carry to the laundry basket"
        bx, by = sim.layout.basket
        sim.walk_to(bx - 0.55, by, heading=0.0, tol=0.1)
        sim.caption = "over the basket, let go"
        over = {"left": np.array([bx - 0.05, by + 0.08, 0.75]), "right": np.array([bx - 0.05, by - 0.08, 0.75])}
        sim.reach(over, 1.5)
        for s in ("left", "right"):
            sim.release(s)
        sim.hold(1.5)
        sim.caption = "arms back"
        sim.arms_home()
        sim.hold(1.0)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    except RuntimeError as e:
        result["fell"] = False
        result["error"] = str(e)
    result["sheet_on_bed_end"] = sim.cloth_on_bed()
    result["sheet_in_basket"] = sim.cloth_in_basket()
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
