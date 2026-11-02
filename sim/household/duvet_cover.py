"""Task: put fresh covers on the two duvets. Two single duvets lie side by side on the made bed, each with its fresh
cover started over its head end (about 55 % on, linen.py; covers open on the short end, hotel style). For each duvet
the robot stands beside the bed on that duvet's side, facing the bed, and repeats:

  - the foot-side hand grips the cover's opening, both layers (the points within 0.4 m: about half the opening of a
    single cover), and sweeps it 0.4 m toward the foot, outward from the body;
  - the other hand holds the duvet through the cover just above the opening, so the duvet does not slide along;
  - let go, step along to the opening, again.

Measured in the bench with bodiless hands first (docs/household-sim.md): held duvet 54 -> 100 % in 3 strokes; free
duvet 100 % in 4 but it slid 0.5 m. One wide duvet (1.74 m opening) only reached 50 % on the robot: a hand grips too
little of it.

    .venv/bin/python duvet_cover.py [--robot r1]
"""

from __future__ import annotations

import json

import numpy as np

import apartment as A
import bags
import linen as L
from sim import Fell, Sim, cli

STROKE = 0.4
GOAL = 0.95


def run(opts: dict, summary: str | None) -> dict:
    lay = opts.get("layout", A.L)
    sim = Sim(**opts, start=lay.start, linen=("cover",), cloths=("sheet",))
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    foot = cy - bl / 2
    op = bags.opening(L.S.cover_count)
    half = L.S.duvet_size[1] / 2
    result = {"task": "duvet_cover", "robot": sim.robot}

    def inside(k):
        return L.inside(sim.m, sim.d, f"cover{k}", L.S.cover_count, sim.cloth_xyz(f"duvet{k}").mean(axis=0), 0.0, half)

    def opening(k):
        return sim.cloth_xyz(f"cover{k}")[op]

    try:
        sim.caption = "two duvets on the bed, their fresh covers started over the head ends"
        sim.hold(1.0)
        d0 = {k: sim.cloth_xyz(f"duvet{k}").mean(axis=0) for k in L.DUVETS}
        for k in L.DUVETS:
            result[f"duvet{k}_start"] = inside(k)
        sim.caption = "walk to the bedroom"
        for wx, wy in lay.route_bed:
            sim.walk_to(wx, wy, tol=0.15)
        for k, side in ((2, "right"), (1, "left")):
            sign = 1 if side == "right" else -1
            x_side = cx + sign * (bw / 2 + 0.3)        # 0.3 m off: the cover's hem hangs to the floor nearer in
            yaw = np.pi if side == "right" else 0.0
            pull_hand = "left" if side == "right" else "right"     # toward the foot when facing the bed
            edge_x = cx + sign * bw / 2
            best, stale = inside(k), 0
            for stroke in range(12):
                if inside(k) >= GOAL or stale >= 3:
                    break
                E = opening(k)
                ey = float(np.median(E[:, 1]))
                sim.caption = f"duvet {k}: pull its cover down ({inside(k):.0%} on)"
                sim.walk_to(x_side, ey + 0.1, heading=yaw, tol=0.06)
                ez = float(np.median(E[:, 2])) + 0.02
                want = np.array([edge_x - sign * 0.15, ey])
                g = E[np.argmin(np.linalg.norm(E[:, :2] - want, axis=1))] + np.array([0, 0, 0.02])
                sim.reach_over({pull_hand: g}, 1.4, waist=True, clear=0.04)
                got = sim.grab(pull_hand, cloths=(f"cover{k}",), verts={f"cover{k}": op}, radius=0.4, max_pts=10)
                # (holding the duvet with the other hand needs a reach across the body the arm cannot make: it missed
                # by 0.32 m on the robot; without the hold the duvet slides along a little, measured 0.5 m per duvet)
                if got:
                    sim.reach({pull_hand: sim.grasp_point(pull_hand) + np.array([0.0, -STROKE, 0.05])}, 1.5,
                              waist=True)
                sim.release(pull_hand)
                sim.arms_home(1.0)
                now = inside(k)
                result.setdefault(f"duvet{k}_after_stroke", []).append(now)
                stale = 0 if now > best + 0.01 else stale + 1
                best = max(best, now)
            if k == 2:   # round the foot of the bed to the other side
                sim.caption = "walk round the foot of the bed"
                here = sim.r.base_pos(sim.d)
                sim.step_to(here[0], foot - 0.6, tol=0.08, timeout=15)
                sim.walk_to(cx - (bw / 2 + 0.3), foot - 0.6, heading=0.0, tol=0.1)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    for k in L.DUVETS:
        result[f"duvet{k}_inside"] = inside(k)
        if "duvet1_start" in result:
            result[f"duvet{k}_moved_m"] = round(float(np.linalg.norm(sim.cloth_xyz(f"duvet{k}").mean(axis=0)[:2]
                                                                    - d0[k][:2])), 3)
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "duvet_cover")
