"""Task: put fresh covers on the two duvets. Two single duvets lie side by side on the made bed, each with its fresh
cover started over its head end (about 55 % on, linen.py; covers open on the short end, hotel style). For each duvet
the robot stands beside the bed on that duvet's side, facing the bed, and repeats:

  - hold_near (default): the head-side hand holds the duvet through the cover on the near edge, just head-ward of the
    opening, so the duvet cannot slide along; the foot-side hand grips the cover's opening (both layers) and sweeps
    it toward the foot. Both hands stay on the robot's own side: holding with a reach across the body missed by
    0.32 m on the robot (measured);
  - sweep: only the foot-side hand, no hold (the duvet slid 0.4-1.7 m along with the cover on the robot: measured).
  - let go, step along to the opening, again.

Measured in the bench with bodiless hands first (docs/household-sim.md): held duvet 54 -> 100 % in 3 strokes; free
duvet 100 % in 4 but it slid 0.5 m.

    .venv/bin/python duvet_cover.py [--robot r1]

PARAMS are the knobs the feedback loop (autoloop.py) searches; a run takes them from Sim(params=...).
"""

from __future__ import annotations

import json

import numpy as np

import apartment as A
import bags
import linen as L
from sim import Fell, Sim, cli

PARAMS = {
    "strategy": ("hold_near", ["hold_near", "sweep"]),
    "stroke": (0.4, (0.2, 0.6)),          # m the opening is swept toward the foot per stroke
    "grip_r": (0.4, (0.15, 0.5)),         # m around the hand whose opening points it grips
    "max_pts": (10, (4, 16)),             # opening points gripped at most
    "standoff": (0.3, (0.15, 0.45)),      # m from the bed edge to the robot's base
    "grip_inset": (0.15, (0.05, 0.3)),    # m in from the bed edge where the pull hand grips the opening
    "hold_inset": (0.12, (0.05, 0.3)),    # m in from the duvet's near edge where the other hand holds it
    "hold_ahead": (0.15, (0.05, 0.35)),   # m head-ward of the opening for the hold
    "hold_r": (0.22, (0.1, 0.35)),        # m around the hold hand whose duvet points it holds (grid ~0.2 m)
    "stand_dy": (0.0, (-0.25, 0.25)),     # m the robot stands head-ward (+) of the opening
    "lift": (0.05, (0.0, 0.2)),           # m the pull hand rises during the stroke (real G1: 0.15, docs/unitree-bed-dataset.md)
    "max_strokes": (10, (4, 16)),
}
GOAL = 0.95


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


def run(opts: dict, summary: str | None) -> dict:
    lay = opts.get("layout", A.L)
    sim = Sim(**{"start": lay.start, **opts}, linen=("cover",), cloths=(), tools=(), static_sheet=True)
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    foot = cy - bl / 2
    op = bags.opening(L.S.cover_count)
    half = L.S.duvet_size[1] / 2
    result = {"task": "duvet_cover", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}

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
        sim.walk_route(lay.route_bed)
        for k, side in ((2, "right"), (1, "left")):
            sign = 1 if side == "right" else -1
            x_side = cx + sign * (bw / 2 + P(sim, "standoff"))
            yaw = np.pi if side == "right" else 0.0
            pull_hand = "left" if side == "right" else "right"     # toward the foot when facing the bed
            hold_hand = "right" if side == "right" else "left"     # toward the head
            edge_x = cx + sign * bw / 2
            best, stale = inside(k), 0
            for stroke in range(int(P(sim, "max_strokes"))):
                if inside(k) >= GOAL or stale >= 3:
                    break
                E = opening(k)
                ey = float(np.median(E[:, 1]))
                sim.caption = f"duvet {k}: pull its cover down ({inside(k):.0%} on)"
                sim.walk_to(x_side, ey + P(sim, "stand_dy"), heading=yaw, tol=0.06)
                held = 0
                if P(sim, "strategy") == "hold_near":
                    D = sim.cloth_xyz(f"duvet{k}")
                    near_x = (D[:, 0].max() if sign > 0 else D[:, 0].min()) - sign * P(sim, "hold_inset")
                    want = np.array([near_x, ey + P(sim, "hold_ahead")])
                    h = D[np.argmin(np.linalg.norm(D[:, :2] - want, axis=1))] + np.array([0, 0, 0.03])
                    sim.reach_over({hold_hand: h}, 1.2, waist=True, clear=0.04)
                    held = sim.grab(hold_hand, cloths=(f"duvet{k}",), radius=P(sim, "hold_r"), max_pts=4)
                want = np.array([edge_x - sign * P(sim, "grip_inset"), ey])
                g = E[np.argmin(np.linalg.norm(E[:, :2] - want, axis=1))] + np.array([0, 0, 0.02])
                sim.reach_over({pull_hand: g}, 1.4, waist=True, clear=0.04)
                got = sim.grab(pull_hand, cloths=(f"cover{k}",), verts={f"cover{k}": op}, radius=P(sim, "grip_r"),
                               max_pts=int(P(sim, "max_pts")))
                if got:
                    sim.reach({pull_hand: sim.grasp_point(pull_hand)
                               + np.array([0.0, -P(sim, "stroke"), P(sim, "lift")])}, 1.5, waist=True)
                sim.release(pull_hand)
                if held:
                    sim.release(hold_hand)
                sim.arms_home(1.0)
                now = inside(k)
                result.setdefault(f"duvet{k}_after_stroke", []).append(now)
                result.setdefault(f"duvet{k}_held", []).append(held)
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
