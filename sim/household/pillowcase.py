"""Task: put the pillows in their cases and lay them at the head of the bed. Two pillows lie at the foot of the made
bed with their new cases started (closed end over the far end, linen.py). For each: stand at the foot, grip the
case's opening with both hands (both layers), pull it toward you over the pillow in short strokes; then take the
pillow by its sides with both hands, carry it round to the side of the bed near the head and put it down there.

    .venv/bin/python pillowcase.py [--robot r1]

Measured: how much of each pillow is inside its case, where each pillow ended up, falls.
"""

from __future__ import annotations

import json

import numpy as np

import apartment as A
import bags
import linen as L
import strokes
from sim import Fell, Sim, cli

GOAL = 0.92
PARAMS = {   # the feedback loop's knobs (autoloop.py): default, range
    "stand_back": (0.22, (0.1, 0.4)),     # m behind the bed's foot the robot stands
    "corner_in": (0.06, (0.0, 0.15)),     # m in from the pillow's side for the hold
    "corner_up": (0.04, (0.0, 0.12)),     # m up the pillow from its bare end for the hold
    # bench (bodiless hands, pillow held): the whole opening in one fist 48 -> 94 % in 5 strokes, only when pulled past
    # the bare end (stopping 4 cm short stalled at 80 %); half the opening per stroke stalled at 72 %
    "pull_dx": (0.0, (0.0, 0.25)),        # m out from the pillow's centre for the pull grip (0: the whole opening)
    "grip_r": (0.3, (0.08, 0.4)),
    "max_pts": (10, (2, 14)),
    "over": (0.06, (-0.04, 0.15)),        # m the opening is pulled past the pillow's bare end
    "pull_max": (0.25, (0.1, 0.4)),       # m pulled per stroke at most
    "lift": (0.01, (0.0, 0.08)),
    "strokes": (8, (4, 14)),
    "hold": ("yes", ["yes", "no"]),
    # to the head: carry = the hand follows a path along the bed while the robot steps (carry_stroke); step = the
    # old way, side-steps with the arm fixed (moved the pillows 0.2 m of the 1 m, one onto the floor: measured)
    "to_head": ("carry", ["carry", "step"]),
    "head_stroke": (0.35, (0.2, 0.5)),
    **strokes.PARAMS,    # line, or a recorded pull's shape (strokes.py) for case_one's pulls
}


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


def case_inside(sim: Sim, k: int) -> float:
    return L.inside(sim.m, sim.d, f"case{k}", L.S.case_count, sim.body_pos(f"pillow{k}"), 0.0, L.S.pillow_half[1])


def pillow_on_bed_head(sim: Sim, k: int) -> bool:
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    p = sim.body_pos(f"pillow{k}")
    return bool(abs(p[0] - cx) < bw / 2 and cy + bl / 2 - 0.75 < p[1] < cy + bl / 2 and p[2] > lay.mattress_top)


def case_one(sim: Sim, k: int, result: dict):
    """Hold the pillow's bare end with the left hand; with the right hand pull the case's opening toward it, the two
    halves of the opening taking turns, until it is near the holding hand. Holding the pillow is what people do: in
    the measured tests it kept the pillow from sliding (a free pillow slid 1-6 cm a stroke)."""
    lay = sim.layout
    cx, cy = lay.bed_center
    foot = cy - lay.bed_size[1] / 2
    op = bags.opening(L.S.case_count)
    name = f"case{k}"
    p = sim.body_pos(f"pillow{k}")
    half = L.S.pillow_half
    sim.caption = f"pillow {k}: hold its end, pull the case on"
    sim.walk_to(p[0], foot - P(sim, "stand_back"), heading=np.pi / 2, tol=0.05)
    # each hand works its own half: one holds the bare end's corner on its side, the other pulls the opening's
    # other half, then they swap (reaching across the holding arm left the pulling hand 0.26-0.48 m short: measured)
    for stroke in range(int(P(sim, "strokes"))):
        if case_inside(sim, k) >= GOAL:
            break
        pull_hand = "right" if stroke % 2 == 0 else "left"
        hold_hand = "left" if pull_hand == "right" else "right"
        sgn = 1 if pull_hand == "right" else -1
        p = sim.body_pos(f"pillow{k}")
        corner = p + np.array([-sgn * (half[0] - P(sim, "corner_in")), -half[1] + P(sim, "corner_up"), half[2] + 0.005])
        hold = P(sim, "hold") == "yes"
        if hold:
            sim.reach_over({hold_hand: corner}, 1.0, waist=True, clear=0.05)
            sim.grip(f"pillow{k}", hold_hand)
        e = sim.cloth_xyz(name)[op]
        mine = e[(e[:, 0] - p[0]) * sgn > 0] if P(sim, "pull_dx") > 0.02 else e
        em = np.median(mine if len(mine) else e, axis=0)
        g = np.array([p[0] + sgn * P(sim, "pull_dx"), em[1], em[2] + 0.01])
        sim.reach_over({pull_hand: g}, 1.2, waist=True, clear=0.04)
        if sim.grab(pull_hand, cloths=(name,), verts={name: op}, radius=P(sim, "grip_r"),
                    max_pts=int(P(sim, "max_pts"))):
            end_y = sim.body_pos(f"pillow{k}")[1] - half[1]
            pull = float(np.clip(sim.grasp_point(pull_hand)[1] - end_y + P(sim, "over"), 0.0, P(sim, "pull_max")))
            delta = np.array([0.0, -pull, P(sim, "lift")])
            if not strokes.pull(sim, [pull_hand], delta, 1.0, waist=True, kind="pull_to_robot"):
                sim.reach({pull_hand: sim.grasp_point(pull_hand) + delta}, 1.0, waist=True)
        sim.release(pull_hand)
        if hold:
            sim.grip(f"pillow{k}", hold_hand, on=False)
        sim.arms_home(0.5)
        result.setdefault(f"case{k}_after_stroke", []).append(case_inside(sim, k))
    result[f"case{k}_inside"] = case_inside(sim, k)


def to_head(sim: Sim, k: int, side: str, result: dict):
    """Slide the cased pillow up the bed to the head: from the side of the bed, hold its outer side and side-step
    along the bed (no carrying: carrying it at arm's length tipped the G1 over, measured)."""
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    head = cy + bl / 2
    sign = 1 if side == "right" else -1
    x_side = cx + sign * (bw / 2 + 0.25)
    p = sim.body_pos(f"pillow{k}")
    sim.caption = f"pillow {k}: slide it up to the head of the bed"
    here = sim.r.base_pos(sim.d)
    sim.step_to(here[0], here[1] - 0.25, tol=0.08, timeout=6)
    sim.walk_to(x_side, p[1], heading=np.pi if side == "right" else 0.0, tol=0.06)
    hand = "left" if side == "right" else "right"        # the hand toward the head when facing the bed
    p = sim.body_pos(f"pillow{k}")
    g = p + np.array([sign * (L.S.pillow_half[0] + 0.01), 0.05, 0.0])
    sim.reach_over({hand: g}, 1.4, waist=True, clear=0.05)
    sim.grip(f"pillow{k}", hand)
    sim.reach({hand: sim.grasp_point(hand) + np.array([0.0, 0.0, 0.03])}, 0.5)
    target_y = head - 0.42
    for _ in range(8 if P(sim, "to_head") == "carry" else 6):
        p = sim.body_pos(f"pillow{k}")
        if p[1] >= target_y - 0.05 or hand not in sim.tool_held:
            break
        if P(sim, "to_head") == "carry":
            sim.carry_stroke([hand], [0.0, min(P(sim, "head_stroke"), target_y - p[1] + 0.03), 0.0],
                             sec=max(1.2, P(sim, "head_stroke") / 0.3))
        else:
            here = sim.r.base_pos(sim.d)
            sim.step_to(x_side, here[1] + min(0.35, target_y - p[1]), tol=0.05, timeout=6)
    sim.grip(f"pillow{k}", hand, on=False)
    sim.hold(0.5)
    sim.arms_home(0.6)
    result[f"pillow{k}_at"] = [round(float(v), 2) for v in sim.body_pos(f"pillow{k}")]
    result[f"pillow{k}_on_bed_head"] = pillow_on_bed_head(sim, k)


def run(opts: dict, summary: str | None) -> dict:
    lay = opts.get("layout", A.L)
    sim = Sim(**{"start": lay.start, **opts}, linen=("case",), cloths=(), tools=("pillow1", "pillow2"),
              static_sheet=True)
    result = {"task": "pillowcase", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    try:
        sim.caption = "two pillows at the foot of the bed, their new cases started"
        sim.hold(1.0)
        result["case1_start"], result["case2_start"] = case_inside(sim, 1), case_inside(sim, 2)
        sim.caption = "walk to the bedroom"
        sim.walk_route(lay.route_bed)
        cx, cy = lay.bed_center
        foot = cy - lay.bed_size[1] / 2
        for k, side in (((2, "right"),) if opts.get("trial") else ((2, "right"), (1, "left"))):
            case_one(sim, k, result)
            if opts.get("trial"):
                break
            to_head(sim, k, side, result)
            if k == 2:   # back round the foot of the bed
                here = sim.r.base_pos(sim.d)
                sim.walk_to(here[0], foot - 0.5, tol=0.12)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    for k in (1, 2):
        result.setdefault(f"case{k}_inside", case_inside(sim, k))
        result.setdefault(f"pillow{k}_on_bed_head", pillow_on_bed_head(sim, k))
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "pillowcase")
