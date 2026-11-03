"""Two single-pillow scenes on a small single bed (1.0 x 2.0 m):

  pillow_off  the robot at the foot of the bed; one pillow in a dirty (grey) pillowcase, fully on: take the case off,
              the pillow stays on the bed. First method: one hand holds the pillow down through the case, the other
              takes the case's opening (both layers) and draws it back toward the robot, a stroke at a time, so the
              case slides off the held pillow (the holding hand is kept where it is during the pull: with the waist
              free it swung with the trunk and dragged the pillow off the bed, measured).
  pillow_on   the robot at the long side of the bed; a bare pillow and a clean (blue) pillowcase lie end to end in
              front of it near the edge, the case's opening facing the pillow's end (at the foot, the case lay 0.75 m
              out of reach). Put the case on. First method: the right hand lifts the case's top layer at the opening,
              the left holds the pillow from above and pushes it in along the bed, a stroke at a time. Not expected
              to work yet: it is the scene to learn on.

    .venv/bin/python worker.py '{"task": "pillow_off", "robot": "r1"}'
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np

import apartment as A
import bags
import linen as L
from sim import Fell, Sim

SMALL = dataclasses.replace(A.L, bed_size=(1.0, 2.0))
DIRTY = (0.55, 0.53, 0.48, 1.0)       # a used, greyish-yellow case
CLEAN = (0.45, 0.62, 0.86, 1.0)       # a fresh blue case
PARAMS = {
    "stand_back": (0.2, (0.08, 0.4)),     # m behind the foot edge
    "hold_dy": (0.25, (0.05, 0.5)),       # m from the pillow's near end where the hold hand presses (pillow_off)
    "pull": (0.25, (0.1, 0.4)),           # m per stroke
    "lift": (0.06, (0.0, 0.15)),
    "grip_r": (0.2, (0.08, 0.35)),
    "strokes": (6, (2, 10)),
    "apart_dx": (0.0, (-0.1, 0.1)),       # unused for now (scene layout knob)
}


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


GAP = 0.03          # m between the pillow's end and the case's opening (pillow_on)


def _scene(opts, apart, pillow_xy=None, start=None):
    L.CASE_ONE = True
    L.CASE_APART = apart
    L.PILLOW_XY = pillow_xy
    lay = SMALL
    cx, cy = lay.bed_center
    foot = cy - lay.bed_size[1] / 2
    o = {k: v for k, v in opts.items() if k not in ("layout", "start", "skip_routes")}
    sim = Sim(**o, layout=lay, start=start or (cx, foot - 0.65, np.pi / 2), skip_routes=True, linen=("case",),
              cloths=(), tools=("pillow1",), static_sheet=True, prepared=False)
    return sim, lay, cx, foot


def side_layout(lay=SMALL):
    """pillow_on: the junction (pillow end / case opening) 0.2 m toward the foot from the bed's middle, the pillow 0.26 m
    in from the robot's (west) edge; the robot stands west of the bed facing east, square to the junction."""
    cx, cy = lay.bed_center
    west = cx - lay.bed_size[0] / 2
    hy = L.S.pillow_half[1]
    j = cy - 0.2
    pillow = (west + 0.26, j - GAP / 2 - hy)
    apart = (0.0, 2 * hy + GAP)
    return west, j, pillow, apart


def inside(sim) -> float:
    """Share of the pillow's length inside the case. bags.covered compares positions along the length only, so a
    pillow on the floor beside the case read 97 % in (measured): the pillow's centre must also be within the case's
    width and height."""
    p = sim.body_pos("pillow1")
    C = sim.cloth_xyz("case1")
    lo, hi = C.min(axis=0) - 0.03, C.max(axis=0) + 0.03
    if not (lo[0] <= p[0] <= hi[0] and lo[2] <= p[2] <= hi[2]):
        return 0.0
    return L.inside(sim.m, sim.d, "case1", L.S.case_count, p, 0.0, L.S.pillow_half[1])


def on_bed(sim) -> bool:
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    p = sim.body_pos("pillow1")
    return bool(abs(p[0] - cx) < bw / 2 + 0.05 and abs(p[1] - cy) < bl / 2 + 0.05 and p[2] > lay.mattress_top)


def run_off(opts: dict, summary) -> dict:
    sim, lay, cx, foot = _scene(opts, None)
    sim.tint("case1", DIRTY)
    result = {"task": "pillow_off", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    op = bags.opening(L.S.case_count)
    half = L.S.pillow_half
    try:
        sim.caption = "a pillow in a dirty pillowcase"
        sim.hold(2.0)
        result["case_start"] = inside(sim)
        sim.walk_to(cx, foot - P(sim, "stand_back"), heading=np.pi / 2, tol=0.05)
        for s in range(int(P(sim, "strokes"))):
            if inside(sim) <= 0.05:
                break
            sim.caption = f"hold the pillow, draw the case off ({inside(sim):.0%} still in)"
            p = sim.body_pos("pillow1")
            hold = p + np.array([0.0, -half[1] + P(sim, "hold_dy"), half[2] + 0.01])
            E = sim.cloth_xyz("case1")[op]
            g = E.mean(axis=0) + np.array([0, 0, 0.02])
            sim.reach_over({"left": hold, "right": g}, 1.4, waist=True, clear=0.05)
            sim.grip("pillow1", "left")
            sim.grab("right", cloths=("case1",), verts={"case1": op}, radius=P(sim, "grip_r"), max_pts=8)
            sim.reach({"right": sim.grasp_point("right") + np.array([0.0, -P(sim, "pull"), P(sim, "lift")]),
                       "left": sim.grasp_point("left")}, 1.2, waist=True)
            sim.release("right")
            sim.grip("pillow1", "left", on=False)
            sim.arms_home(0.6)
            result.setdefault("case_after_stroke", []).append(inside(sim))
            if inside(sim) <= 0.08:
                break
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    result["case_inside"] = inside(sim)
    result["pillow_on_bed"] = on_bed(sim)
    out = sim.close(summary, **result)
    return out


def run_on(opts: dict, summary) -> dict:
    west, j, pillow_xy, apart = side_layout()
    sim, lay, cx, foot = _scene(opts, apart, pillow_xy, start=(west - 0.65, j, 0.0))
    sim.tint("case1", CLEAN)
    result = {"task": "pillow_on", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    op = bags.opening(L.S.case_count)
    nx = L.S.case_count[0]
    half = L.S.pillow_half
    try:
        sim.caption = "a bare pillow and a clean pillowcase"
        sim.hold(2.0)
        result["case_start"] = inside(sim)
        sim.walk_to(west - P(sim, "stand_back"), j, heading=0.0, tol=0.05)
        for s in range(int(P(sim, "strokes"))):
            if inside(sim) >= 0.9:
                break
            sim.caption = f"open the case, push the pillow in ({inside(sim):.0%} in)"
            E = sim.cloth_xyz("case1")[op[:nx]]                    # the top layer of the opening
            g = E.mean(axis=0) + np.array([0, 0, 0.02])
            p = sim.body_pos("pillow1")
            push = p + np.array([0.0, -half[1] + P(sim, "hold_dy"), half[2] + 0.01])
            sim.reach_over({"right": g, "left": push}, 1.4, waist=True, clear=0.05)
            sim.grab("right", cloths=("case1",), verts={"case1": op[:nx]}, radius=P(sim, "grip_r"), max_pts=4)
            sim.reach({"right": sim.grasp_point("right") + np.array([0, 0, P(sim, "lift")]),
                       "left": sim.grasp_point("left")}, 0.6, waist=True)          # open it
            sim.grip("pillow1", "left")
            sim.reach({"left": sim.grasp_point("left") + np.array([0.0, P(sim, "pull"), 0.0]),
                       "right": sim.grasp_point("right")}, 1.2, waist=True)
            sim.grip("pillow1", "left", on=False)
            sim.release("right")
            sim.arms_home(0.6)
            result.setdefault("case_after_stroke", []).append(inside(sim))
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    result["case_inside"] = inside(sim)
    result["pillow_on_bed"] = on_bed(sim)
    out = sim.close(summary, **result)
    return out
