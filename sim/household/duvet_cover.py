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
import strokes
from sim import Fell, Sim, cli

PARAMS = {
    # two_hand_step: both hands grip the opening (near and far part) and the robot side-steps toward the foot holding
    # them (bench: two hand-wide grips of both layers, 42 -> 100 % in 7 strokes with no pin); step_sweep: one hand,
    # side-stepping; hold_near: the head-side hand holds the duvet, the other sweeps with the arm; sweep: arm only
    # the loop's verdict over the night (scored runs since 04:40): hold_near, two hands (one holds the duvet, the
    # other pulls the cover), R1 mean +0.19 with 52 of 92 runs gaining, G1 +0.05; every one-hand variant lost ground
    "strategy": ("hold_near", ["two_hand_step", "step_sweep", "hold_near", "sweep"]),
    "far_inset": (0.35, (0.2, 0.6)),    # m in from the bed edge for the far hand's grip (two_hand_step)
    "stroke": (0.4, (0.2, 0.6)),          # m the opening is swept toward the foot per stroke
    "grip_r": (0.4, (0.15, 0.5)),         # m around the hand whose opening points it grips
    "max_pts": (10, (4, 20)),             # opening points gripped at most
    "standoff": (0.1, (0.04, 0.35)),      # m from the bed edge to the robot's base
    "grip_inset": (0.15, (0.05, 0.5)),    # m in from the bed edge where the pull hand grips the opening
    "hold_inset": (0.12, (0.05, 0.3)),    # m in from the duvet's near edge where the other hand holds it
    "hold_ahead": (0.15, (0.05, 0.35)),   # m head-ward of the opening for the hold
    "hold_r": (0.22, (0.1, 0.35)),        # m around the hold hand whose duvet points it holds (grid ~0.2 m)
    # the pull hand's shoulder is ~0.2 m to the side of the body: standing level with the opening the hand stopped
    # 0.17 m short of the grip in x and y (measured, G1), so stand head-ward by about that much
    "stand_dy": (0.17, (-0.1, 0.35)),     # m the robot stands head-ward (+) of the opening
    "lift": (0.05, (0.0, 0.2)),           # m the pull hand rises during the stroke (real G1: 0.15, docs/unitree-bed-dataset.md)
    "max_strokes": (10, (4, 16)),
    # grip only opening points lying on top of the mattress: from the side the hand's fistful was mostly the hem
    # hanging down the bed's side, pulled along and drawn back down by gravity on release (springback 0.15-0.2 m)
    "top_only": ("yes", ["yes", "no"]),
    # slide the duvet (in its cover) out toward the robot's edge first, so one fist reaches the whole opening, and
    # back afterwards: from one side only, the far half of the opening never moves and the cover stalls near 45 %
    # (bench, docs/household-sim.md); the robot cannot reach a single duvet's far side (0.6 m+ from its base)
    "shift_out": (0.0, (0.0, 0.3)),       # m the duvet is slid toward the robot first (pulls the duvet out of its cover: measured 61 -> 23 %)
    "shift_grip_r": (0.3, (0.15, 0.45)),
    **strokes.PARAMS,    # line, or a recorded pull's shape (strokes.py) for the held strokes
}
GOAL = 0.95


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


def slide(sim: Sim, k: int, sign: int, x_side: float, yaw: float, dist: float, result: dict):
    """Slide duvet k with its cover sideways by `dist` (+ = toward the robot's side of the bed): both hands take a
    fistful of duvet and cover at two places along it, pull (or push) across the bed, let go; twice along the duvet."""
    if abs(dist) < 0.02:
        return
    names = (f"duvet{k}",)     # the duvet only, through the cover: gripping both took mostly cover points and stepping
    # back pulled the cover off the duvet (63 % -> 0, measured); the cover comes along on the duvet
    D = sim.cloth_xyz(f"duvet{k}")
    y0, y1 = float(D[:, 1].min()), float(D[:, 1].max())
    near_x = (D[:, 0].max() if sign > 0 else D[:, 0].min()) - sign * 0.15
    moved = []
    for yc in (y0 + 0.3 * (y1 - y0), y0 + 0.7 * (y1 - y0)):
        sim.caption = f"duvet {k}: slide it {'out to' if dist > 0 else 'back from'} the edge"
        sim.walk_to(x_side, yc, heading=yaw, tol=0.06)
        goals = {"left": np.array([near_x, yc - sign * 0.2, sim.layout.mattress_top + 0.08]),
                 "right": np.array([near_x, yc + sign * 0.2, sim.layout.mattress_top + 0.08])}
        sim.reach_over(goals, 1.2, waist=True, clear=0.04)
        got = {h: sim.grab(h, cloths=names, radius=P(sim, "shift_grip_r"), max_pts=8) for h in goals}
        c0 = sim.cloth_xyz(f"duvet{k}").mean(axis=0)
        if any(got.values()):
            # step back (or in) holding it: pulling toward the body with the arms alone ran out of reach, the duvet
            # did not move (measured)
            sim.carry_stroke([h for h in goals if got[h]], [sign * dist, 0.0, 0.03], sec=max(1.5, abs(dist) / 0.15))
        for h in goals:
            sim.release(h)
        sim.arms_home(0.8)
        moved.append(round(float(sim.cloth_xyz(f"duvet{k}").mean(axis=0)[0] - c0[0]) * sign, 3))
    result.setdefault(f"duvet{k}_slid", []).append(moved)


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
        sim.hold(4.0)        # the two covers touch in the middle and settle apart in the first seconds (measured)
        d0 = {k: sim.cloth_xyz(f"duvet{k}").mean(axis=0) for k in L.DUVETS}
        for k in L.DUVETS:
            result[f"duvet{k}_start"] = inside(k)
        sim.caption = "walk to the bedroom"
        sim.walk_route(lay.route_bed)
        for k, side in (((2, "right"),) if opts.get("trial") else ((2, "right"), (1, "left"))):
            sign = 1 if side == "right" else -1
            x_side = cx + sign * (bw / 2 + P(sim, "standoff"))
            yaw = np.pi if side == "right" else 0.0
            pull_hand = "left" if side == "right" else "right"     # toward the foot when facing the bed
            hold_hand = "right" if side == "right" else "left"     # toward the head
            edge_x = cx + sign * bw / 2
            slide(sim, k, sign, x_side, yaw, P(sim, "shift_out"), result)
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
                grip_verts = op
                if P(sim, "top_only") == "yes":
                    C = sim.cloth_xyz(f"cover{k}")
                    top = [v for v in op if C[v, 2] > lay.mattress_top + 0.01 and sign * (C[v, 0] - edge_x) < -0.02]
                    grip_verts = top or op
                if P(sim, "strategy") == "two_hand_step":
                    far = np.array([edge_x - sign * P(sim, "far_inset"), ey])
                    gf = E[np.argmin(np.linalg.norm(E[:, :2] - far, axis=1))] + np.array([0, 0, 0.02])
                    # the far grip with the head-side hand (it reaches across less), the near one with the other
                    sim.reach_over({pull_hand: g, hold_hand: gf}, 1.6, waist=True, clear=0.04)
                    r = P(sim, "grip_r")
                    got = sum(sim.grab(h, cloths=(f"cover{k}",), verts={f"cover{k}": grip_verts}, radius=r,
                                       max_pts=int(P(sim, "max_pts"))) for h in (pull_hand, hold_hand))
                else:
                    sim.reach_over({pull_hand: g}, 1.4, waist=True, clear=0.04)
                    got = sim.grab(pull_hand, cloths=(f"cover{k}",), verts={f"cover{k}": grip_verts}, radius=P(sim, "grip_r"),
                                   max_pts=int(P(sim, "max_pts")))
                g0 = sim.grasp_point(pull_hand).copy()
                o0 = float(np.median(opening(k)[:, 1]))
                c0 = sim.cloth_xyz(f"duvet{k}").mean(axis=0)
                if got:
                    delta = np.array([0.0, -P(sim, "stroke"), P(sim, "lift")])
                    sec = max(1.5, P(sim, "stroke") / 0.25)
                    if P(sim, "strategy") == "two_hand_step":
                        if not strokes.pull(sim, [pull_hand, hold_hand], delta, sec, step=True, waist=None):
                            sim.carry_stroke([pull_hand, hold_hand], delta, sec=sec)
                    elif P(sim, "strategy") == "step_sweep":
                        if not strokes.pull(sim, [pull_hand], delta, sec, step=True, waist=None):
                            sim.carry_stroke([pull_hand], delta, sec=sec)
                    elif not strokes.pull(sim, [pull_hand], delta, 1.5, waist=True):
                        sim.reach({pull_hand: g0 + delta}, 1.5, waist=True)
                # per stroke: how far the hand, the opening and the duvet actually went along the bed (m, + = head)
                result.setdefault(f"duvet{k}_stroke_moves", []).append(
                    [got, round(float(sim.grasp_point(pull_hand)[1] - g0[1]), 3),
                     round(float(np.median(opening(k)[:, 1])) - o0, 3),
                     round(float(sim.cloth_xyz(f"duvet{k}").mean(axis=0)[1] - c0[1]), 3)])
                sim.release(pull_hand)
                if held or P(sim, "strategy") == "two_hand_step":
                    sim.release(hold_hand)
                sim.arms_home(1.0)
                now = inside(k)
                result.setdefault(f"duvet{k}_after_stroke", []).append(now)
                result.setdefault(f"duvet{k}_held", []).append(held)
                stale = 0 if now > best + 0.01 else stale + 1
                best = max(best, now)
            slide(sim, k, sign, x_side, yaw, -P(sim, "shift_out"), result)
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
        if f"duvet{k}_start" in result:
            result[f"duvet{k}_gain"] = round(result[f"duvet{k}_inside"] - result[f"duvet{k}_start"], 3)
        if "duvet1_start" in result:
            result[f"duvet{k}_moved_m"] = round(float(np.linalg.norm(sim.cloth_xyz(f"duvet{k}").mean(axis=0)[:2]
                                                                    - d0[k][:2])), 3)
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "duvet_cover")
