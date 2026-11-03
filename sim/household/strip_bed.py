"""Task: strip the bed. The G1 walks from the bedroom door to the foot of the bed, takes the hanging end of the flat
sheet in both hands, walks backwards to pull it off the mattress, carries it to the laundry basket and lets go.

    .venv/bin/python strip_bed.py --video out/strip_bed.mp4 --summary out/strip_bed.json

Prints one JSON line per event and a summary: whether it fell, how much of the sheet is still on the bed and how
much is in the basket. Nothing is scripted in joint space: the walking is Unitree's policy driven by velocity
commands, the arms are inverse kinematics to points on the cloth found in the simulation.
"""

from __future__ import annotations

import json

import numpy as np

import apartment as A
from sim import Fell, Sim, cli


def foot_points(sim: Sim, xs=(-0.25, 0.25)) -> dict:
    """One point on the sheet per hand at the foot of the bed (left = -x when facing +y), the one this robot's arm
    reaches best from where it stands: candidates on top of the mattress just behind its edge and where the sheet
    hangs over the edge, scored by the arm's inverse kinematics (the G1 reaches the top; the R1, shorter-armed with no
    waist pitch, takes the edge)."""
    p = sim.cloth_xyz()
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    top = sim.layout.mattress_top
    near = p[(p[:, 1] > foot - 0.08) & (p[:, 1] < foot + 0.3) & (p[:, 2] > top - 0.2)]
    out = {}
    for side, dx in zip(("left", "right"), xs):
        cand = near[np.argsort(np.abs(near[:, 0] - (cx + dx)))[:8]]
        scores = []
        for q in cand:
            sim.ik.solve(sim.d, {side: q + [0, 0, 0.01]}, waist=True, iters=60)
            scores.append(sim.ik.err[side] + 0.2 * abs(q[0] - (cx + dx)))
        out[side] = cand[int(np.argmin(scores))]
    return out


def strip(sim: Sim, result: dict):
    """The job itself from wherever the robot stands in the bedroom: to the foot of the bed, pinch, pull, let go
    beside the basket (autoclean.py chains it after navigating there)."""
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    sim.caption = "walk to the foot of the bed"
    sim.walk_to(cx, foot - 0.30, heading=np.pi / 2)

    sim.caption = "reach for the hanging end of the sheet"
    pts = foot_points(sim)
    result["grasp_targets"] = {s: [round(float(v), 3) for v in p] for s, p in pts.items()}
    err = sim.reach_over({s: p + np.array([0, 0.0, 0.01]) for s, p in pts.items()}, 2.5, waist=True)
    for _ in range(2):
        if max(err.values()) <= 0.06:
            break
        # out of reach from here (the R1 has shorter arms and no waist pitch): step closer and try again
        short = max(err.values())
        result["stepped_closer_m"] = round(result.get("stepped_closer_m", 0) + min(short, 0.12), 3)
        sim.arms_home(0.8)
        here = sim.r.base_pos(sim.d)
        sim.step_to(here[0], here[1] + min(short, 0.12), tol=0.03)
        pts = foot_points(sim)
        err = sim.reach_over({s: p + np.array([0, 0.0, 0.01]) for s, p in pts.items()}, 2.5, waist=True)
    for side in ("left", "right"):   # no cloth within the pinch yet: press the fingers down into it
        near = sim.pinch.nearest(sim.d, side)
        if near and near[0][0] > 0.09:
            sim.reach({side: sim.grasp_point(side) + np.array([0.0, 0.03, -0.05])}, 0.8, waist=True)
    sim.caption = "pinch"
    got = {s: sim.grab(s) for s in ("left", "right")}
    result["pinched_vertices"] = got
    if not any(got.values()):
        raise RuntimeError("nothing within reach to pinch")

    sim.caption = "pull: walk backwards holding the sheet"
    # No lift first: lifting the pinched end up and back tipped the G1 forward onto the bed (measured); walking
    # back with the hands where they pinched drags the sheet off at about 0.17 m/s, pillow and all.
    sim.walk_to(cx, max(foot - 2.3, sim.layout.bed_wall_y + 0.45), tol=0.12, timeout=40, backwards=True, vmax=0.3)
    result["sheet_on_bed_after_pull"] = sim.cloth_on_bed()

    sim.caption = "stand still"
    # the robot leans back against the sheet while it pulls; lifting the gathered sheet then pulled 20 N on each
    # pinch, both slipped and the G1 fell over backwards (measured). It carries it as it holds it instead.
    sim.hold(1.0)
    sim.caption = "side-step to the laundry basket"
    # Turning with the sheet in hand wraps it round the legs: the G1 tripped (measured). The basket is beside
    # the end of the pull, so the robot side-steps to it without turning and drops the sheet at its side.
    bx, by = sim.layout.basket
    held = [s for s in ("left", "right") if sim.pinch.held[s]]
    if held:   # the sheet is off the bed now and light: raise its edge a little so the feet don't step on it
        sim.reach({s: sim.grasp_point(s) + np.array([0.0, -0.05, 0.10]) for s in held}, 2.0)
    here = sim.r.base_pos(sim.d)
    if sim.robot != "r1":
        sim.step_to(bx - 0.3, here[1], tol=0.06, timeout=12)
    # (the R1 does not side-step with the sheet in hand: at 0.38, the least sideways command it steps at, it
    # tipped over dragging the sheet, and 0.3 m from the basket's centre its wider body hit the rim; it lets the
    # sheet go where it stands, off the bed beside the basket)
    sim.caption = "beside the basket, let go"
    held = [s for s in ("left", "right") if sim.pinch.held[s]]
    side = {"left": np.array([bx - 0.12, by + 0.05, 0.55]), "right": np.array([bx + 0.02, by - 0.02, 0.5])}
    if held:
        sim.reach({s: side[s] for s in held}, 2.0)
    for s in ("left", "right"):
        sim.release(s)
    sim.hold(1.5)
    sim.caption = "arms back"
    sim.arms_home()
    sim.hold(1.0)


def run(opts: dict, summary: str | None) -> dict:
    sim = Sim(**{"start": opts.get("layout", A.L).start, **opts})
    sim.tint("sheet", (0.62, 0.62, 0.64, 1.0))         # the old sheet: grey
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    result = {"task": "strip_bed", "robot": sim.robot}
    try:
        sim.caption = "G1 settles; the sheet drapes over the bed"
        sim.hold(1.0)
        result["sheet_on_bed_start"] = sim.cloth_on_bed()

        sim.caption = "walk to the bedroom"
        sim.walk_route(sim.layout.route_bed)
        strip(sim, result)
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
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "strip_bed")
