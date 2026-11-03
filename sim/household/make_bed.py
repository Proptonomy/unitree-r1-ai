"""Task: make the bed with a clean flat sheet, the way one person does it alone: the sheet lies folded in half on the
foot half of the bed (its free edge at the foot); the robot takes the right-hand free corner, walks up the right side
of the bed pulling it to the head, walks round the foot, and does the same with the left corner on the left side.

    .venv/bin/python make_bed.py [--robot r1]

Measured: the share of the mattress top the sheet covers (rasterised from the cloth's triangles), how far toward the
head the free edge got, and whether the robot fell.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

import apartment as A
import strokes
from sim import Fell, Sim, cli

CELL = 0.05
PARAMS = {   # the feedback loop's knobs (autoloop.py): default, range
    "standoff": (0.1, (0.04, 0.4)),       # m from the bed edge to the robot's base (G1 reach at mattress height ~0.45)
    "outer_inset": (0.06, (0.0, 0.2)),    # m in from the bed edge for the outer hand's grip
    "inner_inset": (0.22, (0.1, 0.45)),   # m in from the bed edge for the inner hand's grip (0.3 was out of reach)
    "grip_dy": (0.08, (0.0, 0.2)),        # m the two grips sit apart along the bed
    "grip_r": (0.35, (0.15, 0.5)),
    "max_pts": (6, (2, 12)),
    "stroke": (0.6, (0.25, 0.8)),         # m the edge is carried toward the head per stroke
    "lift": (0.06, (0.0, 0.2)),           # real G1 lifts 0.15 (docs/unitree-bed-dataset.md)
    "stroke_sec": (3.6, (2.0, 6.0)),
    "strokes": (3, (2, 6)),               # strokes per side
    "stand_dy": (-0.05, (-0.3, 0.2)),     # m the robot stands head-ward (+) of the free edge
    **strokes.PARAMS,    # line, or a recorded pull's shape (strokes.py) for the edge_pass strokes
}


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


def fold_sheet(sim: Sim) -> dict:
    """Fold the sheet in half across its length: the head half turned over onto the foot half."""
    m, d = sim.m, sim.d
    nx, ny = sim.layout.sheet_count
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "sheet")
    a = m.flex_vertadr[f]
    bodies = m.flex_vertbodyid[a:a + nx * ny]
    p0 = m.body_pos[bodies].copy()
    yc = (p0[:, 1].min() + p0[:, 1].max()) / 2
    for k, b in enumerate(bodies):
        if p0[k, 1] > yc:
            j = m.body_jntadr[b]
            d.qpos[m.jnt_qposadr[j + 1]] = (2 * yc - p0[k, 1]) - p0[k, 1]       # mirrored across the fold line
            d.qpos[m.jnt_qposadr[j + 2]] = 0.03                                 # lying on the bottom layer
    mujoco.mj_forward(m, d)
    return {"fold_y": float(yc), "bodies": bodies, "p0": p0, "nx": nx, "ny": ny}


def coverage(sim: Sim) -> float:
    """Share of the mattress top under the sheet: each cloth triangle sampled and marked on a 5 cm grid."""
    m, d = sim.m, sim.d
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    grid = np.zeros((int(bw / CELL), int(bl / CELL)), bool)
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "sheet")
    a, n = m.flex_vertadr[f], m.flex_vertnum[f]
    P = d.flexvert_xpos[a:a + n]
    tri = m.flex_elem[m.flex_elemdataadr[f]:m.flex_elemdataadr[f] + 3 * m.flex_elemnum[f]].reshape(-1, 3)
    w = np.array([(i / 6, j / 6, 1 - (i + j) / 6) for i in range(7) for j in range(7 - i)])
    pts = (w[None, :, :, None] * P[tri][:, None, :, :]).sum(axis=2).reshape(-1, 3)
    pts = pts[pts[:, 2] > lay.mattress_top - 0.03]
    i = ((pts[:, 0] - (cx - bw / 2)) / CELL).astype(int)
    j = ((pts[:, 1] - (cy - bl / 2)) / CELL).astype(int)
    ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    grid[i[ok], j[ok]] = True
    return round(float(grid.mean()), 3)


def corner(sim: Sim, fold: dict, side_of_bed: str, hand: str) -> np.ndarray:
    """The free corner of the folded-over layer on one side of the bed, the point near it this hand reaches best."""
    nx, ny = fold["nx"], fold["ny"]
    P = sim.cloth_xyz()
    cols = range(nx - 3, nx) if side_of_bed == "right" else range(0, 3)
    cand = [P[ix * ny + iy] for ix in cols for iy in range(ny - 3, ny)]       # the head edge, now at the foot
    best, err = None, 9.0
    for q in cand:
        sim.ik.solve(sim.d, {hand: q}, waist=True, iters=60)
        if sim.ik.err[hand] < err:
            best, err = q, sim.ik.err[hand]
    return best


def pull_up_side(sim: Sim, fold: dict, side_of_bed: str, result: dict):
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    foot, head = cy - bl / 2, cy + bl / 2
    x_side = cx + (bw / 2 + 0.38) * (1 if side_of_bed == "right" else -1)
    hand = "left" if side_of_bed == "right" else "right"          # the hand nearer the bed
    sim.caption = f"{side_of_bed} side: take the free corner"
    # stand beside the corner, a little behind it, so the bed-side hand meets it in front (the left corner was behind
    # the robot when it stood at a fixed spot)
    nx, ny = fold["nx"], fold["ny"]
    ix = nx - 1 if side_of_bed == "right" else 0
    c = sim.cloth_xyz()[ix * ny + ny - 1]
    sim.walk_to(x_side, min(c[1] - 0.15, foot - 0.1), heading=np.pi / 2, tol=0.06)
    q = corner(sim, fold, side_of_bed, hand)
    sim.reach_over({hand: q + [0, 0, 0.01]}, 2.0, waist=True)
    held = [hand] if sim.grab(hand) else []
    result.setdefault("pinched", {})[side_of_bed] = len(held)
    if not held:
        sim.arms_home()
        return
    # (holding the corner and a second point 0.4 m in with the other hand was worse: 37 -> 39 %, and the G1 fell)
    edge_x = cx + (bw / 2 - 0.05) * (1 if side_of_bed == "right" else -1)
    sim.reach({hand: np.array([edge_x, sim.grasp_point(hand)[1] + 0.05, lay.mattress_top + 0.12])}, 1.5)
    sim.caption = f"{side_of_bed} side: walk to the head of the bed pulling the corner"
    sim.walk_to(x_side, head - 0.75, tol=0.08, vmax=0.3)
    sim.reach({h: sim.grasp_point(h) + np.array([0.0, 0.1, lay.mattress_top + 0.03 - sim.grasp_point(h)[2]])
               for h in held}, 1.2)
    for h in held:
        sim.release(h)
    sim.hold(0.5)
    sim.arms_home()
    result.setdefault("coverage_after", {})[side_of_bed] = coverage(sim)


def edge_pass(sim: Sim, fold: dict, side_of_bed: str, result: dict, strokes: int | None = None):
    """Both hands take a fistful of the folded-over layer's free edge on this side of the bed and the robot
    side-steps toward the head holding them, a stroke at a time (the method that works for the duvet cover; one
    corner per side dragged the layer into a V and stalled at 47 %)."""
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    head = cy + bl / 2
    sign = 1 if side_of_bed == "right" else -1
    x_side = cx + sign * (bw / 2 + P(sim, "standoff"))
    yaw = np.pi if side_of_bed == "right" else 0.0
    nx, ny = fold["nx"], fold["ny"]
    strokes = int(strokes or P(sim, "strokes"))
    free = [ix * ny + ny - 1 for ix in range(nx)]                 # the head edge, folded over to the foot
    edge_x = cx + sign * bw / 2
    for _ in range(strokes):
        E = sim.cloth_xyz()[free]
        near = E[(E[:, 0] - cx) * sign > 0]
        ey = float(np.median(near[:, 1])) if len(near) else float(np.median(E[:, 1]))
        if ey > head - 0.2:
            break
        sim.caption = f"{side_of_bed} side: pull the sheet's free edge up ({coverage(sim):.0%} of the mattress)"
        sim.walk_to(x_side, ey + P(sim, "stand_dy"), heading=yaw, tol=0.06)
        ez = float(np.median(near[:, 2])) if len(near) else lay.mattress_top + 0.03
        ez = max(ez, lay.mattress_top + 0.03)     # never into the mattress (a hand pressing on it tipped the G1)
        dy = P(sim, "grip_dy")
        outer = np.array([edge_x - sign * P(sim, "outer_inset"), ey - dy, ez + 0.02])
        inner = np.array([edge_x - sign * P(sim, "inner_inset"), ey + dy, ez + 0.02])
        grips = {"left": outer, "right": inner} if side_of_bed == "right" else {"right": outer, "left": inner}
        sim.reach_over(grips, 1.6, waist=True, clear=0.04)
        got = {h: sim.grab(h, cloths=("sheet",), verts={"sheet": free}, radius=P(sim, "grip_r"),
                           max_pts=int(P(sim, "max_pts"))) for h in grips}
        if any(got.values()):
            delta = [0.0, min(P(sim, "stroke"), head - 0.25 - sim.grasp_point(list(grips)[0])[1]), P(sim, "lift")]
            if not strokes.pull(sim, list(grips), delta, P(sim, "stroke_sec"), step=True, waist=None):
                sim.carry_stroke(list(grips), delta, sec=P(sim, "stroke_sec"))
        for h in grips:
            sim.release(h)
        sim.arms_home(0.6)
        result.setdefault("coverage_after_stroke", []).append(coverage(sim))


def run(opts: dict, summary: str | None) -> dict:
    lay = opts.get("layout", A.L)
    sim = Sim(**{"start": lay.start, **opts}, tools=())
    sim.tint("sheet", (0.45, 0.62, 0.86, 1.0))         # the fresh sheet: blue
    result = {"task": "make_bed", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    try:
        # the pillow waits on the chest of drawers while the sheet goes on
        pj = sim.m.body_jntadr[mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "pillow")]
        sim.d.qpos[sim.m.jnt_qposadr[pj]:sim.m.jnt_qposadr[pj] + 3] = [3.66, 5.6, 1.1]
        fold = fold_sheet(sim)
        sim.caption = "a clean sheet lies folded on the bed"
        sim.hold(1.5)
        result["coverage_start"] = coverage(sim)
        sim.caption = "walk to the bedroom"
        sim.walk_route(lay.route_bed)
        cx, cy = lay.bed_center
        foot = cy - lay.bed_size[1] / 2
        for rnd, side in enumerate(("right", "left", "right", "left")):
            edge_pass(sim, fold, side, result)
            if coverage(sim) >= 0.85 or rnd == 3 or opts.get("trial"):
                break
            # back off and round the foot of the bed to the other side, clear of the cloth hanging over the foot
            sim.caption = "walk round the foot of the bed"
            here = sim.r.base_pos(sim.d)
            sim.step_to(here[0], foot - 0.6, tol=0.08, timeout=15)
            other = "left" if side == "right" else "right"
            sim.walk_to(cx + (1 if other == "right" else -1) * (lay.bed_size[0] / 2 + 0.25), foot - 0.6,
                        heading=np.pi if other == "right" else 0.0, tol=0.1)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    result["coverage_end"] = coverage(sim)
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "make_bed")
