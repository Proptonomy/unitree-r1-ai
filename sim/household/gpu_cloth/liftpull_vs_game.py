"""The bench's winning lift_pull (pillow_sweep on3, CPU centre 1.0 at case friction 0.35) against the teleop game's
rules, one constraint at a time, on CPU MuJoCo. Each variant runs a few worlds with small start drifts.

Bench winner: the case hand takes only the top layer's opening row (manip.Pinch, radius 0.24, up to 10 points, fist
slip at manip.FIST_N); the pillow is welded at its middle (5 cm toward the case) with no slip limit and raised level
by 0.095 m (both ends in the air); mouth 0.33 m, one 0.45 m pull per stroke, up to five strokes; the case 3 cm beyond
the pillow (pillow_scenes.GAP), friction 0.35.
The game (sim/teleop/scene.py, case_bench.py --liftpull): pillow held 10 cm from its entering end and raised by
turning about its far bottom edge (the far end stays on the bed); the pillow weld slips past PILLOW_SLIP_N (60 N);
the case lies CASE_GAP (0.15 m) beyond the pillow; case friction 0.5.

    sim/household/.venv/bin/python gpu_cloth/liftpull_vs_game.py out/gpu/pillow_apart_mid_x25 --worlds 3
"""
import argparse
import copy
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_bench as BB   # noqa: E402
import pillow_sweep as S   # noqa: E402

WIN = dict(grip_r=0.24, max_pts=10, above=0.08, hold_dy=0.05, raise_=0.095, mouth=0.33, lp_pull=0.45)


def _turn(b, side, pivot, th, sec):
    """Turn the wrist (and what it holds) about the x axis through `pivot` (n, 3) by th (n,) over sec."""
    i = b.meta["mocap"][side]
    w0, q0 = b.e.mocap_pos[:, i].copy(), b.e.mocap_quat[:, i].copy()
    k = max(1, int(round(sec / 0.02)))
    for j in range(1, k + 1):
        u = j / k
        u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        pos, quat = np.zeros_like(w0), np.zeros_like(q0)
        for w in range(b.n):
            a = th[w] * u
            R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            pos[w] = pivot[w] + R @ (w0[w] - pivot[w])
            mujoco.mju_mulQuat(quat[w], np.array([np.cos(a / 2), np.sin(a / 2), 0, 0]), q0[w])
        b.set_wrist(side, pos, quat)
        b.step(0.02)


def stroke(b, v, active):
    half = b.meta["pillow_half"]
    top = b.meta["mattress_top"]
    n = b.n
    z3 = lambda x, y, z: np.column_stack([x, y, z])
    zero = np.zeros(n)
    pil = b.pillow(1)
    if v["hold_from_end"] is not None:    # the game: on top, this far from the entering (+y) end
        hold = pil + z3(zero, np.full(n, half[1] - v["hold_from_end"]), np.full(n, half[2] + 0.01))
    else:
        hold = pil + z3(zero, np.full(n, WIN["hold_dy"]), np.full(n, half[2] + 0.01))
    S.move_over(b, {"left": hold}, active, sec=1.0)
    b.hand("left", np.where(active, 1.0, 0.0), 0.2)
    b.grip_tool("pillow1", "left", active=active)
    if v["pivot"]:                          # the game: turn about the far bottom edge, the far end on the bed
        far = pil + z3(zero, np.full(n, -half[1]), np.full(n, -half[2]))
        th = np.where(active, np.arcsin(min(0.9, WIN["raise_"] / (2 * half[1]))), 0.0)
        _turn(b, "left", far, th, 0.6)
    else:                                   # the bench: raised level
        S._masked(b, {"left": b.grasp_point("left") + z3(zero, zero, np.full(n, WIN["raise_"]))}, active, 0.8)
    C = b.case_xyz(1)
    g = C[:, S.OP_TOP].mean(1) + z3(zero, zero, np.full(n, WIN["above"]))
    S.move_over(b, {"right": g, "left": b.grasp_point("left")}, active, sec=1.2)
    b.hand("right", np.where(active, 1.0, 0.0))
    got = b.close("right", "case1", verts=S.OP_TOP if v["top_only"] else None,
                  groups=None if v["top_only"] else [[S.TOP, S.BOT]] * n, radius=WIN["grip_r"], max_pts=WIN["max_pts"],
                  active=active)
    gr = b.grasp_point("right")
    S._masked(b, {"right": z3(gr[:, 0], gr[:, 1], np.full(n, top + WIN["mouth"]))}, active, 0.6)
    gl, gr = b.grasp_point("left"), b.grasp_point("right")
    S._masked(b, {"right": gr - z3(zero, np.full(n, WIN["lp_pull"]), zero), "left": gl}, active, 0.9)
    if v["pivot"]:
        _turn(b, "left", far, -th, 0.6)
        gr = b.grasp_point("right")
        S._masked(b, {"right": gr - z3(zero, zero, np.full(n, WIN["raise_"]))}, active, 0.6)
    else:
        gl, gr = b.grasp_point("left"), b.grasp_point("right")
        S._masked(b, {"left": gl - z3(zero, zero, np.full(n, WIN["raise_"])),
                      "right": gr - z3(zero, zero, np.full(n, WIN["raise_"]))}, active, 0.6)
    b.grip_tool("pillow1", "left", on=False)
    b.open("right")
    b.hand("right", 0.0, 0.0)
    b.hand("left", 0.0, 0.2)
    S.withdraw(b)
    return got


def run(m0, st, meta, v, worlds, strokes=5):
    m = copy.deepcopy(m0)
    m.flex_friction[int(meta["cloth"]["case1"]["flex"]), 0] = v["case_mu"]
    if v.get("no_hand_contact"):        # the hands do not touch the pillow (the weld alone holds it)
        for side in ("left", "right"):
            for g in meta["hand_geoms"][side]:
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
    e = BB.CpuEngine(m, st, meta, worlds)
    e.tool_slip_n = v["pillow_slip"]
    b = BB.BatchBench(e)
    drift = np.random.default_rng(1).uniform(-0.01, 0.01, (worlds, 2))
    b.shift_case(np.column_stack([drift[:, 0], drift[:, 1] + v["gap_extra"], np.zeros(worlds)]))
    b.step(1.0)
    done = np.zeros(worlds, bool)
    ins, got = [b.inside(1)], []
    for _ in range(strokes):
        if done.all():
            break
        got.append(stroke(b, v, ~done))
        ins.append(b.inside(1))
        done |= ins[-1] >= 0.9
    ins = np.array(ins)
    bed = b.on_bed(1)
    C = b.case_xyz(1)
    p = b.pillow(1)
    # where the bottom layer ended: its median height against the pillow's centre (below: under the pillow)
    bot_dz = np.median(C[:, S.BOT, 2], axis=1) - p[:, 2]
    return {"enclosed_end": ins[-1].round(3).tolist(), "per_stroke_world0": ins[:, 0].round(3).tolist(),
            "score_mean": round(float((ins[-1] * bed).mean()), 3), "pinched_stroke1": got[0].tolist(),
            "pillow_on_bed": bed.tolist(), "bottom_layer_dz_cm": (100 * bot_dz).round(1).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--worlds", type=int, default=3)
    ap.add_argument("--only", default="", help="comma list of variant names")
    a = ap.parse_args()
    m0, st, meta = BB.load(a.model)
    win = dict(top_only=True, pillow_slip=np.inf, hold_from_end=None, pivot=False, case_mu=0.35, gap_extra=0.0)
    variants = {
        "winner": {},
        "pillow_slip_60": dict(pillow_slip=60.0),
        "hold_10cm_from_end": dict(hold_from_end=0.10),
        "pivot_far_end_on_bed": dict(pivot=True),
        "hold_10cm_and_pivot": dict(hold_from_end=0.10, pivot=True),
        "case_mu_0.5": dict(case_mu=0.5),
        "case_gap_0.15": dict(gap_extra=0.12),
        "both_layers": dict(top_only=False),
        "winner_no_hand_contact": dict(no_hand_contact=True),
        "pillow_slip_60_no_hand_contact": dict(pillow_slip=60.0, no_hand_contact=True),
        "game_all_no_hand_contact": dict(pillow_slip=60.0, hold_from_end=0.10, pivot=True, case_mu=0.5, gap_extra=0.12,
                                         no_hand_contact=True),
        "game_all": dict(pillow_slip=60.0, hold_from_end=0.10, pivot=True, case_mu=0.5, gap_extra=0.12),
    }
    for name, over in variants.items():
        if a.only and name not in a.only.split(","):
            continue
        r = run(m0, st, meta, {**win, **over}, a.worlds)
        print(json.dumps({"variant": name, **r}), flush=True)


if __name__ == "__main__":
    main()
