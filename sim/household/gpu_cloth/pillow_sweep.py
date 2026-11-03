"""Stroke sweeps for the pillowcase on the batched bench: every world draws its own stroke parameters, runs up to five
strokes as the robot scenes do (pillow_scenes.run_off / run_on), and passes or fails. Then a box of parameters
that passes widely is found (PRIM: peel off the slice that most raises the pass rate, a few percent at a time). The
box is checked on fresh samples drawn inside it, and a few settings are confirmed on CPU MuJoCo.

    run_pc.sh batch: export first (export_bench.py --state on --center / --state started --center), then
    run_pc.sh pillow_sweep.py models/pillow_on_mid --task off --worlds 2048 --cpu 4
    run_pc.sh pillow_sweep.py models/pillow_started_mid --task on --worlds 2048 --cpu 4

off (from "on"): the left hand takes the case `take_in` in from its closed end (both layers, an even share, or the
top layer only), the right holds the pillow `hold_in` in from its foot end; the case goes `pull` toward the head
(and `lift` up), the pillow `push` toward the foot. Pass: enclosed <= 0.08 with the pillow on the bed.
on (from "started"): the right hand takes the opening (seam_top: the top layer's edge, as the scene; seam_both: both
edges; top_layer / both_layers: anywhere on them), lifts it `lift`; the left holds the pillow `hold_dy` from its
centre (negative: toward its bare end) and pushes it `push` into the case while the right draws the case `case_pull`
over it. Pass: enclosed >= 0.9 with the pillow on the bed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_bench as BB   # noqa: E402  (puts sim/household on the path)
import bags                # noqa: E402
import linen as L          # noqa: E402

COUNT = L.S.case_count
_, _, _TOP, _BOT = bags.bag_points((1.0, 1.0), COUNT, 0.01)
TOP = sorted(set(_TOP.ravel().tolist()))
BOT = sorted(set(_BOT.ravel().tolist()) - set(TOP))
OP = bags.opening(COUNT)
OP_TOP, OP_BOT = OP[:COUNT[0]], OP[COUNT[0]:]
STROKES = 5

SPACES = {   # name: (lo, hi) for a number, [choices] for a category; max_pts is drawn as an integer
    "off": {"pull": (0.0, 0.4), "push": (0.0, 0.3), "take_in": (0.0, 0.2), "hold_in": (0.05, 0.35),
            "grip_r": (0.15, 0.32), "max_pts": (4, 16), "lift": (0.0, 0.15), "layers": ["both", "top"]},
    # put-on from the robot scene's start (export --state apart: the flat case beyond the pillow's end, opening facing
    # it), the three methods of pillow_scenes.run_on; each world draws a mode, the other modes' numbers are unused
    "on3": {"mode": ["push", "pull_over", "lift_pull"], "grip_r": (0.15, 0.32), "max_pts": (4, 16),
            "above": (0.02, 0.15), "hold_dy": (-0.2, 0.3), "lift": (0.0, 0.15), "pull": (0.1, 0.45),
            "raise": (0.05, 0.25), "mouth": (0.1, 0.4), "lp_pull": (0.3, 0.6)},
    "on": {"grip": ["seam_top", "seam_both", "top_layer", "both_layers"], "grip_r": (0.15, 0.32),
           "max_pts": (4, 16), "lift": (0.0, 0.15), "push": (0.0, 0.4), "case_pull": (0.0, 0.4),
           "hold_dy": (-0.3, 0.0)},
}


def sample(space: dict, n: int, rng, box: dict | None = None) -> dict:
    out = {}
    for k, v in space.items():
        lim = (box or {}).get(k, v)
        if isinstance(v, list):
            out[k] = rng.choice(np.array(lim, dtype=object), n)
        elif k == "max_pts":
            out[k] = rng.integers(int(np.ceil(lim[0])), int(np.floor(lim[1])) + 1, n).astype(float)
        else:
            out[k] = rng.uniform(lim[0], lim[1], n)
    return out


def _stay(b, goals, active):
    """Worlds that are done keep their hands where they are."""
    for s, g in goals.items():
        cur = b.grasp_point(s)
        g[~active] = cur[~active]
    return goals


def move_over(b, goals, active, sec=1.2, clear=0.05):
    """Up, across, down (as Sim.reach_over): straight min-jerk lines swept the hands through the pillow."""
    start = {s: b.grasp_point(s) for s in goals}
    top = b.case_xyz(1)[:, :, 2].max(1)
    z = {s: np.maximum.reduce([start[s][:, 2], goals[s][:, 2], top]) + clear for s in goals}
    up = {s: np.column_stack([start[s][:, :2], z[s]]) for s in goals}
    over = {s: np.column_stack([goals[s][:, :2], z[s]]) for s in goals}
    b.move(_stay(b, up, active), sec * 0.25)
    b.move(_stay(b, over, active), sec * 0.5)
    b.move(_stay(b, {s: g.copy() for s, g in goals.items()}, active), sec * 0.25)


def withdraw(b):
    b.move({s: b.grasp_point(s) + [0.0, 0.0, 0.15] for s in ("left", "right")}, 0.5)


def stroke_off(b, p, active):
    half = b.meta["pillow_half"]
    pil, C = b.pillow(1), b.case_xyz(1)
    closed = C[:, b.meta["closed_end"]].mean(1)
    take = np.column_stack([closed[:, 0], closed[:, 1] - p["take_in"], C[:, :, 2].max(1) + 0.01])
    hold = np.column_stack([pil[:, 0], pil[:, 1] - half[1] + p["hold_in"], pil[:, 2] + half[2] + 0.01])
    move_over(b, {"left": take, "right": hold}, active)
    b.hand("left", 1.0)
    both = p["layers"] == "both"
    box = np.column_stack([p["box_x"], p["box_y"], p["box_z"]]) if "box_x" in p else None   # zeros: no box
    got = b.close("left", "case1", verts=[None if x else TOP for x in both],
                  groups=[[TOP, BOT] if x else None for x in both], radius=p["grip_r"], max_pts=p["max_pts"],
                  active=active, box=box)
    b.hand("right", 1.0, 0.2)
    b.grip_tool("pillow1", "right", active=active)
    a = active.astype(float)
    gl, gr = b.grasp_point("left"), b.grasp_point("right")
    b.move({"left": gl + np.column_stack([0 * a, p["pull"] * a, p["lift"] * a]),
            "right": gr + np.column_stack([0 * a, -p["push"] * a, 0 * a])}, 1.2)
    b.open("left")
    b.grip_tool("pillow1", "right", on=False)
    b.hand("left", 0.0, 0.0)
    b.hand("right", 0.0, 0.2)
    withdraw(b)
    return got


def stroke_on(b, p, active):
    half = b.meta["pillow_half"]
    pil, C = b.pillow(1), b.case_xyz(1)
    g = C[:, OP_TOP].mean(1) + [0.0, 0.0, 0.02]
    push_at = pil + np.column_stack([0 * pil[:, 0], p["hold_dy"], np.full(b.n, half[2] + 0.01)])
    move_over(b, {"right": g, "left": push_at}, active)
    b.hand("right", 1.0)
    mode = p["grip"]
    verts = [OP_TOP if m == "seam_top" else OP if m == "seam_both" else TOP if m == "top_layer" else None for m in mode]
    groups = [[OP_TOP, OP_BOT] if m == "seam_both" else [TOP, BOT] if m == "both_layers" else None for m in mode]
    got = b.close("right", "case1", verts=verts, groups=groups, radius=p["grip_r"], max_pts=p["max_pts"],
                  active=active)
    a = active.astype(float)
    b.move({"right": b.grasp_point("right") + np.column_stack([0 * a, 0 * a, p["lift"] * a]),
            "left": b.grasp_point("left")}, 0.6)
    b.hand("left", 1.0, 0.2)
    b.grip_tool("pillow1", "left", active=active)
    gl, gr = b.grasp_point("left"), b.grasp_point("right")
    b.move({"left": gl + np.column_stack([0 * a, p["push"] * a, 0 * a]),
            "right": gr + np.column_stack([0 * a, -p["case_pull"] * a, 0 * a])}, 1.2)
    b.grip_tool("pillow1", "left", on=False)
    b.open("right")
    b.hand("right", 0.0, 0.0)
    b.hand("left", 0.0, 0.2)
    withdraw(b)
    return got


def _masked(b, goals, mask, sec):
    """Move only the worlds in mask; the others hold still."""
    b.move(_stay(b, {s: np.asarray(g, float).copy() for s, g in goals.items()}, mask), sec)


def stroke_on3(b, p, active):
    """One put-on stroke as pillow_scenes.run_on, per world in its own mode (push / pull_over / lift_pull)."""
    half = b.meta["pillow_half"]
    top = b.meta["mattress_top"] + L.SHEET_T                     # the bench's support: mattress plus sheet
    mode = p["mode"]
    lp, po, pu = active & (mode == "lift_pull"), active & (mode == "pull_over"), active & (mode == "push")
    pp = po | pu
    z3 = lambda a, b_, c: np.column_stack([a, b_, c])
    zero = np.zeros(b.n)
    # lift_pull: hold the pillow and raise its end into the air first
    pil = b.pillow(1)
    hold = pil + z3(zero, p["hold_dy"], np.full(b.n, half[2] + 0.01))
    move_over(b, {"left": hold}, lp, sec=1.0)
    b.hand("left", np.where(lp, 1.0, 0.0), 0.2)
    b.grip_tool("pillow1", "left", active=lp)
    _masked(b, {"left": b.grasp_point("left") + z3(zero, zero, p["raise"])}, lp, 0.8)
    # the opening's top edge (all modes); push / pull_over also bring the other hand to the pillow
    C = b.case_xyz(1)
    g = C[:, OP_TOP].mean(1) + z3(zero, zero, p["above"])
    pil = b.pillow(1)
    hold = pil + z3(zero, p["hold_dy"], np.full(b.n, half[2] + 0.01))
    left = np.where(pp[:, None], hold, b.grasp_point("left"))
    move_over(b, {"right": g, "left": left}, active, sec=1.2)
    b.hand("right", np.where(active, 1.0, 0.0))
    got = b.close("right", "case1", verts=OP_TOP, radius=p["grip_r"], max_pts=p["max_pts"], active=active)
    # open the mouth: lift (push / pull_over) or up to `mouth` above the bed (lift_pull)
    gr = b.grasp_point("right")
    up = np.where(lp, top + p["mouth"], gr[:, 2] + p["lift"])
    _masked(b, {"right": z3(gr[:, 0], gr[:, 1], up)}, active, 0.6)
    b.hand("left", np.where(lp | pp, 1.0, 0.0), 0.2)
    b.grip_tool("pillow1", "left", active=pp)
    # the stroke: push: the pillow in; pull_over: the mouth over the pillow; lift_pull: one long pull, then set down
    gl, gr = b.grasp_point("left"), b.grasp_point("right")
    _masked(b, {"left": gl + z3(zero, np.where(pu, p["pull"], 0.0), zero),
                "right": gr - z3(zero, np.where(po, p["pull"], 0.0), zero)}, pp, 1.2)
    gl, gr = b.grasp_point("left"), b.grasp_point("right")
    _masked(b, {"right": gr - z3(zero, p["lp_pull"], zero), "left": gl}, lp, 0.9)
    gl, gr = b.grasp_point("left"), b.grasp_point("right")
    _masked(b, {"left": gl - z3(zero, zero, p["raise"]), "right": gr - z3(zero, zero, p["raise"])}, lp, 0.6)
    b.grip_tool("pillow1", "left", on=False)
    b.open("right")
    b.hand("right", 0.0, 0.0)
    b.hand("left", 0.0, 0.2)
    withdraw(b)
    return got


def run(engine, task: str, p: dict, settle=1.0) -> dict:
    b = BB.BatchBench(engine)
    if "drift_x" in p:      # the case's start position relative to the pillow, as it drifts on the robot (3 cm seen)
        b.shift_case(np.column_stack([p["drift_x"], p["drift_y"], np.zeros(b.n)]))
    b.step(settle)
    done = np.zeros(b.n, bool)
    ins = [b.inside(1)]
    bed, got = [b.on_bed(1)], []
    for _ in range(STROKES):
        active = ~done
        if not active.any():
            break
        got.append({"off": stroke_off, "on": stroke_on, "on3": stroke_on3}[task](b, p, active))
        ins.append(b.inside(1))
        bed.append(b.on_bed(1))
        done |= (ins[-1] <= 0.08) if task == "off" else (ins[-1] >= 0.9)
    ins, bed = np.array(ins), np.array(bed)
    ok = (ins[-1] <= 0.08) if task == "off" else (ins[-1] >= 0.9)
    case_on_bed = (b.case_xyz(1)[:, :, 2] > b.meta["mattress_top"] - 0.05).mean(1) > 0.5
    return {"pass": ok & bed[-1], "inside": ins, "on_bed": bed, "pinched": np.array(got),
            "case_on_bed": case_on_bed, "sim_s": b.t}


# ---- the region --------------------------------------------------------------------------------------------------
def prim(space, p, y, alpha=0.05, min_support=0.08):
    """Patient rule induction: from the whole space, repeatedly drop the alpha-quantile slice of one number's range (or
    one category) that most raises the pass rate of what is left, down to min_support of the samples. Returns the
    peeling path [(support, pass rate, box)]."""
    n = len(y)
    box = {k: (list(v) if isinstance(v, list) else [float(v[0]), float(v[1])]) for k, v in space.items()}
    inside = np.ones(n, bool)
    path = [(1.0, float(y.mean()), {k: list(v) for k, v in box.items()})]
    while inside.mean() > min_support:
        best = None
        for k, v in space.items():
            x = p[k]
            if isinstance(v, list):
                if len(box[k]) < 2:
                    continue
                for c in box[k]:
                    keep = inside & (x != c)
                    cand = (k, [o for o in box[k] if o != c], keep)
                    if keep.sum() and (best is None or y[keep].mean() > best[0]):
                        best = (y[keep].mean(), cand)
            else:
                xs = x[inside]
                for side in ("lo", "hi"):
                    q = np.quantile(xs, alpha if side == "lo" else 1 - alpha)
                    keep = inside & ((x >= q) if side == "lo" else (x <= q))
                    if keep.sum() == inside.sum() or not keep.sum():
                        continue
                    nb = [q, box[k][1]] if side == "lo" else [box[k][0], q]
                    if best is None or y[keep].mean() > best[0]:
                        best = (y[keep].mean(), (k, nb, keep))
        if best is None or best[0] <= y[inside].mean() - 1e-9:
            break
        k, nb, keep = best[1]
        box[k] = nb
        inside = keep
        path.append((float(inside.mean()), float(y[inside].mean()), {k2: list(v2) for k2, v2 in box.items()}))
    return path


def pick(path, target=0.8, min_support=0.1):
    """The widest box on the path whose pass rate reaches target; else the best rate with at least min_support."""
    ok = [x for x in path if x[1] >= target and x[0] >= min_support]
    if ok:
        return max(ok, key=lambda x: x[0])
    return max([x for x in path if x[0] >= min_support] or path, key=lambda x: x[1])


def marginals(space, p, y, bins=4):
    out = {}
    for k, v in space.items():
        if isinstance(v, list):
            out[k] = {c: round(float(y[p[k] == c].mean()), 3) for c in v if (p[k] == c).any()}
        else:
            e = np.linspace(v[0], v[1], bins + 1)
            out[k] = {f"{e[i]:.2f}-{e[i + 1]:.2f}": round(float(y[(p[k] >= e[i]) & (p[k] <= e[i + 1])].mean()), 3)
                      for i in range(bins)}
    return out


def center_of(space, box):
    return {k: (max(set(v), key=list(v).count) if isinstance(space[k], list) else
                (round((v[0] + v[1]) / 2) if k == "max_pts" else (v[0] + v[1]) / 2)) for k, v in box.items()}


def jsonable(box):
    return {k: ([str(c) for c in v] if isinstance(v[0], str) else [round(float(x), 3) for x in v]) for k, v in box.items()}


REL = {"push": ["grip_r", "max_pts", "above", "hold_dy", "lift", "pull"],
       "pull_over": ["grip_r", "max_pts", "above", "hold_dy", "lift", "pull"],
       "lift_pull": ["grip_r", "max_pts", "above", "hold_dy", "raise", "mouth", "lp_pull"]}


def main_on3(a, m, st, meta, engine):
    """The three put-on methods side by side, scored on the enclosed share at the end (0 if the pillow left the
    bed); per method: the share, the pass rate (>= 0.9), the widest box whose mean share reaches --target, checked on
    fresh samples inside it, and its centre plus one more setting confirmed on CPU."""
    space = SPACES["on3"]
    rng = np.random.default_rng(a.seed)
    p = sample(space, a.worlds, rng)
    t0 = time.perf_counter()
    eng = engine("gpu", a.worlds)
    r = run(eng, "on3", p)
    wall = time.perf_counter() - t0
    y = r["inside"][-1] * r["on_bed"][-1]
    out, boxes = {}, {}
    modes = [md for md in REL if md in space["mode"]]
    for mode in modes:
        rel = REL[mode]
        sel = p["mode"] == mode
        sp = {k: space[k] for k in rel}
        pm = {k: p[k][sel] for k in rel}
        path = prim(sp, pm, y[sel])
        sup, mean, box = pick(path, a.target)
        boxes[mode] = box
        out[mode] = {"worlds": int(sel.sum()), "enclosed_mean": round(float(y[sel].mean()), 3),
                     "pass_rate": round(float((y[sel] >= 0.9).mean()), 3),
                     "pillow_on_bed": round(float(r["on_bed"][-1][sel].mean()), 3),
                     "marginal_enclosed": marginals(sp, pm, y[sel]),
                     "box": {"support": round(sup, 3), "enclosed_mean": round(mean, 3), "limits": jsonable(box)}}
    print(json.dumps({"sweep": {"task": "on3", "worlds": a.worlds, "dup": a.dup, "case_mu": a.case_mu, "hands": a.hands, "wall_s": round(wall, 1),
                                "x_realtime": round(a.worlds * r["sim_s"] / wall, 1), "overflow_bits": eng.overflow()},
                      "methods": out}), flush=True)
    del eng
    # fresh samples inside each method's box; per method the centre first, then random ones
    n3 = a.check_worlds // len(modes)
    q = {k: [] for k in space}
    for i, mode in enumerate(modes):
        qm = sample({k: space[k] for k in space if k != "mode"}, n3, np.random.default_rng(a.seed + 1 + i),
                    {k: v for k, v in boxes[mode].items()})
        c = center_of({k: space[k] for k in REL[mode]}, boxes[mode])
        for k in qm:
            if k in c:
                qm[k][0] = c[k]
        for k in space:
            q[k].append(np.full(n3, mode, dtype=object) if k == "mode" else qm[k])
    q = {k: np.concatenate(v) for k, v in q.items()}
    eng = engine("gpu", len(modes) * n3)
    rq = run(eng, "on3", q)
    yq = rq["inside"][-1] * rq["on_bed"][-1]
    del eng
    picks = [i * n3 + j for i in range(len(modes)) for j in range(a.cpu)]
    sel = {k: v[picks] for k, v in q.items()}
    rc = run(engine("cpu", len(picks)), "on3", sel)
    yc = rc["inside"][-1] * rc["on_bed"][-1]
    print(json.dumps({"box_check": {mode: {"enclosed_mean": round(float(yq[i * n3:(i + 1) * n3].mean()), 3),
                                           "pass_rate": round(float((yq[i * n3:(i + 1) * n3] >= 0.9).mean()), 3)}
                                    for i, mode in enumerate(modes)},
                      "cpu_confirm": [{"setting": {k: (str(sel[k][j]) if isinstance(sel[k][j], str) else round(float(sel[k][j]), 3))
                                                   for k in ["mode"] + REL[str(sel["mode"][j])]},
                                       "enclosed_gpu_cpu": [round(float(yq[picks[j]]), 3), round(float(yc[j]), 3)],
                                       "per_stroke_cpu": [round(float(x), 3) for x in rc["inside"][:, j]]}
                                      for j in range(len(picks))]}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--task", choices=["off", "on", "on3"], required=True)
    ap.add_argument("--case-mu", type=float, default=None, help="the case's friction (linen.CASE_FRICTION / case_mu)")
    ap.add_argument("--modes", default="", help="on3: only these methods (comma list)")
    ap.add_argument("--range", action="append", default=[], metavar="NAME=LO,HI",
                    help="override a parameter's range, e.g. --range mouth=0.3,0.6")
    ap.add_argument("--hands", choices=["rigid", "robot"], default="rigid",
                    help="robot: compliant wrists fitted to the R1, slip checked per policy step (batch_bench.set_robot_hands)")
    ap.add_argument("--worlds", type=int, default=2048)
    ap.add_argument("--check-worlds", type=int, default=1024, help="fresh samples inside the box")
    ap.add_argument("--cpu", type=int, default=4, help="settings confirmed on CPU (the box centre first; on3: per method)")
    ap.add_argument("--target", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nconmax", type=int, default=600)
    ap.add_argument("--dup", type=float, default=2.0, help="GPU cloth contacts as stiff as CPU's duplicates "
                    "(batch_bench.stiffen_cloth_contacts); 1 = stock MuJoCo Warp, which passed strokes CPU fails")
    ap.add_argument("--save", default="", help="npz with every world's parameters and outcome")
    a = ap.parse_args()
    for r_ in a.range:
        k, v = r_.split("=")
        SPACES[a.task][k] = tuple(float(x) for x in v.split(","))
    if a.modes:
        SPACES[a.task]["mode"] = a.modes.split(",")
    space = SPACES[a.task]
    m, st, meta = BB.load(a.model)
    if a.case_mu is not None:
        m.flex_friction[int(meta["cloth"]["case1"]["flex"]), 0] = a.case_mu

    def engine(kind, n):
        e = BB.GpuEngine(m, st, meta, n, a.nconmax, dup=a.dup) if kind == "gpu" else BB.CpuEngine(m, st, meta, n)
        return BB.set_robot_hands(e) if a.hands == "robot" else e

    if a.task == "on3":
        return main_on3(a, m, st, meta, engine)
    rng = np.random.default_rng(a.seed)

    t0 = time.perf_counter()
    p = sample(space, a.worlds, rng)
    eng = engine("gpu", a.worlds)
    r = run(eng, a.task, p)
    y = r["pass"].astype(float)
    wall = time.perf_counter() - t0
    path = prim(space, p, y)
    sup, rate, box = pick(path, a.target)
    print(json.dumps({"sweep": {"task": a.task, "worlds": a.worlds, "dup": a.dup, "pass_rate": round(float(y.mean()), 3),
                                "pillow_on_bed_end": round(float(r["on_bed"][-1].mean()), 3),
                                "case_on_bed_end": round(float(r["case_on_bed"].mean()), 3),
                                "pinched_median_stroke1": float(np.median(r["pinched"][0])),
                                "wall_s": round(wall, 1), "x_realtime": round(a.worlds * r["sim_s"] / wall, 1),
                                "overflow_bits": eng.overflow()},
                      "marginal_pass_rate": marginals(space, p, y),
                      "prim_path": [[round(s_, 3), round(r_, 3)] for s_, r_, _ in path[::max(1, len(path) // 12)]],
                      "box": {"support": round(sup, 3), "pass_rate": round(rate, 3), "limits": jsonable(box)}}),
          flush=True)
    if a.save:
        np.savez(a.save, **{f"p_{k}": v for k, v in p.items()}, passed=r["pass"], inside=r["inside"],
                 on_bed=r["on_bed"], allow_pickle=True)
    del eng

    # fresh samples inside the box; the first `cpu` worlds are the settings confirmed on CPU (the centre first)
    t0 = time.perf_counter()
    q = sample(space, a.check_worlds, np.random.default_rng(a.seed + 1), box)
    c = center_of(space, box)
    inb = np.ones(a.worlds, bool)
    for k, v in box.items():
        inb &= np.isin(p[k], v) if isinstance(space[k], list) else (p[k] >= v[0]) & (p[k] <= v[1])
    for k, v in box.items():      # the centre's category: the one that passed most often inside the box
        if isinstance(space[k], list):
            c[k] = max(v, key=lambda o: y[inb & (p[k] == o)].mean() if (inb & (p[k] == o)).any() else -1)
    for k in q:
        q[k][0] = c[k]
    eng = engine("gpu", a.check_worlds)
    rq = run(eng, a.task, q)
    print(json.dumps({"box_check": {"worlds": a.check_worlds, "pass_rate": round(float(rq["pass"].mean()), 3),
                                    "pillow_on_bed_end": round(float(rq["on_bed"][-1].mean()), 3),
                                    "wall_s": round(time.perf_counter() - t0, 1)},
                      "centre": {k: (str(v) if isinstance(v, str) else round(float(v), 3)) for k, v in c.items()}}),
          flush=True)
    del eng
    if a.cpu:
        t0 = time.perf_counter()
        sel = {k: v[:a.cpu] for k, v in q.items()}
        rc = run(engine("cpu", a.cpu), a.task, sel)
        print(json.dumps({"cpu_confirm": [
            {"setting": {k: (str(v[i]) if isinstance(v[i], str) else round(float(v[i]), 3)) for k, v in sel.items()},
             "pass_gpu_cpu": [bool(rq["pass"][i]), bool(rc["pass"][i])],
             "inside_gpu": [round(float(x), 3) for x in rq["inside"][:, i]],
             "inside_cpu": [round(float(x), 3) for x in rc["inside"][:, i]],
             "on_bed_end_gpu_cpu": [bool(rq["on_bed"][-1, i]), bool(rc["on_bed"][-1, i])]} for i in range(a.cpu)],
            "cpu_wall_s": round(time.perf_counter() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
