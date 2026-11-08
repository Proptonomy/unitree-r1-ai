"""Can a flat case be started at all? The put-on's first phase on pillow_bench, with two free hands (mocap wrists: no
reach limit, no shared waist, no robot).

On the robot every start of a flat case (drape, lift, corner, tent; batches 67-77) stayed at cover <= 0.13, with
reach (the mouth's far corner 0.73 m from the shoulder, the right hand 0 points) and the cloth (the fluffy pillow's
girth ~0.9 m against the case's 0.80, the layers collapsed flat) tangled together. Here the reach is gone: if ideal
hands start the case, the robot's problem is where it stands; if they cannot, it is the cloth model.

The scene: pillow_bench's "on" state (the case built round the pillow), the case then moved along +y so its mouth
lies GAP beyond the pillow's +y end, facing it, and left to settle flat. The tent start (the user's insert, docs/
human-demos.md): the left hand pinches the mouth's top layer at its middle and holds it up mouth_h above the
pillow's top; the right hand holds the pillow behind its middle, lifts it `lift`, feeds it 10 cm into the mouth,
sets it down, lets go and takes a new hold; `feeds` times.

    .venv/bin/python bench_start.py --sweep --procs 6 > start.jsonl     # (on the PC)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp

import numpy as np

import bags
import linen as L

GAP = 0.03


def setup(linen: str, wd: float, ld: float, mu: float):
    base = {"foam": L.FOAM, "fluffy": L.FLUFFY}[linen]
    L.S = dataclasses.replace(base, case_friction=mu,
                              case_size=(base.case_size[0] + wd, base.case_size[1] + ld))
    import pillow_bench as PB
    b = PB.Bench(state="on")
    m, d = b.m, b.d
    import mujoco
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "case1")
    a, n = m.flex_vertadr[f], m.flex_vertnum[f]
    shift = L.S.pillow_half[1] + GAP + L.S.case_size[1] / 2
    for bod in m.flex_vertbodyid[a:a + n]:
        j = m.body_jntadr[bod]
        d.qpos[m.jnt_qposadr[j + 1]] += shift
    mujoco.mj_forward(m, d)
    b.step(2.0)
    return b


def cover(b) -> float:
    i = b.m.body("pillow1").id
    return bags.area_enclosed(b.case_xyz(1), b.d.xpos[i], b.d.xmat[i], L.S.pillow_half)


def tent(b, lift: float, feeds: int, mouth_h: float, step: float = 0.10) -> list:
    half = L.S.pillow_half
    nx = L.S.case_count[0]
    top_edge = bags.opening(L.S.case_count)[:nx]
    log = []
    E = b.case_xyz(1)[top_edge]
    mid = E.mean(axis=0)
    b.move({"left": mid + [0.0, 0.0, 0.08]}, 0.6)
    b.move({"left": mid + [0.0, 0.0, 0.005]}, 0.4)
    b.hand("left", 1.0)
    got = b.pinch.close(b.d, "left", ("case1",), {"case1": top_edge}, radius=0.065, max_pts=6)
    p = b.pillow(1)
    g = b.grasp_point("left")
    b.move({"left": np.array([g[0], g[1], p[2] + half[2] + mouth_h])}, 0.6)
    keep = b.grasp_point("left")
    for k in range(feeds):
        p = b.pillow(1)
        hold = p + np.array([0.0, -0.06, half[2] + 0.01])
        b.move({"right": hold + [0.0, 0.0, 0.06], "left": keep}, 0.5)
        b.move({"right": hold - [0.0, 0.0, 0.01], "left": keep}, 0.3)
        b.hold_pillow("right", 1)
        g = b.grasp_point("right")
        b.move({"right": g + [0.0, 0.0, lift], "left": keep}, 0.4)
        g = b.grasp_point("right")
        b.move({"right": g + [0.0, step, 0.0], "left": keep}, 0.8)
        g = b.grasp_point("right")
        b.move({"right": g - [0.0, 0.0, lift], "left": keep}, 0.4)
        b.hold_pillow("right", 1, on=False)
        b.move({"right": b.grasp_point("right") + [0.0, 0.0, 0.08], "left": keep}, 0.3)
        C = b.case_xyz(1)
        log.append({"feed": k + 1, "cover": round(float(cover(b)), 3), "inside": round(float(b.inside(1)), 3),
                    "pillow_y": round(float(b.pillow(1)[1]), 3),
                    "mouth_y": round(float(C[bags.opening(L.S.case_count)].mean(axis=0)[1]), 3),
                    "closed_y": round(float(C[bags.closed_end(L.S.case_count)].mean(axis=0)[1]), 3)})
    b.let_go("left")
    b.step(1.0)
    return got, log


def run(args) -> dict:
    linen, wd, ld, mu, lift, feeds, mouth_h = args
    try:
        b = setup(linen, wd, ld, mu)
        p0 = b.pillow(1)
        C0 = b.case_xyz(1)
        start = {"cover": round(float(cover(b)), 3), "mouth_y": round(float(C0[bags.opening(L.S.case_count)].mean(axis=0)[1]), 3),
                 "pillow_end_y": round(float(p0[1] + L.S.pillow_half[1]), 3),
                 "layer_gap": round(float(np.ptp(C0[bags.opening(L.S.case_count)][:, 2])), 3)}
        got, log = tent(b, lift, feeds, mouth_h)
        return {"linen": linen, "case_w_d": wd, "case_l_d": ld, "case_mu": mu, "lift": lift, "feeds": feeds,
                "mouth_h": mouth_h, "start": start, "pinched": int(got), "log": log,
                "cover_end": round(float(cover(b)), 3), "inside_end": round(float(b.inside(1)), 3)}
    except Exception as e:      # one bad setting must not stop the sweep
        return {"args": list(args), "error": repr(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if not a.sweep:
        print(json.dumps(run(("fluffy", 0.0, 0.0, 0.5, 0.06, 4, 0.08))), flush=True)
        return
    jobs = [("fluffy", wd, 0.04, 0.5, lift, 5, mh) for wd in (0.0, 0.06, 0.12) for lift in (0.04, 0.08)
            for mh in (0.05, 0.12)]
    jobs += [("foam", wd, 0.04, 0.5, 0.06, 5, 0.08) for wd in (0.0, 0.06, 0.12)]
    jobs += [("fluffy", 0.06, 0.04, mu, 0.06, 5, 0.08) for mu in (0.3, 0.8)]
    with mp.Pool(a.procs) as pool:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
