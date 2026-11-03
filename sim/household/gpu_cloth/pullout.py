"""Pull-out force: the force needed to draw a held pillow out of a held case, for several case friction values
(linen.CASE_FRICTION, pillow_scenes case_mu). One hand pinches the case at its closed end (both layers) and stays
put; the other holds the pillow (weld) and draws it out through the opening at 0.1 m/s. The pillow hand's weld force
is the pull-out force. Pinch and grip slip limits are off, so nothing lets go and the force is the cloth's alone.

    sim/household/.venv/bin/python gpu_cloth/pullout.py out/gpu/pillow_on_mid --engine cpu
    run_pc.sh pullout.py models/pillow_on_mid --engine gpu --dup 4
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_bench as BB   # noqa: E402
import pillow_sweep as S   # noqa: E402


def weld_force(e, eq):
    """|force| of one equality per world, from the last physics step."""
    if e.name == "gpu":
        return np.linalg.norm(e.g_f.numpy()[:, eq, :3], axis=1)
    out = []
    for d in e.ds:
        n = d.nefc
        r = np.nonzero((d.efc_type[:n] == BB.EQ) & (d.efc_id[:n] == eq))[0]
        out.append(float(np.linalg.norm(d.efc_force[r[:3]])) if len(r) >= 3 else 0.0)
    return np.array(out)


def pullout(engine, speed=0.1, dist=0.6):
    b = BB.BatchBench(engine)
    meta = engine.meta
    b.step(1.0)
    half = meta["pillow_half"]
    C = b.case_xyz(1)
    closed = C[:, meta["closed_end"]].mean(1)
    pil = b.pillow(1)
    S.move_over(b, {"left": closed + [0.0, -0.06, 0.0] + np.column_stack([0 * pil[:, 0], 0 * pil[:, 0], C[:, :, 2].max(1) - closed[:, 2] + 0.01]),
                    "right": pil + [0.0, 0.0, half[2] + 0.01]}, np.ones(b.n, bool))
    b.hand("left", 1.0)
    got = b.close("left", "case1", groups=[S.TOP, S.BOT], radius=0.15, max_pts=12)
    b.hand("right", 1.0, 0.2)
    b.grip_tool("pillow1", "right")
    eq = meta["grip"]["pillow1"]["right"]
    start = b.grasp_point("right")
    p0, c0 = b.pillow(1), b.case_xyz(1)[:, meta["closed_end"]].mean(1)
    steps = int(round(dist / speed / 0.02))
    F, ins = [], []
    for k in range(1, steps + 1):
        b.set_wrist("right", b.wrist_for_grasp("right", start + [0.0, -speed * 0.02 * k, 0.0]),
                    b.e.mocap_quat[:, b.meta["mocap"]["right"]].copy())
        b.step(0.02)
        F.append(weld_force(engine, eq))
        if k % 25 == 0:
            ins.append(b.inside(1))
    F = np.array(F)                               # ticks x worlds
    p1, c1 = b.pillow(1), b.case_xyz(1)[:, meta["closed_end"]].mean(1)
    C1 = b.case_xyz(1)
    length = np.linalg.norm(C1[:, meta["closed_end"]].mean(1) - C1[:, meta["opening"]].mean(1), axis=1)
    return {"pillow_moved_m": (p1 - p0)[:, 1].round(3).tolist(), "closed_end_moved_m": (c1 - c0)[:, 1].round(3).tolist(),
            "case_length_end_m": length.round(3).tolist(), "pinched": got.tolist(), "force_peak_n": F.max(0).round(1).tolist(),
            "force_median_n": np.median(F[: steps // 2], 0).round(1).tolist(),     # the first 0.3 m: still inside
            "enclosed_end": b.inside(1).round(3).tolist(), "enclosed_every_0.05m": np.array(ins)[:, 0].round(3).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--engine", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--mu", default="0.2,0.35,0.5,0.65,0.8")
    ap.add_argument("--dup", type=float, default=2.0)
    a = ap.parse_args()
    m0, st, meta = BB.load(a.model)
    meta = dict(meta, slip_n=1e9, fist_n=1e9)     # nothing slips: the force is the cloth's
    for mu in (float(x) for x in a.mu.split(",")):
        m = copy.deepcopy(m0)
        f = int(meta["cloth"]["case1"]["flex"])
        m.flex_friction[f, 0] = mu
        for s_ in ("left", "right"):      # the hands' own contacts with the pillow would load the weld too
            for g in meta.get("hand_geoms", {}).get(s_, []):
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
        e = BB.GpuEngine(m, st, meta, 1, dup=a.dup) if a.engine == "gpu" else BB.CpuEngine(m, st, meta, 1)
        r = pullout(e)
        print(json.dumps({"engine": a.engine, "dup": a.dup if a.engine == "gpu" else None, "case_mu": mu, **r}), flush=True)


if __name__ == "__main__":
    main()
