"""Calibrate the pillowcase against the user's own video (docs/human-demos.md, docs/sim-variation-research.md).

The recorded put-ons (sim/household/data/human_demos/20261104/004436-case_on, episodes 02/04/06, phase
"upright_drop") end the same way: the case held up by its mouth, the pillow inside it slides down to the closed end on
its own weight. That is a yes/no outcome the simulation must reproduce, and it depends on the case's friction and how
tight it is. (The take-offs give no such test: the hands hold the pillow and the case throughout.)

The drop test, on pillow_bench (two free hands, no robot): the case started over its pillow (linen.prepare, the
put-on's start), both hands pinch the mouth at its two sides, lift the case 0.6 m, hold, shake (3 x 3 cm), hold.
Measured: how much of the pillow ends inside. Swept over the case's friction and size; the settings that put the
pillow in (>= 0.9, as in the video) are the calibrated range, and domain randomization should draw from it.

    .venv/bin/python calibrate_cloth.py --sweep --procs 6 > calib.jsonl     # (on the PC)
    .venv/bin/python calibrate_cloth.py --mu 0.5 --dsize 0                   # one test
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp

import numpy as np

import bags
import linen as L

REAL = {"upright_drop": "the pillow slides fully into the case held up by its mouth (3/3 recorded put-ons)"}


def drop_test(mu: float, dsize: float, linen: str = "foam", lift: float = 0.6) -> dict:
    base = {"foam": L.FOAM, "fluffy": L.FLUFFY}[linen]
    L.S = dataclasses.replace(base, case_friction=mu,
                              case_size=(base.case_size[0] + dsize, base.case_size[1] + dsize))
    import pillow_bench as PB
    b = PB.Bench(state="started")
    i0 = b.inside(1)
    op = bags.opening(L.S.case_count)
    E = b.case_xyz(1)[op]
    sides = {"left": E[np.argmin(E[:, 0])], "right": E[np.argmax(E[:, 0])]}   # the mouth's two sides
    b.move({s: p + [0.0, 0.0, 0.08] for s, p in sides.items()}, 1.0)
    b.move({s: p + [0.0, 0.0, 0.01] for s, p in sides.items()}, 0.5)
    got = {s: b.pinch_case(s, 1, radius=0.065, max_pts=6) for s in sides}
    up = {s: b.grasp_point(s) + [0.0, 0.0, lift] for s in sides}
    b.move(up, 1.5)
    b.step(1.5)
    for _ in range(3):
        b.move({s: b.grasp_point(s) - [0.0, 0.0, 0.03] for s in sides}, 0.15)
        b.move({s: b.grasp_point(s) + [0.0, 0.0, 0.03] for s in sides}, 0.15)
    b.step(1.5)
    out = {"test": "upright_drop", "linen": linen, "case_mu": mu, "case_dsize": dsize, "pinched": got,
           "inside_start": round(float(i0), 3), "inside_end": round(float(b.inside(1)), 3),
           "pillow_z": round(float(b.pillow(1)[2]), 3)}
    out["matches_video"] = bool(out["inside_end"] >= 0.9 and min(got.values()) > 0)
    return out


def _run(args):
    try:
        return drop_test(*args)
    except Exception as e:      # one bad setting must not stop the sweep
        return {"args": list(args), "error": repr(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--dsize", type=float, default=0.0)
    ap.add_argument("--linen", default="foam")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if not a.sweep:
        print(json.dumps(drop_test(a.mu, a.dsize, a.linen)), flush=True)
        return
    jobs = [(mu, ds, "foam") for mu in (0.3, 0.5, 0.8, 1.1) for ds in (-0.02, 0.0, 0.02)]
    jobs += [(mu, 0.0, "fluffy") for mu in (0.3, 0.5, 0.8, 1.1)]
    with mp.Pool(a.procs) as pool:
        for r in pool.imap_unordered(_run, jobs):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
