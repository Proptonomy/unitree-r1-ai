"""Calibrate the GPU's cloth-contact stiffness (`dup`, batch_bench.stiffen_cloth_contacts) against CPU MuJoCo for a
stroke task: the same random stroke settings run on CPU (twice: clean, and with 1e-4 m/s start noise for CPU's own
floor) and on the GPU at several dup values, 4 copies each (the GPU's own spread). Reports for each dup how often
pass/fail agrees with CPU and how far the final enclosed share is from CPU's. Pick the dup that agrees about as
well as CPU agrees with itself.

    run_pc.sh calibrate_dup.py models/pillow_on_mid --task off --settings 24 --dups 1,2,3,4
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_bench as BB   # noqa: E402
import pillow_sweep as S   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--task", choices=["off", "on"], required=True)
    ap.add_argument("--settings", type=int, default=24)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--dups", default="1,2,3,4")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    m, st, meta = BB.load(a.model)
    p = S.sample(S.SPACES[a.task], a.settings, np.random.default_rng(a.seed))
    t0 = time.perf_counter()
    cpu = S.run(BB.CpuEngine(m, st, meta, a.settings), a.task, p)
    cpu_n = S.run(BB.CpuEngine(m, st, meta, a.settings, noise=1e-4), a.task, p)
    cpu_s = time.perf_counter() - t0
    end = lambda r: r["inside"][-1]
    out = {"task": a.task, "settings": a.settings, "cpu_pass_rate": round(float(cpu["pass"].mean()), 3),
           "cpu_floor": {"pass_agree": round(float((cpu["pass"] == cpu_n["pass"]).mean()), 3),
                         "inside_end_abs_diff": round(float(np.abs(end(cpu) - end(cpu_n)).mean()), 3)},
           "cpu_wall_s": round(cpu_s, 1), "gpu": {}}
    pc = {k: np.concatenate([v] * a.copies) for k, v in p.items()}
    for dup in (float(x) for x in a.dups.split(",")):
        g = S.run(BB.GpuEngine(m, st, meta, a.settings * a.copies, 600, dup=dup), a.task, pc)
        gp = g["pass"].reshape(a.copies, a.settings)
        ge = end(g).reshape(a.copies, a.settings)
        out["gpu"][str(dup)] = {"pass_rate": round(float(gp.mean()), 3),
                                "pass_agree": round(float((gp == cpu["pass"][None]).mean()), 3),
                                "inside_end_abs_diff": round(float(np.abs(ge - end(cpu)[None]).mean()), 3),
                                "gpu_copies_pass_agree": round(float((gp == gp[0][None]).mean()), 3)}
        print(json.dumps({"dup": dup, **out["gpu"][str(dup)]}), flush=True)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
