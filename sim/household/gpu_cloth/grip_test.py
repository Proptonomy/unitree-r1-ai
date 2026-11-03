"""Grip selection for take-off under start-position noise: the robot scene's pillow_off stroke (take_in 0.12,
hold_in 0.12, pull 0.25, push 0.2, lift 0.06) with the case's start drifted by up to +-3 cm (x and y) relative to the
pillow, once with the default nearest-points grip (radius 0.26, 10 points, both layers) and once per box grip
(manip.Pinch.close box=(hx, hy, hz)). Pass rate per grip; the best ones and the default confirmed on CPU.

    run_pc.sh grip_test.py models/pillow_on_mid --per 96 --cpu 8
"""
import argparse, itertools, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batch_bench as BB   # noqa: E402
import pillow_sweep as S   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--per", type=int, default=96, help="worlds per grip (each with its own drift)")
ap.add_argument("--drift", type=float, default=0.03)
ap.add_argument("--cpu", type=int, default=8, help="worlds per confirmed grip on CPU")
ap.add_argument("--dup", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=3)
a = ap.parse_args()
m, st, meta = BB.load(a.model)
grips = [("nearest r0.26 n10", (0, 0, 0), 10)]
for hx, hy, mp in itertools.product((0.06, 0.1, 0.15), (0.06, 0.1, 0.15), (12, 20)):
    grips.append((f"box {hx}x{hy}x0.2 n{mp}", (hx, hy, 0.2), mp))
rng = np.random.default_rng(a.seed)
drift = rng.uniform(-a.drift, a.drift, (a.per, 2))


def params(sel, n_per, dr):
    rows = [(g, d) for g in sel for d in dr[:n_per]]
    n = len(rows)
    p = {"pull": np.full(n, 0.25), "push": np.full(n, 0.2), "take_in": np.full(n, 0.12), "hold_in": np.full(n, 0.12),
         "grip_r": np.full(n, 0.26), "max_pts": np.array([g[2] for g, _ in rows], float), "lift": np.full(n, 0.06),
         "layers": np.array(["both"] * n, dtype=object),
         "box_x": np.array([g[1][0] for g, _ in rows]), "box_y": np.array([g[1][1] for g, _ in rows]),
         "box_z": np.array([g[1][2] for g, _ in rows]),
         "drift_x": np.array([d[0] for _, d in rows]), "drift_y": np.array([d[1] for _, d in rows])}
    return p


t0 = time.perf_counter()
p = params(grips, a.per, drift)
r = S.run(BB.GpuEngine(m, st, meta, len(p["pull"]), dup=a.dup), "off", p)
res = []
for i, g in enumerate(grips):
    sl = slice(i * a.per, (i + 1) * a.per)
    res.append({"grip": g[0], "pass": round(float(r["pass"][sl].mean()), 3),
                "enclosed_end_mean": round(float(r["inside"][-1][sl].mean()), 3),
                "pillow_on_bed": round(float(r["on_bed"][-1][sl].mean()), 3),
                "pinched_median": float(np.median(r["pinched"][0][sl]))})
print(json.dumps({"gpu": res, "worlds": len(p["pull"]), "wall_s": round(time.perf_counter() - t0, 1)}), flush=True)
best = sorted(range(1, len(grips)), key=lambda i: -res[i]["pass"])[:3]
sel = [grips[0]] + [grips[i] for i in best]
pc = params(sel, a.cpu, drift)
rc = S.run(BB.CpuEngine(m, st, meta, len(pc["pull"])), "off", pc)
print(json.dumps({"cpu": [{"grip": g[0], "pass_cpu": round(float(rc["pass"][i * a.cpu:(i + 1) * a.cpu].mean()), 3),
                           "pass_gpu_same_drifts": round(float(r["pass"][grips.index(g) * a.per:grips.index(g) * a.per + a.cpu].mean()), 3),
                           "enclosed_end_cpu": [round(float(x), 3) for x in rc["inside"][-1][i * a.cpu:(i + 1) * a.cpu]]}
                          for i, g in enumerate(sel)]}), flush=True)
