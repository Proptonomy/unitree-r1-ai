"""Finds the back-to-stomach roll: CMA-ES over keyframes, judged on the floor model in several worlds.

    python search_roll.py --minutes 1.5 --stage 1 [--init keys.npz] --out keys.npz      (needs: pip install cma)
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sim import run, STANCE, WORLDS, _model
from slot import J, ARM, FPS, N, smooth

KEYS = Path(__file__).parent / "roll_keys.json"                        # the roll in use, found with this search
T = np.array([0.0, 0.7, 1.3, 1.9, 2.5, 3.1, 3.8, 4.6, 6.2])          # keyframe times; first = stance, last two = same rest pose
FREE = 7                                                               # keyframes 1..7 are searched
LO, HI = _model(1.0, 1.0, True, False, 1.0)[1]["lim"]
LO, HI = LO + 0.08, HI - 0.08
W = {1: ["normal"], 2: ["normal", "slippery", "heavier", "weak motors"], 3: ["normal", "slippery", "grippy", "heavier", "weak motors", "strong motors", "soft floor", "20 ms late", "no handle"]}


def pose(**kw):
    q = np.zeros(20); q[[J.index("left_ankle_pitch"), J.index("right_ankle_pitch")]] = 0.3
    for k, v in kw.items(): q[J.index(k)] = v
    return q


def guess():
    arm_up = dict(left_shoulder_pitch=-2.7, left_shoulder_roll=0.3, left_elbow=1.4)
    across = dict(right_shoulder_pitch=-1.4, right_shoulder_roll=0.1, right_shoulder_yaw=0.8, right_elbow=1.0)
    a = pose(left_knee=0.2, right_hip_pitch=-0.8, right_knee=1.4, left_shoulder_pitch=-1.4, left_shoulder_roll=0.3, left_elbow=1.4, right_shoulder_pitch=-0.8)
    b = pose(left_knee=0.2, right_hip_pitch=-1.4, right_hip_roll=0.5, right_knee=1.4, **arm_up, **across)
    c = pose(left_knee=0.2, right_hip_pitch=-1.4, right_hip_roll=0.9, right_hip_yaw=0.6, right_knee=1.0, **arm_up, **across)
    d = pose(left_knee=0.2, right_hip_pitch=-0.6, right_hip_roll=0.7, right_hip_yaw=0.4, right_knee=0.6, **arm_up, **across)
    e = pose(left_knee=0.1, right_hip_pitch=0.0, right_hip_roll=0.2, right_knee=0.2, **arm_up, **across)
    f = pose(left_knee=0.1, right_knee=0.1, left_shoulder_pitch=-2.4, left_shoulder_roll=0.6, left_elbow=1.2, right_shoulder_pitch=-1.0, right_shoulder_roll=-0.6, right_elbow=1.2)
    return np.stack([a, b, c, d, e, f, f])


def expand(x):
    k = np.clip(np.asarray(x).reshape(FREE, 20), LO, HI)
    return smooth(np.concatenate([STANCE[None], k, k[-1:]]), T)


def load(path=KEYS):
    """.json (what the repo keeps) or .npz (what a search writes) -> 311 x 20 reference poses"""
    return expand(json.loads(Path(path).read_text())["keys"] if str(path).endswith(".json") else np.load(path)["x"])


def score(r):
    phi = np.unwrap(np.arctan2(r["g"][:, 1], -r["g"][:, 0]))              # 0 on the back, 90 deg on the left side, 180 deg on the stomach
    end = np.degrees(phi[-1]); c = 4 * abs(180 - end) / 180 + (1 - r["final"][0])
    over = lambda v, a, s: max(0.0, v - a) / s
    c += over(r["face"].max(), 40, 100) + 0.5 * over(r["hand"].max(), 180, 200) + 0.5 * over(r["press"].max(), 550, 300)
    c += over(r["tau"], 0.6, 0.3) + over(r["speed"], 4.5, 3) + over(r["spin"], 2.5, 1.5) + 4 * min(r["selfc"], 0.5) + over(-r["gap"], -0.04, 0.05)
    return c + 0.3 * over(r["end"][0], 0.3, 1.0) + 0.02 * np.abs(np.diff(r["q"], axis=0)).sum() / 20 + (3 if r["damped"] else 0)


def cost(a):
    x, stage = a; Q = expand(x)
    v = [score(run(Q, **WORLDS[w], after=0.6)) for w in W[stage]]
    return 0.5 * np.mean(v) + 0.5 * np.max(v)


if __name__ == "__main__":
    import cma
    p = argparse.ArgumentParser(); p.add_argument("--minutes", type=float, default=1.5); p.add_argument("--stage", type=int, default=1); p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--init", help="npz from an earlier search"); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=1); p.add_argument("--workers", type=int, default=7); a = p.parse_args()
    x0 = np.load(a.init)["x"] if a.init else guess().ravel(); t0 = time.time()
    es = cma.CMAEvolutionStrategy(np.clip(x0, np.tile(LO, FREE), np.tile(HI, FREE)), a.sigma, dict(popsize=42, seed=a.seed, verbose=-9, CMA_diagonal=60)); best = (1e9, None)
    with ProcessPoolExecutor(a.workers) as ex:
        while time.time() - t0 < a.minutes * 60:
            X = es.ask(); f = list(ex.map(cost, [(x, a.stage) for x in X], chunksize=2)); es.tell(X, f)
            if min(f) < best[0]: best = (min(f), X[int(np.argmin(f))]); np.savez(a.out, x=best[1], f=best[0])
            if es.countiter % 15 == 1: print("%4.0f s gen %d best %.3f now %.3f sigma %.3f" % (time.time() - t0, es.countiter, best[0], min(f), es.sigma), flush=True)
    r = run(expand(best[1])); print("best %.3f | final %s face %.0f N handle %.0f N total %.0f N self %.3f motor %.0f%% speed %.1f spin %.1f gap %.2f" % (best[0], r["final"].round(2), r["face"].max(), r["hand"].max(), r["press"].max(), r["selfc"], 100 * r["tau"], r["speed"], r["spin"], r["gap"]))
