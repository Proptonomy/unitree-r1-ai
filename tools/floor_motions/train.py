"""Trains the floor motions that Unitree's own don't cover: CMA-ES over keyframes, scored on the floor model.

    python train.py bank --out out/bank.npz                          (once: 1100 robots thrown down at random)
    python train.py unroll|liedown --out keys.npz [--minutes 2] [--stage 1..3] [--init earlier.npz]      (needs: pip install cma)

unroll   from the stomach onto the back over the left side, starting from the roll that worked on the robot, played backwards
liedown  Unitree's own lie-down (their network, from your own robot: UNITREE=folder) with changed poses and timing, for a softer landing
"""
import argparse, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco, numpy as np
from fw import Robot, unitree
from sim import STANCE, WORLDS, _model
from slot import J, DEF, KP, KD, ARM, FPS, N, MIRROR, SIGN, gravity, smooth, tilt

LO, HI = _model(1.0, 1.0, True, False, 1.0)[1]["lim"]; LO, HI = LO + .08, HI - .08
j = J.index
LEFT = [j("left_" + n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
T = dict(unroll=np.array([0, .9, 1.7, 2.4, 3.0, 3.6, 4.2, 4.8, 6.2]), liedown=np.array([0, .8, 1.6, 2.3, 2.9, 3.5, 4.1, 4.8, 6.2]))
HERE = Path(__file__).parent; BANK = Path(os.environ.get("BANK", HERE / "out/bank.npz")); UNITREE = os.environ.get("UNITREE", str(Path.home() / "r1-originals"))
STAND = DEF.astype(float)                                                 # how it stands in walking mode, close enough: starts vary around it


def pose(base=None, **kw):
    q = np.zeros(20) if base is None else base.copy()
    for k, v in kw.items():
        if k.startswith(("left_", "right_")): q[j(k)] = v
        else: q[j("left_" + k)] = v; q[j("right_" + k)] = v * SIGN[j("left_" + k)]
    return q


def guess(task):
    if task == "liedown": return np.zeros(77)
    from search_roll import KEYS; import json
    return np.asarray(json.loads(KEYS.read_text())["keys"], float).reshape(-1, 20)[:7][::-1].ravel()


def expand(task, x):
    """unroll: reference poses 311 x 20. liedown: the changed clip (pose changes, left = right, and how fast each part goes)."""
    x = np.asarray(x, float)
    if task == "unroll": return smooth(np.concatenate([STANCE[None], np.clip(x.reshape(7, 20), LO, HI), STANCE[None]]), T[task])
    import copy; c = copy.copy(original()); k = np.zeros((7, 20)); k[:, LEFT] = x[:70].reshape(7, 10); m = k[:, MIRROR] * SIGN; k = np.where(np.isin(np.arange(20), LEFT), k, m)
    rate = np.exp(np.clip(x[70:], -.3, .3)); knots = np.linspace(0, 6.2, 8); src = np.concatenate([[0], np.cumsum(rate)]) / rate.sum() * 6.2
    t = np.arange(N + 4) / FPS; row = (np.interp(np.minimum(t, 6.2), knots, src) + 3.5) * FPS; i = row.astype(int); a = (row - i)[:, None]; mix = lambda M: (1 - a) * M[i] + a * M[i + 1]
    d = smooth(np.concatenate([np.zeros((1, 20)), k, k[-1:]]), T[task]); d = np.concatenate([d, np.repeat(d[-1:], 4, 0)])[:N + 4]
    c.row, c.q, c.g, c.start, c.end = row, np.clip(mix(original().q) + d, LO - .06, HI + .06), mix(original().g), 0.0, 6.2; c.g = c.g / np.linalg.norm(c.g, axis=1)[:, None]; return c


def fallen(s):
    """One realistic start: thrown down limp in any position, then stance, limp while the controller restarts, stance again."""
    rng = np.random.default_rng(5000 + s); w = list(WORLDS)[s % len(WORLDS)]; r = Robot(seed=s, **WORLDS[w]); lo, hi = r.ids["lim"]
    y, z = np.radians(-90 + rng.normal(0, 12)) / 2, rng.uniform(-np.pi, np.pi) / 2; Q = np.zeros(4); mujoco.mju_mulQuat(Q, np.array([np.cos(y), 0, np.sin(y), 0]), np.array([np.cos(z), 0, 0, np.sin(z)]))
    r.place(Q, .5, rng.uniform(lo * .7, hi * .7)); r.lower_to_floor(); r.limp(1.5); r.stance(.6); r.limp(2.0); r.stance(.8); return np.concatenate([[r.turn], r.d.qpos])


def original_csv(): return next(Path(UNITREE).glob("robot-originals-2*")) / "r1_air_tangxia_qili.csv"
def original_onnx(): return original_csv().with_name("r1_tangxia_qili.onnx")
def original():
    if "u" not in _b: _b["u"] = unitree(UNITREE)["liedown"]
    return _b["u"]


def standing(r, s):
    rng = np.random.default_rng(s); p = np.radians(rng.normal(0, 3, 2)) * (s > 0); r.place([1, p[0] / 2, p[1] / 2, 0], .8, original().at(3.5)[0] + rng.normal(0, .05, 20) * (s > 0)); r.lower_to_floor(); r.d.qvel[:2] = rng.normal(0, .15, 2) * (s > 0)


_b = {}
def starts(task):
    if "x" not in _b: _b["x"] = np.load(BANK)["x"]
    t = _b["x"][:, 0]; return _b["x"][((t > 128) | (t < -160)), 1:]


def begin(task, w, s):
    r = Robot(seed=s, **WORLDS[w])
    if task == "liedown": standing(r, s)
    else: B = starts(task); r.d.qpos[:] = B[s % len(B)]; r.d.qvel[:] = 0; mujoco.mj_forward(r.m, r.d)
    r.reset_stats(); return r


def play(r, Q, G=None, after=0.6, limit=1.0):
    """The slot without the ONNX: same blend, gains and tilt check."""
    if not isinstance(Q, np.ndarray):                                     # Unitree's network following a changed clip
        tr = []; ok = r.play(Q, trace=tr); end = np.abs(r.dq).max(); r.limp(after, 4.0); return dict(r.stat, final=r.g, turn=r.turn, stopped=None if ok else tr[-1][0], end=end, path=0.0, lean=max(t[3] for t in tr))
    prev = r.q; g = np.zeros((N, 3)); stopped = None; path = 0.0; last = r.q
    for i in range(N):
        q = r.q + (r.rng.normal(0, r.noise, 20) if r.noise else 0); g[i] = r.g
        if G is not None and i > 2 and tilt(g[i], G[i]) > limit: stopped = i / FPS; break
        b = min(i / FPS / .5, 1.); goal = (1 - b) * q + b * Q[i]; r.tick(prev if r.delay else goal, KP * r.k, KD); prev = goal; path += np.abs(r.q - last).sum(); last = r.q
    end = np.abs(r.dq).max(); r.limp(after, 4.0); return dict(r.stat, g=g, final=r.g, turn=r.turn, stopped=stopped, end=end, path=path)


def score(task, r):
    over = lambda v, a, s: max(0.0, v - a) / s
    c = 4 * abs(r["turn"]) / 180 + 2 * (1 + r["final"][0])
    c += over(r["face"], 25, 80) + .5 * over(r["handle"], 160, 150) + .5 * over(r["floor"], 700, 600) + over(r["tau"], .55, .3) + over(r["speed"], 4, 3) + over(r["spin"], 2.5, 1.5)
    c += 4 * min(r["selfc"], .5) + over(-r["gap"], -.04, .05) + .3 * over(r["end"], .3, 1) + .02 * r["path"] / 20
    c += .5 * over(r["arm_v"], .35, .4) + over(r["hip_v"], .15, .2) + over(r["back_v"], .2, .25)
    if task == "liedown": c += over(r["fall"], .45, .4) + 3 * over(r["lean"], .45, .3) + (6 if r["stopped"] else 0)
    return c


CASES = {1: [("normal", 0), ("normal", 1)], 2: [("normal", 0), ("slippery", 1), ("heavier", 2), ("weak motors", 3), ("normal", 4)],
         "show": [("normal", 0), ("slippery", 1), ("grippy", 2), ("heavier", 3), ("weak motors", 4), ("strong motors", 5), ("soft floor", 6), ("20 ms late", 7), ("lighter", 8), ("sensor noise", 9), ("normal", 10), ("slippery", 11)]}


def one(a): task, x, w, s = a; return score(task, play(begin(task, w, s), expand(task, x)))


if __name__ == "__main__":
    import cma
    p = argparse.ArgumentParser(); p.add_argument("task"); p.add_argument("--out", required=True); p.add_argument("--minutes", type=float, default=3); p.add_argument("--stage", type=int, default=1); p.add_argument("--sigma", type=float, default=.12)
    p.add_argument("--init"); p.add_argument("--seed", type=int, default=1); p.add_argument("--workers", type=int, default=7); p.add_argument("--pop", type=int, default=36); a = p.parse_args(); t0 = time.time()
    if a.task == "bank":
        with ProcessPoolExecutor(a.workers) as ex: x = np.array(list(ex.map(fallen, range(1100), chunksize=10)))
        np.savez(a.out, x=x); t = np.abs(x[:, 0]); print("rest angles after stance:", np.histogram(t, [0, 30, 60, 90, 120, 150, 165, 181])); raise SystemExit
    x0 = np.load(a.init)["x"] if a.init else guess(a.task); C = CASES.get(a.stage)
    es = cma.CMAEvolutionStrategy(x0, a.sigma, dict(popsize=a.pop, seed=a.seed, verbose=-9, CMA_diagonal=30)); best = (1e9, x0)
    with ProcessPoolExecutor(a.workers) as ex:
        while time.time() - t0 < a.minutes * 60:
            X = es.ask()
            if a.stage == 3: rng = np.random.default_rng(1000 * a.seed + es.countiter); C = [(w, int(rng.integers(0, 100))) for w in rng.choice(list(WORLDS), 4, replace=False)]      # new conditions every round; seeds from 100 up are kept for check_moves.py
            v = np.array(list(ex.map(one, [(a.task, x, w, s) for x in X for w, s in C], chunksize=3))).reshape(len(X), -1); f = .5 * v.mean(1) + .5 * v.max(1); es.tell(X, f.tolist())
            if a.stage == 3: best = (min(best[0], f.min()), es.mean.copy()); np.savez(a.out, x=best[1], f=np.median(f))
            elif f.min() < best[0]: best = (f.min(), X[int(f.argmin())]); np.savez(a.out, x=best[1], f=best[0])
            if es.countiter % 10 == 1: print("%4.0f s gen %d best %.3f now %.3f median %.3f sigma %.3f" % (time.time() - t0, es.countiter, best[0], f.min(), np.median(f), es.sigma), flush=True)
    Q = expand(a.task, best[1])
    for w, s in CASES["show"][:8]: r = play(begin(a.task, w, s), Q); print("%-13s turn %4.0f face %3.0f handle %3.0f floor %4.0f motor %2.0f%% %.1f rad/s | down: arms %.2f hips %.2f back %.2f m/s" % (w, r["turn"], r["face"], r["handle"], r["floor"], 100 * r["tau"], r["speed"], r["arm_v"], r["hip_v"], r["back_v"]))
