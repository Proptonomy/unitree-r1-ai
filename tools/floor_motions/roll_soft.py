"""The roll again, with a softer end: the arms slide out and back along the body while the robot already lies on its stomach.

    python roll_soft.py train --out FILE.npz [--minutes 4] [--init FILE.npz]      (needs: pip install cma)
    python roll_soft.py check [--init FILE.npz] [--video FILE] [--record FILE]      writes out/roll_left.* and out/roll_right.* from roll_soft_keys.json
The first roll ended with the arms in front of the head. Stance then swept them back, lifted the chest 20 cm and let the face drop on the floor (2026-12-31).
So every try here ends with limp and stance, and the force on the face counts there too.
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from shift import begin, UNSEEN
from sim import STANCE, WORLDS, video
from slot import J, KP, KD, FPS, N, smooth, tilt, write, mirror
from train import LO, HI

HERE = Path(__file__).parent; OUT = HERE / "out"; KEYS = HERE / "roll_soft_keys.json"
T = np.array([0, .7, 1.3, 1.9, 2.5, 3.1, 3.8, 4.5, 5.2, 5.85, 6.2]); FREE = 8                      # stance, eight free poses, stance, stance
MAX = dict(face=150, face2=150, handle=350, floor=900, tau=.9, speed=6.5, spin=4, selfc=.25, lean=.8)


def guess():
    k = np.array(json.loads((HERE / "roll_keys.json").read_text())["keys"], float).reshape(7, 20); w = np.zeros(20)
    for n, v in dict(left_shoulder_roll=1.2, right_shoulder_roll=-1.2, left_elbow=.8, right_elbow=.8, left_ankle_pitch=.3, right_ankle_pitch=.3).items(): w[J.index(n)] = v
    return np.concatenate([k, w[None]]).ravel()


def expand(x): return smooth(np.concatenate([STANCE[None], np.clip(np.asarray(x, float).reshape(FREE, 20), LO, HI), STANCE[None], STANCE[None]]), T)


def play(r, Q, G=None, after=.6):
    g = np.zeros((N, 3)); prev, stopped = r.q, None
    for i in range(N):
        q = r.q + (r.rng.normal(0, r.noise, 20) if r.noise else 0); g[i] = r.g
        if G is not None and i > 2 and tilt(g[i], G[i]) > 1: stopped = i / FPS; break
        b = min(i / FPS / .5, 1.); goal = (1 - b) * q + b * Q[i]; r.tick(prev if r.delay else goal, KP * r.k, KD); prev = goal
    end, st, face2 = np.abs(r.dq).max(), dict(r.stat), 0.
    if after: r.limp(after, 4.0); r.limp(.4); st = dict(r.stat); r.reset_stats(); r.stance(.3); face2 = r.stat["face"]
    return dict(st, face2=face2, g=g, stopped=stopped, end=end, turn=r.turn, lean=0. if G is None else float(tilt(g, G).max()))


def score(r):
    over = lambda v, a, s: max(0., v - a) / s; phi = np.unwrap(np.arctan2(r["g"][:, 1], -r["g"][:, 0]))
    c = 6 * abs(180 - np.degrees(phi[-1])) / 180 + over(20, abs(r["turn"]) - 160, 20) + over(r["face"], 30, 50) + over(r["face2"], 15, 60) + .5 * over(r["handle"], 180, 200) + .5 * over(r["floor"], 550, 300)
    c += over(r["tau"], .6, .3) + over(r["speed"], 4.5, 3) + over(r["spin"], 2.5, 1.5) + 4 * min(r["selfc"], .5) + over(-r["gap"], -.03, .05)
    return c + .3 * over(r["end"], .3, 1) + .5 * over(r["arm_v"], .6, .5) + .5 * over(r["back_v"], .3, .3)


def one(a): x, w, s = a; return score(play(begin(w, s), expand(x)))
def free(a): Q, w, s = a; return play(begin(w, s), Q, after=0)["g"]
def case(a):
    Q, G, w, s = a; r = play(begin(w, s), Q, G); bad = ["stopped by the tilt check"] if r["stopped"] else [k for k, v in MAX.items() if r[k] > v]
    return w, bad + [n for n, no in (("not on the stomach", abs(r["turn"]) < 160), ("joint limit", r["gap"] < -.03)) if no], {k: v for k, v in r.items() if k != "g"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["train", "check"]); p.add_argument("--out"); p.add_argument("--minutes", type=float, default=4); p.add_argument("--init"); p.add_argument("--sigma", type=float, default=.15); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--video"); p.add_argument("--record"); p.add_argument("--cases", type=int, default=7); a = p.parse_args(); t0 = time.time(); W = list(WORLDS)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.what == "train":
            import cma; es = cma.CMAEvolutionStrategy(np.load(a.init)["x"] if a.init else guess(), a.sigma, dict(popsize=40, seed=a.seed, verbose=-9, CMA_diagonal=60))
            while time.time() - t0 < a.minutes * 60:
                X, rng = es.ask(), np.random.default_rng(1000 * a.seed + es.countiter); C = [("normal", int(rng.integers(0, 400)))] + [(w, int(rng.integers(0, 400))) for w in rng.choice(W, 3 if a.init else 1, replace=False)]
                v = np.array(list(ex.map(one, [(x, w, s) for x in X for w, s in C], chunksize=3))).reshape(len(X), -1); f = .5 * v.mean(1) + .5 * v.max(1); es.tell(X, f.tolist()); np.savez(a.out, x=es.mean.copy(), f=np.median(f))
                if es.countiter % 15 == 1: print("%4.0f s gen %d best %.2f median %.2f sigma %.3f" % (time.time() - t0, es.countiter, f.min(), np.median(f), es.sigma), flush=True)
            r = play(begin("normal", UNSEEN), expand(es.mean)); r.pop("g"); print({k: (round(float(v), 2) if v is not None else None) for k, v in r.items()}); raise SystemExit
        x = np.load(a.init)["x"] if a.init else np.array(json.loads(KEYS.read_text())["keys"]).ravel(); Q = expand(x)
        g = np.mean(list(ex.map(free, [(Q, w, UNSEEN + 200 + 11 * k + i) for k in range(4) for i, w in enumerate(W)], chunksize=2)), 0); G = g / np.linalg.norm(g, axis=1)[:, None]
        write("roll_left", Q, OUT, G=G); write("roll_right", mirror(Q), OUT, G=G * [1, -1, 1]); R = list(ex.map(case, [(Q, G, w, UNSEEN + 11 * k + i) for i, w in enumerate(W) for k in range(a.cases)], chunksize=2))
    for w in W:
        q = [c for c in R if c[0] == w]; bad = [b for c in q for b in c[1]]; f = lambda k, how=max: how(c[2][k] for c in q)
        print("%-14s %2d/%2d | worst: face %3.0f N, in the stance after it %3.0f N, handle %3.0f floor %3.0f N, motor %2.0f%%, %.1f rad/s, tilt check %.2f %s" % (w, sum(not c[1] for c in q), len(q), f("face"), f("face2"), f("handle"), f("floor"), 100 * f("tau"), f("speed"), f("lean"), {b: bad.count(b) for b in set(bad)} or ""))
    print("roll_left: %d of %d passed" % (sum(not c[1] for c in R), len(R)))
    if a.record: import check_moves as c; c.TASK["roll_left"] = "roll_left"; c.begin = lambda t, w, s: begin(w, s); c.files = lambda n: c.Clip(OUT / (n + ".csv"), OUT / (n + ".onnx"), 3.5, 9.7); c.record("roll_left", a.record)
    if a.video: r = begin("normal", UNSEEN); r.frames = []; play(r, Q, G); video(a.video, r.frames)
