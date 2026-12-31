"""Moving on the floor, on the back, to a place and a direction where standing up works: `scoot` slides towards the head, `spin_left` turns the feet to the left.

    python shift.py train scoot|spin_left --out FILE.npz [--minutes 3] [--init FILE.npz]      (needs: pip install cma)
    python shift.py check scoot|spin_left [--init FILE.npz] [--video FILE] [--record FILE]      writes out/<name>.csv and .onnx (spin_left also spin_right) from shift_keys.json
Two rounds of four poses, stance before and after. The robot can play it again and again (run_motion.py scoot scoot spin_left ...).
"""
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco, numpy as np
from fw import Clip, Robot, get_up, unitree
from sim import STANCE, WORLDS, video
from slot import J, KP, KD, FPS, N, MIRROR, SIGN, smooth, tilt, write, mirror
from train import LEFT, LO, HI, UNITREE, pose

HERE = Path(__file__).parent; OUT = HERE / "out"; KEYS = HERE / "shift_keys.json"; UNSEEN = 500
T = np.array([0, .5, 1.1, 1.7, 2.3, 2.9, 3.5, 4.1, 4.7, 5.4, 6.2]); ORDER = [None, 0, 1, 2, 3, 0, 1, 2, 3, None, None]
WANT = dict(scoot=.40, spin_left=70); MAX = dict(handle=350, floor=900, face=5, tau=.85, speed=6, spin=3, selfc=.25, lean=.6, side=45)


def guess(task):
    a = dict(ankle_pitch=0, shoulder_pitch=.3, shoulder_roll=.5, elbow=.8)
    if task == "scoot": return np.array([p[LEFT] for p in (pose(**a, hip_pitch=-1.6, knee=2.0), pose(**a, hip_pitch=-1.0, knee=2.1), pose(**a, hip_pitch=-.5, knee=1.2), pose(**a, hip_pitch=-.7, knee=.6))]).ravel()
    q = [pose(**a, hip_pitch=-1.4, knee=1.4), pose(**a, hip_pitch=-1.4, knee=1.4), pose(**a, hip_pitch=-.7, knee=1.2), pose(**a, hip_pitch=-.7, knee=1.2)]
    for k, s in ((0, 0), (1, .5), (2, .5), (3, -.3)): q[k][J.index("left_hip_roll")] = .1 + s; q[k][J.index("right_hip_roll")] = -.1 + s
    return np.array(q).ravel()


def expand(task, x):
    x = np.asarray(x, float)
    if task == "scoot": P = np.zeros((4, 20)); P[:, LEFT] = x.reshape(4, 10); m = P[:, MIRROR] * SIGN; P = np.where(np.isin(np.arange(20), LEFT), P, m)
    else: P = x.reshape(4, 20)
    P = np.clip(P, LO, HI); return smooth(np.stack([STANCE if k is None else P[k] for k in ORDER]), T)


def begin(w, s):
    """On the back like after a lie-down, a little crooked, stance."""
    r = Robot(seed=s, **WORLDS[w]); z = r.rng.normal(0, .15); y = -np.pi / 4; q = np.zeros(4); mujoco.mju_mulQuat(q, np.array([np.cos(y), 0, np.sin(y), 0]), np.array([np.cos(z), 0, 0, np.sin(z)]))
    r.place(q, .5, STANCE + r.rng.normal(0, .15, 20)); r.lower_to_floor(); r.limp(1.0); r.stance(.6); r.reset_stats(); return r


def feet(r): R = np.zeros(9); mujoco.mju_quat2Mat(R, r.d.qpos[3:7]); z = R.reshape(3, 3)[:, 2]; return np.degrees(np.arctan2(-z[1], -z[0]))


def play(r, Q, G=None):
    g = np.zeros((N, 3)); prev, stopped, side, f0, p0 = r.q, None, 0.0, feet(r), r.d.qpos[:2].copy()
    for i in range(N):
        q = r.q + (r.rng.normal(0, r.noise, 20) if r.noise else 0); g[i] = r.g; side = max(side, abs(r.turn))
        if G is not None and i > 2 and tilt(g[i], G[i]) > 1: stopped = i / FPS; break
        b = min(i / FPS / .5, 1.); goal = (1 - b) * q + b * Q[i]; r.tick(prev if r.delay else goal, KP * r.k, KD); prev = goal
    end = np.abs(r.dq).max(); st = dict(r.stat); r.limp(.6, 4.0); d, a = r.d.qpos[:2] - p0, np.radians(f0); turned = (feet(r) - f0 + 180) % 360 - 180
    return dict(st, g=g, stopped=stopped, side=side, turn=r.turn, end=end, up=float(-(d @ [np.cos(a), np.sin(a)])), aside=float(d @ [-np.sin(a), np.cos(a)]), turned=float(turned), lean=0. if G is None else float(tilt(g, G).max()))


def score(task, r):
    over = lambda v, a, s: max(0., v - a) / s; w = WANT[task]
    c = 5 * over(w, r["up"], w) + abs(r["turned"]) / 15 + abs(r["aside"]) / .15 if task == "scoot" else 5 * over(w, r["turned"], w) + over(abs(r["up"]), .15, .2) + over(abs(r["aside"]), .25, .2)
    c += over(r["handle"], 200, 100) + .5 * over(r["floor"], 500, 300) + over(r["face"], 0, 20) + over(r["tau"], .65, .2) + over(r["speed"], 4, 2) + over(r["spin"], 2, 1) + 4 * min(r["selfc"], .5) + over(-r["gap"], -.03, .05)
    return c + over(r["side"], 25, 15) + over(abs(r["turn"]), 8, 8) + .3 * over(r["end"], .3, 1) + .5 * over(r["arm_v"], .5, .5) + .5 * over(r["back_v"], .3, .3)


def one(a): task, x, w, s = a; return score(task, play(begin(w, s), expand(task, x)))
def free(a): Q, w, s = a; return play(begin(w, s), Q)["g"]
def case(a):
    task, Q, G, w, s = a; r = begin(w, s); v = play(r, Q, G); bad = ["stopped by the tilt check"] if v["stopped"] else [k for k, m in MAX.items() if v[k] > m]; v.pop("g")
    bad += [n for n, no in (("too little", (v["up"] < .15 if task == "scoot" else v["turned"] < 25)), ("not flat", abs(v["turn"]) > 15), ("joint limit", v["gap"] < -.03)) if no]
    if os.path.isdir(UNITREE): r.limp(1.5); r.stance(1.0); bad += [] if get_up(r, unitree(UNITREE)) else ["get-up"]
    return w, bad, v


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["train", "check"]); p.add_argument("task", choices=list(WANT)); p.add_argument("--out"); p.add_argument("--minutes", type=float, default=3); p.add_argument("--init"); p.add_argument("--sigma", type=float, default=.3)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--workers", type=int, default=6); p.add_argument("--video"); p.add_argument("--record"); p.add_argument("--cases", type=int, default=6); a = p.parse_args(); t0 = time.time(); W = list(WORLDS)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.what == "train":
            import cma; es = cma.CMAEvolutionStrategy(np.load(a.init)["x"] if a.init else guess(a.task), a.sigma, dict(popsize=32, seed=a.seed, verbose=-9))
            while time.time() - t0 < a.minutes * 60:
                X, rng = es.ask(), np.random.default_rng(1000 * a.seed + es.countiter); C = [("normal", int(rng.integers(0, 400)))] + [(w, int(rng.integers(0, 400))) for w in rng.choice(W, 3 if a.init else 1, replace=False)]
                v = np.array(list(ex.map(one, [(a.task, x, w, s) for x in X for w, s in C], chunksize=3))).reshape(len(X), -1); f = .5 * v.mean(1) + .5 * v.max(1); es.tell(X, f.tolist()); np.savez(a.out, x=es.mean.copy(), f=np.median(f))
                if es.countiter % 15 == 1: print("%4.0f s gen %d best %.2f median %.2f sigma %.3f" % (time.time() - t0, es.countiter, f.min(), np.median(f), es.sigma), flush=True)
            r = play(begin("normal", UNSEEN), expand(a.task, es.mean)); r.pop("g"); print({k: (round(float(v), 2) if v is not None else None) for k, v in r.items()}); raise SystemExit
        x = np.load(a.init)["x"] if a.init else np.array(json.loads(KEYS.read_text())[a.task]).ravel(); Q = expand(a.task, x)
        g = np.mean(list(ex.map(free, [(Q, w, UNSEEN + 200 + 11 * k + i) for k in range(4) for i, w in enumerate(W)], chunksize=2)), 0); G = g / np.linalg.norm(g, axis=1)[:, None]; write(a.task, Q, OUT, G=G)
        if a.task == "spin_left": write("spin_right", mirror(Q), OUT, G=G * [1, -1, 1])
        R = list(ex.map(case, [(a.task, Q, G, w, UNSEEN + 11 * k + i) for i, w in enumerate(W) for k in range(a.cases)], chunksize=2))
    for w in W:
        q = [c for c in R if c[0] == w]; bad = [b for c in q for b in c[1]]; f = lambda k, how=max: how(c[2][k] for c in q)
        print("%-14s %2d/%2d | headward %3.0f to %3.0f cm, aside %3.0f to %3.0f cm, turned %3.0f to %3.0f | worst: handle %3.0f floor %3.0f N, motor %2.0f%%, %.1f rad/s, tilt check %.2f %s" % (w, sum(not c[1] for c in q), len(q), 100 * f("up", min), 100 * f("up"), 100 * f("aside", min), 100 * f("aside"), f("turned", min), f("turned"), f("handle"), f("floor"), 100 * f("tau"), f("speed"), f("lean"), {b: bad.count(b) for b in set(bad)} or ""))
    print("%s: %d of %d passed" % (a.task, sum(not c[1] for c in R), len(R)))
    if a.record: import check_moves as c; c.TASK[a.task] = a.task; c.begin = lambda t, w, s: begin(w, s); c.files = lambda n: c.Clip(OUT / (n + ".csv"), OUT / (n + ".onnx"), 3.5, 9.7); c.record(a.task, a.record)      # for sim/mujoco-web/scripts/replay_slot.ts
    if a.video: r = begin("normal", UNSEEN); r.frames = []; play(r, Q, G); video(a.video, r.frames)
