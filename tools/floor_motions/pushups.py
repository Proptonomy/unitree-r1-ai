"""Two push-ups on the floor model, then tired: finds the poses, checks them in every world and writes the files for the slot.

    python pushups.py train --out out/pushups.npz [--minutes 3] [--init earlier.npz]     (needs: pip install cma)
    python pushups.py check [--video out/pushups.mp4] [--record FILE]                    writes out/pushups.csv and .onnx from pushups_keys.json
    python pushups.py chain [--video FILE]        on the back -> roll_left -> pushups -> to_back -> Unitree's get-up -> standing? With the finished files, limp in
                                                  between like run_motion.py. UNITREE=folder with your robot's own files, see fw.unitree

Starts on the stomach, from the positions random falls ended in (train.py bank). Left and right do the same. Four poses:
reach (hands beside the chest), low (chest near the floor, arms loaded), up (arms straight), flop (tired).
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sim import STANCE, WORLDS, video
from slot import J, KP, KD, FPS, N, MIRROR, SIGN, ARM, smooth, tilt, write
from train import LEFT, LO, HI, begin, pose

HERE = Path(__file__).parent; OUT = HERE / "out"; KEYS = HERE / "pushups_keys.json"; UNSEEN = 100
#            reach    low       up         low         up, slower  down   arms out to the sides, and back along the body: stance after it must not lift the chest
T = np.array([0, .5, 1.0, 1.3, 1.9, 2.25, 2.75, 2.95, 3.8, 4.2, 4.7, 5.25, 5.85, 6.2]); ORDER = [None, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 3, None, None]
UP1, LOW, UP2 = (1.75, 2.5), (2.6, 3.25), (3.4, 4.45)                     # when to look for the tops and the bottom between them (s)
MAX = dict(face=150, face2=150, floor=700, tau=.9, speed=6, spin=3, selfc=.25, lean=.7, arm_v=1.0, hip_v=.6, side=15)


def guess():
    a = dict(hip_pitch=.05, hip_roll=.05, hip_yaw=0, knee=.35, ankle_pitch=-.3, ankle_roll=0)
    P = [pose(**a, shoulder_pitch=.3, shoulder_roll=.9, shoulder_yaw=0, elbow=-.4), pose(**a, shoulder_pitch=.5, shoulder_roll=.5, shoulder_yaw=0, elbow=-.4),
         pose(**a, shoulder_pitch=-1.4, shoulder_roll=.35, shoulder_yaw=0, elbow=1.4), pose(**a, shoulder_pitch=0, shoulder_roll=1.2, shoulder_yaw=0, elbow=.8)]
    return np.array([p[LEFT] for p in P]).ravel()


def expand(x):
    P = np.zeros((4, 20)); P[:, LEFT] = np.asarray(x, float).reshape(4, 10); m = P[:, MIRROR] * SIGN; P = np.clip(np.where(np.isin(np.arange(20), LEFT), P, m), LO, HI)
    return smooth(np.stack([STANCE if k is None else P[k] for k in ORDER]), T)


def play(r, Q, G=None, after=.6):
    m, d = r.m, r.d; S, B = m.geom("shoulders").id, m.geom("pelvis").id; h0 = d.geom_xpos[S, 2], d.geom_xpos[B, 2]; h, g, arm, prev, stopped = np.zeros((N, 2)), np.zeros((N, 3)), 0.0, r.q, None
    for i in range(N):
        q = r.q + (r.rng.normal(0, r.noise, 20) if r.noise else 0); g[i] = r.g
        if G is not None and i > 2 and tilt(g[i], G[i]) > 1: stopped = i / FPS; break
        b = min(i / FPS / .5, 1.); goal = (1 - b) * q + b * Q[i]; r.tick(prev if r.delay else goal, KP * r.k, KD); prev = goal; h[i] = d.geom_xpos[S, 2] - h0[0], d.geom_xpos[B, 2] - h0[1]
        arm = max(arm, np.abs(d.actuator_force[r.ids["act"]][ARM]).max())
    end, st = np.abs(r.dq).max(), dict(r.stat); face2 = 0.
    if after: r.limp(after, 4.0); r.limp(.4); st = dict(r.stat); r.reset_stats(); r.stance(.3); face2 = r.stat["face"]      # the next motion starts with stance: on 2026-12-31 that dropped the robot on its face
    w = lambda s: slice(int(s[0] * FPS), int(s[1] * FPS)); a, c = [w(s).start + int(h[w(s), 0].argmax()) for s in (UP1, UP2)]
    return dict(st, face2=face2, g=g, h=h, up1=h[a, 0], up2=h[c, 0], hips1=h[a, 1], hips2=h[c, 1], low=h[w(LOW), 0].min(), side=float(np.degrees(np.abs(np.arcsin(np.clip(g[:, 1], -1, 1)))).max()),
                lean=0. if G is None else float(tilt(g, G).max()), turn=r.turn, stopped=stopped, end=end, arm=arm)


def score(r):
    over = lambda v, a, s: max(0., v - a) / s
    c = 4 * over(.24, r["up1"], .24) + 4 * over(.22, r["up2"], .22) + 2 * over(r["low"], .05, .08) + 2 * over(.45 * r["up1"], r["hips1"], .08) + 2 * over(.45 * r["up2"], r["hips2"], .08)
    c += over(r["face"], 15, 40) + over(r["face2"], 15, 60) + .5 * over(r["floor"], 420, 300) + over(r["tau"], .7, .2) + over(r["speed"], 4, 2) + over(r["spin"], 2, 1.5) + 4 * min(r["selfc"], .5) + over(-r["gap"], -.03, .05)
    return c + over(r["side"], 4, 8) + .3 * over(r["end"], .3, 1) + .5 * over(r["arm_v"], .5, .5) + over(r["hip_v"], .3, .3) + 2 * over(20, abs(r["turn"]) - 160, 20)


def one(a): x, w, s = a; return score(play(begin("unroll", w, s), expand(x)))
def free(a): Q, w, s = a; return play(begin("unroll", w, s), Q, after=0)["g"]
def case(a):
    Q, G, w, s = a; r = play(begin("unroll", w, s), Q, G); bad = ["stopped by the tilt check"] if r["stopped"] else [k for k, v in MAX.items() if r[k] > v]
    bad += [n for n, no in (("first too low", r["up1"] < .15), ("second too low", r["up2"] < .13), ("not down between", r["low"] > .1), ("hips stay down", min(r["hips1"], r["hips2"]) < .04), ("not on the stomach", abs(r["turn"]) < 160), ("joint limit", r["gap"] < -.03)) if no]
    return w, bad, {k: v for k, v in r.items() if k not in ("g", "h")}


def chain(a, frames=None):
    """What run_motion.py roll_left pushups to_back does, then stand.py. Returns where it went wrong, or None."""
    import mujoco, train; from fw import Clip, Robot, get_up, unitree; w, s = a; r = Robot(seed=s, **WORLDS[w]); r.frames = frames; z = r.rng.normal(0, .1); y = -np.pi / 4; q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array([np.cos(y), 0, np.sin(y), 0]), np.array([np.cos(z), 0, 0, np.sin(z)])); r.place(q, .5, STANCE + r.rng.normal(0, .1, 20)); r.lower_to_floor(); r.limp(1.0); arm = 0
    for n, start in (("roll_left", 0), ("pushups", 180), ("to_back", 180)):
        r.limp(2.0); r.stance(.8); off = abs((r.turn - start + 180) % 360 - 180)
        if off > (15 if start == 0 else 20): return w, "%s: does not lie flat before it (%.0f)" % (n, r.turn), r.stat
        r.reset_stats()
        if not r.play(Clip(OUT / (n + ".csv"), OUT / (n + ".onnx"), 3.5, 9.7)): return w, n + ": stopped by the tilt check", r.stat
        st = dict(r.stat); r.limp(1.0, 4.0)
    r.limp(2.0); r.stance(1.0)
    return w, None if abs(r.turn) < 25 and get_up(r, unitree(train.UNITREE)) else "get-up", st


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["train", "check", "chain"]); p.add_argument("--out"); p.add_argument("--minutes", type=float, default=3); p.add_argument("--init"); p.add_argument("--sigma", type=float, default=.25); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--video"); p.add_argument("--record"); p.add_argument("--cases", type=int, default=14); a = p.parse_args(); t0 = time.time(); W = list(WORLDS)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.what == "train":
            import cma; es = cma.CMAEvolutionStrategy(np.load(a.init)["x"] if a.init else guess(), a.sigma, dict(popsize=30, seed=a.seed, verbose=-9))
            while time.time() - t0 < a.minutes * 60:
                X, rng = es.ask(), np.random.default_rng(1000 * a.seed + es.countiter); C = [("normal", int(rng.integers(0, 100)))] + [(w, int(rng.integers(0, 100))) for w in rng.choice(W, 1 if es.countiter < 40 and not a.init else 3, replace=False)]
                v = np.array(list(ex.map(one, [(x, w, s) for x in X for w, s in C], chunksize=3))).reshape(len(X), -1); f = .5 * v.mean(1) + .5 * v.max(1); es.tell(X, f.tolist()); np.savez(a.out, x=es.mean.copy(), f=np.median(f))
                if es.countiter % 15 == 1: print("%4.0f s gen %d best %.2f median %.2f sigma %.3f" % (time.time() - t0, es.countiter, f.min(), np.median(f), es.sigma), flush=True)
            r = play(begin("unroll", "normal", UNSEEN), expand(es.mean)); print({k: (round(float(v), 2) if v is not None else None) for k, v in r.items() if k not in ("g", "h")}); raise SystemExit
        if a.what == "chain":
            R = list(ex.map(chain, [(w, 1000 + 11 * k + i) for i, w in enumerate(W) for k in range(a.cases)])); bad = [(w, b) for w, b, _ in R if b]; print("%d of %d stand again at the end" % (len(R) - len(bad), len(R))); [print("  ", *b) for b in bad]
            if a.video: f = []; print(chain(("normal", 1000), f)[:2]); video(a.video, f)
            raise SystemExit
        x = np.load(a.init)["x"] if a.init else np.array(json.loads(KEYS.read_text())["keys"]).ravel(); Q = expand(x)
        g = np.mean(list(ex.map(free, [(Q, w, UNSEEN + 200 + 11 * k + i) for k in range(6) for i, w in enumerate(W)], chunksize=2)), 0); G = g / np.linalg.norm(g, axis=1)[:, None]; write("pushups", Q, OUT, G=G)
        R = list(ex.map(case, [(Q, G, w, UNSEEN + 11 * k + i) for i, w in enumerate(W) for k in range(a.cases)], chunksize=3))
    for w in W:
        q = [c for c in R if c[0] == w]; bad = [b for c in q for b in c[1]]; f = lambda k, how=max: how(c[2][k] for c in q)
        print("%-14s %2d/%2d | shoulders up %2.0f and %2.0f cm, hips %2.0f | worst: face %3.0f floor %3.0f N, motor %2.0f%%, arm %2.0f Nm, %.1f rad/s, tilt check %.2f %s" % (w, sum(not c[1] for c in q), len(q), 100 * f("up1", min), 100 * f("up2", min), 100 * min(f("hips1", min), f("hips2", min)), f("face"), f("floor"), 100 * f("tau"), f("arm"), f("speed"), f("lean"), {b: bad.count(b) for b in set(bad)} or ""))
    print("%d of %d passed" % (sum(not c[1] for c in R), len(R)))
    if a.record: import check_moves as c; c.TASK["pushups"] = "unroll"; c.files = lambda n: c.Clip(OUT / (n + ".csv"), OUT / (n + ".onnx"), 3.5, 9.7); c.record("pushups", a.record)      # for sim/mujoco-web/scripts/replay_slot.ts
    if a.video: r = begin("unroll", "normal", UNSEEN); r.frames = []; play(r, Q, G, after=1.5); video(a.video, r.frames)
