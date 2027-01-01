"""Half sitting on the floor with something behind my back and a table at my right shoulder: pull myself forward with my heels until I lie flat and clear of it.

    python pull_free.py train --out FILE.npz [--minutes 8] [--init FILE.npz] [--cycles 2]
    python pull_free.py check [--init FILE.npz]        writes out/pull_free.csv and .onnx and tries them as on the robot: limp, stance, motion, limp, stance, Unitree's get-up
pull_free_keys.json holds how I sat on 2027-01-01 (joints in the simulator's order, and the lean) and the motion that got me out. UNITREE=folder with Unitree's own get-up, for the check. Stance before and after, as the lie-down slot needs it.
"""
import argparse, json, os, sys, time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, os.environ.get("FLOOR", ".")); import sim, fw
from model import build
from sim import STANCE, WORLDS
from slot import J, KP, KD, FPS, N, MIRROR, SIGN, smooth, tilt, write
from train import LEFT, LO, HI, pose
KEYS = json.load(open(Path(__file__).parent / "pull_free_keys.json")); P = KEYS["pose"]; Q0 = np.clip(np.array(P["q"]), LO, HI); OUT = Path("out"); UNSEEN = 5000; HOME = Path(os.environ.get("UNITREE", Path.home() / "r1-originals"))
K = 4; T2 = np.array([0, .5, 1.0, 1.55, 2.1, 2.65, 3.2, 3.75, 4.3, 4.85, 6.2]); ORDER = [None, 0, 1, 2, 3, 0, 1, 2, 3, None, None]


def room(spec):
    box, cap, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER; wood = dict(friction=[.4, .005, .0001], priority=2)
    b = spec.worldbody.add_body(name="behind", pos=[-5, 0, 0]); b.add_geom(name="behind", type=box, pos=[0, 0, 0], size=[.2, .6, .5], **wood)
    t = spec.worldbody.add_body(name="table", pos=[0, -5, 0]); t.add_geom(name="leg", type=cap, fromto=[.35, 0, .03, .35, 0, .66], size=[.035, 0, 0], **wood); t.add_geom(name="top", type=cyl, pos=[.1, -.46, .72], size=[.62, .018, 0], **wood)


_plain = sim._model
@lru_cache(None)
def _model(*a):
    keep, sim.build = sim.build, (lambda *x, **k: build(*x, extra=room, **k))
    try: return _plain.__wrapped__(*a)
    finally: sim.build = keep
fw._model = _model


class Stuck(fw.Robot):
    def tick(self, *a):
        super().tick(*a)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in self.tg or c.geom2 in self.tg: mujoco.mj_contactForce(self.m, self.d, i, self.f6); self.bump = max(self.bump, float(self.f6[0]))
        y = self.d.xpos[self.parts]; near = (y[:, 2] < .8); self.right = max(self.right, float(-(y[near, 1]).min()))


def begin(w, s):
    """Limp against something 12 to 50 cm high, the table leg 40 to 50 cm to the right of my middle; then stance, as the controller wants it."""
    g = np.random.default_rng(s); r = Stuck(seed=s, **WORLDS[w]); m, d = r.m, r.d; bid, tid = m.body("behind").id, m.body("table").id; r.cg = {i for i in range(m.ngeom) if m.geom_bodyid[i] in (bid, tid)}; r.tg = {i for i in range(m.ngeom) if m.geom_bodyid[i] == tid}
    r.parts = [b for b in range(m.nbody) if any(k in m.body(b).name for k in ("elbow", "wrist", "hand", "shoulder", "knee", "ankle"))]; r.bump = r.right = 0.
    top = g.choice([g.uniform(.12, .30), g.uniform(.3, .5)]); m.body_pos[tid] = [g.uniform(-.06, .10), -g.uniform(.41, .50), 0]; m.body_pos[bid] = [-5, 0, top - .5]
    y, z = -np.radians(90 - g.uniform(54, 63)), np.radians(g.uniform(-4, 8)); q = np.zeros(4); mujoco.mju_mulQuat(q, np.array([np.cos(z / 2), 0, 0, np.sin(z / 2)]), np.array([np.cos(y / 2), 0, np.sin(y / 2), 0])); r.place(q, .3, Q0 + g.normal(0, .04, 20)); r.lower_to_floor(); lo = 9.
    for i in range(m.ngeom):                                               # the front of the thing behind me touches the lowest part of my back that reaches it
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and m.geom(i).name in ("skull", "jaw", "shoulders", "chest", "belly"):
            k = m.geom_dataid[i]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]; v = v[v[:, 2] < top + .03]
            if len(v): lo = min(lo, v[:, 0].min())
    m.body_pos[bid][0] = (lo if lo < 9 else -.45) - .205; mujoco.mj_forward(m, d); r.limp(1.0, 2.0); r.x0 = d.qpos[:2].copy(); r.stance(hold=.6, move=1.0); r.reset_stats(); r.bump = r.right = 0.; return r


def expand(x):
    k = np.zeros((4, 20)); k[:, LEFT] = np.asarray(x, float).reshape(4, 10); m = k[:, MIRROR] * SIGN; k = np.clip(np.where(np.isin(np.arange(20), LEFT), k, m), LO, HI); return smooth(np.stack([STANCE if i is None else k[i] for i in ORDER]), T2)


def guess():
    a = dict(shoulder_pitch=.3, shoulder_roll=.2, elbow=.9)      # heels far out and down; hips up; pull the heels in; hips down and legs out again
    return np.array([p[LEFT] for p in (pose(**a, hip_pitch=-.9, knee=.9, ankle_pitch=-.1), pose(**a, hip_pitch=-.5, knee=1.2, ankle_pitch=-.3), pose(**a, hip_pitch=-.9, knee=1.9, ankle_pitch=-.5), pose(**a, hip_pitch=-1.6, knee=1.5, ankle_pitch=0))]).ravel()


def up(r): return 90 - np.degrees(np.arccos(np.clip(-r.g[2], -1, 1)))


def play(r, Q, G=None):
    g = np.zeros((N, 3)); prev, stopped = r.q, None
    for i in range(N):
        q = r.q + (r.rng.normal(0, r.noise, 20) if r.noise else 0); g[i] = r.g
        if G is not None and i > 2 and tilt(g[i], G[i]) > 1: stopped = i / FPS; break
        b = min(i / FPS / .5, 1.); goal = (1 - b) * q + b * Q[i]; r.tick(prev if r.delay else goal, KP * r.k, KD); prev = goal
    st = dict(r.stat, bump=r.bump, right=r.right); r.limp(.8, 3.0); d = r.d.qpos[:2] - r.x0
    return dict(st, g=g, stopped=stopped, ahead=float(d[0]), left=float(d[1]), turn=float(r.turn), tip=float(up(r)), lean=0. if G is None else float(tilt(g, G).max()))


def score(r):
    over = lambda v, a, s: max(0., v - a) / s
    c = 8 * over(.55, r["ahead"], .55) + over(r["tip"], 12, 12) + over(abs(r["turn"]), 10, 10) + over(-r["left"], .02, .05) + over(r["left"], .25, .1) + min(4., r["bump"] / 15) + over(r["right"], .34, .05)
    return c + over(r["handle"], 250, 100) + .5 * over(r["floor"], 600, 300) + over(r["tau"], .65, .2) + over(r["speed"], 4.5, 2) + over(r["spin"], 2.2, 1) + 4 * min(r["selfc"], .5) + over(-r["gap"], -.03, .05)


def one(a): x, w, s = a; return score(play(begin(w, s), expand(x)))
def free(a): Q, w, s = a; return play(begin(w, s), Q)["g"]
_c = {}
def case(a):
    Q, G, w, s, times = a; r = begin(w, s)
    for k in range(times):                                                 # the same motion again when one go was not enough, each time through limp and stance
        if k: r.limp(1.0, 2.0); r.stance(hold=.6, move=1.0); r.reset_stats()
        v = play(r, Q, G); v.pop("g")
        if v["stopped"]: break
    bad = ["tilt check"] if v["stopped"] else [n for n, no in (("not free", v["ahead"] < .40), ("not flat", abs(v["turn"]) > 20 or v["tip"] > 24), ("table", v["bump"] > 20), ("motor", v["tau"] > .9), ("speed", v["speed"] > 7.5)) if no]
    if "u" not in _c: _c["u"] = fw.unitree(HOME)
    r.limp(1.0); r.stance(1.0); b0, r.bump = r.bump, 0.; stood = bool(fw.get_up(r, _c["u"])); return w, bad, v, stood, r.bump, float(r.d.qpos[0] - r.x0[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["train", "check"]); p.add_argument("--out"); p.add_argument("--init"); p.add_argument("--minutes", type=float, default=5); p.add_argument("--workers", type=int, default=6); p.add_argument("--sigma", type=float, default=.3); p.add_argument("--pop", type=int, default=36); p.add_argument("--seed", type=int, default=1); p.add_argument("--cases", type=int, default=6)
    a = p.parse_args(); W = list(WORLDS); t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        if a.what == "train":
            import cma; es = cma.CMAEvolutionStrategy(np.load(a.init)["x"] if a.init else guess(), a.sigma, dict(popsize=a.pop, seed=a.seed, verbose=-9))
            while time.time() - t0 < a.minutes * 60:
                X, rng = es.ask(), np.random.default_rng(1000 * a.seed + es.countiter); C = [(w, int(rng.integers(0, 4000))) for w in rng.choice(W, 4, replace=False)]
                v = np.array(list(ex.map(one, [(x, w, s) for x in X for w, s in C], chunksize=3))).reshape(len(X), -1); f = .6 * v.mean(1) + .4 * v.max(1); es.tell(X, f.tolist()); np.savez(a.out, x=es.mean.copy(), f=np.median(f))
                if es.countiter % 15 == 1: print("%4.0f s gen %d best %.2f median %.2f sigma %.3f" % (time.time() - t0, es.countiter, f.min(), np.median(f), es.sigma), flush=True)
        f = a.out if a.what == "train" else a.init; x = np.load(f)["x"] if f else np.array(KEYS["x"]); Q = expand(x); g = np.mean(list(ex.map(free, [(Q, w, UNSEEN + 200 + 11 * k + i) for k in range(4) for i, w in enumerate(W)], chunksize=2)), 0); G = g / np.linalg.norm(g, axis=1)[:, None]; OUT.mkdir(exist_ok=True); write("pull_free", Q, OUT, G=G); np.savez(OUT / "pull_free_plan.npz", Q=Q, G=G, x=x)
        for times in (1, 2):
            R = list(ex.map(case, [(Q, G, w, UNSEEN + 11 * k + i, times) for i, w in enumerate(W) for k in range(a.cases)], chunksize=2)); f = lambda k: np.percentile([c[2][k] for c in R], (5, 50, 95)); bad = [b for c in R for b in c[1]]
            print("%d go: free and flat %d of %d, stands up after it %d, both without touching the table %d | ahead %.2f / %.2f / %.2f m, left %.2f / %.2f / %.2f | head end %.0f / %.0f / %.0f up | worst motor %.0f%%, %.1f rad/s, table %.0f N, get-up against the table %.0f N | %s" % (times, sum(not c[1] for c in R), len(R), sum(c[3] for c in R), sum(not c[1] and c[3] and c[4] < 20 for c in R), *f("ahead"), *f("left"), *f("tip"), 100 * max(c[2]["tau"] for c in R), max(c[2]["speed"] for c in R), max(c[2]["bump"] for c in R), max(c[4] for c in R), {b: bad.count(b) for b in set(bad)}), flush=True)
