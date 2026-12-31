"""Sitting down in an armchair, sitting there limp, and standing up again.

    python chair.py train sit|rise --out FILE.npz [--minutes 5] [--init FILE.npz]      (needs: pip install cma)
    python chair.py check [--sit FILE.npz] [--rise FILE.npz] [--video FILE]      writes out/chair_sit.* (lie-down slot, 702) and out/chair_rise.* (get-up slot, 701)
`sit` starts standing with the chair right behind the legs (702 starts from walking mode, lasts 6.2 s and ends limp). `rise` starts limp in the chair:
stance first, like on the robot, then the 3.5 s of the face-up get-up, which hands over to the walking controller.
The chair is the one measured on 2026-12-31: seat 41 cm high and 53 cm deep, 54 cm between the armrests, armrests 55 cm, back 73 cm high. My thighs are 30 cm, so a loose
cushion (17 cm) goes behind my back; CUSHION=0 leaves it out.
"""
import argparse, signal, json, os, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import mujoco, numpy as np
import sim, fw
from fw import Robot, GETUP
from model import build
from sim import STANCE, WORLDS, video
from slot import J, DEF, KP, KD, FPS, ARM, MIRROR, SIGN, smooth, tilt
from train import LEFT, LO, HI, pose

HERE = Path(__file__).parent; OUT = HERE / "out"; KEYS = HERE / "chair_keys.json"; UNSEEN = 500; STAND = DEF.astype(float); R3 = lambda q: (lambda a: (mujoco.mju_quat2Mat(a, np.asarray(q, float)), a.reshape(3, 3))[1])(np.zeros(9))
CHAIR = dict(seat=.41, inner=.54, depth=.53, arm=.55, back=.73, tilt=12, cushion=float(os.environ.get("CUSHION", .17)))      # cushion: thickness of a loose one behind my back
TS = np.array([0, .7, 1.3, 1.9, 2.5, 3.2, 4.0, 6.2]); TR = np.array([0, .5, .95, 1.4, 1.85, 2.3, 2.9, 3.5]); NS, NR = 311, 176
MAX = dict(tau=.9, speed=7, spin=4, selfc=.25, hit=1100, face=5); FAST = dict(MAX, speed=11, spin=5.5)      # getting up needs a swing; Unitree's own get-up reached 11.6 rad/s on my real body


def furniture(spec):
    """Front edge of the seat at x = 0 of the body `chair`, the seat behind it (towards -x)."""
    c = CHAIR; b = spec.worldbody.add_body(name="chair", pos=[-5, 0, 0]); box, cap = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE; w = c["inner"] / 2
    soft = dict(solref=[.05, 1.0], solimp=[.7, .95, .03, .5, 2], friction=[.7, .01, .001], priority=2); wood = dict(friction=[.5, .005, .0001], priority=2); a = np.radians(c["tilt"]); q = [np.cos(-a / 2), 0, np.sin(-a / 2), 0]
    b.add_geom(name="seat_edge", type=cap, fromto=[-.05, -w + .05, c["seat"] - .05, -.05, w - .05, c["seat"] - .05], size=[.05, 0, 0], **soft); b.add_geom(name="seat", type=box, pos=[-.05 - (c["depth"] - .05) / 2, 0, c["seat"] - .05], size=[(c["depth"] - .05) / 2, w, .05], **soft)
    h = (c["back"] - c["seat"] + .04) / 2; b.add_geom(name="back", type=box, pos=[-c["depth"] + c["cushion"] - .05 - np.sin(a) * h, 0, c["seat"] - .04 + np.cos(a) * h], quat=q, size=[.05, w, h], **soft)
    b.add_geom(name="frame", type=box, pos=[-.27, 0, .28], size=[.24, w + .03, .03], **wood)
    for s, y in (("l", w + .03), ("r", -w - .03)):
        b.add_geom(name="rest_" + s, type=box, pos=[-.27, y, c["arm"] - .015], size=[.25, .03, .015], **wood); b.add_geom(name="side_" + s, type=box, pos=[-.32, y, .43], size=[.18, .012, .13], **wood); b.add_geom(name="leg_" + s, type=cap, fromto=[-.04, y, .02, -.04, y, .30], size=[.02, 0, 0], **wood)


_plain = sim._model
@lru_cache(None)
def _model(friction, mass, handle, soft_floor, kp):
    sim.build, keep = (lambda *a, **k: build(*a, extra=furniture, **k)), sim.build
    try: return _plain.__wrapped__(friction, mass, handle, soft_floor, kp)
    finally: sim.build = keep


_back = {}
class Sitter(Robot):
    def __init__(self, seed=0, **world):
        fw._model, keep = _model, fw._model
        try: super().__init__(seed=seed, **world)
        finally: fw._model = keep
        m = self.m; self.cb = m.body("chair").id; self.cg = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.cb}; self.hit = 0.; self.low = [m.geom(n).id for n in ("pelvis",)]
        self.fg = [g for g in range(m.ngeom) if "ankle_roll" in m.body(m.geom_bodyid[g]).name and m.geom_contype[g]]

    def chair_at(self, x, y, yaw, dz=0.):
        self.c0 = np.array([x, y]); self.cy = yaw; self.m.body_pos[self.cb] = [x, y, dz]; self.m.body_quat[self.cb] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]; mujoco.mj_forward(self.m, self.d)

    def without(self, less):
        """The cushion behind the back is `less` metres thinner than CHAIR says."""
        self.less = less; b = self.m.geom("back").id; x = _back.setdefault(id(self.m), float(self.m.geom_pos[b][0]))      # every try with the same world shares one model: always count from where it was built
        self.m.geom_pos[b][0] = x - less; mujoco.mj_forward(self.m, self.d)

    def sinks(self, by):
        """The seat gives way under me: `by` metres lower than CHAIR says. Measured on 2026-12-31 by sitting in it: my pelvis ends up about 10 cm lower than on a firm seat."""
        self.soft = by; m = self.m
        for n in ("seat", "seat_edge"): g = m.geom(n).id; m.geom_pos[g][2] = _back.setdefault((id(m), n), float(m.geom_pos[g][2])) - by
        mujoco.mj_forward(m, self.d)

    def tick(self, t, kp, kd):
        super().tick(t, kp, kd); f = 0.
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in self.cg or c.geom2 in self.cg: mujoco.mj_contactForce(self.m, self.d, i, self.f6); f += self.f6[0]
        self.hit = max(self.hit, f)

    @property
    def seat(self):
        """How far behind the front edge the pelvis is, how far to the side, its height, lean back (deg), lean to the side (deg), direction off the chair's (deg)."""
        p = self.d.qpos[:2] - self.c0; c, s = np.cos(self.cy), np.sin(self.cy); g = self.g; x = R3(self.d.qpos[3:7])[:, 0]
        return -(p[0] * c + p[1] * s), -p[0] * s + p[1] * c, self.d.qpos[2], np.degrees(np.arctan2(-g[0], -g[2])), np.degrees(np.arcsin(np.clip(g[1], -1, 1))), (np.degrees(np.arctan2(x[1], x[0]) - self.cy) + 180) % 360 - 180

    def grip(self, f): self.m.geom_friction[[self.m.geom(n).id for n in ("seat", "seat_edge", "back")], 0] = f      # velvet against plastic: not measured, so every try has another one

    @property
    def off_feet(self):
        """How far my weight is from the middle of my feet, along the floor (m)."""
        f = np.mean([self.d.geom_xpos[g][:2] for g in self.fg], 0); return float(np.hypot(*(self.d.subtree_com[self.base][:2] - f)))

    @property
    def ahead(self): return float(self.d.subtree_com[self.base][0] - np.mean([self.d.xpos[self.m.body(s + "_ankle_roll_link").id][0] for s in ("left", "right")]))      # my weight ahead of my ankles (m)

    def feet_up(self): return max(0., min(self.d.geom_xpos[g][2] for g in self.fg) - .05)


def begin(w, s):
    """Standing in walking mode, the seat edge 2 to 10 cm behind my middle (at 1 to 4 cm the calves touch it), up to 5 cm to the side, turned up to 7 degrees."""
    r = Sitter(seed=s, **WORLDS[w]); g = np.random.default_rng(s + 7); b = g.uniform(-.07, .16); q = STAND + g.normal(0, .03, 20); q[HIP] -= b; roll, want = g.normal(0, .012), g.uniform(.02, .06)      # my walking mode stops me anywhere from 4 deg back to 9 deg forward
    for _ in range(4): r.place([1, roll, b / 2, 0], .8, q); e = r.ahead - want; q[HIP] -= e / .62; q[ANKLE] += e / .62; q = np.clip(q, LO, HI)      # with the legs slanted so that the weight is over the feet, as it must be
    r.place([1, roll, b / 2, 0], .8, q); r.lower_to_floor()
    r.chair_at(r.d.qpos[0] - g.uniform(.02, .10), g.uniform(-.05, .05), np.radians(g.uniform(-7, 7)), g.uniform(-.025, .015)); r.grip(g.uniform(.4, .9)); r.without(CHAIR["cushion"] * (0 if s % 2 else g.uniform(.3, 1))); r.sinks(g.uniform(0, .13)); r.reset_stats(); r.hit = 0.; return r      # every other try with less of a cushion, or none


GAIN = np.array([4.0, .6, 2.0, .3]); ANKLE, HIP = [J.index(s + "_ankle_pitch") for s in ("left", "right")], [J.index(s + "_hip_pitch") for s in ("left", "right")]
class Plan(np.ndarray):
    """Motor targets for every tick, with the reflex that goes with them (K: ankles per tilt and per turn rate, hips per tilt and per turn rate).
    Without it I cannot crouch: the ankle springs hold 80 Nm per radian and my weight needs about 170."""
    K, P = np.zeros(4), None      # P: the planned lean for every tick
    def __array_finalize__(self, o): self.K, self.P = getattr(o, "K", np.zeros(4)), getattr(o, "P", None)
    def __reduce__(self): f, args, state = super().__reduce__(); return f, args, (state, self.K, self.P)      # numpy forgets both on the way to a worker process: the checks then ran without the reflex
    def __setstate__(self, s): super().__setstate__(s[0]); self.K, self.P = s[1:]


def drive(q, K, g, w):
    """The motor targets: the plan plus the reflex, never past what the joints can do (8 hundredths of a radian before their stops)."""
    return np.clip(np.asarray(q) + reflex(K, g, w), LO, HI)


def reflex(K, g, w):
    """Added to the targets: forward tilt (g[0] > 0) or tipping forward (w[1] > 0) pushes the toes down."""
    f = np.zeros(20); f[ANKLE] = K[0] * g[0] + K[1] * w[1]; f[HIP] = K[2] * g[0] + K[3] * w[1]; return f


def expand(task, x):
    """x: 6 poses of 10 joints, the 4 reflex gains, the planned lean (sine, forward +) at the 6 poses. The planned lean is taken out of the targets, so the reflex only answers to what was not planned."""
    x = np.asarray(x, float).ravel(); Q = _expand(task, x[:60]).view(Plan); Q.K = x[60:64] * GAIN; P = np.concatenate([[-.05 if task == "sit" else -.3], x[64:70], x[69:70]])[:, None]
    P = smooth(np.repeat(P, 20, 1), TR if task == "rise" else TS)[:len(Q), 0]; P = np.concatenate([P, np.repeat(P[-1:], len(Q) - len(P))]); Q.P = P; Q[:, ANKLE] -= Q.K[0] * P[:, None]; Q[:, HIP] -= Q.K[2] * P[:, None]; return Q
def _expand(task, x):
    k = np.zeros((6, 20)); k[:, LEFT] = np.asarray(x, float).reshape(6, 10); m = k[:, MIRROR] * SIGN; k = np.clip(np.where(np.isin(np.arange(20), LEFT), k, m), LO, HI)
    if task != "rise": return smooth(np.concatenate([(STAND if task == "sit" else STANCE)[None], k, k[-1:]]), TS)[:NS]
    Q = smooth(np.concatenate([STANCE[None], k, k[-1:]]), TR); return np.concatenate([Q, np.repeat(Q[-1:], max(0, NR - len(Q)), 0)])[:NR]


def play(r, Q, kp, kd, G=None):
    g = np.zeros((len(Q), 3)); prev, stopped = r.q, None; r.hit = 0.; r.way = []; r.toes_up = 0.; r.lies = 0.
    for i in range(len(Q)):
        q = r.q + (r.rng.normal(0, r.noise, 20) if r.noise else 0); g[i] = r.g
        if G is not None and i > 2 and tilt(g[i], G[i]) > 1: stopped = i / FPS; break
        b = min(i / FPS / .5, 1.); goal = (1 - b) * q + b * drive(Q[i], Q.K, g[i], r.d.qvel[3:6] + (r.rng.normal(0, 2 * r.noise, 3) if r.noise else 0)); r.tick(prev if r.delay else goal, kp * r.k, kd); prev = goal; r.toes_up = max(r.toes_up, r.feet_up()); r.lies = max(r.lies, float(np.degrees(np.arctan2(-r.g[0], -r.g[2])))); r.way.append((r.off_feet, r.d.qpos[2], -r.g[2]))
        if r.d.qpos[2] < .33: g[i:] = g[i]; break                          # on the floor: no need to watch the rest
    r.plan = float(np.sqrt(np.mean((g[:, 0] - Q.P) ** 2))) if Q.P is not None else 0.
    return g, stopped, 0. if G is None else float(tilt(g, G).max())


def sit(r, Q, G=None, limp=2.0):
    g, stopped, lean = play(r, Q, KP, KD, G); a = r.seat; st = dict(r.stat, hit=r.hit); r.limp(limp, 2.0); b = r.seat; r.limp(.2, 2.0); c = r.seat
    return dict(st, soft=r.soft, lift=r.toes_up, lay=r.lies, hit2=r.hit, more=135 * r.less, plan=r.plan, g=g, stopped=stopped, tl=lean, deep=b[0], aside=b[1], high=b[2], back=b[3], side=b[4], off=b[5], slip=float(np.hypot(b[0] - a[0], b[1] - a[1])), creep=float(abs(c[0] - b[0]) + abs(c[3] - b[3]) / 60), feet=r.feet_up(), q=r.q)


def door(r):
    """The controller only starts a motion from stance, and stance straightens my legs and pushes me off the seat. So I ask for the motion in the same moment stance is accepted
    (robot/chair_motion.py `door`). Measured on 2026-12-31: about 40 ms of stance, the legs jump 0.1 to 0.3 rad towards it, then the motion has them."""
    r.reset_stats()
    for _ in range(int(r.rng.integers(1, 4))): r.tick(STANCE, np.where(ARM, 100., 200.), np.where(ARM, 2., 3.))


def rise(r, Q, G=None):
    """From limp in the chair: the door, the clip, then its last pose held for 0.8 s (on the robot the walking controller takes over)."""
    door(r); s0 = dict(r.stat); mid = r.seat; r.reset_stats(); g, stopped, lean = play(r, Q, GETUP["kp"], GETUP["kd"], G); z, a = r.d.qpos[2], r.g.copy(); v = float(np.abs(r.d.qvel[:6]).max()); st = dict(r.stat, hit=r.hit)
    for _ in range(40):
        if r.d.qpos[2] < .33: break
        r.tick(drive(Q[-1], Q.K, r.g, r.d.qvel[3:6]), GETUP["kp"] * r.k, GETUP["kd"]); r.way.append((r.off_feet, r.d.qpos[2], -r.g[2]))
    b = r.g; w = np.array(r.way); fine = np.clip((w[:, 1] - .56) / .18, 0, 1) * np.clip((w[:, 2] - .5) / .45, 0, 1); fine = float(fine[95:].sum() / (NR + 40 - 95))      # the part of the time from 1.9 s on that I am up
    return dict(st, fine=fine, plan=r.plan, g=g, stopped=stopped, tl=lean, face0=s0["face"], mid=mid, z=float(z), up=float(-a[2]), v=v, off1=float(np.mean([w[0] for w in r.way[85:105]] or [1.])), off2=r.off_feet,  z2=float(r.d.qpos[2]), up2=float(-b[2]), v2=float(np.abs(r.d.qvel[:6]).max()), feet=r.feet_up(), out=float(-r.seat[0]), yaw=r.seat[5])


DEEP, LEAN = (.24, 27) if CHAIR["cushion"] > .1 else (.24, 50)
over = lambda v, a, s: max(0., v - a) / s
WISH = pose(hip_pitch=-1.0, hip_roll=.12, hip_yaw=-.1, knee=1.25, ankle_pitch=.05, shoulder_pitch=.3, shoulder_roll=.32, shoulder_yaw=0, elbow=.45)      # thighs level, shins upright, leaning back a little, forearms on the armrests
def body(r): return over(r["tau"], .6, .2) + .7 * over(r["speed"], 3.5, 2) + over(r["spin"], 1.8, 1) + 4 * min(r["selfc"], .5) + over(-r["gap"], -.03, .05) + over(r["face"], 0, 30) + 4 * r["plan"] + over(r["floor"], 1300, 500)
def scoot(r, Q, G=None, limp=2.0):
    """From limp, deep in the chair, forward to its edge, and limp again: people do this too before they stand up from a deep chair."""
    door(r); return sit(r, Q, G, limp)


EDGE = (.09, .14)
def score(task, r):
    if task == "scoot":
        if r["high"] + r["soft"] < .4 or r["high"] < .33 or r["back"] < -15: return 60 + 30 * min(1.5, max(0., .3 - r["deep"])) + body(r)      # slid off, or bowed over
        c = 4 * over(r["deep"], EDGE[1], .05) + 6 * over(EDGE[0], r["deep"], .03) + over(abs(r["aside"]), .06, .05) + over(abs(r["side"]), 4, 6) + over(0, r["back"], 8) + over(r["back"], 40, 8) + over(abs(r["off"]), 8, 8) + 4 * over(r["creep"], .004, .02)
        return c + min(4., over(r["hit2"], 500, 300)) + over(r["feet"], .01, .03) + min(3., over(r["lift"], .15, .1)) + body(dict(r, plan=.3 * min(r["plan"], 1.)))
    if task == "sit":
        if r["high"] + r["soft"] < .4 or r["high"] < .33: return 60 + 30 * min(1.5, max(0., .3 - r["deep"])) + 20 * (r["back"] < 0) + body(r)      # on the floor: worse than any way of sitting, and forwards worse than backwards
        c = 3 * over(DEEP - .04, r["deep"], .1) + 2 * over(r["deep"], DEEP + .06, .1) + 3 * over(abs(r["high"] + .8 * r["soft"] - .55), .04, .05) + over(abs(r["aside"]), .06, .05) + over(abs(r["side"]), 4, 6) + over(8, r["back"], 8) + over(r["back"], LEAN + r["more"], 8) + over(abs(r["off"]), 6, 8)
        return c + min(6., over(r["hit"], 380, 300)) + min(5., over(r["hit2"], 600, 600)) + over(r["slip"], .03, .04) + 3 * over(r["creep"], .004, .02) + over(r["feet"], .01, .04) + 2 * min(4., over(r["lift"], .02, .06)) + 2 * min(3., over(r["lay"], 26, 8)) + .5 * float(np.sqrt(np.mean((r["q"] - WISH) ** 2))) + body(r)
    c = 40 * (1 - r["fine"]) + 1.5 * min(3., over(r["off1"], .06, .1)) + 1.5 * min(4., over(r["off2"], .04, .1)) + 3 * over(.71, r["z2"], .15) + 4 * over(.985, r["up2"], .2) + min(3., over(r["v"], .4, .6)) + min(3., 1.5 * over(r["v2"], .25, .5)) + min(4., over(.05, r["out"], .1)) + min(4., over(abs(r["yaw"]), 8, 10)) + over(r["feet"], .01, .04)
    return c + .5 * over(r["hit"], 500, 300) + body(dict(r, speed=r["speed"] - 4, spin=r["spin"] - 1.5, face=min(r["face"], 90.), floor=min(r["floor"], 2300.), plan=.5 * min(r["plan"], 1.)))


SEATS = Path(os.environ.get("SEATS", OUT / "chair_seats.npz")); _s = {}
def seated(w, s):
    """Limp in the chair, the way `sit` left the robot there."""
    if not _s: z = np.load(SEATS, allow_pickle=True); _s.update({k: z[k] for k in z.files})
    k = np.flatnonzero(_s["w"] == w); k = k if len(k) else np.arange(len(_s["w"])); k = k[s % len(k)]; r = Sitter(seed=s, **WORLDS[w]); r.d.qpos[:] = _s["q"][k]; r.d.qvel[:] = 0; r.chair_at(*_s["c"][k][:4]); r.without(_s["c"][k][4]); r.sinks(_s["c"][k][5] if len(_s["c"][k]) > 5 else 0.); r.grip(np.random.default_rng(s).uniform(.4, .9)); r.reset_stats(); r.limp(.5, 1.0); r.hit = 0.; return r


def dropped(a):
    """A first bank of seats without a sitting-down motion: let the limp robot sink into the chair from just above it."""
    w, s = a; r = Sitter(seed=s, **WORLDS[w]); g = np.random.default_rng(s); y = -g.uniform(.25, .5); r.place([np.cos(y / 2), 0, np.sin(y / 2), 0], g.uniform(.58, .62), WISH + g.normal(0, .08, 20)); r.chair_at(g.uniform(.18, .26), g.uniform(-.05, .05), np.radians(g.uniform(-7, 7)), g.uniform(-.015, .01)); r.grip(g.uniform(.5, .9)); r.limp(2.5, 2.0); return w, r.d.qpos.copy(), [*r.c0, r.cy, r.m.body_pos[r.cb][2], 0., 0.], r.seat


DO = dict(sit=sit, scoot=scoot, rise=rise)
def start(task, w, s): return (begin if task == "sit" else seated)(w, s)
def late(*_): raise TimeoutError
def one(a):
    """One try. On the rented Linux machines one in a thousand never ended: after 8 seconds (normal 0.3) it counts as a bad one."""
    task, x, w, s = a; signal.signal(signal.SIGALRM, late); signal.alarm(8)
    try: return score(task, DO[task](start(task, w, s), expand(task, x)))
    except TimeoutError: return 99.
    finally: signal.alarm(0)
def good(task, r): return [n for n, no in ((("not at the edge", not .05 < r["deep"] < .18), ("off the seat", r["high"] + r["soft"] < .47), ("creeps", r["creep"] > .02), ("leans to the side", abs(r["side"]) > 14), ("feet in the air", r["feet"] > .04)) if task == "scoot" else (("not deep enough", r["deep"] < DEEP - .10), ("not on the seat", not .47 < r["high"] + r["soft"] < .66), ("leans to the side", abs(r["side"]) > 12), ("leans forward", r["back"] < 0), ("sinks back too far", r["back"] > LEAN + 14 + r["more"]), ("creeps", r["creep"] > .02), ("feet in the air", r["feet"] > .04), ("legs thrown up", r["lift"] > .12)) if task == "sit" else
    (("does not stand", r["z2"] < .68 or r["up2"] < .95), ("still moving", r["v2"] > 1.0), ("feet in the air", r["feet"] > .03))) if no] + [k for k, v in (FAST if task == "rise" else MAX).items() if r[k] > v] + (["stopped by the tilt check"] if r["stopped"] else []) + (["joint limit"] if r["gap"] < -.03 else [])
def free(a): task, Q, w, s = a; r = start(task, w, s); return (rise(r, Q) if task == "rise" else DO[task](r, Q, limp=0.02))["g"]
def case(a):
    task, Q, G, w, s = a; r = start(task, w, s); v = DO[task](r, Q, G); c = [*r.c0, r.cy, r.m.body_pos[r.cb][2], r.less, r.soft]; v.pop("g"); return w, good(task, v), v, r.d.qpos.copy(), c


def files(name, Q, G, get_up=False):
    """CSV + ONNX for the robot. The net is one matrix (the reference joints from the CSV plus the reflex, in the controller's units) and the joint limits."""
    import onnx, slot; from onnx import helper as h, numpy_helper as nh, TensorProto as T
    Q, K = np.asarray(Q), Q.K; scale = GETUP["scale"] if get_up else slot.SCALE; W = np.zeros((106, 20), np.float32); W[:20] = np.eye(20)
    for ax, gi, wi in ((ANKLE, 0, 1), (HIP, 2, 3)): W[40, ax] = K[gi]; W[44, ax] = K[wi]
    net = h.make_graph([h.make_node("Gemm", ["obs", "W", "b"], ["a"]), h.make_node("Max", ["a", "lo"], ["c"]), h.make_node("Min", ["c", "hi"], ["actions"])], name, [h.make_tensor_value_info("obs", T.FLOAT, [1, 106])], [h.make_tensor_value_info("actions", T.FLOAT, [1, 20])], [nh.from_array(W / scale, "W"), nh.from_array((-DEF / scale).astype(np.float32), "b"), nh.from_array(((LO - DEF) / scale).astype(np.float32)[None], "lo"), nh.from_array(((HI - DEF) / scale).astype(np.float32)[None], "hi")])
    m = h.make_model(net, opset_imports=[h.make_opsetid("", 11)], ir_version=6); onnx.checker.check_model(m); onnx.save(m, str(OUT / (name + ".onnx"))); first = 0 if get_up else int(slot.START * FPS)
    P = np.concatenate([np.tile([0, 0, .5], (len(Q), 1)), slot.lean(G), Q], 1); P = np.concatenate([np.repeat(P[:1], first, 0), P]); P = np.concatenate([P, np.repeat(P[-1:], max(10, slot.ROWS - len(P)) if not get_up else 10, 0)]); np.savetxt(OUT / (name + ".csv"), P, delimiter=",", fmt="%.6f")


def legs(thigh, shank, bow, **arms): return pose(hip_pitch=-(thigh + bow), knee=thigh + shank, ankle_pitch=-shank, **arms)      # angles off the vertical: thigh and shank forward, upper body bowed forward
A = lambda p, r, e: dict(shoulder_pitch=p, shoulder_roll=r, elbow=e)


def balanced(thigh, shank, arms, kp, ahead=.035):
    """Motor targets that hold a crouch: bow until the weight is `ahead` of the ankles, then add what the springs give way under that weight."""
    m, ids = _model(1.0, 1.0, True, False, 1.0); d = mujoco.MjData(m); feet = [m.body(n + "_ankle_roll_link").id for n in ("left", "right")]; lo, hi = -.3, 1.4
    for _ in range(30):
        bow = (lo + hi) / 2; q = legs(thigh, shank, bow, **arms); d.qpos[:3] = 0, 0, 1; d.qpos[3:7] = np.cos(bow / 2), 0, np.sin(bow / 2), 0; d.qpos[ids["qa"]] = q; mujoco.mj_forward(m, d)
        ank = d.xpos[feet].mean(0); com = d.subtree_com[m.jnt_bodyid[0]]; lo, hi = (lo, bow) if com[0] - ank[0] > ahead else (bow, hi)
    J, f6, jac = [], [], np.zeros((3, m.nv))
    for b in feet:
        for dx in (-.04, .09): mujoco.mj_jac(m, d, jac, None, d.xpos[b] + [dx, 0, -.04], b); J.append(jac[2].copy())
    J = np.array(J); g = d.qfrc_bias; f = np.linalg.lstsq(J[:, :6].T, g[:6], rcond=None)[0]; tau = (g - J.T @ f)[ids["va"]]; return q + tau / kp, bow, float(d.qpos[2] - ank[2] + .045), float(ank[0]), tau


def guess(task):
    if task == "sit":
        # hips back over the seat while the weight goes from the middle of the feet to behind the heels, then the last bit falls on the seat
        c = [balanced(t, s, A(p, r, e), KP, ahead=a)[:2] for t, s, p, r, e, a in ((.5, .2, -.3, .35, .8, 0), (.95, .25, -.8, .4, .6, -.06), (1.25, .28, -1.0, .45, .6, -.12))]
        k = [a for a, _ in c] + [legs(1.35, .15, .35, **A(-.6, .45, .6)), legs(1.35, 0, -.1, **A(.1, .4, .5)), legs(1.3, -.05, -.35, **A(.3, .32, .45))]; k[0][ANKLE] += .3
        return np.r_[np.array([a[LEFT] for a in k]).ravel(), np.array([3, .5, 0, 0]) / GAIN, [np.sin(b) - .12 for _, b in c], .3, -.1, -.4]
    if task == "scoot":      # hips up with the shoulders against the back, heels pull the seat forward, down; twice
        S = lambda h, k, a, **m: pose(hip_pitch=h, hip_roll=.1, knee=k, ankle_pitch=a, **m); up, pull, low = S(-.55, 1.35, .1, **A(.6, .3, .4)), S(-.75, 1.9, -.15, **A(.6, .3, .4)), S(-1.15, 1.75, -.1, **A(.3, .3, .6))
        return np.r_[np.array([a[LEFT] for a in (up, pull, low, up, pull, low)]).ravel(), .5, .5, 0, 0, [-.6, -.6, -.5, -.6, -.6, -.4]]
    else:
        # ARMS=1 in the environment: forearms on the armrests, then press down
        c = [balanced(t, s, A(p, r, e), GETUP["kp"])[:2] for t, s, p, r, e in ((1.2, .42, -.9, .3, .7), (.8, .34, -.6, .25, .8), (.4, .25, -.1, .2, .85), (.1, .2, .35, .18, .87))]; push = os.environ.get("ARMS"); k = [legs(1.3, .35, .2, **(A(.8, .4, -.2) if push else A(.1, .35, .5))), legs(1.35, .45, .9, **(A(1.2, .4, .5) if push else A(-.8, .35, .7)))] + [a for a, _ in c]; p = [-.1, .6] + [np.sin(b) for _, b in c]
    return np.r_[np.array([a[LEFT] for a in k]).ravel(), .5, .5, 0, 0, p]


def chain(a):
    """The files themselves, one after the other as on the robot: walking mode, lie-down slot, limp, restart (limp), the door, get-up slot."""
    w, s = a; r = begin(w, s); down = fw.Clip(OUT / "chair_sit.csv", OUT / "chair_sit.onnx", 3.5, 9.7); up = fw.Clip(OUT / "chair_rise.csv", OUT / "chair_rise.onnx", 0, 3.5, **GETUP)
    a_ = r.play(down); r.limp(3, 2.0); r.limp(1, .5); m = r.seat; st = dict(r.stat); r.reset_stats(); door(r); n = r.seat; b_ = r.play(up); r.hold = r.d.qpos[2]
    for _ in range(40): x = np.concatenate([up.q[-3], np.zeros(20), r.g, r.d.qvel[3:6], np.zeros(60)]).astype(np.float32)[None]; r.tick(np.clip(up.net(x), -100, 100) * up.scale + DEF, up.kp * r.k, up.kd)
    return w, bool(a_), bool(b_), m, n, float(r.d.qpos[2]), float(-r.g[2]), st, dict(r.stat)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["train", "check", "seats", "chain"]); p.add_argument("task", nargs="?", choices=list(DO)); p.add_argument("--out"); p.add_argument("--minutes", type=float, default=5); p.add_argument("--init"); p.add_argument("--sigma", type=float, default=.25); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--pop", type=int, default=40); p.add_argument("--sit"); p.add_argument("--rise"); p.add_argument("--video"); p.add_argument("--cases", type=int, default=8); a = p.parse_args(); t0 = time.time(); W = list(WORLDS); show = lambda r: {k: round(float(v), 2) for k, v in r.items() if k not in ("g", "q", "mid") and v is not None}
    key = lambda t, f: np.load(f)["x"] if f else np.array(json.loads(KEYS.read_text())[t]).ravel()
    with ProcessPoolExecutor(a.workers) as ex:
        if a.what == "train":
            import cma; x0 = np.load(a.init)["x"] if a.init else guess(a.task); es = cma.CMAEvolutionStrategy(x0, a.sigma, dict(popsize=a.pop, seed=a.seed, verbose=-9))
            while time.time() - t0 < a.minutes * 60:
                X, rng = es.ask(), np.random.default_rng(1000 * a.seed + es.countiter); C = [("normal", int(rng.integers(0, 400)))] + [(w, int(rng.integers(0, 400))) for w in rng.choice(W, 5 if a.init else 3, replace=False)]
                v = np.array(list(ex.map(one, [(a.task, x, w, s) for x in X for w, s in C], chunksize=2))).reshape(len(X), -1); f = .6 * v.mean(1) + .4 * v.max(1); es.tell(X, f.tolist()); np.savez(a.out, x=es.mean.copy(), f=np.median(f))
                if es.countiter % 12 == 1: print("%4.0f s gen %d best %.2f median %.2f sigma %.3f" % (time.time() - t0, es.countiter, f.min(), np.median(f), es.sigma), flush=True)
            Q = expand(a.task, es.mean); r = DO[a.task](start(a.task, "normal", UNSEEN), Q); print(show(r)); raise SystemExit
        if a.what == "chain":
            R = list(ex.map(chain, [(w, UNSEEN + 900 + 13 * k + i) for i, w in enumerate(W) for k in range(a.cases)])); ok = lambda c: c[1] and c[2] and c[5] > .68 and c[6] > .95 and c[7]["face"] < 5 and c[8]["face"] < 5
            for w in W: q = [c for c in R if c[0] == w]; print("%-14s %2d/%2d sat down and stood up | sits %.0f to %.0f cm deep leaning back %.0f to %.0f | worst motor %3.0f%% down %3.0f%% up, %4.1f and %4.1f rad/s" % (w, sum(map(ok, q)), len(q), *[100 * f(c[3][0] for c in q) for f in (min, max)], *[f(c[3][3] for c in q) for f in (min, max)], *[100 * max(c[i]["tau"] for c in q) for i in (7, 8)], *[max(c[i]["speed"] for c in q) for i in (7, 8)]))
            print("chain: %d of %d" % (sum(map(ok, R)), len(R))); raise SystemExit
        if a.what == "seats":
            R = list(ex.map(dropped, [(w, 40 * i + k) for i, w in enumerate(W) for k in range(16)])); S = np.array([c[3] for c in R]); ok = [c for c in R if 0 < c[3][3] < 60 and c[3][0] > .15]; OUT.mkdir(exist_ok=True); np.savez(SEATS, w=np.array([c[0] for c in ok]), q=np.array([c[1] for c in ok]), c=np.array([c[2] for c in ok]))
            print("%d of %d sit; deep %.2f to %.2f m, high %.2f to %.2f, lean back %.0f to %.0f" % (len(ok), len(R), *np.percentile(S[:, 0], (5, 95)), *np.percentile(S[:, 2], (5, 95)), *np.percentile(S[:, 3], (5, 95)))); raise SystemExit
        for t in ("sit", "rise"):
            f = getattr(a, t)
            if t == "rise" and (not (f or KEYS.exists() and t in json.loads(KEYS.read_text()))): break
            Q = expand(t, key(t, f)); g = np.mean(list(ex.map(free, [(t, Q, w, UNSEEN + 200 + 11 * k + i) for k in range(4) for i, w in enumerate(W)], chunksize=2)), 0); G = g / np.linalg.norm(g, axis=1)[:, None]; OUT.mkdir(exist_ok=True); files("chair_" + t, Q, G, t == "rise")
            R = list(ex.map(case, [(t, Q, G, w, UNSEEN + 11 * k + i) for i, w in enumerate(W) for k in range(a.cases)], chunksize=2))
            if t == "sit": ok = [c for c in R if not c[1]] or R; np.savez(SEATS, w=np.array([c[0] for c in ok]), q=np.array([c[3] for c in ok]), c=np.array([c[4] for c in ok]))
            for w in W:
                q = [c for c in R if c[0] == w]; bad = [b for c in q for b in c[1]]; f = lambda k, how=max: how(c[2][k] for c in q); m = "seat %3.0f to %3.0f cm deep, leans back %3.0f to %3.0f, creep %.3f" % (100 * f("deep", min), 100 * f("deep"), f("back", min), f("back"), f("creep")) if t == "sit" else "height %2.0f cm, upright %.2f, still moving %.2f" % (100 * f("z2", min), f("up2", min), f("v2"))
                print("%-4s %-14s %2d/%2d | %s | worst: chair %4.0f N, motor %3.0f%%, %.1f rad/s, tilt check %.2f %s" % (t, w, sum(not c[1] for c in q), len(q), m, f("hit"), 100 * f("tau"), f("speed"), f("tl"), {b: bad.count(b) for b in set(bad)} or ""))
            print("%s: %d of %d passed" % (t, sum(not c[1] for c in R), len(R)))
            if a.video: r = begin("normal", UNSEEN) if t == "sit" else seated("normal", UNSEEN); r.frames = []; (sit if t == "sit" else rise)(r, Q, G); video(a.video.replace(".mp4", "_%s.mp4" % t), r.frames)
