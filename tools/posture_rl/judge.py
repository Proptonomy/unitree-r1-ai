"""The judge: our own C MuJoCo robot (floor_motions/fw.py) run exactly as the controller runs FSM 830 (posture.Walk), six worlds.

    .venv/bin/python judge.py NET.onnx [--quick] [--no-arms | --arms | --calm] [--seeds] [--short] [--stress] [--base831]        the table
    .venv/bin/python judge.py NET.onnx --walk                       largest difference from Unitree's answer on normal walks
"""
import sys
from pathlib import Path
import numpy as np, mujoco
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "floor_motions"))
import posture as P
from posture import REST, KP, KD, FULL, J
from slot import ARM
from sim import WORLDS
SIX = ("normal", "slippery", "heavier", "20 ms late", "sensor noise", "weak motors")
#        name                    lean sway turn axis (+ crouch, - lift)
CASES = [("one leg, left up", (0, -1, -1)), ("one leg, right up", (0, 1, -1)), ("crouch 1 + lean 1", (1, 0, 1)), ("crouch .6 + sway left", (0, 1, .6)), ("crouch .6 + sway right", (0, -1, .6)), ("crouch 1", (0, 0, 1)), ("lean 1", (1, 0, 0))]
ALO = np.array([-2.6, -.15, -1.2, -.6, -2.6, -1.8, -1.2, -.6]); AHI = np.array([.8, 1.8, 1.2, 2., .8, .15, 1.2, 2.])      # as in wbc_common: what a person's arm maps to
AN = [s + n for s in ("left_", "right_") for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]; AI = np.array([J.index(n) for n in AN])


class Arms:
    """Somebody else moves the arms (FSM 833): a new random pose every 1 to 2.5 s, at 1 to 3 rad/s. The network still sees the real arm joints and its own raw answers."""
    calm = False                                                      # calm: half the range, up to 1.5 rad/s (gestures rather than flailing)
    def __init__(s, seed): s.rng = np.random.default_rng(seed); s.q = REST[AI].copy(); s.t = 0; s.goal = s.q.copy(); s.v = 1.
    def __call__(s):
        if s.t <= 0: s.goal = s.rng.uniform(ALO, AHI); s.v = s.rng.uniform(1, 3)
        if s.calm and s.t <= 0: s.goal = REST[AI] + .5 * (s.goal - REST[AI]); s.v *= .5
        if s.t <= 0: s.t = s.rng.uniform(1, 2.5)
        s.t -= .02; s.q = s.q + np.clip(s.goal - s.q, -s.v * .02, s.v * .02); return s.q


class Walk(P.Walk):
    arms = None
    def step(s, cmd):
        if s.arms is None: return super().step(cmd)
        r, tick = s.r, s.r.tick; a = s.arms()
        def moved(t, kp, kd): t = np.array(t, float); t[AI] = a; tick(t, kp, kd)
        r.tick = moved
        try: return super().step(cmd)
        finally: r.tick = tick


def sole(w):
    """Lowest point of each foot above the floor, and where each foot is."""
    m, d = w.r.m, w.r.d; z, xy = [], []
    for side in ("left", "right"):
        b = m.body(side + "_ankle_roll_link").id; g = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]; z.append(min(d.geom_xpos[i, 2] - m.geom_size[i, 0] for i in g)); xy.append(np.mean([d.geom_xpos[i, :2] for i in g], 0))
    return np.array(z), np.array(xy)


def one(a):
    """1.5 s standing, 1.5 s easing in, 4.5 s holding, 1.5 s back, 2 s standing."""
    path, name, want, world, arms, seed, ease, drop = a; Arms.calm = arms == 'calm'; w = Walk(P.net(path), seed=seed, **WORLDS[world]); w.arms = Arms(seed + 11) if arms else None
    k = np.zeros(3); want = np.array(want, float); Z, XY, H, L, T = [], [], [], [], []; old = 0; n0, n1, n2 = 75, 75 + int(50 * ease), 75 + int(50 * ease) + 225; down = np.ones(2, bool); steps = 0; ok = True; tail = 5 if drop else int(50 * ease) + 100
    if drop: tail = 200
    for i in range(n2 + tail):
        goal = want if n0 <= i < n2 else 0 * want; k = 0 * k if drop and i >= n2 else k + np.clip(goal - k, -1 / (50 * ease), 1 / (50 * ease)); ok = w.step(k * FULL); z, xy = sole(w); g = w.r.g; T.append(.25 * (w.last - old)[~ARM]) if n1 <= i < n2 else None; old = w.last.copy()
        if n1 <= i < n2: Z.append(z); XY.append(xy); H.append(w.r.height); L.append(np.arctan2(g[0], -g[2])); now = z < .008; steps += int((now & ~down).sum()); down = now
        else: down = z < .008
        if not ok: break
    r = dict(name=name, world=world, arms=arms, ok=bool(ok), t=(i + 1) / 50, tau=100 * w.r.stat["tau"], speed=w.r.stat["speed"], steps=steps)
    if len(Z) > 5:
        Z, XY = np.array(Z), np.array(XY); up = 0 if want[1] < 0 else 1; lift = want[2] < 0; st = 1 - up if lift else 0
        r.update(h=100 * (.73 - np.mean(H[25:] or H)), lean=np.degrees(np.mean(L[25:] or L)), z=100 * np.min(Z[25:, up]) if lift and len(Z) > 30 else np.nan, zm=100 * np.mean(Z[:, up]) if lift else np.nan, jump=np.abs(np.array(T)[1:]).max(), jitter=np.sqrt(np.mean(np.square(np.array(T)[1:]))),
                 move=100 * max(np.linalg.norm(XY[:, s] - XY[0, s], axis=-1).max() for s in ((st,) if lift else (0, 1))))
    return r


def story(a):
    """A longer run without a break: walk, stop, one leg, straight over to the other leg, crouch + lean, kicks of 0.25 m/s sideways while standing on one leg, walk again."""
    path, world, arms, kick = a; w = Walk(P.net(path), seed=3, **WORLDS[world]); w.arms = Arms(3) if arms else None; k = np.zeros(3); ok = True; low = []; Z = (0, 0, 0); go = (.5, 0, 0)
    plan = [(1, Z, Z), (4, go, Z), (5.5, Z, Z), (10, Z, (0, 1, -1)), (15, Z, (0, -1, -1)), (19, Z, (1, 0, 1)), (21, Z, Z), (24, go, Z), (26, Z, Z)]
    for i in range(26 * 50):
        t = i / 50; _, v, want = next(p for p in plan if t < p[0]); k = k + np.clip(np.array(want, float) - k, -1 / 75, 1 / 75)
        if kick and i in (400, 650): w.r.d.qvel[1] += kick if i == 400 else -kick
        if not w.step(np.array(v) if any(v) else k * FULL): return world, arms, kick, "FELL at %.1f s" % t, 100 * w.r.stat["tau"]
        if 7.5 < t < 10: low.append(sole(w)[0][1])
        if 12.5 < t < 15: low.append(sole(w)[0][0])
    return world, arms, kick, "up, lifted foot at least %.1f cm" % (100 * min(low)), 100 * w.r.stat["tau"]


def walks(path, base="unitree_walk"):
    a, b = P.net(HERE / ("private/%s.onnx" % base)), P.net(path); worst = 0.
    for go in ((0, 0, 0), (.5, 0, 0), (-.3, 0, 0), (0, .4, 0), (0, 0, 1.5), (.37, .11, -.6), (1., 0, 0)):
        w = P.Walk(a)
        for i in range(250): w.step(go if 50 <= i < 170 else (0, 0, 0)); worst = max(worst, np.abs(a(w.x) - b(w.x)).max())
    return worst


def table(path, arms=(False, True), worlds=SIX, cases=CASES, seeds=(0,), ease=1.5, drop=False, show=True):
    from multiprocessing import Pool
    with Pool(4) as p: R = p.map(one, [(str(path), n, k, w, a, s, ease, drop) for a in arms for n, k in cases for w in worlds for s in seeds], chunksize=1)
    if show:
        for r in R: print("%-22s %-12s %-10s %-10s hips %5.1f cm lower | lean %5.1f deg | foot up min %4.1f mean %4.1f cm | feet moved %5.1f cm | steps %2d | motor %3.0f%% | %4.1f rad/s" % (r["name"], r["world"], "arms moved" if r["arms"] else "arms own", "up" if r["ok"] else "FELL %.1f s" % r["t"], r.get("h", np.nan), r.get("lean", np.nan), r.get("z", np.nan), r.get("zm", np.nan), r.get("move", np.nan), r["steps"], r["tau"], r["speed"]))
    return R


def short(R):
    """One line per case over all worlds: the worst of each number."""
    for key in dict.fromkeys((r["name"], r["arms"]) for r in R):
        v = [r for r in R if (r["name"], r["arms"]) == key]; g = lambda k, f: f([r.get(k, np.nan) for r in v]); hi, lo = np.nanmax, np.nanmin; import warnings; warnings.simplefilter("ignore")
        print("%-22s %-10s up %2d of %2d | hips lower %5.1f to %5.1f cm | lean %5.1f to %5.1f | foot up at least %5.1f cm | feet moved up to %5.1f cm | steps, all %3d | motor up to %3.0f%% | %4.1f rad/s | holding: leg targets jump up to %.2f rad%s" % (key[0], {True: "arms moved", "calm": "arms calm"}.get(key[1], "arms own"), sum(r["ok"] for r in v), len(v), g("h", lo), g("h", hi), g("lean", lo), g("lean", hi), g("z", lo), g("move", hi), sum(r["steps"] for r in v), g("tau", hi), g("speed", hi), g("jump", hi),
              "" if all(r["ok"] for r in v) else " | fell: " + ", ".join("%s %.1f s" % (r["world"], r["t"]) for r in v if not r["ok"])))


if __name__ == "__main__":
    f = sys.argv[1]; has = lambda x: x in sys.argv; base = "arms831" if has("--base831") else "unitree_walk"; print("largest difference from Unitree's answer (%s) on 7 normal walks: %.1e" % (base, walks(f, base)))
    if has("--walk"): sys.exit()
    kw = dict(arms=(False,) if has("--no-arms") else ('calm',) if has("--calm") else (True,) if has("--arms") else (False, True), worlds=SIX[:1] if has("--quick") else SIX, seeds=range(3) if has("--seeds") else (0,), show=not has("--short"))
    R = table(f, **kw); has("--short") and short(R); print("up at the end: %d of %d" % (sum(r["ok"] for r in R), len(R)))
    if has("--stress"):
        from multiprocessing import Pool; print("walk, stop, one leg, other leg, crouch + lean, walk:")
        with Pool(4) as p: [print("  %-12s %-10s kick %.2f m/s  %s, motor up to %3.0f%%" % (r[0], "arms moved" if r[1] else "arms own", r[2], *r[3:])) for r in p.map(story, [(f, w, a, v) for a in kw["arms"] for v in (0, .15, .3) for w in kw["worlds"]], chunksize=1)]
        kw["show"] = False; print("eased in and out in 0.5 s instead of 1.5:"); short(table(f, ease=.5, **kw)); print("the sender dies (command jumps to zero) after the hold:"); short(table(f, drop=True, **kw))
