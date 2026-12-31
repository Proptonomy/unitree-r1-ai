"""Plays the finished files (CSV + ONNX) of the trained moves the way the slot does, in every world, from starts the training never saw.

    python check_moves.py to_back [KEYS]           stomach -> back; writes out/to_back.*
    python check_moves.py soft_liedown [KEYS]      standing -> back; writes out/soft_liedown.csv (played by Unitree's own network)
    python check_moves.py recover                  1100 random falls -> stance -> to_back if needed -> Unitree's get-up -> standing?
    options: --cases 14 (per world)  --video FILE  --record FILE  --workers 7      UNITREE=folder with your robot's own files, see fw.unitree
"""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import fw, train
from fw import Clip, Robot, get_up, unitree
from sim import WORLDS, STANCE, video
from slot import N, START, END, FPS, ROWS, gravity, write
from train import begin, expand, original, starts, standing

OUT, HERE = Path(__file__).parent / "out", Path(__file__).parent
KEYS = dict(to_back=HERE / "to_back_keys.json", soft_liedown=HERE / "soft_liedown_keys.json"); TASK = dict(to_back="unroll", soft_liedown="liedown")
# what a run may do at most. Unitree's own lie-down lands its arms at up to 2.2 m/s and presses the floor with up to 3700 N in the same cases.
MAX = dict(to_back=dict(face=170, handle=350, floor=900, tau=.8, speed=6, spin=4, selfc=.25, lean=.7, arm_v=.7, hip_v=.6, back_v=.6),
           soft_liedown=dict(face=5, handle=250, floor=1300, tau=.7, speed=6, spin=3.5, selfc=.1, lean=.7, arm_v=.9, hip_v=.45, back_v=.4))
UNSEEN = 100


def load(name, path=None): p = Path(path or KEYS[name]); return np.asarray(json.loads(p.read_text())["keys"] if p.suffix == ".json" else np.load(p)["x"], float).ravel()
def files(name): return Clip(OUT / f"{name}.csv", OUT / f"{name}.onnx" if name == "to_back" else train.original_onnx(), START, END)


def write_liedown(c):
    """Unitree's rows at the changed times with the changed joints; the network stays theirs."""
    C = np.loadtxt(train.original_csv(), delimiter=","); i = c.row[:N].astype(int); a = (c.row[:N] - i)[:, None]; A, B = C[i], C[i + 1]
    B[:, 3:7] *= np.sign((A[:, 3:7] * B[:, 3:7]).sum(1))[:, None]; P = (1 - a) * A + a * B; P[:, 3:7] /= np.linalg.norm(P[:, 3:7], axis=1)[:, None]; P[:, 7:27] = c.q[:N]
    s = int(START * FPS); np.savetxt(OUT / "soft_liedown.csv", np.concatenate([np.repeat(P[:1], s, 0), P, np.repeat(P[-1:], ROWS - s - N, 0)]), delimiter=",", fmt="%.6f")


def free(a): Q, w, s = a; return train.play(begin("unroll", w, s), Q, after=0)["g"]


_c = {}
def clip(name):
    if name not in _c: _c[name] = files(name)
    return _c[name]


def case(a):
    name, w, s = a; r = begin(TASK[name], w, s); tr = []; ok = r.play(clip(name), trace=tr); end = np.abs(r.dq).max(); r.limp(1.0, 4.0)
    bad = [] if ok else ["stopped by the tilt check at %.1f s" % (tr[-1][0] - START)]; v = dict(r.stat, lean=max(t[3] for t in tr), turn=r.turn)
    bad += [k for k, m in MAX[name].items() if v[k] > m] + (["not flat on its back"] if abs(r.turn) > 20 or r.g[0] > -.93 else []) + (["joint limit"] if v["gap"] < -.03 else []) + (["still moving"] if end > 1.2 else [])
    return name, w, s, bad, v


def record(name, path):
    """One run's joint states, inputs and actions, for sim/mujoco-web/scripts/replay_slot.ts (the decoded firmware driver)."""
    r = begin(TASK[name], "normal", UNSEEN); c, S, R = files(name), [], []; net = c.net
    def spy(x): y = net(x); S.append((r.d.qpos.tolist(), r.d.qvel.tolist())); R.append(dict(obs=x[0].tolist(), act=y.tolist())); return y
    c.net = spy; r.play(c); m = r.m; H = [(m.joint(i).name, int(m.jnt_qposadr[i]), int(m.jnt_dofadr[i])) for i in range(m.njnt) if m.jnt_type[i] == 3]
    Path(path).write_text(json.dumps(dict(hinges=H, base=[0, 0], states=S, rec=R)))


def fallen(s):
    """Thrown down limp anywhere; then what a person would do with the remote and our script. Returns (first angle, tries, standing, face load)."""
    x = np.load(train.BANK)["x"][s]; w = list(WORLDS)[s % len(WORLDS)]; r = Robot(seed=s, **WORLDS[w]); r.d.qpos[:] = x[1:]; r.d.qvel[:] = 0; fw.mujoco.mj_forward(r.m, r.d); r.reset_stats(); first = r.turn; path = []
    if "u" not in _c: _c["u"] = unitree(train.UNITREE)
    for k in range(4):
        t = abs(r.turn)
        if t < 25: ok = get_up(r, _c["u"]); path.append("stand"); return first, path, ok, dict(r.stat)
        if t > 150: r.play(clip("to_back")); path.append("to_back"); r.limp(2.0, 4.0)
        else: path.append("again"); r.limp(2.0)                               # on its side: limp, then stance once more
        r.stance(1.0)
    return first, path, False, dict(r.stat)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("move", choices=["to_back", "soft_liedown", "recover"]); p.add_argument("keys", nargs="?"); p.add_argument("--cases", type=int, default=14); p.add_argument("--video"); p.add_argument("--record"); p.add_argument("--workers", type=int, default=7); a = p.parse_args(); OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.move == "recover":
            R = list(ex.map(fallen, range(1100), chunksize=10)); ang = np.abs([r[0] for r in R]); ok = np.array([r[2] for r in R])
            for lo, hi, n in ((0, 30, "on its back"), (30, 150, "on its side"), (150, 181, "on its stomach")): i = (ang >= lo) & (ang < hi); print("%-15s %4d falls, %4d stand up (%.1f%%)" % (n, i.sum(), ok[i].sum(), 100 * ok[i].mean() if i.any() else 0))
            print("all             %4d falls, %4d stand up (%.1f%%)" % (len(ok), ok.sum(), 100 * ok.mean())); import collections; print(collections.Counter(" > ".join(r[1]) for r in R).most_common(6)); raise SystemExit
        x = load(a.move, a.keys)
        if a.move == "to_back":
            Q = expand("unroll", x); g = np.array(list(ex.map(free, [(Q, w, UNSEEN + 200 + 11 * k + i) for k in range(6) for i, w in enumerate(WORLDS)], chunksize=2))); g = np.mean(g, 0); write("to_back", Q, OUT, G=g / np.linalg.norm(g, axis=1, keepdims=True))
        else: write_liedown(expand("liedown", x))
        R = list(ex.map(case, [(a.move, w, UNSEEN + 11 * k + i) for i, w in enumerate(WORLDS) for k in range(a.cases)], chunksize=3))
    for w in WORLDS:
        r = [q for q in R if q[1] == w]; v = {k: max(q[4][k] for q in r) for k in MAX[a.move]}; bad = [b for q in r for b in q[3]]
        print("%-14s %2d/%2d | worst: face %3.0f handle %3.0f floor %4.0f N, motor %2.0f%%, %.1f rad/s, tilt check %.2f | lands: arms %.2f hips %.2f back %.2f m/s %s" % (w, sum(not q[3] for q in r), len(r), v["face"], v["handle"], v["floor"], 100 * v["tau"], v["speed"], v["lean"], v["arm_v"], v["hip_v"], v["back_v"], "| " + ", ".join("%s x%d" % (b, bad.count(b)) for b in sorted(set(bad))) if bad else ""))
    med = lambda k: (np.median([q[4][k] for q in R]), max(q[4][k] for q in R))
    print("%d/%d passed, %d/%d end on the back" % (sum(not q[3] for q in R), len(R), sum(abs(q[4]["turn"]) < 20 for q in R), len(R)))
    print("typical / worst: floor %.0f / %.0f N, handle %.0f / %.0f N, face %.0f / %.0f N, arms land at %.2f / %.2f m/s, hips %.2f / %.2f m/s | hard falls (over 1.5 m/s down, or stopped by the tilt check): %d" % (*med("floor"), *med("handle"), *med("face"), *med("arm_v"), *med("hip_v"), sum(q[4]["fall"] > 1.5 or any("stopped" in b for b in q[3]) for q in R)))
    if a.record: record(a.move, a.record)
    if a.video: r = begin(TASK[a.move], "normal", UNSEEN); r.frames = []; r.play(clip(a.move)); r.limp(.8, 4.0); video(a.video, r.frames)
