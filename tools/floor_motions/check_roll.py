"""Back-to-stomach roll through the real files (CSV + ONNX) in every world and from starts the search never saw.

    python check_roll.py [KEYS] [--right] [--video out/roll.mp4] [--record out/roll_rec.json]

    writes out/roll_left.* and prints one line per case
"""
import argparse, itertools, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sim import run, video, STANCE, WORLDS
from slot import J, N, START, FPS, gravity, mirror, tilt, write
from search_roll import KEYS, load

OUT = Path(__file__).parent / "out"
j = J.index
def moved(**kw):
    q = STANCE.copy()
    for k, v in kw.items(): q[j(k)] += v
    return q
STARTS = {"stance": {}, "leaning 6 deg left": dict(lean=0.1), "leaning 6 deg right": dict(lean=-0.1),
          "legs 10 deg wider": dict(start=moved(left_hip_roll=.17, right_hip_roll=-.17)), "knees more bent": dict(start=moved(left_knee=.3, right_knee=.3, left_hip_pitch=-.2, right_hip_pitch=-.2)),
          "arms out": dict(start=moved(left_shoulder_roll=.4, right_shoulder_roll=-.4)), "joints off by 3 deg": dict(start=STANCE + np.random.default_rng(3).normal(0, .05, 20))}
_net = {}


def case(a):
    name, w, s = a
    if name not in _net:
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 1
        f = ort.InferenceSession(str(OUT / f"{name}.onnx"), o, providers=["CPUExecutionProvider"])
        C = np.loadtxt(OUT / f"{name}.csv", delimiter=",")[int(START * FPS):int(START * FPS) + N]
        _net[name] = (C[:, 7:], lambda x: f.run(None, {"obs": x})[0][0], gravity(C[:, 3:7]))
    Q, net, G = _net[name]; r = run(Q, net=net, G_ref=G, **WORLDS[w], **STARTS[s]); r["tilt"] = tilt(r["g"], G[:len(r["g"])]).max()
    side = -1 if name.endswith("right") else 1
    r["phi"] = np.degrees(np.unwrap(np.arctan2(side * r["g"][:, 1], -r["g"][:, 0]))); return r


def free(a): Q, w, s = a; return run(Q, after=0, **WORLDS[w], **STARTS[s])["g"]


def plan(Q, ex):
    """The orientation to put in the file for every tick: the middle of what all the cases do."""
    g = np.mean(list(ex.map(free, [(Q, w, s) for w in WORLDS for s in STARTS], chunksize=3)), 0); return g / np.linalg.norm(g, axis=1, keepdims=True)


def record(name, path):
    """One run's joint states, inputs and actions, so the decoded firmware driver can be fed the same states."""
    import mujoco, sim
    case((name, "normal", "stance")); Q, net, _ = _net[name]; m, _ = sim._model(1.0, 1.0, True, False, 1.0); hold, S, R = {}, [], []; real = mujoco.mj_step
    def step(mm, d, n=1): hold["d"] = d; real(mm, d, n)
    def spy(x):
        y = net(x); d = hold["d"]; S.append((d.qpos.tolist(), d.qvel.tolist())); R.append(dict(obs=x[0].tolist(), act=y.tolist())); return y
    mujoco.mj_step = step
    try: run(Q, net=spy)
    finally: mujoco.mj_step = real
    H = [(m.joint(i).name, int(m.jnt_qposadr[i]), int(m.jnt_dofadr[i])) for i in range(m.njnt) if m.jnt_type[i] == 3]
    Path(path).write_text(json.dumps(dict(hinges=H, base=[0, 0], states=S, rec=R)))


def problems(r):
    n = r["n"]
    return [k for k, bad in {"not on its stomach": r["final"][0] < 0.95 or not 150 < r["phi"][-1] < 210, "stopped by the tilt check": r["damped"] is not None, "tilt margin": r["tilt"] > .7, "face > 150 N": r["face"].max() > 150,
            "handle > 350 N": r["hand"].max() > 350, "impact > 900 N": r["press"].max() > 900, "motor > 75%": r["tau"] > .75, "joint > 6 rad/s": r["speed"] > 6,
            "spin > 4 rad/s": r["spin"] > 4, "limbs press together": r["selfc"] > .25, "joint limit": r["gap"] < .01, "still moving": r["end"][0] > 1.0}.items() if bad]


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("keys", nargs="?", default=KEYS); p.add_argument("--record", help="states for sim/mujoco-web/scripts/replay_slot.ts"); p.add_argument("--video"); p.add_argument("--right", action="store_true"); a = p.parse_args()
    Q = load(a.keys); name = "roll_left"
    if a.right: Q, name = mirror(Q), "roll_right"
    C = list(itertools.product([name], WORLDS, STARTS)); ok = 0
    with ProcessPoolExecutor(7) as ex: write(name, Q, OUT, G=plan(Q, ex)); R = list(ex.map(case, C, chunksize=3))
    for (_, w, s), r in zip(C, R):
        b = problems(r); ok += not b
        if b or s == "stance":
            t = np.argmax(r["phi"] > 90) / FPS
            print(f"{'ok  ' if not b else 'FAIL'} {w:14s} {s:20s} on its side at {t:.1f} s, turned {r['phi'][-1]:3.0f} deg | face {r['face'].max():3.0f} N handle {r['hand'].max():3.0f} N floor {r['press'].max():3.0f} N | motor {100*r['tau']:2.0f}% {r['speed']:.1f} rad/s spin {r['spin']:.1f} tilt {r['tilt']:.2f} | self {r['selfc']:.2f} gap {r['gap']:.2f} | {', '.join(b)}")
    print(f"{ok}/{len(C)} passed | worst: face {max(r['face'].max() for r in R):.0f} N, handle {max(r['hand'].max() for r in R):.0f} N, floor {max(r['press'].max() for r in R):.0f} N, motor {100*max(r['tau'] for r in R):.0f}%, {max(r['speed'] for r in R):.1f} rad/s, tilt check {max(r['tilt'] for r in R):.2f} of 1.00 rad")
    if a.record: record(name, a.record)
    if a.video: f = []; run(Q, frames=f, **({"view": (60, -28)} if a.right else {})); video(a.video, f)
