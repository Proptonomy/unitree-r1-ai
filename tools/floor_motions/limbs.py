"""Any joint by name, one limb at a time or several together, for a robot lying on its back. No training: I say where a joint should be and when.

    python limbs.py NAME "0.6 right_shoulder_pitch=-1.2 right_elbow=0.2" "1.6 ..." ...      writes out/NAME.csv and .onnx and shows where the hands go and what touches what

Each step says at how many seconds (0 to 5.8) the named joints have arrived; a joint starts from its step before (or from stance) and moves evenly in between, joints not named stay where they are.
`up=60` in a step: by then the head end should be 60 degrees up (the controller stops a motion when the lean is more than 57 degrees off the plan; left out = flat).
Everything goes back to stance at 6.1 s unless the last step says `stay`. Angles in radians, both sides the same sign as on the robot. Never past the joint limits, never faster than FAST.
"""
import sys
from pathlib import Path
import numpy as np
import fw
from sim import STANCE
from slot import J, FPS, N, KP, KD, smooth, tilt, write
from train import LO, HI
FAST = 3.0                                                               # rad/s


def plan(steps):
    T, K, U, stay = [0.0], [STANCE.copy()], [0.0], False
    for s in steps:
        w = s.split(); t = float(w[0]); q = K[-1].copy(); before, u = T[-1], U[-1]
        for p in w[1:]:
            if p == "stay": stay = True; continue
            n, v = p.split("=")
            if n == "up": u = float(v); continue
            for m in ([n] if n.startswith(("left_", "right_")) else ["left_" + n, "right_" + n]):
                i = J.index(m); v_ = float(v) * (-1 if m is not n and m.startswith("right_") and ("roll" in m or "yaw" in m) else 1); q[i] = np.clip(v_, LO[i], HI[i])
        if not before < t <= 5.8: raise SystemExit("step times must rise, up to 5.8 s: " + s)
        v = np.abs(q - K[-1]).max() / (t - before)
        if v > FAST: raise SystemExit("%.1f rad/s is faster than %.1f: %s" % (v, FAST, s))
        T.append(t); K.append(q); U.append(u)
    if not stay: T.append(6.1); K.append(STANCE.copy()); U.append(0.0)
    a = np.radians(np.interp(np.arange(N) / FPS, T, U)); T.append(6.3); K.append(K[-1]); return smooth(np.array(K), np.array(T)), np.stack([-np.cos(a), 0 * a, -np.sin(a)], 1)


def look(Q, G):
    """Plays it once on an empty floor: where the hands are (m, along the body towards the head, to the left, above the floor) and whether I hit myself."""
    r = fw.Robot(seed=1); r.place([np.cos(-np.pi / 4), 0, np.sin(-np.pi / 4), 0], .2, STANCE); r.lower_to_floor(); r.limp(.3); r.stance(.5); r.reset_stats(); m = r.m; ends, off, high = {}, [], []
    for s in ("left", "right"):
        b = [i for i in range(m.nbody) if s in m.body(i).name and ("hand" in m.body(i).name or "elbow" in m.body(i).name or "wrist" in m.body(i).name)][-1]; ends[s] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b][-1]
    for i in range(N):
        r.tick(Q[i], KP, KD); off.append(float(tilt(r.g, G[i]))); high.append(90 - np.degrees(np.arccos(np.clip(-r.g[2], -1, 1))))
        if i % 25 == 0: p = {s: r.d.geom_xpos[g] - r.d.qpos[:3] * [1, 1, 0] for s, g in ends.items()}; print("%.1f s  left hand %5.2f %5.2f %5.2f   right hand %5.2f %5.2f %5.2f   head end %3.0f up" % (i / FPS, *(x for s in ("left", "right") for x in (-p[s][0], p[s][1], p[s][2])), high[-1]))
    print({k: round(float(v), 2) for k, v in r.stat.items() if k in ("tau", "speed", "selfc", "gap", "face")}, "| turned %.0f, head end up at most %.0f, lean off the plan at most %.2f rad (stops at 1)" % (r.turn, max(high), max(off)))


if __name__ == "__main__":
    Q, G = plan(sys.argv[2:]); write(sys.argv[1], Q, Path(__file__).parent / "out", G=G); look(Q, G)
