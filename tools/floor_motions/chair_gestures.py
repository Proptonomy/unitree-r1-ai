#!/usr/bin/env python3
"""Arms while I sit in a chair: whole-body motions for the lie-down slot in which the legs hold the pose I sit in and only the arms move.

The arm service is off when the robot sits limp, so a seated gesture has to be a motion of its own. The hands start in the lap: raised straight from the side they hook under the armrest and
spring loose (12 rad/s in the simulator), so every gesture first draws the hands in, then lifts them.

    chair_gestures.py POSE.txt [NAME ...]      POSE.txt: a line "Q [29 joints] IMU [w, x, y, z]" read from the robot as it sits. Writes out/chair_NAME.csv/.onnx, checks them in the simulator
"""
import re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import chair as C
from sim import WORLDS
from slot import J, smooth

LEG, ARM = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"), ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
SDK = {f"{s}_{n}": o + i for s, a, b in (("left", 0, 15), ("right", 6, 22)) for o, L in ((a, LEG), (b, ARM)) for i, n in enumerate(L)}
# one arm: shoulder pitch (minus = forward and up), roll (outwards), yaw (outwards), elbow (0 = 90 degrees, minus = more bent)
REST, TUCK, LIFT, END = (.25, .3, 0, .45), (.35, 0, 0, -.5), (-1.3, .05, 0, -.3), (.3, .05, 0, .35)
WAVE = lambda k: (-1.4, .75, .5 * k, -.4)
G = dict(      # seconds, left arm, right arm
    wave=[(.7, REST, TUCK), (1.5, REST, LIFT), (2., REST, WAVE(0)), (2.45, REST, WAVE(1)), (2.9, REST, WAVE(-1)), (3.35, REST, WAVE(1)), (3.8, REST, WAVE(-1)), (4.2, REST, WAVE(0)), (4.75, REST, LIFT), (5.6, REST, TUCK), (6.2, REST, END)],
    cheer=[(.7, TUCK, TUCK), (1.5, LIFT, LIFT)] + [(2.2 + .5 * i, *2 * [(-2.5 if i % 2 == 0 else -2.0, .8, 0, .7 if i % 2 == 0 else .1)]) for i in range(5)] + [(4.8, LIFT, LIFT), (5.6, TUCK, TUCK), (6.2, END, END)],
    toast=[(.7, REST, TUCK), (1.4, REST, (-.9, .05, 0, -.4)), (2.3, REST, (-1.7, .1, 0, .3)), (3.3, REST, (-1.75, .1, 0, .35)), (4.2, REST, (-.9, .05, 0, -.6)), (4.7, REST, (-.9, .05, 0, -.6)), (5.5, REST, TUCK), (6.2, REST, END)],
    hands=[(.7, TUCK, TUCK), (1.5, *2 * [(-.55, .1, 0, -.35)]), (2.3, *2 * [(-.6, .3, .55, -.1)]), (3., *2 * [(-.6, .3, .55, -.1)]), (3.6, *2 * [(-.55, .1, 0, -.4)]), (4.3, *2 * [(-.65, .3, .6, -.05)]), (4.9, *2 * [(-.55, .1, 0, -.35)]), (5.6, TUCK, TUCK), (6.2, END, END)])


def seat_pose(path):
    t = open(path).read(); q, (w, x, y, z) = (eval(re.search(k + r" (\[.*?\])", t).group(1)) for k in ("Q", "IMU"))
    return np.clip([q[SDK[j.replace("_joint", "")]] for j in J], C.LO, C.HI), np.array([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))])


def plan(q, name):
    def at(left, right):
        p = q.copy()
        for side, s, v in (("left", 1, left), ("right", -1, right)):
            for n, a in zip(ARM, (v[0], s * v[1], s * v[2], v[3])): p[[j.replace("_joint", "") for j in J].index(f"{side}_{n}")] = a
        return p
    K = [(0., q)] + [(t, at(a, b)) for t, a, b in G[name]]; Q = smooth(np.array([k for _, k in K]), np.array([t for t, _ in K]))[:C.NS]
    Q = np.clip(np.concatenate([Q, np.repeat(Q[-1:], max(0, C.NS - len(Q)), 0)]), C.LO, C.HI).view(C.Plan); Q.K = np.zeros(4); return Q


def one(a):
    q, name, w, s, film = a; r = C.seated(w, s); d0 = r.seat; C.door(r); r.reset_stats(); r.hit = 0.
    if film: r.frames, r.every = [], 40
    F = r.frames; C.play(r, plan(q, name), C.KP, C.KD); d1 = r.seat
    return name, w, d0[0] - d1[0], r.stat["face"], r.stat["selfc"], r.stat["tau"], r.stat["speed"], [f[20:400, 260:680] for f in F] if film else None


if __name__ == "__main__":
    q, g = seat_pose(sys.argv[1]); names = sys.argv[2:] or list(G)
    for n in names: C.files("chair_" + n, plan(q, n), np.tile(g, (C.NS, 1)), False)
    with ProcessPoolExecutor(8) as p: R = list(p.map(one, [(q, n, w, 900 + k, False) for n in names for w in WORLDS for k in range(3)]))
    R += [one((q, n, "heavier", 900, True)) for n in names]      # the pictures
    for n in names:
        X = [c for c in R if c[0] == n]; print("%-6s slides %4.1f cm (median) | face %.0f N, hands against body %.2f, motor %.0f%%, fastest joint %.1f rad/s (worst of %d)" % (n, 100 * np.median([c[2] for c in X]), *(max(c[k] for c in X) * (100 if k == 5 else 1) for k in (3, 4, 5, 6)), len(X)))
    import imageio.v3 as iio; iio.imwrite(C.OUT / "chair_gestures.jpg", np.concatenate([np.concatenate(c[7][:8], 1) for c in R if c[7]])[::2, ::2])
