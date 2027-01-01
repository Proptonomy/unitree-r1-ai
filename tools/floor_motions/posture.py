"""Crouch, lean and sway live, on top of his own walk (FSM 830) - no restart between moves, and Unitree's network keeps the balance.

The walk network gets three live numbers 50 times a second: forward, left, turn. Values up to 0.02 are far too small to walk on, and SetVelocity (sport 7105)
passes them on untouched, so they carry the posture: forward axis = lean (0..1), left axis = sway (-1..1, + = hips to his left), turn axis = crouch (0..1), each times 0.02.
A crouch can also come as a negative forward value, so that he can turn in a crouch.
`build` wraps Unitree's own network: it is told that its joints (and the floor) are where they would be without the posture, and the posture is added to what it answers.
Without posture values the answers are the same numbers as Unitree's. One axis can walk while another holds a posture (walk forward in a crouch).
The crouch and the lean in a crouch are calculated (poses.py): soles flat, weight over the feet. That is why they hold together. Sway fades out as he crouches or leans: crouch + sway fell.

python posture.py build UNITREE.onnx OUT.onnx     python posture.py check UNITREE.onnx OUT.onnx       for FSM 830 (locomotion_20dofs)
python posture.py arms ARMSDK.onnx OUT.onnx       python posture.py armcheck OUT.onnx                  for FSM 833 (locomotion_armsdk_gait): another program moves the arms.
python posture.py adapt NET.onnx OUT.onnx         any network in the 830 format (../posture_rl) for 833
    833 is the only mode that passes the three numbers on AND leaves the arms free (831 zeroes them). Unitree's arm-mode network (locomotion_armsdk) goes in; the walk network falls when the arms are moved.
"""
import sys
import numpy as np
from slot import J

FULL, SMALL, W = 0.02, 0.025, 6                                # his own ramp starts at 0.03 (turn 0.05), so a normal walk never looks like a posture
SWAY, LEAN, DEEP = 0.10, 0.30, 0.4                            # rad: full sway, full lean standing tall; in a full crouch the lean goes DEEP further
Y = [s + n for s in ("left_", "right_") for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] + [s + n for s in ("left_", "right_") for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
A = [Y.index(n) for n in J]                                    # locomotion_20dofs.yaml action_joint_idx: the network's order is slot.J
REST = np.array([-.23, .03, -.11, .22, -.02, -.04, -.23, -.03, .11, .22, -.02, .04, .25, .2, 0, .8, .25, -.2, 0, .8])[A]
KP, KD = np.array([50, 50, 50, 50, 30, 30] * 2 + [40] * 8, float)[A], np.array([4, 4, 4, 4, 3, 3] * 2 + [3] * 8, float)[A]


def legs(**kw): return np.array([kw.get(n.split("_", 1)[1], 0.0) for n in J])


def both(hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll):
    v = dict(zip(Y[:6], (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll))); return np.array([(-1 if n[0] == "r" and ("roll" in n or "yaw" in n) else 1) * v.get(n.replace("right", "left"), 0.0) for n in J])


# what each part of a posture adds to the joints (poses.py prints the calculated rows): crouch, its square, its cube (16 cm lower; his joints sag to about 23), lean standing tall, lean in a crouch, sway
B = np.stack([both(-1.8591, -.2907, -.8073, 2.8314, -1.1361, .0244), both(1.9044, .0994, .9295, -2.8261, 1.1779, -.0160), both(-.8959, -.0476, -.4195, 1.3170, -.5350, .0092),
              legs(hip_pitch=-LEAN), both(-.3769, -.1750, -.0349, -.0085, .1202, .0202), legs(hip_roll=-SWAY, ankle_roll=SWAY)])


def parts(K):
    """(lean, sway, crouch) rows -> how much of each row of B, and how far the body leans (rad)."""
    l, y, c = np.asarray(K, float).T; deep = l * (1 + DEEP * c ** 3); return np.stack([c, c * c, c ** 3, l * (1 - c), deep * c, y * np.maximum(0, 1 - l - 2 * c)], 1), LEAN * deep


def build(src, out):
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T
    m = onnx.load(src); g = m.graph; i, o = g.input[0].name, g.output[0].name
    for n in g.node: n.input[:] = ["p_obs" if x == i else x for x in n.input]; n.output[:] = ["p_act" if x == o else x for x in n.output]; n.input[:] = ["p_act" if x == o else x for x in n.input]
    N, C = [], []
    def c(name, v, t=np.float32): C.append(nh.from_array(np.asarray(v, t), "p_" + name)); return "p_" + name
    def op(kind, *x, **kw): N.append(h.make_node(kind, list(x), ["p_n%d" % len(N)], **kw)); return N[-1].output[0]
    ax = c("ax", [1], np.int64); cut = lambda x, a, b: op("Slice", x, c("s%d_%d" % (a, len(C)), [a], np.int64), c("e%d_%d" % (b, len(C)), [b], np.int64), ax)
    H = op("Reshape", i, c("s10", [10, 69], np.int64)); gyro, gx, gy, gz, cmd, q, rest = cut(H, 0, 3), cut(H, 3, 4), cut(H, 4, 5), cut(H, 5, 6), cut(H, 6, 9), cut(H, 9, 29), cut(H, 29, 49); last = cut(H, 49, 69)
    small = op("Cast", op("Less", op("Abs", cmd), c("small", SMALL)), to=T.FLOAT); walk = op("Mul", cmd, op("Sub", c("one", 1.0), small))
    prev = np.eye(10, k=-1); prev[0, 0] = 1                                                                # a posture counts only when the step before was small too: the last step of braking is not one
    k = op("Mul", op("Mul", small, op("MatMul", c("prev", prev), small)), op("Div", cmd, c("full", FULL)))
    k = op("Min", op("Max", k, c("lo", [-1, -1, 0])), c("hi", [1, 1, 1]))
    M = np.zeros((10, 10)); [M.__setitem__((r, slice(max(1, r - W + 1), r + 1)), 1 / len(range(max(1, r - W + 1), r + 1))) for r in range(1, 10)]; M[0] = M[1]
    K = op("MatMul", c("mean", M), k); l, y = op("Max", cut(K, 0, 1), c("none", 0.0)), cut(K, 1, 2); d = op("Min", op("Add", cut(K, 2, 3), op("Max", op("Neg", cut(K, 0, 1)), c("none2", 0.0))), c("top", 1.0)); one = "p_one"; dd = op("Mul", d, d); ddd = op("Mul", dd, d); deep = op("Mul", l, op("Add", one, op("Mul", ddd, c("deep", DEEP))))      # parts(), in ONNX
    free = op("Max", op("Sub", op("Sub", one, l), op("Add", d, d)), c("zero", 0.0)); off = op("MatMul", op("Concat", d, dd, ddd, op("Mul", l, op("Sub", one, d)), op("Mul", deep, d), op("Mul", y, free), axis=1), c("B", B))
    a = op("Mul", deep, c("tip", LEAN)); cs, sn = op("Cos", a), op("Sin", a)
    gx2, gz2 = op("Add", op("Mul", cs, gx), op("Mul", sn, gz)), op("Sub", op("Mul", cs, gz), op("Mul", sn, gx))
    L = np.eye(10, k=-1); L[0, 0] = 1; scaled = op("Div", off, c("scale", .25))
    F = op("Concat", gyro, gx2, gy, gz2, walk, op("Sub", q, off), rest, op("Sub", last, op("MatMul", c("shift", L), scaled)), axis=1)
    N.append(h.make_node("Reshape", [F, c("s690", [1, 690], np.int64)], ["p_obs"])); now = h.make_node("Gather", [scaled, c("nine", [9], np.int64)], ["p_now"], axis=0)
    nodes = N + list(g.node) + [now, h.make_node("Add", ["p_act", "p_now"], [o])]; del g.node[:]; g.node.extend(nodes); g.initializer.extend(C)
    onnx.checker.check_model(m); onnx.save(m, out); return m


def arms(src, out):
    """Arm-mode network with the postures, for FSM 833."""
    build(src, out); return adapt(out, out)


def adapt(src, out):
    """830 format -> 833 format: 10 frames of 75 in Y order (the last six, a step clock, are not used) in, answers in Y order out."""
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T
    m = onnx.load(src); g = m.graph; i, o = g.input[0].name, g.output[0].name; I = np.arange(9).tolist() + [b + int(a) for b in (9, 29, 49) for a in A]
    for n in g.node: n.input[:] = ["q_obs" if x == i else x for x in n.input]; n.output[:] = ["q_act" if x == o else x for x in n.output]
    k = lambda name, v: (g.initializer.append(nh.from_array(np.asarray(v, np.int64), name)), name)[1]
    front = [h.make_node("Reshape", [i, k("q_s", [10, 75])], ["q_h"]), h.make_node("Gather", ["q_h", k("q_i", I)], ["q_f"], axis=1), h.make_node("Reshape", ["q_f", k("q_r", [1, 690])], ["q_obs"])]
    nodes = front + list(g.node) + [h.make_node("Gather", ["q_act", k("q_o", np.argsort(A))], [o], axis=1)]; del g.node[:]; g.node.extend(nodes); g.input[0].CopyFrom(h.make_tensor_value_info(i, T.FLOAT, [1, 750]))
    onnx.checker.check_model(m); onnx.save(m, out); return m


def net(path):
    import onnxruntime as ort
    s = ort.SessionOptions(); s.intra_op_num_threads = 1; s.log_severity_level = 3; f = ort.InferenceSession(str(path), s, providers=["CPUExecutionProvider"]); i, o = f.get_inputs()[0].name, f.get_outputs()[0].name
    return lambda x: f.run([o], {i: x})[0][0]


class Walk:
    """FSM 830 in the simulator as the controller runs it. step(cmd): one 20 ms tick with the command as SetVelocity gives it."""
    UP, DOWN = np.array([.03, .03, .05]), np.array([.06, .06, .13])
    def __init__(self, f, seed=0, **world):
        import fw
        self.f = f; r = self.r = fw.Robot(seed=seed, **world); r.place([1, 0, 0, 0], .75, REST); r.lower_to_floor(); r.reset_stats(); self.c, self.last, self.h, self.prev = np.zeros(3), np.zeros(20), None, REST
    def step(self, cmd):
        r, w = self.r, np.asarray(cmd, float); b = np.where(np.abs(w) > np.abs(self.c), self.UP, self.DOWN); self.c = self.c + np.clip(w - self.c, -b, b); q, dq = r.q, r.dq
        if r.noise: q = q + r.rng.normal(0, r.noise, 20); dq = dq + r.rng.normal(0, 20 * r.noise, 20)
        o = np.concatenate([r.d.qvel[3:6], r.g, self.c, q - REST, dq, self.last]); self.h = np.tile(o, (10, 1)) if self.h is None else np.vstack([self.h[1:], o]); self.x = self.h.astype(np.float32).reshape(1, 690)
        self.last = self.f(self.x); t = REST + .25 * self.last; r.tick(self.prev if r.delay else t, KP * r.k, KD); self.prev = t; return self.ok
    @property
    def ok(self): return bool(self.r.g[2] < -.6 and self.r.height > .35)


class Armed(Walk):
    """FSM 833 as the controller runs it, while somebody else moves the arms to random places (speed rad/s, reach 0..1 of their range)."""
    AI = [J.index(n) for n in Y[12:]]; LO, HI = np.array([-2.6, -.15, -1.2, -.6, -2.6, -1.8, -1.2, -.6]), np.array([.8, 1.8, 1.2, 2.0, .8, .15, 1.2, 2.0]); UP, DOWN = np.array([.05, .06, .10]), np.array([.10, .10, .16])
    def __init__(self, f, seed=0, speed=1.0, reach=.6, **world):
        super().__init__(f, seed, **world); self.g, self.a, self.v, self.reach, self.n = np.random.default_rng(seed + 10), REST[self.AI].copy(), speed, reach, 50; self.goal = self.a.copy(); back = np.argsort(A)
        self.f = lambda x: f(np.concatenate([x.reshape(10, 69)[:, np.r_[0:9, 9 + back, 29 + back, 49 + back]], np.zeros((10, 6), np.float32)], 1).reshape(1, 750))[A]
        tick = self.r.tick
        def moved(t, kp, kd): t = t.copy(); t[self.AI] = self.a; tick(t, kp, kd)
        self.r.tick = moved
    def step(self, cmd):
        self.n -= 1
        if self.n < 0: m = REST[self.AI]; self.goal = m + self.reach * (self.g.uniform(self.LO, self.HI) - m); self.n = int(self.g.uniform(25, 90))
        self.a = self.a + np.clip(self.goal - self.a, -self.v / 50, self.v / 50); return super().step(cmd)


def play(f, plan, seed=0, **world):
    """plan: (until second, walk (ahead, left, turn), posture (lean, sway, crouch)). The sender takes 1.5 s for a full posture. -> rows t, hips, lean deg, x, y and the Walk."""
    w = Walk(f, seed, **world); k = np.zeros(3); R = []
    for i in range(int(plan[-1][0] * 50)):
        _, go, want = next(p for p in plan if i / 50 < p[0]); k = k + np.clip(np.asarray(want, float) - k, -1 / 75, 1 / 75); ok = w.step(np.where(np.asarray(go) != 0, go, k * FULL)); g = w.r.g
        R.append((i / 50, w.r.height, np.degrees(np.arctan2(g[0], -g[2])), *w.r.d.qpos[:2]))
        if not ok: break
    return np.array(R), w


def _one(a):
    path, name, go, want, world, seed = a; from sim import WORLDS; import poses
    w = (Walk if seed is None else Armed)(net(path), seed or 0, **WORLDS[world]); k = np.zeros(3); R = []
    for i in range(700):                                                          # 11 s: a deep crouch looked fine for 2.5 s and fell after 6
        k = k + np.clip((np.array(want, float) if 50 <= i < 600 else 0) - k, -1 / 75, 1 / 75); u = np.array([-k[2], k[1], 0]) if go[2] else k; ok = w.step(np.where(np.asarray(go) != 0, go, u * FULL) if 125 <= i < 600 else u * FULL); g, F = w.r.g, w.r.d.xpos[poses.F]
        R.append((w.r.height, np.degrees(np.arctan2(g[0], -g[2])), w.r.d.qpos[1] - F[:, 1].mean(), *F[:, :2].ravel()))
        if not ok: break
    R = np.array(R); m = R[150:600] if len(R) > 160 else R[-5:]; return name, world, len(R) == 700, 100 * (.73 - m[:, 0].mean()), m[:, 1].mean(), 100 * m[:, 2].mean(), 100 * np.abs(R[:, 3:] - R[min(30, len(R) - 1), 3:]).max(), 100 * w.r.stat["tau"], w.r.stat["speed"]


Z = (0, 0, 0); SIX = ("normal", "slippery", "heavier", "20 ms late", "sensor noise", "weak motors")
CASES = [("crouch", Z, (0, 0, 1)), ("half a crouch", Z, (0, 0, .5)), ("lean", Z, (1, 0, 0)), ("crouch + lean", Z, (1, 0, 1)), ("half crouch + lean", Z, (1, 0, .5)), ("sway left", Z, (0, 1, 0)), ("sway right", Z, (0, -1, 0)), ("walk in a third of a crouch", (.4, 0, 0), (0, 0, .33)), ("turn in a light crouch", (0, 0, .8), (0, 0, .2)), ("sidestep in a light crouch", (0, .3, 0), (0, 0, .25))]


def table(T):
    from multiprocessing import Pool
    out = {}
    with Pool(4) as p:
        for r in p.imap(_one, T, chunksize=2): out.setdefault(r[0], []).append(r[2:])
    for n, v in out.items(): v = np.array(v, float); print("%-31s stayed up %d of %d | hips %5.1f cm lower | leans %5.1f deg | hips %5.1f cm to his left | feet moved %s cm | strongest motor %3.0f%%, %4.1f rad/s" % (n, v[:, 0].sum(), len(v), *v[:, 1:4].mean(0), " ".join("%3.0f" % x for x in v[:, 4]), v[:, 5].max(), v[:, 6].max()))


def check(src, out):
    a, b = net(src), net(out); worst = 0.0                                       # the same walk, tick for tick: does ours ever answer differently?
    for go in (Z, (.5, 0, 0), (-.3, 0, 0), (0, .4, 0), (0, 0, 1.5), (.37, .11, -.6), (1.0, 0, 0)):
        w = Walk(a)
        for i in range(250): w.step(go if 50 <= i < 170 else Z); worst = max(worst, np.abs(a(w.x) - b(w.x)).max())
    print("largest difference from Unitree's answer on 7 normal walks: %.1e (answers are about 1)" % worst); table([(out, n, go, k, w, None) for n, go, k in CASES for w in SIX])


def armcheck(out): table([(out, n, go, k, w, s) for n, go, k in [("stand", Z, Z)] + CASES[:7] + [("walk", (.4, 0, 0), Z), ("turn", (0, 0, .8), Z)] for s, w in enumerate(SIX)])


if __name__ == "__main__": {"build": build, "check": check, "arms": arms, "adapt": adapt, "armcheck": armcheck}[sys.argv[1]](*sys.argv[2:4])
