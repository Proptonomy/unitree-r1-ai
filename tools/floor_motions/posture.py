"""Crouch, lean and sway live, on top of his own walk (FSM 830) - no restart between moves, and Unitree's network keeps the balance.

The walk network gets three live numbers 50 times a second: forward, left, turn. Values up to 0.02 are far too small to walk on, and SetVelocity (sport 7105)
passes them on untouched, so they carry the posture: forward axis = lean (0..1), left axis = sway (-1..1, + = hips to his left), turn axis = crouch (0..1), each times 0.02.
`build` wraps Unitree's own network: it is told that its joints (and the floor) are where they would be without the posture, and the posture is added to what it answers.
Without posture values the answers are the same numbers as Unitree's. One axis can walk while another holds a posture (walk forward in a crouch).

python posture.py build UNITREE.onnx OUT.onnx     python posture.py check UNITREE.onnx OUT.onnx
"""
import sys
import numpy as np
from slot import J

FULL, SMALL, W = 0.02, 0.025, 6                                # his own ramp starts at 0.03 (turn 0.05), so a normal walk never looks like a posture
CROUCH, SWAY, LEAN, THIGH = 0.6, 0.10, 0.30, 0.38              # full scale, rad: half the knee bend, hip roll, hip pitch; THIGH: how the knee bend is shared so the feet stay under the hips
Y = [s + n for s in ("left_", "right_") for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] + [s + n for s in ("left_", "right_") for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
A = [Y.index(n) for n in J]                                    # locomotion_20dofs.yaml action_joint_idx: the network's order is slot.J
REST = np.array([-.23, .03, -.11, .22, -.02, -.04, -.23, -.03, .11, .22, -.02, .04, .25, .2, 0, .8, .25, -.2, 0, .8])[A]
KP, KD = np.array([50, 50, 50, 50, 30, 30] * 2 + [40] * 8, float)[A], np.array([4, 4, 4, 4, 3, 3] * 2 + [3] * 8, float)[A]


def legs(**kw): return np.array([kw.get(n.split("_", 1)[1], 0.0) for n in J])


B = np.stack([legs(hip_pitch=-LEAN), legs(hip_roll=-SWAY, ankle_roll=SWAY), legs(hip_pitch=-2 * CROUCH * (1 - THIGH), knee=2 * CROUCH, ankle_pitch=-2 * CROUCH * THIGH)])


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
    k = op("Min", op("Max", k, c("lo", [0, -1, 0])), c("hi", [1, 1, 1]))
    k = op("Div", k, op("Max", op("ReduceSum", op("Abs", k), axes=[1], keepdims=1), c("one2", 1.0)))       # together never more than one full posture
    M = np.zeros((10, 10)); [M.__setitem__((r, slice(max(1, r - W + 1), r + 1)), 1 / len(range(max(1, r - W + 1), r + 1))) for r in range(1, 10)]; M[0] = M[1]
    K = op("MatMul", c("mean", M), k); off = op("MatMul", K, c("B", B)); a = op("MatMul", K, c("tip", [[LEAN], [0], [0]])); cs, sn = op("Cos", a), op("Sin", a)
    gx2, gz2 = op("Add", op("Mul", cs, gx), op("Mul", sn, gz)), op("Sub", op("Mul", cs, gz), op("Mul", sn, gx))
    L = np.eye(10, k=-1); L[0, 0] = 1; scaled = op("Div", off, c("scale", .25))
    F = op("Concat", gyro, gx2, gy, gz2, walk, op("Sub", q, off), rest, op("Sub", last, op("MatMul", c("shift", L), scaled)), axis=1)
    N.append(h.make_node("Reshape", [F, c("s690", [1, 690], np.int64)], ["p_obs"])); now = h.make_node("Gather", [scaled, c("nine", [9], np.int64)], ["p_now"], axis=0)
    nodes = N + list(g.node) + [now, h.make_node("Add", ["p_act", "p_now"], [o])]; del g.node[:]; g.node.extend(nodes); g.initializer.extend(C)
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


def play(f, plan, seed=0, **world):
    """plan: (until second, walk (ahead, left, turn), posture (lean, sway, crouch)). The sender takes 1.5 s for a full posture. -> rows t, hips, lean deg, x, y and the Walk."""
    w = Walk(f, seed, **world); k = np.zeros(3); R = []
    for i in range(int(plan[-1][0] * 50)):
        _, go, want = next(p for p in plan if i / 50 < p[0]); k = k + np.clip(np.asarray(want, float) - k, -1 / 75, 1 / 75); ok = w.step(np.where(np.asarray(go) != 0, go, k * FULL)); g = w.r.g
        R.append((i / 50, w.r.height, np.degrees(np.arctan2(g[0], -g[2])), *w.r.d.qpos[:2]))
        if not ok: break
    return np.array(R), w


def _one(a):
    path, name, go, want, world = a; from sim import WORLDS
    Z = (0, 0, 0); R, w = play(net(path), [(1.5, Z, Z), (6, go, want), (9, Z, Z)], **WORLDS[world]); m = R[(R[:, 0] > 4) & (R[:, 0] < 6)]; m = m if len(m) else R[-5:]
    return name, world, w.ok and len(R) == 450, 100 * (.73 - m[:, 1].mean()), m[:, 2].mean(), 100 * np.hypot(m[-1, 3] - m[0, 3], m[-1, 4] - m[0, 4]), 100 * m[0, 4], 100 * w.r.stat["tau"]


def check(src, out):
    from multiprocessing import Pool
    a, b = net(src), net(out); worst = 0.0                                       # the same walk, tick for tick: does ours ever answer differently?
    for go in ((0, 0, 0), (.5, 0, 0), (-.3, 0, 0), (0, .4, 0), (0, 0, 1.5), (.37, .11, -.6), (1.0, 0, 0)):
        w = Walk(a)
        for i in range(250): w.step(go if 50 <= i < 170 else (0, 0, 0)); worst = max(worst, np.abs(a(w.x) - b(w.x)).max())
    print("largest difference from Unitree's answer on 7 normal walks: %.1e (answers are about 1)" % worst); Z = (0, 0, 0); T = []
    for w in ("normal", "slippery", "heavier", "20 ms late", "sensor noise", "weak motors"):
        T += [(out, n, go, k, w) for n, go, k in (("crouch half", Z, (0, 0, .5)), ("crouch full", Z, (0, 0, 1)), ("lean full", Z, (1, 0, 0)), ("sway left", Z, (0, 1, 0)), ("sway right", Z, (0, -1, 0)), ("crouch + lean, half each", Z, (.5, 0, .5)), ("walk in half a crouch", (.4, 0, 0), (0, 0, .5)))]
    with Pool(5) as p:
        for r in p.imap(_one, T, chunksize=2): print("%-25s %-13s %-4s hips %4.1f cm lower | leans %5.1f deg | moved while holding %5.1f cm | to his left %5.1f cm | motor %3.0f%%" % (r[0], r[1], "up" if r[2] else "FELL", *r[3:]))


if __name__ == "__main__": {"build": build, "check": check}[sys.argv[1]](*sys.argv[2:4])
