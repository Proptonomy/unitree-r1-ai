"""Everything in one ONNX file for the controller: obs [1, 690] -> actions [1, 20], opset and ir_version as Unitree's file.

    .venv/bin/python export.py runs/NAME/params_final.pkl OUT.onnx      (`none` instead of params: the calculated poses without the trained part)
    add --arms for the version on Unitree's arm-mode network (FSM 833)
"""
import pickle, sys
import numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
import common as C
from nominal import MONO, LEAN


def policy(path):
    """Params of brax PPO -> mean, std, [(w, b)] of the correction network."""
    n, p = pickle.load(open(path, "rb"))[:2]; mean, std = n.mean, n.std
    if isinstance(mean, dict): mean, std = mean["state"], std["state"]
    p = p["params"]; L = p["MLP_0"]; f = lambda x: np.asarray(x, np.float32)
    return f(mean), f(std), [(f(L["hidden_%d" % i]["kernel"]), f(L["hidden_%d" % i]["bias"])) for i in range(len(L))] + [(f(p["Dense_0"]["kernel"]), f(p["Dense_0"]["bias"]))]


def build(params, out, src=C.HERE / "private/unitree_walk.onnx", hide=True):
    m = onnx.load(str(src)); g = m.graph; i, o = g.input[0].name, g.output[0].name
    for n in g.node: n.input[:] = ["p_obs" if x == i else "p_act" if x == o else x for x in n.input]; n.output[:] = ["p_act" if x == o else x for x in n.output]
    N, K, seen = [], [], []
    def c(v, t=np.float32): K.append(nh.from_array(np.asarray(v, t), "p_c%d" % len(K))); return K[-1].name
    def op(kind, *x, **kw): N.append(h.make_node(kind, [y if isinstance(y, str) else c(y) for y in x], ["p_n%d" % len(seen)], **kw)); seen.append(0); return N[-1].output[0]
    cut = lambda x, a, b, ax=1: op("Slice", x, c([a], np.int64), c([b], np.int64), c([ax], np.int64)); clip = lambda x, a, b: op("Min", op("Max", x, a), b); cat = lambda *x, axis=1: op("Concat", *x, axis=axis)
    H = op("Reshape", i, c([10, 69], np.int64)); cmd = cut(H, 6, 9); small = op("Cast", op("Less", op("Abs", cmd), C.SMALL), to=T.FLOAT)
    still = op("Mul", op("Mul", cut(small, 0, 1), cut(small, 1, 2)), cut(small, 2, 3)); walk = op("Sub", 1., still)
    k = clip(op("Div", op("Mul", op("Mul", small, op("MatMul", C.PREV, small)), cmd), C.FULL), [0, -1, -1], [1, 1, 1])
    k = op("Div", k, op("Max", op("Mul", op("ReduceSum", op("Abs", k), axes=[1], keepdims=1), walk), 1.)); lean, s, t = (cut(k, a, a + 1) for a in range(3))
    lift = op("Mul", op("Max", op("Neg", t), 0.), still); lam = op("Min", op("Mul", lift, 3.), 1.)
    shift = op("Add", op("Mul", op("Mul", op("Sub", 1., lam), .5), s), op("Mul", lam, clip(op("Div", s, .5), -1., 1.)))
    left, right = (op("Mul", lift, clip(op("Div", op("Sub", x, .3), .3), 0., 1.)) for x in (op("Neg", s), s))
    p = cat(lean, op("Max", t, 0.), shift, left, right); P = op("MatMul", C.MEAN, p); col = [cut(P, a, a + 1) for a in range(5)]; mono = []
    for q in MONO:
        x = col[q[0]]
        for a in q[1:]: x = op("Mul", x, col[a])
        mono.append(x)
    X = cat(*mono); oq, ot = op("MatMul", X, C.CQ), op("Div", op("MatMul", X, C.CT), .25); a = op("Mul", col[0], LEAN); cs, sn = op("Cos", a), op("Sin", a); gx, gy, gz = (cut(H, j, j + 1) for j in (3, 4, 5))
    gate = op("Mul", op("MatMul", C.GW[None], op("Min", op("Mul", op("ReduceMax", op("Abs", p), axes=[1], keepdims=1), 50.), 1.)), op("Max", op("Sub", 1., op("MatMul", C.GW[None], walk)), 0.))
    q, dq, last = op("Sub", cut(H, 9, 29), oq), cut(H, 29, 49), cut(H, 49, 69)
    if hide: y = op("Mul", gate, C.ARM.astype(np.float32)[None]); n = op("Sub", 1., y); q, dq = op("Add", op("Mul", n, q), op("Mul", y, op("Mul", last, .25))), op("Mul", n, dq)
    # the lifted leg joint by joint (common.free)
    u = op("Mul", -6., clip(op("Div", op("Mul", op("Mul", cut(small, 0, 1), op("MatMul", C.PREV, cut(small, 0, 1))), cut(cmd, 0, 1)), C.FULL), -1., 0.)); ok = op("Mul", op("Min", op("Mul", 50., op("Add", left, right)), 1.), op("Min", op("Mul", op("Max", op("Sub", u, .05), 0.), 1e4), 1.))
    fl = op("Min", op("Floor", u), 5.); hit = op("Mul", ok, op("Max", op("Sub", 1., op("Abs", op("Sub", fl, np.arange(6, dtype=np.float32)[None]))), 0.)); v = clip(op("Div", op("Sub", op("Sub", u, fl), .5), .4), -1., 1.)
    v = op("Div", op("MatMul", op("Transpose", op("Mul", C.AGE[:, None], v), perm=[1, 0]), hit), op("Max", op("MatMul", C.AGE[None], hit), 1e-3)); up3, up4 = cut(cut(P, 3, 4), 9, 10, 0), cut(cut(P, 4, 5), 9, 10, 0); use = op("Mul", op("Min", op("Div", op("ReduceSum", hit, axes=[0, 1], keepdims=1), 6.), 1.), clip(op("Div", op("Sub", op("Add", up3, up4), .5), .3), 0., 1.))
    d = op("Mul", 50., op("Sub", up3, up4)); l, r = clip(d, 0., 1.), clip(op("Neg", d), 0., 1.); ours = op("Mul", use, op("Add", op("Mul", l, C.ONLY[0].sum(0)[None]), op("Mul", r, C.ONLY[1].sum(0)[None]))); off = op("Div", op("MatMul", op("Mul", v, C.REACH[None]), op("Add", op("Mul", l, C.ONLY[0]), op("Mul", r, C.ONLY[1]))), .25); his = op("Sub", 1., ours)
    F = cat(cut(H, 0, 3), op("Add", op("Mul", cs, gx), op("Mul", sn, gz)), gy, op("Sub", op("Mul", cs, gz), op("Mul", sn, gx)), op("Mul", cmd, op("Sub", 1., small)),
            op("Mul", his, q), op("Mul", his, dq), op("Mul", his, op("Sub", last, op("MatMul", C.PREV, ot))))
    N.append(h.make_node("Reshape", [F, c([1, 690], np.int64)], ["p_obs"])); first = N[:]; N.clear(); add = op("Add", cut(ot, 9, 10, 0), op("Mul", ours, off)); act = op("Mul", his, "p_act")
    if params:
        new = cut(H, 10 - C.FR, 10, 0); mean, std, L = policy(params)
        x = cat(op("Reshape", cat(cut(new, 0, 6), cut(new, 9, 69)), c([1, C.FR * 66], np.int64)), cut(P, 9, 10, 0), cut(p, 9, 10, 0), gate, act, op("Mul", use, v), use); x = op("Div", op("Sub", x, mean[None]), std[None])
        for j, (w, b) in enumerate(L):
            x = op("Gemm", x, w, b)
            if j < len(L) - 1: x = op("Mul", x, op("Sigmoid", x))
        add = op("Add", add, op("Mul", op("Mul", his, gate), op("Mul", op("Tanh", x), C.RES[None] / .25)))
    nodes = first + list(g.node) + N + [h.make_node("Add", [act, add], [o])]; del g.node[:]; g.node.extend(nodes); g.initializer.extend(K)
    onnx.checker.check_model(m); onnx.save(m, str(out)); return m


if __name__ == "__main__": build(None if sys.argv[1] == "none" else sys.argv[1], sys.argv[2], *((C.HERE / "private/arms831.onnx", False) if "--arms" in sys.argv else ())); print("wrote", sys.argv[2])
