"""What the network does around Unitree's: read the posture out of the command numbers, hide it from Unitree's network, add the
calculated pose and a small trained correction. One source for training (jax), for numpy and for the ONNX file (export.py mirrors `front`)."""
from pathlib import Path
import numpy as np
from nominal import basis, MONO, LEAN
HERE = Path(__file__).resolve().parent
FULL, SMALL, W, FR = 0.02, 0.025, 6, 5                             # W: frames the posture is averaged over, FR: newest frames the correction sees
_z = np.load(HERE / "assets/poses.npz"); J = [str(x) for x in _z["J"]]
CQ, CT, REST, KP, KD, LIMIT, LO, HI, P0 = (_z[k].astype(np.float32) for k in ("cq", "ct", "REST", "KP", "KD", "LIMIT", "LO", "HI", "P0"))
ARM = np.array(["shoulder" in n or "elbow" in n for n in J])
RES = np.where(ARM, .10, .45).astype(np.float32)                   # most the correction may move a motor target, rad
_p = np.eye(10, k=-1); _p[0, 0] = 1; PREV = _p.astype(np.float32)
_m = np.zeros((10, 10))
for _r in range(1, 10): _m[_r, max(1, _r - W + 1):_r + 1] = 1 / len(range(max(1, _r - W + 1), _r + 1))
_m[0] = _m[1]; MEAN = _m.astype(np.float32)
GW = np.float32([0] + [1 / 9] * 9)                                 # the oldest frame has no frame before it, so it cannot say whether it was a posture
LEG = np.array([[J.index(s + n) for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] for s in ("left_", "right_")])
REACH = np.float32([.7, .35, .5, .9, .45, .25])                     # rad: how far each joint of a lifted leg can be moved from the lifted pose
AGE = np.float32([1, 2, 3, 4, 5, 5, 4, 3, 2, 1])                    # a joint comes every sixth frame: weights that slide from the last value to the new one
ONLY = np.zeros((2, 6, 20), np.float32); [ONLY.__setitem__((a, b, LEG[a, b]), 1.) for a in range(2) for b in range(6)]
NOBS = FR * 66 + 5 + 5 + 1 + 20 + 7


def pack(joint, v):
    """One joint (0..5) of the lifted leg, v -1..1 of its REACH -> the forward number, in units of FULL. Always below zero, where a posture has nothing."""
    return -(joint + .5 + .4 * v) / 6


def free(xp, cmd, p, K):
    """The lifted leg moved joint by joint: history -> (how much it is ours 0..1, v of the six joints, which of the 20 joints are ours, their offsets in rad)."""
    small = (xp.abs(cmd) < SMALL).astype(np.float32); u = -6 * xp.clip((small * (PREV @ small) * cmd / FULL)[:, 0], -1., 0.); up = xp.minimum(1., 50 * (p[:, 3] + p[:, 4])); ok = up * xp.minimum(1., xp.maximum(0., u - .05) * 1e4)
    f = xp.minimum(xp.floor(u), 5.); hit = ok[:, None] * xp.maximum(0., 1 - xp.abs(f[:, None] - np.arange(6, dtype=np.float32))); v = xp.clip((u - f - .5) / .4, -1., 1.)
    v = ((AGE * v) @ hit) / xp.maximum(AGE @ hit, 1e-3); use = xp.minimum(1., xp.sum(hit) / 6) * xp.clip((K[-1, 3] + K[-1, 4] - .5) / .3, 0., 1.); d = 50 * (K[-1, 3] - K[-1, 4]); l, r = xp.clip(d, 0., 1.), xp.clip(-d, 0., 1.)
    return use, v, use * (l * ONLY[0].sum(0) + r * ONLY[1].sum(0)), (v * REACH) @ (l * ONLY[0] + r * ONLY[1])


def posture(xp, cmd):
    """Command numbers [10, 3] -> posture per frame [10, 5], and 1 where any axis walks."""
    small = (xp.abs(cmd) < SMALL).astype(np.float32); walk = 1 - small[:, 0:1] * small[:, 1:2] * small[:, 2:3]
    k = xp.clip(small * (PREV @ small) * cmd / FULL, np.float32([0, -1, -1]), np.float32([1, 1, 1]))
    k = k / xp.maximum(1., xp.sum(xp.abs(k), -1, keepdims=True) * walk)                    # while walking: together never more than one full posture
    lean, s, t = k[:, 0:1], k[:, 1:2], k[:, 2:3]; lift = xp.maximum(-t, 0) * (1 - walk); lam = xp.minimum(1., 3 * lift)
    shift = (1 - lam) * .5 * s + lam * xp.clip(s / .5, -1, 1)                              # lift: the weight goes all the way over the standing foot first
    left, right = lift * xp.clip((-s - .3) / .3, 0, 1), lift * xp.clip((s - .3) / .3, 0, 1)
    return xp.concatenate([lean, xp.maximum(t, 0), shift, left, right], -1), walk


def front(xp, H, uni, hide=True):
    """History [10, 69] -> Unitree's answer, pose offset / .25, gate, what the correction network sees, posture, and the lifted leg (free())."""
    cmd = H[:, 6:9]; p, walk = posture(xp, cmd); K = MEAN @ p; X = basis(xp, K); oq, ot = X @ CQ, X @ CT
    a = K[:, 0:1] * LEAN; c, s = xp.cos(a), xp.sin(a); gx, gy, gz = H[:, 3:4], H[:, 4:5], H[:, 5:6]; small = (xp.abs(cmd) < SMALL).astype(np.float32)
    gate = (GW @ xp.minimum(1., 50 * xp.max(xp.abs(p), -1))) * xp.maximum(0., 1 - GW @ walk[:, 0]); q, dq = H[:, 9:29] - oq, H[:, 29:49]
    if hide: y = gate * ARM.astype(np.float32); q = (1 - y) * q + y * .25 * H[:, 49:69]; dq = (1 - y) * dq          # the arms: as if they did what his network asked
    use, v, ours, off = free(xp, cmd, p, K); n = 1 - ours                                     # the leg we move: his network is told that it is where the posture has it
    F = xp.concatenate([H[:, 0:3], c * gx + s * gz, gy, c * gz - s * gx, cmd * (1 - small), n * q, n * dq, n * (H[:, 49:69] - PREV @ ot / .25)], -1)
    au = uni(F.reshape(690))
    N = xp.concatenate([H[-FR:, 0:6], H[-FR:, 9:69]], -1).reshape(FR * 66)
    return au, ot[-1] / .25, gate, xp.concatenate([N, K[-1], p[-1], xp.reshape(gate, (1,)), n * au, use * v, xp.reshape(use, (1,))]), K[-1], (use, ours, off)


def weights(path=HERE / "private/unitree_walk.onnx"):
    import onnx
    from onnx import numpy_helper as nh
    return [nh.to_array(i).astype(np.float32) for i in onnx.load(str(path)).graph.initializer]      # w, b of 4 layers


def unitree(xp, w, elu):
    def f(x):
        for i in range(0, 8, 2): x = w[i] @ x + w[i + 1]; x = elu(x) if i < 6 else x
        return x
    return f
