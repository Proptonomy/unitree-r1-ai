"""The lie-down slot (Tangxia, FSM 702) of the R1 AIR's own controller: what it plays and how.

The controller runs a 50 Hz loop on two files: a trajectory CSV (1053 x 27: position 3, quaternion xyzw 4, joints 20 in
the order below) and a policy ONNX (`obs` 1 x 106 -> `actions` 1 x 20). It plays the CSV from 3.5 to 9.7 s, blends in
over 0.5 s, sends target = action * scale + default to the motors with the gains below, and ends in damping.

Tilt check: it stops the motion (damping) when the robot leans more than 1 rad from the orientation in the CSV, turning
about the vertical ignored. So the CSV's quaternions have to follow the motion. Our first roll kept "flat on its back"
throughout and was stopped at 1.02 rad, 2026-12-31; `tilt` below gives the same 1.02046 rad as the robot's log.
Values decoded from our robot's own tangxia.yaml (firmware 1.4.2).
"""
from pathlib import Path
import numpy as np

FPS, START, END, ROWS = 50, 3.5, 9.7, 1053
N = 311                                                      # ticks played
J = ["left_hip_pitch", "left_shoulder_pitch", "right_hip_pitch", "right_shoulder_pitch", "left_hip_roll",
     "left_shoulder_roll", "right_hip_roll", "right_shoulder_roll", "left_hip_yaw", "left_shoulder_yaw",
     "right_hip_yaw", "right_shoulder_yaw", "left_knee", "left_elbow", "right_knee", "right_elbow",
     "left_ankle_pitch", "right_ankle_pitch", "left_ankle_roll", "right_ankle_roll"]
DEF = np.array([-0.1, 0.35, -0.1, 0.35, 0, 0.18, 0, -0.18, 0, 0, 0, 0, 0.3, 0.87, 0.3, 0.87, -0.2, -0.2, 0, 0], np.float32)
SCALE = np.array([.1875, .375, .1875, .375, .1875, .375, .1875, .375, .1875, .4125, .1875, .4125, .1875, .4125,
                  .1875, .4125, .3125, .3125, .3125, .3125], np.float32)
KP = np.array([80, 40, 80, 40, 80, 40, 80, 40, 80, 20, 80, 20, 80, 20, 80, 20, 40, 40, 40, 40], float)
KD = np.array([5, 2, 5, 2, 5, 2, 5, 2, 5, 1, 5, 1, 5, 1, 5, 1, 2, 2, 2, 2], float)
ARM = np.array(["shoulder" in n or "elbow" in n for n in J])
LIMIT = np.array([33 if ("elbow" in n or "shoulder_yaw" in n) else 50 if "ankle" in n else 60 for n in J], float)
MIRROR = np.array([J.index(n.replace("left", "#").replace("right", "left").replace("#", "right")) for n in J])
SIGN = np.array([-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in J])


def mirror(q): return np.asarray(q)[..., MIRROR] * SIGN


def smooth(keys, times):
    """Keyframes (k x 20) at `times` (s into the slot) -> 311 x 20, eased so speed never jumps."""
    t = np.arange(N) / FPS
    out = np.stack([np.interp(t, times, keys[:, j]) for j in range(20)], 1)
    w = np.hanning(17); w /= w.sum(); p = np.pad(out, ((8, 8), (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, j], w, "valid") for j in range(20)], 1)


BACK = np.array([-1.0, 0.0, 0.0])                              # gravity in the body frame, flat on its back
TILT_LIMIT = 1.0


def gravity(xyzw):
    x, y, z, w = np.moveaxis(np.asarray(xyzw, float), -1, 0)
    return np.stack([-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))], -1)


def lean(g):
    """Gravity in the body frame -> quaternion xyzw with that lean (shortest turn, no heading)."""
    g = np.asarray(g, float); g = g / np.linalg.norm(g, axis=-1, keepdims=True)
    q = np.concatenate([np.cross(g, [0.0, 0.0, -1.0]), 1 - g[..., 2:]], -1); return q / np.linalg.norm(q, axis=-1, keepdims=True)


def tilt(a, b):
    """What the slot's check compares with TILT_LIMIT: the angle between two gravity directions (rad)."""
    return np.arccos(np.clip((np.asarray(a) * np.asarray(b)).sum(-1), -1, 1))


def write(name, Q, out, soft_arms=False, G=None):
    """Q (311 x 20) -> <name>.csv and <name>.onnx. soft_arms: arm targets follow the measured angle.
    G (311 x 3): the gravity direction planned for every tick; left out = flat on its back all the time."""
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T
    out = Path(out); out.mkdir(exist_ok=True); a = int(START * FPS)
    pose = np.concatenate([np.tile([0, 0, 0.08], (N, 1)), lean(np.tile(BACK, (N, 1)) if G is None else G), Q], 1)
    full = np.concatenate([np.repeat(pose[:1], a, 0), pose, np.repeat(pose[-1:], ROWS - a - N, 0)])
    np.savetxt(out / f"{name}.csv", full, delimiter=",", fmt="%.6f")
    c = lambda n, v: nh.from_array(np.asarray(v), n)
    track = np.where(ARM & soft_arms, 0, 1).astype(np.float32)
    g = h.make_graph([
        h.make_node("Slice", ["obs", "s0", "e0", "ax"], ["ref"]), h.make_node("Slice", ["obs", "s1", "e1", "ax"], ["qrel"]),
        h.make_node("Sub", ["ref", "def"], ["refrel"]), h.make_node("Mul", ["refrel", "track"], ["a"]),
        h.make_node("Mul", ["qrel", "soft"], ["b"]), h.make_node("Add", ["a", "b"], ["ab"]), h.make_node("Div", ["ab", "scale"], ["actions"]),
    ], name, [h.make_tensor_value_info("obs", T.FLOAT, [1, 106])], [h.make_tensor_value_info("actions", T.FLOAT, [1, 20])],
       [c("s0", np.array([0], np.int64)), c("e0", np.array([20], np.int64)), c("s1", np.array([46], np.int64)), c("e1", np.array([66], np.int64)),
        c("ax", np.array([1], np.int64)), c("def", DEF[None]), c("scale", SCALE[None]), c("track", track[None]), c("soft", (1 - track)[None])])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 11)], ir_version=6)      # what the robot's onnxruntime 1.18 originals use
    onnx.checker.check_model(m); onnx.save(m, out / f"{name}.onnx")
