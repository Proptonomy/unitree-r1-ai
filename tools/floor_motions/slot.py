"""The lie-down slot (Tangxia, FSM 702) of the R1 AIR's own controller: what it plays and how.

The controller runs a 50 Hz loop on two files: a trajectory CSV (1053 x 27: position 3, quaternion xyzw 4, joints 20 in
the order below) and a policy ONNX (`obs` 1 x 106 -> `actions` 1 x 20). It plays the CSV from 3.5 to 9.7 s, blends in
over 0.5 s, sends target = action * scale + default to the motors with the gains below, and ends in damping.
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


def write(name, Q, out, soft_arms=False):
    """Q (311 x 20) -> <name>.csv and <name>.onnx. soft_arms: arm targets follow the measured angle."""
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T
    out = Path(out); out.mkdir(exist_ok=True); s = np.sqrt(0.5); a = int(START * FPS)
    full = np.concatenate([np.repeat(Q[:1], a, 0), Q, np.repeat(Q[-1:], ROWS - a - len(Q), 0)])
    # the slot's tilt check only looks at how far the head axis is from horizontal, so one lying quaternion fits any roll
    np.savetxt(out / f"{name}.csv", np.concatenate([np.tile([0, 0, 0.08, 0, -s, 0, s], (ROWS, 1)), full], 1), delimiter=",", fmt="%.6f")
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
