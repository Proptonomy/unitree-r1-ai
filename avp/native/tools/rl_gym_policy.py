"""unitree_rl_gym's deployed policies (H1, H1-2, BSD-3) without torch: an LSTM and an MLP, read straight out of the TorchScript zip, and the same network in numpy for proving a robot stands before the Swift's written.

The file is a zip: data.pkl names each tensor and a storage in data/<n>. PyTorch's own LSTM equations, ELU in the actor, as code/__torch__/... says.
"""

from __future__ import annotations

import collections
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np


def read_tensors(path: Path) -> dict[str, np.ndarray]:
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    class Storage:
        pass

    class Unpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            _, storage, key, _, _ = pid
            return np.frombuffer(z.read(f"{root}/data/{key}"), {"FloatStorage": "<f4", "DoubleStorage": "<f8", "LongStorage": "<i8"}[storage.__name__])

        def find_class(self, mod, name):
            if mod == "torch._utils" and name.startswith("_rebuild_tensor"):
                return lambda storage, off, size, stride, *a: storage[off:off + int(np.prod(size))].reshape(size)
            if mod == "torch" and name.endswith("Storage"):
                return type(name, (Storage,), {})
            if mod == "collections":
                return collections.OrderedDict

            class Anything:
                def __init__(self, *a, **k):
                    pass

                def __setstate__(self, state):
                    self.__dict__.update(state if isinstance(state, dict) else {"state": state})
            return Anything

    top = Unpickler(io.BytesIO(z.read(f"{root}/data.pkl"))).load()
    out: dict[str, np.ndarray] = {}

    def walk(o, prefix="", depth=0):
        if isinstance(o, np.ndarray):
            out[prefix.lstrip(".")] = o
        elif depth < 8 and hasattr(o, "__dict__"):
            for k, v in o.__dict__.items():
                walk(v, f"{prefix}.{k}", depth + 1)
        elif depth < 8 and isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{prefix}.{k}", depth + 1)
    walk(top)
    return out


class Numpy:
    """The deployed network: LSTM (one layer), then the actor, ELU between. Keeps its state."""

    def __init__(self, t: dict):
        self.t = t
        self.layers = sorted(int(k.split(".")[1]) for k in t if k.startswith("actor.") and k.endswith(".weight"))
        self.reset()

    def reset(self):
        n = self.t["memory.weight_hh_l0"].shape[1]
        self.h, self.c = np.zeros(n, np.float32), np.zeros(n, np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        t = self.t
        gates = t["memory.weight_ih_l0"] @ x + t["memory.bias_ih_l0"] + t["memory.weight_hh_l0"] @ self.h + t["memory.bias_hh_l0"]
        n = len(self.h)
        i, f, g, o = gates[:n], gates[n:2 * n], gates[2 * n:3 * n], gates[3 * n:]
        sig = lambda v: 1 / (1 + np.exp(-v))     # noqa: E731
        self.c = sig(f) * self.c + sig(i) * np.tanh(g)
        self.h = sig(o) * np.tanh(self.c)
        y = self.h
        for k, l in enumerate(self.layers):
            y = t[f"actor.{l}.weight"] @ y + t[f"actor.{l}.bias"]
            if k < len(self.layers) - 1:
                y = np.where(y > 0, y, np.exp(y) - 1)
        return y


def h1_with_arms(cache: Path):
    """Unitree's H1 as its deployed policy knows it, legs, feet and joint settings untouched, with Menagerie's arm chains where its model has them fused into the pelvis. The arms' mass and inertia are carved
    out of the pelvis, so with the arms hanging the whole robot is the one the policy was trained on: only moving them is new to it. Returns a spec, no floor."""
    import mujoco
    gym = cache / "unitree_rl_gym/resources/robots/h1"
    men = cache / "mujoco_menagerie/unitree_h1"
    s = mujoco.MjSpec.from_file(str(gym / "h1.xml"))
    s.meshdir = str(gym / "meshes")
    a = mujoco.MjSpec.from_file(str(men / "h1.xml"))
    for el in list(a.keys) + list(a.actuators) + list(a.sensors):
        a.delete(el)
    full = a.compile()
    d = mujoco.MjData(full)
    mujoco.mj_forward(full, d)
    pelvis = s.body("pelvis")
    # what goes: the arm geoms fused onto the pelvis, visual and collision
    fused = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow")
    for g in list(pelvis.geoms):
        if g.meshname.startswith(fused):
            s.delete(g)
    for mesh in list(s.meshes):
        if mesh.name.startswith(fused):
            s.delete(mesh)
    # the arms' mass, where they hang with every joint at zero (the fused model's pose)
    arm_bodies = [i for i in range(full.nbody) if full.body(i).name.split("_")[0] in ("left", "right") and any(k in full.body(i).name for k in ("shoulder", "elbow"))]
    root = full.body("pelvis").id
    def in_pelvis(p):
        return p - d.xpos[root]
    probe = mujoco.MjSpec.from_file(str(gym / "h1.xml"))      # not `s`: compiling a spec loads its meshes' faces into it, and then they can't be cut to hulls
    probe.meshdir = str(gym / "meshes")
    gym_m = probe.compile()
    p = gym_m.body("pelvis").id
    m0, c0 = float(gym_m.body_mass[p]), gym_m.body_ipos[p].copy()
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, gym_m.body_iquat[p])
    R = R.reshape(3, 3)
    I0 = R @ np.diag(gym_m.body_inertia[p]) @ R.T          # about the fused pelvis's COM, in the pelvis frame
    mass = sum(float(full.body_mass[i]) for i in arm_bodies)
    com = sum(float(full.body_mass[i]) * in_pelvis(d.xipos[i]) for i in arm_bodies) / mass
    m1 = m0 - mass
    c1 = (m0 * c0 - mass * com) / m1
    def steiner(mm, r):
        return mm * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    I1 = I0 - steiner(m1, c1 - c0)
    for i in arm_bodies:
        Rb = np.zeros(9)
        mujoco.mju_quat2Mat(Rb, d.ximat[i] if False else _quat(full, d, i))
        Rb = Rb.reshape(3, 3)
        Ib = Rb @ np.diag(full.body_inertia[i]) @ Rb.T
        I1 = I1 - Ib - steiner(float(full.body_mass[i]), in_pelvis(d.xipos[i]) - c0)
    pelvis.mass = m1
    pelvis.ipos = c1.tolist()
    # as the principal moments and their frame, never less than a physical minimum
    w, v = np.linalg.eigh((I1 + I1.T) / 2)
    w = np.maximum(w, 1e-3)
    if np.linalg.det(v) < 0:
        v[:, 0] = -v[:, 0]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, v.flatten())
    pelvis.inertia = w.tolist()
    pelvis.iquat = q.tolist()
    pelvis.fullinertia = [float("nan")] * 6
    pelvis.explicitinertial = True
    # attach copies every asset of its spec, and the legs' meshes are already here
    keep = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow")
    for b in list(a.bodies):
        if b.name in ("left_hip_yaw_link", "right_hip_yaw_link"):
            a.delete(b)
    torso = a.body("torso_link")
    for g in list(torso.geoms):
        a.delete(g)
    for g in list(a.body("pelvis").geoms):
        a.delete(g)
    for mesh in list(a.meshes):
        if mesh.name.startswith(keep):
            mesh.file = str(men / "assets" / mesh.file)
        else:
            a.delete(mesh)
    for side in ("left", "right"):
        frame = pelvis.add_frame()
        frame.attach_body(a.body(f"{side}_shoulder_pitch_link"), "", "")
    return s


def _quat(m, d, i):
    """A body's inertial frame, as a quaternion, in the world."""
    import mujoco
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, d.xquat[i], m.body_iquat[i])
    return out


def h1_2_full(cache: Path):
    """Unitree's H1-2 with its arms and hands, from the full model, with what its 12-joint training model has: gravity (the full file has none) and those joint settings. Masses and centre of mass are the same in both."""
    import mujoco
    gym = cache / "unitree_rl_gym/resources/robots/h1_2"
    s = mujoco.MjSpec.from_file(str(gym / "h1_2.xml"))
    s.meshdir = str(gym / "meshes")
    s.option.gravity = [0, 0, -9.81]
    for j in s.joints:
        if j.name != "floating_base_joint":
            j.damping = [0.001, 0, 0]
            j.armature = 0.01
            j.frictionloss = 0.1
    return s
