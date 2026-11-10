"""Robot World's Berkeley Humanoid Lite: its model, robot.json and the numpy run the Swift is held to. Kept apart from the X1 (robots_more.py) because its model and meshes are
CC BY-SA 4.0 (the owner said yes, 2026-11-10): our adapted model, meshes and render files are CC BY-SA 4.0 too. robots.py reaches it only for the id "bhl".

    Berkeley Humanoid Lite (HybridRobotics, MIT code and policy; its model and meshes CC BY-SA 4.0): policy_humanoid_legs.onnx at 25 Hz, an Isaac Lab velocity MLP.
Sources, in ~/.cache/r1ai/household: berkeley_humanoid_lite/{Berkeley-Humanoid-Lite,Berkeley-Humanoid-Lite-Assets}.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

import robots_more as RM
from robots_more import CACHE, SIDES, Reference, _arm_lengths, _hand_body, _torque_motors, check_against_onnx, elu, mirror_signs, onnx_tensors

BHL_ROOT = CACHE / "berkeley_humanoid_lite"
BHL_XML = BHL_ROOT / "Berkeley-Humanoid-Lite-Assets/main/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/berkeley_humanoid_lite.xml"
BHL_POLICY = BHL_ROOT / "Berkeley-Humanoid-Lite/main/checkpoints/policy_humanoid_legs.onnx"

BHL_LEG_NAMES = ["hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll"]
BHL_LEGS = [f"{s}_{n}" for s in SIDES for n in BHL_LEG_NAMES]
BHL_ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll"]
BHL_LEG_DEFAULT = [0.0, 0.0, -0.2, 0.4, -0.3, 0.0] * 2
BHL_FRAME, BHL_PRINTED = [0.33, 0.34, 0.35, 1.0], [0.20, 0.20, 0.21, 1.0]
BHL_PELVIS_Z = 0.68     # the model's base frame is on the floor; ours is at the IMU, so a fall and a crouch are measured from there

def bhl_mesh(name: str) -> tuple[np.ndarray, np.ndarray]:
    """One of the Berkeley Humanoid Lite's visual meshes, welded at 0.5 mm, in its file's frame, for the renderer to decimate (stream.fine_mesh). Visual only: its physics is boxes
    and cylinders, and its masses are the file's own. Onshape's export leaves each part's faces unshared, and a decimator can't take half of those away: 420 000 triangles
    otherwise, three times another robot's. Cached next to the meshes."""
    src = BHL_XML.parent.parent / "meshes" / name
    cached = BHL_ROOT / "welded" / (name + ".npz")
    if cached.exists() and cached.stat().st_mtime > src.stat().st_mtime:
        z = np.load(cached)
        return z["v"], z["f"]
    raw = src.read_bytes()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].reshape(-1, 3).astype(np.float64)
    u, first, inv = np.unique(np.round(tri / 5e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    v = tri[first]
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cached, v=np.asarray(v, np.float64), f=np.asarray(f, np.int32))
    return np.asarray(v, np.float64), np.asarray(f, np.int32)


def bhl_motors() -> list[str]:
    return BHL_LEGS + [f"{s}_{n}" for s in SIDES for n in BHL_ARM_NAMES]


def bhl_spec() -> mujoco.MjSpec:
    """The Berkeley Humanoid Lite as its own MJCF has it (onshape-to-robot), named as the rest are named, its base frame lifted from the floor to the IMU, torque motors at its
    configs' effort limits (6 N m legs, 4 N m arms). Its hands are fixed: the pinch closes in the fist."""
    s = mujoco.MjSpec.from_file(str(BHL_XML))
    for mesh in s.meshes:
        v, f = bhl_mesh(Path(mesh.file).name)
        mesh.file = ""
        mesh.uservert = v.reshape(-1).tolist()
        mesh.userface = f.reshape(-1).tolist()
    for x in list(s.sensors) + list(s.keys):
        s.delete(x)
    # onshape-to-robot's colours are mid greys at alpha 0.65 to 0.8. Opaque, and dark printed parts on a light aluminium frame as the Lite is built: RobotView gives a light
    # part a clearcoat, and in the mid greys that clearcoat mirrored the floor so well the robot looked see-through (lead, the lounge render). Only colours.
    for mat in s.materials:
        mat.rgba = BHL_FRAME if mat.name.startswith(("base_", "imu_")) else BHL_PRINTED
    base = s.body("base")
    lift = np.array([0, 0, BHL_PELVIS_Z])
    base.ipos = (np.array(base.ipos) - lift).tolist()
    for g in base.geoms:
        g.pos = (np.array(g.pos) - lift).tolist()
    for child in base.bodies:
        child.pos = (np.array(child.pos) - lift).tolist()
    base.name = "pelvis"
    for b in s.bodies:
        n = b.name
        if n.startswith(("arm_", "leg_")):
            n = n.split("_", 1)[1]
            n = "left_wrist_roll_link" if n == "left_hand_link" else "right_wrist_roll_link" if n == "right_hand_link" else n.replace("elbow_pitch", "elbow") + "_link"
            b.name = n
    for j in s.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            j.name = "floating_base_joint"
        elif j.name.startswith(("arm_", "leg_")):
            j.name = j.name.split("_", 1)[1]
    _torque_motors(s, bhl_motors(), {n: (6.0 if n in BHL_LEGS else 4.0) for n in bhl_motors()})
    s.option.timestep = 0.002
    for side in SIDES:
        _hand_body(s, f"{side}_wrist_roll_link", side, 0.03)
    return s


def bhl_definition(m: mujoco.MjModel) -> dict:
    upper, fore = _arm_lengths(m)
    motors = bhl_motors()
    nl, na = len(BHL_LEGS), len(BHL_ARM_NAMES)
    return {
        "id": "bhl", "name": "Berkeley Humanoid Lite", "height_m": 0.8, "balance": "simulated",
        "note": "UC Berkeley's 3D-printed humanoid, 0.8 m tall. Steady while it copies your arms, but too small for the chores here and easily pushed over.",
        "motors": motors, "kp": [20.0] * nl + [10.0] * (2 * na), "kd": [2.0] * (nl + 2 * na), "default_q": BHL_LEG_DEFAULT + [0.0] * (2 * na),
        "arm_motors": [list(range(nl, nl + na)), list(range(nl + na, nl + 2 * na))], "arm_joint_names": BHL_ARM_NAMES,
        "arm_rest_left": [0.0] * na, "arm_mirror": mirror_signs(m, BHL_ARM_NAMES),
        "override_kp": 10.0, "override_kd": 0.5,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},
        "place_z": BHL_PELVIS_Z, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "foot_timeconst": 0.005,        # g1sim-check walk: slid 6% of the way instead of 16%, no falls either way
        "walk": {"forward": 0.5, "back": 0.4, "side": 0.25, "turn": 1.0},
        "locomotion": {"type": "mlp_velocity", "policy": "policy.bin", "policy_dt": 0.04, "layers": [[256, 45], [128, 256], [128, 128], [12, 128]], "legs": nl, "first_leg": 0,
                       "action_scale": 0.25,
                       # training's are x +-1.0, y +-0.5, yaw +-1.5; the app's walker asks for 1 m/s on a route, and at that the 0.8 m robot went over a second in
                       # (g1sim-check worlds, 5 of 14 routes). The app reads no other limit than these: robot.json's "walk" isn't used by the walker
                       "cmd_lo": [-0.4, -0.25, -1.0], "cmd_hi": [0.5, 0.25, 1.0]},
        "ankle_pairs": [],
    }


def mlp_net(t: dict):
    keys = [0, 2, 4, 6]

    def net(x):
        y = x.astype(np.float32)
        for i, k in enumerate(keys):
            y = t[f"actor.{k}.weight"] @ y + t[f"actor.{k}.bias"]
            if i < 3:
                y = elu(y)
        return y.astype(np.float32)
    return net


def projected_gravity(q):
    """Berkeley's quat_rotate_inverse(q, (0, 0, -1))."""
    w, v = q[0], np.asarray(q[1:4])
    g = np.array([0.0, 0.0, -1.0])
    return g * (2 * w * w - 1) - np.cross(v, g) * w * 2 + v * np.dot(v, g) * 2


def bhl_policy(t: dict, definition: dict):
    """Berkeley's rl_controller.py: command, gyro, projected gravity, legs' q - default, dq, the last action; no history. Target default + 0.25 x action."""
    net = mlp_net(t)
    L = definition["locomotion"]
    n, first = L["legs"], L["first_leg"]
    lo, hi = np.array(L["cmd_lo"]), np.array(L["cmd_hi"])
    state = {"action": np.zeros(n, np.float32), "cases": []}

    def step(r: Reference, cmd):
        d = r.d
        legs = slice(first, first + n)
        o = np.concatenate([np.clip(cmd, lo, hi), d.qvel[r.rv + 3:r.rv + 6], projected_gravity(d.qpos[r.rq + 3:r.rq + 7]),
                            d.qpos[r.qa[legs]] - r.default[legs], d.qvel[r.va[legs]], state["action"]]).astype(np.float32)
        a = net(o)
        state["cases"].append(np.concatenate([o, a]))
        state["action"] = a
        r.target = r.default.copy()
        r.target[legs] = r.default[legs] + a.astype(np.float64) * L["action_scale"]
    return step, state


def bhl_pieces(full: mujoco.MjModel, out: Path):
    definition = bhl_definition(full)
    t = onnx_tensors(BHL_POLICY)
    check_against_onnx(BHL_POLICY, mlp_net(t), 45, "bhl")
    (out / "policy.bin").write_bytes(b"".join(t[f"actor.{i}.{k}"].astype("<f4").tobytes() for i in (0, 2, 4, 6) for k in ("weight", "bias")))
    step, state = bhl_policy(t, definition)
    return definition, step, state, 45, 1


RM.PIECES["bhl"] = bhl_pieces
RM.FINE["bhl"] = True
