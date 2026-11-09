"""Robot World's robots. A robot is a model, a policy and a joint map: this writes all three for the app, which has no compiler and no Python.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/robots.py [g1 r1 ...]

avp/native/G1Assets/robots/<id>/ (gitignored: nothing from Unitree or NVIDIA goes in git)
    robot.json      what the app needs to drive it (Core/RobotDefinition.swift reads this)
    policy*.bin     little-endian float32: each layer's weights, rows first, then its bias
    bare.mjb        the robot on an empty floor: "Your room"
    render.bin/json the visual meshes for RealityKit

~/.cache/r1ai/avp_native/parity/robot_<id>/ what the Swift has to match: policy inputs and outputs, and a run tick by tick.

`spec(id)` is also what build_world_physics.py attaches a world to.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import dex5  # noqa: E402
import export_assets as EA  # noqa: E402
import g1 as G1M  # noqa: E402
import onnx_lite  # noqa: E402
import r1 as R1M  # noqa: E402
import rl_gym_policy as RG  # noqa: E402

OUT = ROOT / "avp/native/G1Assets/robots"
PARITY = Path.home() / ".cache/r1ai/avp_native/parity"
GROOT_ORDER = EA.policy_order()
ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
R1_ARM_NAMES = ARM_NAMES[:5]


def add_floor(spec: mujoco.MjSpec):
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], rgba=[0.32, 0.34, 0.36, 1], condim=3, friction=[1.0, 0.005, 0.0001])


def add_grasp_sites(spec: mujoco.MjSpec, robot: str = "g1"):
    """Where a pinch closes, in the wrist_yaw_link frame: between the thumb and the first two fingers (dex5.GRASP), or in the R1's fist."""
    for side in ("left", "right"):
        pos = dex5.GRASP[side].tolist() if robot == "g1" else [0.07, 0, 0]
        spec.body(f"{side}_wrist_yaw_link").add_site(name=f"{side}_grasp", pos=pos, size=[0.01, 0.01, 0.01], group=5)


SELF_CONTACT = os.environ.get("ROBOT_SELF_CONTACT", "") == "all"


def exclude_arm_binding(s: mujoco.MjSpec):
    """No contact inside an arm, or between a shoulder and the torso. These are the convex hulls of concave CAD parts, not surfaces that really meet: a scripted person's reach had right_shoulder_roll_link + torso_link
    pressing at the IK's 80 N m / rad, and that pushed a standing robot over (tilt 2 to 16 deg in 0.4 s with a zero command). A hand or elbow on the body still collides."""
    if SELF_CONTACT:
        return
    names = {b.name for b in s.bodies}
    for side in ("left", "right"):
        chain = [f"{side}_{n}_link" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        chain = [n for n in chain if n in names]
        for i, a in enumerate(chain):
            for b in chain[i + 1:]:
                s.add_exclude(bodyname1=a, bodyname2=b)
        for a in chain[:3]:
            s.add_exclude(bodyname1=a, bodyname2="torso_link" if "torso_link" in names else "pelvis")


def spec(robot: str) -> mujoco.MjSpec:
    """The robot, torque motors, five-finger hands, grasp sites, no floor."""
    if robot == "g1":
        s = G1M.g1_spec()
        dex5.graft(s, "g1")
    elif robot == "r1":
        # The R1's own arm ends in a fist, and a grafted hand floats past it: it's shown as it is, and a pinch closes on the fist.
        s = R1M.r1_spec(hands=False)
        s.option.timestep = 0.002
        for side in ("left", "right"):
            s.body(f"{side}_wrist_roll_link").add_body(name=f"{side}_wrist_yaw_link", pos=[R1M.HAND_MOUNT_X, 0, 0], mass=0.001, inertia=[1e-6, 1e-6, 1e-6])
    elif robot == "h1":
        s = h1_spec()
    elif robot == "h1_2":
        s = h1_2_spec()
    else:
        raise SystemExit(f"no robot {robot!r} here")
    add_grasp_sites(s, robot)
    exclude_arm_binding(s)
    return s


H1_LEGS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
H1_ARMS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"]
H1_FOREARM = 0.27       # m from the elbow to the end of its fist, along x


def h1_spec() -> mujoco.MjSpec:
    """rl_gym_policy.h1_with_arms, named as the rest are named, torque motors with Menagerie's limits."""
    s = RG.h1_with_arms(G1M.CACHE)
    limits = {"hip_yaw": 200, "hip_roll": 200, "hip_pitch": 200, "knee": 300, "ankle": 40, "shoulder_pitch": 40, "shoulder_roll": 40, "shoulder_yaw": 18, "elbow": 18}
    for a in list(s.actuators):
        s.delete(a)
    for j in s.joints:
        if j.name and not j.name.endswith("_joint"):
            j.name += "_joint"
    motors = H1_LEGS + [f"{side}_{n}" for side in ("left", "right") for n in H1_ARMS]
    for m in motors:
        lim = next(v for k, v in limits.items() if m.endswith(k))
        s.add_actuator(name=m, target=m + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-lim, lim], ctrllimited=True)
    for side in ("left", "right"):
        s.body(f"{side}_elbow_link").add_body(name=f"{side}_wrist_yaw_link", pos=[H1_FOREARM - 0.07, 0, -0.02], mass=0.001, inertia=[1e-6, 1e-6, 1e-6])
    s.option.timestep = 0.002
    return s


H12_LEGS = ["left_hip_yaw", "left_hip_pitch", "left_hip_roll", "left_knee", "left_ankle_pitch", "left_ankle_roll", "right_hip_yaw", "right_hip_pitch", "right_hip_roll", "right_knee", "right_ankle_pitch", "right_ankle_roll"]
H12_ARMS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll", "wrist_pitch", "wrist_yaw"]
H12_FINGERS = ["thumb_proximal_yaw", "thumb_proximal_pitch", "thumb_intermediate", "thumb_distal", "index_proximal", "index_intermediate", "middle_proximal", "middle_intermediate", "ring_proximal", "ring_intermediate", "pinky_proximal", "pinky_intermediate"]
H12_FIST = [0.6, 0.45, 0.4, 0.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4]


def h1_2_spec() -> mujoco.MjSpec:
    """rl_gym_policy.h1_2_full, named as the rest are named, torque motors."""
    s = RG.h1_2_full(G1M.CACHE)
    limits = {j.name: (j.actfrcrange[1] if j.actfrcrange[1] > 0 else 100.0) for j in s.joints}
    for a in list(s.actuators):
        s.delete(a)
    for b in s.bodies:
        for side in ("left", "right"):
            if b.name == f"{side}_elbow_pitch_link":
                b.name = f"{side}_elbow_link"
    for pre, side in (("L_", "left"), ("R_", "right")):
        for j in s.joints:
            if j.name.startswith(pre):
                old = j.name
                j.name = f"{side}_hand_{j.name[2:]}"
                limits[j.name] = limits.pop(old, 1.0)
    # the fingers' passive tips and mimicked joints have no motor of their own in the file: each named one gets one
    motors = H12_LEGS + ["torso"] + [f"{side}_{n}" for side in ("left", "right") for n in H12_ARMS]
    names = {j.name for j in s.joints}
    for m in motors:
        s.add_actuator(name=m, target=m + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-limits[m + "_joint"], limits[m + "_joint"]], ctrllimited=True)
    for side in ("left", "right"):
        for f in H12_FINGERS:
            n = f"{side}_hand_{f}"
            if n + "_joint" not in names:
                raise SystemExit(f"no {n}_joint in the H1-2: {sorted(x for x in names if 'hand' in x)[:6]}")
            s.add_actuator(name=n, target=n + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-1.0, 1.0], ctrllimited=True)
    s.option.timestep = 0.002
    return s


def h1_2_definition() -> dict:
    import yaml
    cfg = yaml.safe_load((G1M.CACHE / "unitree_rl_gym/deploy/deploy_mujoco/configs/h1_2.yaml").read_text())
    m = spec("h1_2").compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    upper = float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link")))
    fore = float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))
    legs, n = len(H12_LEGS), len(H12_ARMS)
    motors = H12_LEGS + ["torso"] + [f"{side}_{a}" for side in ("left", "right") for a in H12_ARMS]
    return {
        "id": "h1_2", "name": "Unitree H1-2", "height_m": 1.78, "balance": "simulated",
        "note": "Physics, with Unitree's own H1-2 walking policy (BSD-3), and five-fingered hands. It marks time on the spot: this policy has no standing still.",
        "motors": motors, "kp": list(map(float, cfg["kps"])) + [300.0] + [80.0] * (2 * n), "kd": list(map(float, cfg["kds"])) + [6.0] + [2.0] * (2 * n), "default_q": list(map(float, cfg["default_angles"])) + [0.0] * (1 + 2 * n),
        "arm_motors": [list(range(legs + 1, legs + 1 + n)), list(range(legs + 1 + n, legs + 1 + 2 * n))], "arm_joint_names": H12_ARMS,
        "arm_rest_left": [-0.4, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0], "arm_mirror": [1, -1, -1, 1, -1, 1, -1],
        "override_kp": 80.0, "override_kd": 2.0,
        "hand_joints": H12_FINGERS, "hand_kp": 2.0, "hand_kd": 0.05, "hand_closed_left": H12_FIST, "hand_mirror_index": -1,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},
        "place_z": 1.03, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 1.0, "back": 0.5, "side": 0.5, "turn": 0.8},
        "locomotion": {"type": "lstm_phase", "policy": "policy.bin", "lstm_inputs": int(cfg["num_obs"]), "lstm_hidden": 64, "layers": [[32, 64], [int(cfg["num_actions"]), 32]],
                       "phase_period": 0.8, "legs": legs, "ang_vel_scale": cfg["ang_vel_scale"], "dof_pos_scale": cfg["dof_pos_scale"], "dof_vel_scale": cfg["dof_vel_scale"], "action_scale": cfg["action_scale"], "cmd_scale": cfg["cmd_scale"],
                       "cmd_lo": [-0.8, -0.5, -1.0], "cmd_hi": [1.2, 0.5, 1.0]},
        "ankle_pairs": [],
    }


def h1_definition() -> dict:
    import yaml
    cfg = yaml.safe_load((G1M.CACHE / "unitree_rl_gym/deploy/deploy_mujoco/configs/h1.yaml").read_text())
    m = spec("h1").compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    upper = float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link")))
    fore = float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))
    legs, arm_count = len(H1_LEGS), len(H1_ARMS)
    return {
        "id": "h1", "name": "Unitree H1", "height_m": 1.8, "balance": "simulated",
        "note": "Physics, with Unitree's own H1 walking policy (BSD-3). It marks time on the spot: this policy has no standing still.",
        "motors": H1_LEGS + [f"{side}_{n}" for side in ("left", "right") for n in H1_ARMS],
        "kp": list(map(float, cfg["kps"])) + [80.0] * (2 * arm_count), "kd": list(map(float, cfg["kds"])) + [2.0] * (2 * arm_count), "default_q": list(map(float, cfg["default_angles"])) + [0.0] * (2 * arm_count),
        "arm_motors": [list(range(legs, legs + arm_count)), list(range(legs + arm_count, legs + 2 * arm_count))], "arm_joint_names": H1_ARMS,
        "arm_rest_left": [-0.4, 0.2, 0.0, 0.6], "arm_mirror": [1, -1, -1, 1],
        "override_kp": 80.0, "override_kd": 2.0,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},      # filled in once it has stood
        "place_z": 1.03, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 1.0, "back": 0.5, "side": 0.5, "turn": 0.8},
        "locomotion": {"type": "lstm_phase", "policy": "policy.bin", "lstm_inputs": int(cfg["num_obs"]), "lstm_hidden": 64, "layers": [[32, 64], [int(cfg["num_actions"]), 32]],
                       "phase_period": 0.8, "legs": legs, "ang_vel_scale": cfg["ang_vel_scale"], "dof_pos_scale": cfg["dof_pos_scale"], "dof_vel_scale": cfg["dof_vel_scale"], "action_scale": cfg["action_scale"], "cmd_scale": cfg["cmd_scale"],
                       "cmd_lo": [-0.8, -0.5, -1.0], "cmd_hi": [1.2, 0.5, 1.0]},
        "ankle_pairs": [],
    }


def h1_policy(out: Path, name: str = "h1"):
    t = RG.read_tensors(G1M.CACHE / f"unitree_rl_gym/deploy/pre_train/{name}/motion.pt")
    order = ["memory.weight_ih_l0", "memory.weight_hh_l0", "memory.bias_ih_l0", "memory.bias_hh_l0", "actor.0.weight", "actor.0.bias", "actor.2.weight", "actor.2.bias"]
    (out / "policy.bin").write_bytes(b"".join(t[k].astype("<f4").tobytes() for k in order))
    return t


def run_h1_reference(physics: mujoco.MjModel, definition: dict, t: dict, out: Path) -> dict:
    """The numpy network on the arms' model: what Swift's LSTM and run have to match. Policy first, then the substeps, as Humanoid does."""
    def grav(q):
        w, x, y, z = q
        return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])
    net = RG.Numpy(t)
    d = mujoco.MjData(physics)
    L = definition["locomotion"]
    motors = definition["motors"]
    jid = lambda n: mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")      # noqa: E731
    qa = np.array([physics.jnt_qposadr[jid(n)] for n in motors])
    va = np.array([physics.jnt_dofadr[jid(n)] for n in motors])
    act = np.array([mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in motors])
    root_q = physics.jnt_qposadr[mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")]
    default, kp, kd = np.array(definition["default_q"]), np.array(definition["kp"]), np.array(definition["kd"])
    finger_a, finger_q, finger_v = {}, {}, {}
    for sd in ("left", "right") if definition["hand_joints"] else ():
        names = [f"{sd}_hand_{f}" for f in definition["hand_joints"]]
        finger_a[sd] = np.array([mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_ACTUATOR, x) for x in names])
        finger_q[sd] = np.array([physics.jnt_qposadr[jid(x)] for x in names])
        finger_v[sd] = np.array([physics.jnt_dofadr[jid(x)] for x in names])
    n = L["legs"]
    d.qpos[root_q:root_q + 3] = [0, 0, definition["place_z"]]
    d.qpos[root_q + 3] = 1
    d.qpos[qa] = default
    mujoco.mj_forward(physics, d)
    action = np.zeros(n)
    target = default.copy()
    legs_seq = [((0, 0, 0), 4.0), ((0.4, 0, 0), 4.0), ((0, 0.25, 0), 2.0), ((0, 0, 0.6), 2.0), ((0.3, 0, 0.3), 3.0), ((0, 0, 0), 3.0)]
    rows, cases, settled, tick = [], [], None, 0
    for cmd, seconds in legs_seq:
        for _ in range(int(seconds / 0.02)):
            ph = (tick * 0.02) % L["phase_period"] / L["phase_period"]
            obs = np.concatenate([d.qvel[3:6] * L["ang_vel_scale"], grav(d.qpos[root_q + 3:root_q + 7]), np.array(cmd) * np.array(L["cmd_scale"]),
                                  (d.qpos[qa[:n]] - default[:n]) * L["dof_pos_scale"], d.qvel[va[:n]] * L["dof_vel_scale"], action, [np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)]]).astype(np.float32)
            action = net(obs).astype(np.float64)
            cases.append(np.concatenate([obs, action.astype(np.float32)]))
            target = default.copy()
            target[:n] = action * L["action_scale"] + default[:n]
            for _ in range(10):
                d.ctrl[act] = kp * (target - d.qpos[qa]) - kd * d.qvel[va]
                for sd in ("left", "right") if finger_a else ():
                    d.ctrl[finger_a[sd]] = definition["hand_kp"] * (0 - d.qpos[finger_q[sd]]) - definition["hand_kd"] * d.qvel[finger_v[sd]]
                mujoco.mj_step(physics, d)
            tick += 1
            rows.append(np.concatenate([d.qpos[root_q:root_q + 7], d.qpos[qa]]))
        if settled is None:
            settled = {"pelvis_z": float(d.qpos[root_q + 2]), "shoulder_z": float((d.xpos[physics.body("left_shoulder_pitch_link").id][2] + d.xpos[physics.body("right_shoulder_pitch_link").id][2]) / 2),
                       "shoulder_x": float((d.xpos[physics.body("left_shoulder_pitch_link").id][0] + d.xpos[physics.body("right_shoulder_pitch_link").id][0]) / 2 - d.qpos[root_q])}
    out.mkdir(parents=True, exist_ok=True)
    np.array(rows, "<f8").tofile(out / "trace.bin")
    np.array(cases, "<f4").tofile(out / "policy.bin")
    fell = float(d.qpos[root_q + 2]) < 0.6
    meta = {"ticks": len(rows), "row": len(rows[0]), "legs": [[list(c), s] for c, s in legs_seq], "place_z": definition["place_z"], "settled": settled, "fell": fell, "inputs": L["lstm_inputs"], "outputs": n, "cases": len(cases), "sequential": True, "end": d.qpos[root_q:root_q + 3].round(3).tolist()}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"{definition['id']} on numpy: {meta['ticks']} ticks, fell {fell}, ended at {meta['end']}, pelvis {settled['pelvis_z']:.3f}, shoulders {settled['shoulder_z']:.3f}")
    if fell:
        raise SystemExit(f"{definition['id']} fell on the reference run")
    return meta


def cut_to_hulls(make) -> mujoco.MjModel:
    """Compile without visuals and with each collision mesh only its hull, from a function that makes a fresh spec. See export_assets.physics_scene."""
    first = make()
    first.compiler.discardvisual = True
    m0 = first.compile()
    s = make()
    s.compiler.discardvisual = True
    for mesh in s.meshes:
        i = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_MESH, mesh.name)
        if i < 0 or m0.mesh_graphadr[i] < 0:
            continue
        mesh.uservert = EA.hull_vertices(m0, i).flatten().tolist()
        mesh.file = ""
        mesh.scale = [1, 1, 1]
        mesh.maxhullvert = -1
    try:
        return s.compile()
    except ValueError as e:       # a model's own meshes can refuse this (H1's STL files, on face normals). They're small: leave them whole
        print(f"meshes left whole: {str(e).splitlines()[0]}")
        return m0


def layers_of(graph, order) -> tuple[bytes, list]:
    blob = b"".join(graph.init[k].astype("<f4").tobytes() for k in order)
    return blob, [list(graph.init[k].shape) for k in order if k.endswith("weight")]


def groot_definition() -> dict:
    motors = list(G1M.MOTORS)
    kp, kd, default = G1M.GROOT_KP.tolist(), G1M.GROOT_KD.tolist(), G1M.GROOT_DEFAULT.tolist()
    return {
        "id": "g1", "name": "Unitree G1", "height_m": 1.32,
        "balance": "simulated", "note": "Physics, with NVIDIA's GR00T balance and walking policies.",
        "motors": motors, "kp": kp, "kd": kd, "default_q": default,
        "arm_motors": [G1M.ARM_L, G1M.ARM_R], "arm_joint_names": ARM_NAMES,
        "arm_rest_left": [-0.4, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0], "arm_mirror": [1, -1, -1, 1, -1, 1, -1],
        "override_kp": G1M.OVERRIDE_KP, "override_kd": G1M.OVERRIDE_KD,
        "hand_joints": dex5.JOINTS, "hand_kp": G1M.HAND_KP, "hand_kd": G1M.HAND_KD, "hand_closed_left": dex5.CLOSED_L.tolist(), "hand_mirror_index": 1,
        "geometry": {"shoulder_z": 1.085, "shoulder_x": 0.0, "arm_m": 0.39, "forearm_m": 0.184, "pelvis_z": 0.793},
        "place_z": 0.79, "fell_z": 0.45, "stand_height": 0.74, "max_crouch": 0.16,
        "walk": {"forward": 1.0, "back": 0.4, "side": 0.3, "turn": 1.0},
        "locomotion": {"type": "groot", "balance": "policy_balance.bin", "walk": "policy_walk.bin", "cmd_lo": [-0.5, -0.3, -1.0], "cmd_hi": [1.0, 0.3, 1.0]},
        "ankle_pairs": [],
    }


def r1_definition(graph, cfg) -> dict:
    r = cfg["r1"]
    aidx = np.array(r["action_idx"], int)
    def_i, scale_i = np.array(r["default_joint_pos"], float), np.array(r["action_scale"], float)
    m = spec("r1").compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    upper = float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link")))
    fore = float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))
    pairs = []
    for (a, b), mm in R1M.ANKLE_PAIRS:
        pairs.append({"a": a, "b": b, "m": list(mm)})
    return {
        "id": "r1", "name": "Unitree R1", "height_m": 1.21,
        "balance": "simulated", "note": "Physics, with Unitree's own R1 arm-SDK walking policy (firmware 1.0.2.223).",
        "motors": list(R1M.MOTORS), "kp": (np.array(r["stiffness"], float)[aidx]).tolist(), "kd": (np.array(r["damping"], float)[aidx]).tolist(), "default_q": def_i[aidx].tolist(),
        "arm_motors": [R1M.ARM_L, R1M.ARM_R], "arm_joint_names": R1_ARM_NAMES,
        "arm_rest_left": def_i[aidx][R1M.ARM_L].tolist(), "arm_mirror": [1, -1, -1, 1, -1],
        "override_kp": R1M.OVERRIDE_KP, "override_kd": R1M.OVERRIDE_KD,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},      # filled in once it has stood
        "place_z": 0.0, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 0.5, "back": 0.4, "side": 0.4, "turn": 0.8},
        "locomotion": {"type": "mlp_816", "policy": "policy.bin", "layers": [list(graph.init[f"actor.{i}.weight"].shape) for i in (0, 2, 4, 6)], "memory": int(r["memory"]),
                       "action_idx": aidx.tolist(), "default_isaac": def_i.tolist(), "scale_isaac": scale_i.tolist(),
                       "control_dof": r["control"]["dof"], "control_act": r["control"]["act"], "cmd_scale": r["control"]["cmd_scale"]},
        "ankle_pairs": pairs,
    }


class Recording:
    """An ONNX session that remembers what it was asked."""

    def __init__(self, sess, every: int = 10):
        self.sess, self.every, self.n, self.cases = sess, every, 0, []

    def get_inputs(self):
        return self.sess.get_inputs()

    def run(self, names, feed):
        out = self.sess.run(names, feed)
        if self.n % self.every == 0:
            self.cases.append(np.concatenate([next(iter(feed.values())).astype("<f4").ravel(), out[0].astype("<f4").ravel()]))
        self.n += 1
        return out


def run_r1_reference(physics: mujoco.MjModel, out: Path) -> dict:
    """Standing, then walking, on Python's R1: the numbers the Swift has to reach, and the heights the mapping needs."""
    r = R1M.R1(physics, policy="816")
    r.net = Recording(r.net)
    d = mujoco.MjData(physics)
    r.place(d, 0, 0, 0)
    place_z = float(d.qpos[r.root_q + 2])
    mujoco.mj_forward(physics, d)
    dec = int(round(r.step_dt / physics.opt.timestep))
    rows = []
    legs = [((0, 0, 0), 4.0), ((0.4, 0, 0), 4.0), ((0, 0.25, 0), 2.0), ((0, 0, 0.6), 2.0), ((0.3, 0, 0.3), 3.0), ((0, 0, 0), 3.0)]
    settled = None
    for cmd, seconds in legs:
        r.cmd = np.array(cmd, float)
        for _ in range(int(seconds / r.step_dt)):
            r.policy_step(d)
            for _ in range(dec):
                r.apply_pd(d)
                mujoco.mj_step(physics, d)
            rows.append(np.concatenate([d.qpos[:r.root_q + 7], r.q(d)]))
        if settled is None:
            settled = {"pelvis_z": float(d.qpos[r.root_q + 2]),
                       "shoulder_z": float((d.xpos[physics.body("left_shoulder_pitch_link").id][2] + d.xpos[physics.body("right_shoulder_pitch_link").id][2]) / 2),
                       "shoulder_x": float((d.xpos[physics.body("left_shoulder_pitch_link").id][0] + d.xpos[physics.body("right_shoulder_pitch_link").id][0]) / 2 - d.qpos[r.root_q])}
    out.mkdir(parents=True, exist_ok=True)
    np.array(rows, "<f8").tofile(out / "trace.bin")
    np.array(r.net.cases, "<f4").tofile(out / "policy.bin")
    fell = float(d.qpos[r.root_q + 2]) < 0.3
    meta = {"ticks": len(rows), "row": len(rows[0]), "legs": [[list(c), s] for c, s in legs], "place_z": place_z, "settled": settled, "fell": fell,
            "inputs": 710, "outputs": 14, "cases": len(r.net.cases), "end": d.qpos[:3].round(3).tolist()}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"R1 on Python: {meta['ticks']} ticks, fell {fell}, ended at {meta['end']}, stands with pelvis {settled['pelvis_z']:.3f}, shoulders {settled['shoulder_z']:.3f}")
    if fell:
        raise SystemExit("the R1 fell on Python's own run: not a reference worth matching")
    return meta


def export(robot: str):
    out = OUT / robot
    out.mkdir(parents=True, exist_ok=True)

    def make() -> mujoco.MjSpec:
        s = spec(robot)
        add_floor(s)
        return s

    full, physics = make().compile(), cut_to_hulls(make)
    EA.check_same_physics(full, physics)
    mujoco.mj_saveModel(physics, str(out / "bare.mjb"))
    print(f"{robot}: bare.mjb {(out / 'bare.mjb').stat().st_size / 1e6:.1f} MB, nq {physics.nq}, {physics.ngeom} geoms, mass {physics.body_mass.sum():.1f} kg, dt {physics.opt.timestep}")
    if robot == "g1":
        definition = groot_definition()
        for name, file in (("policy_balance.bin", G1M.GROOT_FILES[0]), ("policy_walk.bin", G1M.GROOT_FILES[1])):
            g = onnx_lite.load(G1M.CACHE / "groot_wbc" / file)
            (out / name).write_bytes(b"".join(g.init[k].astype("<f4").tobytes() for k in GROOT_ORDER))
    elif robot == "r1":
        cfg, main, _ = R1M.load_pack("816")
        tmp = out / ".816.onnx"
        tmp.write_bytes(main)
        g = onnx_lite.load(tmp)
        tmp.unlink()
        blob = b"".join(g.init[f"actor.{i}.{k}"].astype("<f4").tobytes() for i in (0, 2, 4, 6) for k in ("weight", "bias"))
        (out / "policy.bin").write_bytes(blob)
        definition = r1_definition(g, cfg)
        ref = run_r1_reference(physics, PARITY / "robot_r1")
        s = ref["settled"]
        definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
        definition.update(place_z=ref["place_z"], fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"], max_crouch=0.0)
    elif robot in ("h1", "h1_2"):
        definition = h1_definition() if robot == "h1" else h1_2_definition()
        t = h1_policy(out, robot)
        ref = run_h1_reference(physics, definition, t, PARITY / f"robot_{robot}")
        s = ref["settled"]
        definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
        definition.update(fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"])
    blob, manifest = EA.render_assets(full)
    (out / "render.bin").write_bytes(blob)
    (out / "render.json").write_text(json.dumps(manifest))
    (out / "robot.json").write_text(json.dumps(definition, indent=1))
    print(f"{robot}: render {len(blob) / 1e6:.1f} MB, {manifest['triangles']} triangles; {sum(p.stat().st_size for p in out.iterdir()) / 1e6:.1f} MB in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robots", nargs="*", default=["g1", "r1", "h1", "h1_2"])
    args = ap.parse_args()
    for r in args.robots:
        export(r)


if __name__ == "__main__":
    main()
