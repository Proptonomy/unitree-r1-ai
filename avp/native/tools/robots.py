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
import robots_more as RM  # noqa: E402

OUT = ROOT / "avp/native/G1Assets/robots"
PARITY = Path.home() / ".cache/r1ai/avp_native/parity"
GROOT_ORDER = EA.policy_order()
ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
R1_ARM_NAMES = ARM_NAMES[:5]


def add_floor(spec: mujoco.MjSpec):
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], rgba=[0.32, 0.34, 0.36, 1], condim=3, friction=[1.0, 0.005, 0.0001])


def add_grasp_sites(spec: mujoco.MjSpec, robot: str = "g1"):
    """Where a pinch closes, in the wrist_yaw_link frame: between the thumb and the first two fingers (dex5.GRASP), or in the fist of a robot without fingers."""
    for side in ("left", "right"):
        # the T1's forearm runs along its hand link's y, ours past the wrist; the rest along x
        pos = dex5.GRASP[side].tolist() if robot == "g1" else [0, 0.07 if side == "left" else -0.07, 0] if robot == "t1" else [0, 0, 0] if robot in ("x1", "bhl") else [0.07, 0, 0]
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


R1_SHELL, R1_DARK = [0.66, 0.67, 0.69, 1], [0.09, 0.09, 0.10, 1]
R1_DARK_BODIES = ("hip_roll", "ankle_pitch", "ankle_roll", "shoulder_roll", "waist_roll", "wrist_roll")


def r1_air_spec() -> mujoco.MjSpec:
    """The R1 AIR as Unitree describes it (r1_air.xml: R1_AIR.urdf, BSD-3): 20 joints, no waist and no wrists, its own mass, meshes and motor limits.
    The EDU's walking policy reads and drives a waist and wrist rolls the AIR hasn't got: they're here as joints on weightless bodies that carry nothing, so the policy sees
    them and nothing it does with them moves the robot. The hand is fixed at the end of the forearm, as on the AIR."""
    path = R1M.R1_XML.parent / "r1_air.xml"
    s = mujoco.MjSpec.from_file(str(path))
    s.meshdir = str(path.parent / "meshes")
    limits = {a.target.replace("_joint", ""): float(a.ctrlrange[1]) for a in s.actuators}
    for a in list(s.actuators):
        s.delete(a)
    edu = mujoco.MjSpec.from_file(str(R1M.R1_XML))
    edu_limits = {a.target.replace("_joint", ""): float(a.ctrlrange[1]) for a in edu.actuators if a.ctrlrange[1] > 0}
    edu_range = {j.name.replace("_joint", ""): list(j.range) for j in edu.joints}
    for j in s.joints:
        if j.name != "floating_base_joint":
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    light = dict(mass=1e-3, inertia=[1e-6, 1e-6, 1e-6])
    roll = s.body("pelvis").add_body(name="waist_roll_link", **light)
    roll.add_joint(name="waist_roll_joint", axis=[1, 0, 0], range=edu_range["waist_roll"])
    roll.add_body(name="waist_yaw_link", **light).add_joint(name="waist_yaw_joint", axis=[0, 0, 1], range=edu_range["waist_yaw"])
    probe = mujoco.MjSpec.from_file(str(path))       # measured on a copy: a spec once compiled keeps its files' faces, and a hull cut then fails on them
    probe.meshdir = s.meshdir
    m = probe.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for side in ("left", "right"):
        elbow = s.body(f"{side}_elbow_link")
        # the fist: the far end of the forearm mesh, in the elbow's frame
        b = m.body(f"{side}_elbow_link").id
        ends = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                w = (d.geom_xmat[g].reshape(3, 3) @ v.T).T + d.geom_xpos[g]
                ends.append((d.xmat[b].reshape(3, 3).T @ (w - d.xpos[b]).T).T)
        loc = np.concatenate(ends)
        tip = loc[loc[:, 0] > loc[:, 0].max() - 0.06].mean(0)
        elbow.add_body(name=f"{side}_wrist_roll_link", pos=[tip[0] - 0.08, tip[1], tip[2]], **light).add_joint(name=f"{side}_wrist_roll_joint", axis=[1, 0, 0], range=edu_range[f"{side}_wrist_roll"])
        elbow.add_body(name=f"{side}_wrist_yaw_link", pos=[tip[0] - 0.08, tip[1], tip[2]], **light)
    for name in R1M.MOTORS:
        lim = edu_limits[name] if os.environ.get("R1_AIR_EDU_LIMITS") else limits.get(name) or edu_limits[name]     # the env: for comparison only
        s.add_actuator(name=name, target=name + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-lim, lim], ctrllimited=True)
    s.option.timestep = 0.002
    return s


AIR_PACK = "locomotion_armsdk_831_legs_new.zip"      # the AIR's 831 net from firmware 1.0.2.223: legs only, walks with the arms free (docs/community-firmware-and-sim.md)
AIR_OWN_PACK = "locomotion_20dofs_locomotion_20dofs.zip"     # 830, the AIR's own walk on firmware 1.0.2.154: what the real robot runs, arms included


def air_pack(name: str) -> tuple[dict, bytes, dict]:
    """(config, onnx bytes, actor tensors as float32) of one of the AIR's firmware packs."""
    cfg, main, _ = R1M.load_pack(name)
    tmp = OUT / f".{os.getpid()}.onnx"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(main)
    g = onnx_lite.load(tmp)
    tmp.unlink()
    return cfg, main, {k: v.astype(np.float32) for k, v in g.init.items()}


def gait_blob(t: dict) -> bytes:
    return b"".join(t[f"actor.{i}.{k}"].astype("<f4").tobytes() for i in (0, 2, 4, 6) for k in ("weight", "bias"))


def r1_gait_spec(cfg: dict, t: dict, policy: str) -> dict:
    """One firmware gait pack as a locomotion: sim/mujoco-web's R1GaitDriver's numbers, mapped onto the model's motors (the EDU's names; waist and wrist roll weightless)."""
    r = cfg["r1"]
    motors = list(R1M.MOTORS)
    motor_of = [motors.index(n.replace("_joint", "")) for n in r["joint_names"]]
    return {"type": "r1_gait", "policy": policy, "layers": [list(t[f"actor.{i}.weight"].shape) for i in (0, 2, 4, 6)], "memory": int(r["memory"]),
            "obs_idx": r.get("obs_joint_idx", r["action_joint_idx"]), "gait_act_idx": r["action_joint_idx"], "policy_motor": motor_of,       # R1GaitDriver: perm = obs_joint_idx ?? action_joint_idx
            "default_policy": list(map(float, r["default_dof_pos"])),
            "action_scale": float(r["action_scale"]), "vel_range": list(map(float, r["vel_range"])), "vx_limit": float(r["default_vx_forward_limit"]),
            "coupling": float(r["angular_coupling_strength"]), "deadband": float(r.get("joystick_deadband", 0.08)), "acc": list(map(float, r.get("acc", [0.03, 0.06, 0.03, 0.06, 0.05, 0.13])))}


def r1_air_gait_definition(own: tuple[dict, dict], arms: tuple[dict, dict]) -> dict:
    """The AIR on two of its firmware's nets: its own 830 walk (`locomotion`), and while a person's arms are copied the legs-only 831 (`locomotion_arms`), which leaves the arms free.
    830 is what the real robot runs and stands still; 831 creeps forward on a zero command (about 0.15 m/s, any friction). Gains are the packs' own, the same in both."""
    (cfg, t), (cfg_a, t_a) = own, arms
    r, ra = cfg["r1"], cfg_a["r1"]
    assert list(r["kp"]) == list(ra["kp"]) and list(r["kd"]) == list(ra["kd"]) and r["joint_names"] == ra["joint_names"], "830 and 831 gains differ: one kp/kd won't do"
    motors = list(R1M.MOTORS)
    motor_of = [motors.index(n.replace("_joint", "")) for n in r["joint_names"]]
    R1_ARM_JOINTS = {motors[i] for i in R1M.ARM_L + R1M.ARM_R}
    kp, kd, default, rest = [20.0] * len(motors), [1.0] * len(motors), [0.0] * len(motors), [0.0] * len(motors)     # the weightless joints: held, they carry nothing
    for p, mi in enumerate(motor_of):
        kp[mi], kd[mi], default[mi], rest[mi] = float(r["kp"][p]), float(r["kd"][p]), float(r["default_dof_pos"][p]), float(ra["default_dof_pos"][p])
    m = spec("r1_air").compile()
    d = mujoco.MjData(m)
    d.qpos[0:3] = 0         # the model's own qpos0 has the pelvis at 0.735
    d.qpos[3] = 1
    for n, q in zip(motors, default):
        d.qpos[m.jnt_qposadr[m.joint(n + "_joint").id]] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    feet = [m.body(n).id for n in R1M.FOOT_BODIES]
    low = min(d.geom_xpos[g][2] - m.geom_rbound[g] for g in range(m.ngeom) if m.geom_bodyid[g] in feet and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)
    for n, q in zip(motors, rest):      # the arms measured as they're copied
        if n in R1_ARM_JOINTS:
            d.qpos[m.jnt_qposadr[m.joint(n + "_joint").id]] = q
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    upper = float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link")))
    fore = float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))
    arm_motors = [R1M.ARM_L[:4], R1M.ARM_R[:4]]
    return {
        "id": "r1_air", "name": "Unitree R1 AIR", "height_m": 1.23, "balance": "simulated",
        "note": "The R1's simpler version, 1.2 m tall, no waist. Copying your arms uses a different walking program that creeps forward while standing.",
        "motors": motors, "kp": kp, "kd": kd, "default_q": default,
        # the arms' rest for copying them is 831's, the net that runs while they're copied
        "arm_motors": arm_motors, "arm_joint_names": R1_ARM_NAMES[:4], "arm_rest_left": [rest[i] for i in arm_motors[0]], "arm_mirror": [1, -1, -1, 1],
        "override_kp": R1M.OVERRIDE_KP, "override_kd": R1M.OVERRIDE_KD,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},
        "place_z": round(float(-low) + 0.003, 4), "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 0.6, "back": 0.4, "side": 0.4, "turn": 0.8},
        "locomotion": r1_gait_spec(cfg, t, "policy.bin"),
        "locomotion_arms": r1_gait_spec(cfg_a, t_a, "policy_arms.bin"),
        "ankle_pairs": [{"a": a, "b": b, "m": list(mm)} for (a, b), mm in R1M.ANKLE_PAIRS],
    }


def run_r1_gait_reference(physics: mujoco.MjModel, definition: dict, t: dict, out: Path) -> dict:
    """numpy, as R1GaitLocomotion and Humanoid.applyPD do it: what Swift has to match."""
    L = definition["locomotion"]
    motors = definition["motors"]
    d = mujoco.MjData(physics)
    jid = lambda n: mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")      # noqa: E731
    qa = np.array([physics.jnt_qposadr[jid(n)] for n in motors])
    va = np.array([physics.jnt_dofadr[jid(n)] for n in motors])
    act = np.array([mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in motors])
    root_q = physics.jnt_qposadr[mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")]
    root_v = physics.jnt_dofadr[mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")]
    default, kp, kd = np.array(definition["default_q"]), np.array(definition["kp"]), np.array(definition["kd"])
    d.qpos[root_q:root_q + 3] = [0, 0, definition["place_z"]]
    d.qpos[root_q + 3] = 1
    d.qpos[qa] = default
    mujoco.mj_forward(physics, d)
    perm, aidx, motor_of, dp = L["obs_idx"], L["gait_act_idx"], L["policy_motor"], np.array(L["default_policy"])
    nd, na, mem = len(perm), len(aidx), L["memory"]
    vr, vxl, coup, dbd, acc = L["vel_range"], L["vx_limit"], L["coupling"], L["deadband"], L["acc"]
    keys = [0, 2, 4, 6]

    def net(x):
        y = x.astype(np.float32)
        for i, k in enumerate(keys):
            y = t[f"actor.{k}.weight"] @ y + t[f"actor.{k}.bias"]
            if i < 3:
                y = np.where(y > 0, y, np.exp(y) - 1).astype(np.float32)      # as MLP.run in Swift: expf - 1, not expm1, or the two part by 1e-8 at once and chaos grows it
        return y

    pairs = []
    for p in definition["ankle_pairs"]:
        mm = p["m"]
        det = mm[0] * mm[3] - mm[1] * mm[2]
        pairs.append((p["a"], p["b"], mm, [mm[3] / det, -mm[1] / det, -mm[2] / det, mm[0] / det]))
    cmd = np.zeros(3)

    def command(want):
        m = [vxl, max(abs(vr[2]), abs(vr[3])), max(abs(vr[4]), abs(vr[5]))]
        db = lambda v: v if abs(v) >= dbd else 0.0     # noqa: E731
        sx, sy, sw = (db(min(max(w / mm, -1), 1)) for w, mm in zip(want, m))
        vx = vxl * sx if sx >= 0 else abs(sx) * vr[0]
        vy = vr[3] * sy if sy >= 0 else abs(sy) * vr[2]
        k = 1 - coup * min(np.hypot(vx, vy) / np.hypot(vxl, vr[3]), 1)
        wz = sw * vr[5] * k if sw >= 0 else abs(sw) * vr[4] * k

        def ramp(n, o, up, dn):
            lim = up if abs(n) > abs(o) else dn
            dd = n - o
            return o + (max(dd, -lim) if dd <= 0 else min(dd, lim))
        return np.array([ramp(vx, cmd[0], acc[0], acc[1]), ramp(vy, cmd[1], acc[2], acc[3]), ramp(wz, cmd[2], acc[4], acc[5])])

    last = np.zeros(na, np.float32)

    def frame():
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.qpos[root_q + 3:root_q + 7])
        f = np.zeros(9 + 2 * nd + na, np.float32)
        f[0:3] = d.qvel[root_v + 3:root_v + 6]
        f[3:6] = -R[6:9]
        f[6:9] = cmd
        for k, p in enumerate(perm):
            mi = motor_of[p]
            f[9 + k] = d.qpos[qa[mi]] - dp[p]
            f[9 + nd + k] = d.qvel[va[mi]]
        f[9 + 2 * nd:] = last
        return f

    hist = [frame()] * mem
    legs_seq = [((0, 0, 0), 4.0), ((0.4, 0, 0), 4.0), ((0, 0.25, 0), 2.0), ((0, 0, 0.6), 2.0), ((0.3, 0, 0.3), 3.0), ((0, 0, 0), 3.0)]
    rows, cases, settled = [], [], None
    for want, seconds in legs_seq:
        for _ in range(int(seconds / 0.02)):
            cmd = command(want)
            f = frame()
            hist = hist[1:] + [f]
            obs = np.concatenate(hist)
            raw = net(obs)
            cases.append(np.concatenate([obs, raw]))
            last = raw[:na].astype(np.float32)
            target = default.copy()
            for p in range(nd):
                target[motor_of[p]] = dp[p]
            for k, p in enumerate(aidx):
                target[motor_of[p]] = dp[p] + float(last[k]) * L["action_scale"]
            for _ in range(10):
                ctrl = kp * (target - d.qpos[qa]) - kd * d.qvel[va]
                for a, b, mm, mi in pairs:
                    kda = kd[a] * mm[0] * mm[0] + kd[b] * mm[2] * mm[2]       # Humanoid.applyPD's order, left to right: kd * (m * m) rounds differently
                    kdb = kd[a] * mm[1] * mm[1] + kd[b] * mm[3] * mm[3]
                    dqa, dqb = d.qvel[va[a]], d.qvel[va[b]]
                    ta, tb = kda * (mi[0] * dqa + mi[1] * dqb), kdb * (mi[2] * dqa + mi[3] * dqb)
                    ctrl[a] = kp[a] * (target[a] - d.qpos[qa[a]]) - (mi[0] * ta + mi[2] * tb)
                    ctrl[b] = kp[b] * (target[b] - d.qpos[qa[b]]) - (mi[1] * ta + mi[3] * tb)
                d.ctrl[act] = ctrl
                mujoco.mj_step(physics, d)
            rows.append(np.concatenate([d.qpos[root_q:root_q + 7], d.qpos[qa]]))
        if settled is None:
            settled = {"pelvis_z": float(d.qpos[root_q + 2]), "shoulder_z": float((d.xpos[physics.body("left_shoulder_pitch_link").id][2] + d.xpos[physics.body("right_shoulder_pitch_link").id][2]) / 2),
                       "shoulder_x": float((d.xpos[physics.body("left_shoulder_pitch_link").id][0] + d.xpos[physics.body("right_shoulder_pitch_link").id][0]) / 2 - d.qpos[root_q])}
    out.mkdir(parents=True, exist_ok=True)
    np.array(rows, "<f8").tofile(out / "trace.bin")
    np.array(cases[::10], "<f4").tofile(out / "policy.bin")
    fell = float(d.qpos[root_q + 2]) < 0.4
    meta = {"ticks": len(rows), "row": len(rows[0]), "legs": [[list(c), s] for c, s in legs_seq], "place_z": definition["place_z"], "settled": settled, "fell": fell,
            "inputs": int(t["actor.0.weight"].shape[1]), "outputs": int(t["actor.6.weight"].shape[0]), "cases": len(cases[::10]), "end": d.qpos[root_q:root_q + 3].round(3).tolist()}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"r1_air on {L['policy']}, numpy: {meta['ticks']} ticks, fell {fell}, ended at {meta['end']}, pelvis {settled['pelvis_z']:.3f}, shoulders {settled['shoulder_z']:.3f}")
    if fell:
        raise SystemExit(f"the AIR fell on {L['policy']}'s reference run")
    return meta


FEET = ("left_ankle_roll_link", "right_ankle_roll_link", "left_ankle_link", "right_ankle_link")


def apply_foot_timeconst(m: mujoco.MjModel, tc: float | None):
    """WorldSim.setFootContact, here: the soles' contact time constant, winning the pair's mix. The app sets it at runtime from robot.json's
    foot_timeconst, so a reference run has to as well, or Swift and numpy differ from the first contact."""
    if not tc:
        return
    for name in FEET:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            continue
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b:
                m.geom_solref[g, 0] = tc
                m.geom_solmix[g] = 1000


def r1_finish(s: mujoco.MjSpec):
    """The model comes in one flat blue-grey with its ankle rods painted red and blue to tell them apart. Retail R1 AIRs ship in a grey base finish; dark joints, feet and fists are a judgement from
    the G1's look until someone holds this against the real one. Only colours: nothing here is physics."""
    for b in s.bodies:
        dark = any(n in b.name for n in R1_DARK_BODIES)
        for g in b.geoms:
            rod = list(g.rgba)[:3] in ([1, 0, 0], [0, 0, 1]) or "ankle_" in g.meshname and b.name.endswith("knee_link")
            g.material = ""
            g.rgba = R1_DARK if dark or rod else R1_SHELL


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
        r1_finish(s)
    elif robot == "r1_air":
        s = r1_air_spec()
        r1_finish(s)
    elif robot == "h1":
        s = h1_spec()
    elif robot == "h1_2":
        s = h1_2_spec()
    elif robot == "t1":
        s = t1_spec()
    elif robot == "x1":
        s = RM.x1_spec()
    elif robot == "bhl":
        import robots_bhl
        s = robots_bhl.bhl_spec()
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


# Booster's T1, in the order of booster_gym's deploy/configs/T1.yaml: head, arms, waist, then the legs its policy drives.
T1_JOINTS = ["AAHead_yaw", "Head_pitch", "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw", "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw", "Waist",
             "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll", "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll"]
T1_ARMS = ["shoulder_pitch", "shoulder_roll", "elbow_pitch", "elbow_yaw"]


def t1_motor(j: str) -> str:
    return j.lower().replace("aahead", "head")


def t1_spec() -> mujoco.MjSpec:
    """Menagerie's T1 (Apache-2.0), torque motors at Booster's limits, named as the rest are named."""
    import yaml
    cfg = yaml.safe_load((G1M.CACHE / "booster_gym/deploy/configs/T1.yaml").read_text())
    folder = G1M.CACHE / "mujoco_menagerie/booster_t1"
    s = mujoco.MjSpec.from_file(str(folder / "t1.xml"))
    s.meshdir = str(folder / "assets")
    for k in list(s.keys):
        s.delete(k)
    for a in list(s.actuators):
        s.delete(a)
    renames = {"Trunk": "pelvis", "AL1": "left_shoulder_pitch_link", "AL2": "left_shoulder_roll_link", "AL3": "left_elbow_link", "AR1": "right_shoulder_pitch_link", "AR2": "right_shoulder_roll_link", "AR3": "right_elbow_link",
               "left_foot_link": "left_ankle_roll_link", "right_foot_link": "right_ankle_roll_link"}
    for b in s.bodies:
        if b.name in renames:
            b.name = renames[b.name]
    for j in s.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            j.name = "floating_base_joint"
        elif j.name:
            j.name = t1_motor(j.name) + "_joint"
    for j, lim in zip(T1_JOINTS, cfg["common"]["torque_limit"]):
        m = t1_motor(j)
        s.add_actuator(name=m, target=m + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-lim, lim], ctrllimited=True)
    for side in ("left", "right"):
        hand = s.body(f"{side}_hand_link")
        hand.add_body(name=f"{side}_wrist_yaw_link", pos=[0, 0.1 if side == "left" else -0.1, 0], mass=0.001, inertia=[1e-6, 1e-6, 1e-6])
    s.option.timestep = 0.002
    return s


def t1_definition() -> dict:
    import yaml
    cfg = yaml.safe_load((G1M.CACHE / "booster_gym/deploy/configs/T1.yaml").read_text())
    m = spec("t1").compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    upper = float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link")))
    fore = float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))
    c = cfg["common"]
    return {
        "id": "t1", "name": "Booster T1", "height_m": 1.18, "balance": "simulated",
        "note": "Booster Robotics' T1, 1.2 m tall. The steadiest on its feet while it copies your arms, but a push most of the others shrug off knocks it over.",
        "motors": [t1_motor(j) for j in T1_JOINTS], "kp": list(map(float, c["stiffness"])), "kd": list(map(float, c["damping"])), "default_q": list(map(float, c["default_qpos"])),
        "arm_motors": [[2, 3, 4, 5], [6, 7, 8, 9]], "arm_joint_names": T1_ARMS,
        "arm_rest_left": list(map(float, c["default_qpos"][2:6])), "arm_mirror": [1, -1, 1, -1],
        "override_kp": 50.0, "override_kd": 2.0,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},
        "place_z": 0.72, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 0.8, "back": 0.4, "side": 0.3, "turn": 0.8},
        "foot_timeconst": 0.005,        # g1sim-check walk: slid 4.7% of the way instead of 11.7%
        # four arm joints can't turn the hand as a person's turns: at the G1's IK weights the hand's turn and the rest pose held its wrist about 0.30 m out
        # whatever was asked (ArmIK). Position only: g1sim-check world, chores held 0 of 37 -> 18 of 37, median pinch gap 44 -> 12 cm
        "ik_rot_w": 0.0, "ik_posture_w": 0.0,
        "locomotion": {"type": "mlp_gait", "policy": "policy.bin", "layers": [[256, 47], [128, 256], [128, 128], [12, 128]], "first_leg": 11, "legs": 12, "gait_frequency": float(cfg["policy"]["gait_frequency"]),
                       "dof_vel_scale": float(cfg["policy"]["normalization"]["dof_vel"]), "action_scale": float(cfg["policy"]["control"]["action_scale"]), "cmd_lo": [-0.8, -0.5, -1.0], "cmd_hi": [1.0, 0.5, 1.0]},
        "ankle_pairs": [],
    }


def run_t1_reference(physics: mujoco.MjModel, definition: dict, t: dict, out: Path) -> dict:
    """The numpy network on the T1, policy first, then the substeps, as Humanoid does: what Swift has to match. booster_gym's deploy/utils/policy.py."""
    def grav(q):
        w, x, y, z = q
        return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])
    keys = [0, 2, 4, 6]

    def net(x):
        y = x
        for i, k in enumerate(keys):
            y = t[f"{k}.weight"] @ y + t[f"{k}.bias"]
            if i < len(keys) - 1:
                y = np.where(y > 0, y, np.exp(y) - 1)
        return y
    L = definition["locomotion"]
    motors = definition["motors"]
    d = mujoco.MjData(physics)
    jid = lambda n: mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")      # noqa: E731
    qa = np.array([physics.jnt_qposadr[jid(n)] for n in motors])
    va = np.array([physics.jnt_dofadr[jid(n)] for n in motors])
    act = np.array([mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in motors])
    root_q = physics.jnt_qposadr[mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")]
    default, kp, kd = np.array(definition["default_q"]), np.array(definition["kp"]), np.array(definition["kd"])
    d.qpos[root_q:root_q + 3] = [0, 0, definition["place_z"]]
    d.qpos[root_q + 3] = 1
    d.qpos[qa] = default
    mujoco.mj_forward(physics, d)
    first = L["first_leg"]
    action = np.zeros(L["legs"], np.float32)
    smooth = np.zeros(3)
    target = default.copy()
    now = 0.0
    legs_seq = [((0, 0, 0), 4.0), ((0.4, 0, 0), 4.0), ((0, 0.2, 0), 2.0), ((0, 0, 0.6), 2.0), ((0.3, 0, 0.3), 3.0), ((0, 0, 0), 3.0)]
    rows, cases, settled = [], [], None
    for cmd, seconds in legs_seq:
        for _ in range(int(seconds / 0.02)):
            smooth = smooth + np.clip(np.array(cmd) - smooth, -0.02, 0.02)
            freq = 0.0 if np.linalg.norm(smooth) < 1e-5 else L["gait_frequency"]
            process = np.fmod(now * freq, 1.0)
            on = 1.0 if freq > 1e-8 else 0.0
            obs = np.zeros(47, np.float32)
            obs[0:3] = grav(d.qpos[root_q + 3:root_q + 7])
            obs[3:6] = d.qvel[3:6]
            obs[6:9] = smooth * on
            obs[9] = np.cos(2 * np.pi * process) * on
            obs[10] = np.sin(2 * np.pi * process) * on
            obs[11:23] = (d.qpos[qa] - default)[first:]
            obs[23:35] = d.qvel[va][first:] * L["dof_vel_scale"]
            obs[35:47] = action
            raw = net(obs)
            cases.append(np.concatenate([obs, raw.astype(np.float32)]))
            action = np.clip(raw, -1, 1).astype(np.float32)
            target = default.copy()
            target[first:] += action.astype(np.float64) * L["action_scale"]
            for _ in range(10):
                d.ctrl[act] = kp * (target - d.qpos[qa]) - kd * d.qvel[va]
                mujoco.mj_step(physics, d)
            now += 0.02
            rows.append(np.concatenate([d.qpos[root_q:root_q + 7], d.qpos[qa]]))
        if settled is None:
            settled = {"pelvis_z": float(d.qpos[root_q + 2]), "shoulder_z": float((d.xpos[physics.body("left_shoulder_pitch_link").id][2] + d.xpos[physics.body("right_shoulder_pitch_link").id][2]) / 2),
                       "shoulder_x": float((d.xpos[physics.body("left_shoulder_pitch_link").id][0] + d.xpos[physics.body("right_shoulder_pitch_link").id][0]) / 2 - d.qpos[root_q])}
    out.mkdir(parents=True, exist_ok=True)
    np.array(rows, "<f8").tofile(out / "trace.bin")
    np.array(cases[::10], "<f4").tofile(out / "policy.bin")
    fell = float(d.qpos[root_q + 2]) < 0.4
    meta = {"ticks": len(rows), "row": len(rows[0]), "legs": [[list(c), s] for c, s in legs_seq], "place_z": definition["place_z"], "settled": settled, "fell": fell, "inputs": 47, "outputs": 12, "cases": len(cases[::10]), "end": d.qpos[root_q:root_q + 3].round(3).tolist()}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"t1 on numpy: {meta['ticks']} ticks, fell {fell}, ended at {meta['end']}, pelvis {settled['pelvis_z']:.3f}, shoulders {settled['shoulder_z']:.3f}")
    if fell:
        raise SystemExit("t1 fell on the reference run")
    return meta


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
        "note": "The H1's newer version, 1.8 m tall, with wrists and five-fingered hands. Like the H1, it keeps stepping on the spot even when it isn't going anywhere.",
        "motors": motors, "kp": list(map(float, cfg["kps"])) + [300.0] + [80.0] * (2 * n), "kd": list(map(float, cfg["kds"])) + [6.0] + [2.0] * (2 * n), "default_q": list(map(float, cfg["default_angles"])) + [0.0] * (1 + 2 * n),
        "arm_motors": [list(range(legs + 1, legs + 1 + n)), list(range(legs + 1 + n, legs + 1 + 2 * n))], "arm_joint_names": H12_ARMS,
        "arm_rest_left": [-0.4, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0], "arm_mirror": [1, -1, -1, 1, -1, 1, -1],
        "override_kp": 80.0, "override_kd": 2.0,
        "hand_joints": H12_FINGERS, "hand_kp": 2.0, "hand_kd": 0.05, "hand_closed_left": H12_FIST, "hand_mirror_index": -1,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},
        "place_z": 1.03, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 1.0, "back": 0.5, "side": 0.5, "turn": 0.8},
        "foot_timeconst": 0.005,        # g1sim-check walk: H1 slid 6.3% instead of 14.2%, H1-2 6.9% instead of 17.1%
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
        "note": "Unitree's full-size H1, 1.8 m tall, with simple arms and no hands. It copies your arms fine but never stands still: it keeps stepping on the spot.",
        "motors": H1_LEGS + [f"{side}_{n}" for side in ("left", "right") for n in H1_ARMS],
        "kp": list(map(float, cfg["kps"])) + [80.0] * (2 * arm_count), "kd": list(map(float, cfg["kds"])) + [2.0] * (2 * arm_count), "default_q": list(map(float, cfg["default_angles"])) + [0.0] * (2 * arm_count),
        "arm_motors": [list(range(legs, legs + arm_count)), list(range(legs + arm_count, legs + 2 * arm_count))], "arm_joint_names": H1_ARMS,
        "arm_rest_left": [-0.4, 0.2, 0.0, 0.6], "arm_mirror": [1, -1, -1, 1],
        "override_kp": 80.0, "override_kd": 2.0,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},      # filled in once it has stood
        "place_z": 1.03, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 1.0, "back": 0.5, "side": 0.5, "turn": 0.8},
        "foot_timeconst": 0.005,        # g1sim-check walk: H1 slid 6.3% instead of 14.2%, H1-2 6.9% instead of 17.1%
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
    """Compile without visuals and with each collision mesh only its hull, from a function that makes a fresh spec. See export_assets.physics_scene.
    A mesh that refuses (some STL files, on their face normals) stays whole; the rest are still cut."""
    first = make()
    first.compiler.discardvisual = True
    m0 = first.compile()

    def cut(skip: set[str]):
        s = make()
        s.compiler.discardvisual = True
        names = []
        for mesh in s.meshes:
            i = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_MESH, mesh.name)
            if i < 0 or m0.mesh_graphadr[i] < 0 or mesh.name in skip:
                continue
            mesh.uservert = EA.hull_vertices(m0, i).flatten().tolist()
            mesh.file = ""
            mesh.scale = [1, 1, 1]
            mesh.maxhullvert = -1
            names.append(mesh.name)
        return s, names

    s, names = cut(set())
    try:
        return s.compile()
    except ValueError as e:
        print(f"cutting all meshes to hulls failed ({str(e).splitlines()[0]}): one at a time")
    whole = set()
    for n in names:
        s, _ = cut(whole | (set(names) - {n}))
        try:
            s.compile()
        except ValueError:
            whole.add(n)
    print(f"meshes left whole: {sorted(whole)}")
    return cut(whole)[0].compile()


def layers_of(graph, order) -> tuple[bytes, list]:
    blob = b"".join(graph.init[k].astype("<f4").tobytes() for k in order)
    return blob, [list(graph.init[k].shape) for k in order if k.endswith("weight")]


def groot_definition() -> dict:
    motors = list(G1M.MOTORS)
    kp, kd, default = G1M.GROOT_KP.tolist(), G1M.GROOT_KD.tolist(), G1M.GROOT_DEFAULT.tolist()
    return {
        "id": "g1", "name": "Unitree G1", "height_m": 1.32,
        "balance": "simulated", "note": "Unitree's G1, 1.3 m tall, with five-fingered hands. It copies your arms and stays up through harder pushes than any other robot here.",
        "motors": motors, "kp": kp, "kd": kd, "default_q": default,
        "arm_motors": [G1M.ARM_L, G1M.ARM_R], "arm_joint_names": ARM_NAMES,
        "arm_rest_left": [-0.4, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0], "arm_mirror": [1, -1, -1, 1, -1, 1, -1],
        "override_kp": G1M.OVERRIDE_KP, "override_kd": G1M.OVERRIDE_KD,
        "hand_joints": dex5.JOINTS, "hand_kp": G1M.HAND_KP, "hand_kd": G1M.HAND_KD, "hand_closed_left": dex5.CLOSED_L.tolist(), "hand_mirror_index": 1,
        "geometry": {"shoulder_z": 1.085, "shoulder_x": 0.0, "arm_m": 0.39, "forearm_m": 0.184, "pelvis_z": 0.793},
        "foot_timeconst": 0.005,        # stiffer soles: slid 4.5% of the distance walked instead of 10.9% (g1sim-check walk), no more falls; not in Python's G1
        "place_z": 0.79, "fell_z": 0.45, "stand_height": 0.74, "max_crouch": 0.16,
        "walk": {"forward": 1.0, "back": 0.4, "side": 0.3, "turn": 1.0},
        "locomotion": {"type": "groot", "balance": "policy_balance.bin", "walk": "policy_walk.bin", "cmd_lo": [-0.5, -0.3, -1.0], "cmd_hi": [1.0, 0.3, 1.0]},
        "ankle_pairs": [],
    }


def r1_definition(graph, cfg, robot: str = "r1") -> dict:
    r = cfg["r1"]
    aidx = np.array(r["action_idx"], int)
    def_i, scale_i = np.array(r["default_joint_pos"], float), np.array(r["action_scale"], float)
    m = spec(robot).compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    upper = float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link")))
    fore = float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))
    air = robot == "r1_air"
    arms = [R1M.ARM_L[:4], R1M.ARM_R[:4]] if air else [R1M.ARM_L, R1M.ARM_R]
    pairs = []
    for (a, b), mm in R1M.ANKLE_PAIRS:
        pairs.append({"a": a, "b": b, "m": list(mm)})
    return {
        "id": robot, "name": "Unitree R1 AIR" if air else "Unitree R1 EDU", "height_m": 1.23 if air else 1.21, "balance": "simulated",
        "note": ("The R1's simpler version, 1.2 m tall: no waist and fixed hands. It walks the R1 EDU's way with the missing waist held still, so it falls more often "
                 "walking and turning fast.") if air else "Unitree's R1, 1.2 m tall, here with a turning waist and wrists. Steady while it copies your arms and takes a firm push, but it walks slowly.",
        "motors": list(R1M.MOTORS), "kp": (np.array(r["stiffness"], float)[aidx]).tolist(), "kd": (np.array(r["damping"], float)[aidx]).tolist(), "default_q": def_i[aidx].tolist(),
        "arm_motors": arms, "arm_joint_names": R1_ARM_NAMES[:len(arms[0])],
        "arm_rest_left": def_i[aidx][arms[0]].tolist(), "arm_mirror": [1, -1, -1, 1, -1][:len(arms[0])],
        "override_kp": R1M.OVERRIDE_KP, "override_kd": R1M.OVERRIDE_KD,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},      # filled in once it has stood
        "place_z": 0.0, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 0.5, "back": 0.4, "side": 0.4, "turn": 0.8},
        "locomotion": {"type": "mlp_816", "policy": "policy.bin", "layers": [list(graph.init[f"actor.{i}.weight"].shape) for i in (0, 2, 4, 6)], "memory": int(r["memory"]),
                       "action_idx": aidx.tolist(), "default_isaac": def_i.tolist(), "scale_isaac": scale_i.tolist(),
                       "control_dof": r["control"]["dof"], "control_act": r["control"]["act"], "cmd_scale": r["control"]["cmd_scale"]},
        "ankle_pairs": pairs,
        # stiffer soles: slid 4.4% of the way instead of 11.9%. Not the AIR: on the EDU's policy it fell more with them (12 of 60 random people, 6 without)
        **({} if air else {"foot_timeconst": 0.005}),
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
    elif robot == "r1_air":
        cfg, _, t = air_pack(AIR_OWN_PACK)
        cfg_a, _, t_a = air_pack(AIR_PACK)
        (out / "policy.bin").write_bytes(gait_blob(t))
        (out / "policy_arms.bin").write_bytes(gait_blob(t_a))
        definition = r1_air_gait_definition((cfg, t), (cfg_a, t_a))
        run_r1_gait_reference(physics, definition, t, PARITY / "robot_r1_air")
        # 831 from the same start, as `g1sim-check robot <assets> r1_air --arms` runs it; the arm mapping's geometry is its stance, the net under copied arms
        ref = run_r1_gait_reference(physics, {**definition, "locomotion": definition["locomotion_arms"]}, t_a, PARITY / "robot_r1_air_arms")
        s = ref["settled"]
        definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
        definition.update(fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"])
    elif robot == "r1":
        cfg, main, _ = R1M.load_pack("816")
        tmp = out / ".816.onnx"
        tmp.write_bytes(main)
        g = onnx_lite.load(tmp)
        tmp.unlink()
        blob = b"".join(g.init[f"actor.{i}.{k}"].astype("<f4").tobytes() for i in (0, 2, 4, 6) for k in ("weight", "bias"))
        (out / "policy.bin").write_bytes(blob)
        definition = r1_definition(g, cfg, robot)
        apply_foot_timeconst(physics, definition.get("foot_timeconst"))
        ref = run_r1_reference(physics, PARITY / f"robot_{robot}")
        s = ref["settled"]
        definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
        definition.update(place_z=ref["place_z"], fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"], max_crouch=0.0)
    elif robot == "t1":
        definition = t1_definition()
        t = RG.read_tensors(G1M.CACHE / "booster_gym/deploy/models/T1.pt")
        (out / "policy.bin").write_bytes(b"".join(t[f"{k}.{w}"].astype("<f4").tobytes() for k in (0, 2, 4, 6) for w in ("weight", "bias")))
        apply_foot_timeconst(physics, definition.get("foot_timeconst"))
        ref = run_t1_reference(physics, definition, t, PARITY / "robot_t1")
        s = ref["settled"]
        definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
        definition.update(fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"])
    elif robot in ("h1", "h1_2"):
        definition = h1_definition() if robot == "h1" else h1_2_definition()
        t = h1_policy(out, robot)
        apply_foot_timeconst(physics, definition.get("foot_timeconst"))
        ref = run_h1_reference(physics, definition, t, PARITY / f"robot_{robot}")
        s = ref["settled"]
        definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
        definition.update(fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"])
    elif robot in ("x1", "bhl"):
        if robot == "bhl":
            import robots_bhl  # noqa: F401  (adds its pieces to robots_more)
        definition = RM.export_more(robot, physics, full, out, PARITY)
    blob, manifest = EA.render_assets(full, fine=True if robot == "r1_air" else RM.FINE.get(robot, False))
    (out / "render.bin").write_bytes(blob)
    (out / "render.json").write_text(json.dumps(manifest))
    (out / "robot.json").write_text(json.dumps(definition, indent=1))
    print(f"{robot}: render {len(blob) / 1e6:.1f} MB, {manifest['triangles']} triangles; {sum(p.stat().st_size for p in out.iterdir()) / 1e6:.1f} MB in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robots", nargs="*", default=["g1", "r1", "r1_air", "h1", "h1_2", "t1", "x1", "bhl"])
    args = ap.parse_args()
    for r in args.robots:
        export(r)


if __name__ == "__main__":
    main()
