"""Unitree R1 EDU (24 joints) with the G1's three-finger hands in MuJoCo, walked by Unitree's own R1 firmware policies.

Model: Unitree's `R1_C++.xml` (the EDU, as vendored in sim/mujoco-web/public/assets/models/r1). Its five placeholder
joints (waist pitch, wrist pitch/yaw: bodies parked at z = 20 m, nothing on the robot) are removed. The R1 EDU has
no hands in Unitree's model; the G1's hand (Menagerie `g1_with_hands.xml`: palm + thumb, middle, index fingers) is
fixed to the end of each `*_wrist_roll_link`, in a body named `*_wrist_yaw_link` so manip.py (grasp sites, cloth
pinch, tool welds) works unchanged. It has no wrist-yaw joint: the R1's only wrist joint is the roll.

Torques: motors with the ctrlrange of Unitree's `<motor>` lines (legs 88/139, ankles 50, waist roll 50 / yaw 88,
arms 25) and the PD law at the physics rate, as the browser sim does (sim/mujoco-web src/sim/fsm.ts); the joints'
`actuatorfrcrange` (60 / 33) is dropped so it does not clamp a second time. The ankles are PD'd as on the robot:
joint-space stiffness, motor-space damping (RobotSpec.ankle_pairs, BaseDriver.pairPD).

Policies: packs from ~/.cache/r1ai/policy-packs/r1-all (read straight from the zip; nothing is committed), run the
way sim/mujoco-web/src/core/drivers/r1_fw.ts R1AmpLocoDriver runs them (`obs_scheme: amp_loco`):

  frame (81 or 71) = gyro, projected gravity, command (3), q - default (24, Isaac order), dq (24, Isaac order),
                     last raw action (24, or 14 for 816); 10 frames oldest first, filled with the entry frame
  "811"  AmpLocomotion, the EDU's default walk (amp_locomotion/amp_locomotion; bench-matched in the browser sim).
         The command is read as sticks (command / max) and shaped like the firmware: dead zones, the low speed
         profile (0.9 m/s at full stick), slew limits; turn and run nets switch by the slewed command.
  "816"  ArmSdkLocomotion from firmware 1.0.2.223 (policy_32.5k): legs + waist only (14 actions), command =
         sticks x (0.5, 0.4, 0.8), no ramp; the arms are free for us. The shipping 1.0.2.154 forces 816's command
         to 0 (docs/community-firmware-and-sim.md); "816_154" is that net, fed a command anyway.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from g1 import G1_XML, HAND_EFFORT, HAND_JOINTS, HAND_KD, HAND_KP

REPO = Path(__file__).resolve().parents[2]
R1_XML = REPO / "sim/mujoco-web/public/assets/models/r1/R1_C++.xml"
PACKS = Path(os.environ.get("R1AI_POLICY_PACKS", Path.home() / ".cache/r1ai/policy-packs")) / "r1-all"
POLICIES = {
    "811": "amp_locomotion_amp_locomotion.zip",
    "811_40k": "amp_locomotion_811_main_policy_40k.zip",
    "816": "arm_sdk_locomotion_816_policy_32.5k.zip",
    "816_154": "arm_sdk_locomotion_816_arm_sdk.zip",
}

# the policy's dof order = motor order here (sim/mujoco-web src/robots/r1.ts JOINT_NAMES)
MOTORS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_roll", "waist_yaw",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll",
]
OVERRIDE_KP, OVERRIDE_KD = 80.0, 2.0   # arm joints under arm_override (apply_pd), as in g1.py
LEGS = list(range(0, 12))
WAIST = [12, 13]          # roll, yaw (the EDU has no waist pitch)
ARM_L = list(range(14, 19))
ARM_R = list(range(19, 24))
PLACEHOLDERS = ["waist_pitch", "left_wrist_pitch", "left_wrist_yaw", "right_wrist_pitch", "right_wrist_yaw"]
HAND_MOUNT = "{side}_wrist_yaw_link"     # the fixed hand body (no joint), named like the G1's for manip.py
HAND_MOUNT_X = 0.06                      # along the wrist roll link; its mesh ends at x = 0.143
# ankle pitch/roll -> the two ankle motors (joint = m . motor), sim/mujoco-web src/robots/r1.ts R1_ANKLE_PAIRS
ANKLE_PAIRS = [((4, 5), (-0.3663, 0.3658, 0.5716, 0.5710)), ((10, 11), (0.3663, -0.3658, 0.5716, 0.5710))]
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")


def r1_spec(hands: bool = True) -> mujoco.MjSpec:
    """The R1 EDU with G1 hands, torque motors; root body `pelvis`, like g1.g1_spec()."""
    spec = mujoco.MjSpec.from_file(str(R1_XML))
    spec.meshdir = str(R1_XML.parent / "meshes")
    limits = {}
    for a in list(spec.actuators):
        if a.target.replace("_joint", "") in MOTORS and a.ctrlrange[1] > 0:
            limits[a.target.replace("_joint", "")] = float(a.ctrlrange[1])
        spec.delete(a)
    for s in list(spec.sensors):
        if any(p in s.objname or p in s.name for p in PLACEHOLDERS):
            spec.delete(s)
    for p in PLACEHOLDERS:
        spec.delete(spec.body(p))
    for j in spec.joints:
        if j.name != "floating_base_joint":
            j.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE

    if not hands:
        for m in MOTORS:
            spec.add_actuator(name=m, target=m + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              ctrlrange=[-limits[m], limits[m]], ctrllimited=True)
        spec.option.timestep = 0.002
        return spec
    g1 = mujoco.MjSpec.from_file(str(G1_XML))
    # attach copies the child's keyframes, actuators and sensors too; the G1's position servos would bind to the
    # R1's joints of the same names (hips, knees...)
    for el in list(g1.keys) + list(g1.actuators) + list(g1.sensors):
        g1.delete(el)
    for mesh in list(g1.meshes):
        if "_hand_" not in mesh.name:     # attach copies every asset; the R1 has its own meshes of the same names
            g1.delete(mesh)
        else:
            mesh.file = str(G1_XML.parent / "assets" / mesh.file)
    for side in ("left", "right"):
        hand = g1.body(f"{side}_wrist_yaw_link")
        for j in list(hand.joints):
            g1.delete(j)                                   # fixed to the wrist roll link
        for g in list(hand.geoms):
            if g.meshname == f"{side}_wrist_yaw_link":     # the G1's wrist piece: the R1 has its own
                g1.delete(g)
    for side in ("left", "right"):
        frame = spec.body(f"{side}_wrist_roll_link").add_frame(pos=[HAND_MOUNT_X, 0, 0])
        frame.attach_body(g1.body(f"{side}_wrist_yaw_link"), "", "")
        for b in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"):
            spec.add_exclude(bodyname1=f"{side}_wrist_roll_link", bodyname2=f"{side}_hand_{b}_link")
    for m in MOTORS:
        lim = limits[m]
        spec.add_actuator(name=m, target=m + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-lim, lim],
                          ctrllimited=True)
    for side in ("left", "right"):
        for j in HAND_JOINTS:
            spec.add_actuator(name=f"{side}_hand_{j}", target=f"{side}_hand_{j}_joint",
                              trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-HAND_EFFORT, HAND_EFFORT],
                              ctrllimited=True)
    spec.option.timestep = 0.002
    return spec


def load_pack(name: str):
    """(config, main net bytes, {aux role: bytes}) from a pack zip."""
    with zipfile.ZipFile(PACKS / POLICIES.get(name, name)) as z:
        pack = json.loads(z.read("pack.json"))
        cfg = yaml.safe_load(io.BytesIO(z.read(pack.get("config", "config.yaml"))))
        main = z.read(pack["checkpoints"][0]["file"])
        aux = {role: z.read(p) for role, p in (pack.get("aux") or {}).items()}
    return cfg, main, aux


def _slew(n, p, up_pos, dn_pos, up_neg, dn_neg):
    """firmware slew (r1_fw.ts slewAxis): per sign of the previous value"""
    if p >= 0:
        d = n - p
        if d >= 0:
            if d > up_pos:
                n = p + up_pos
        elif d < -dn_pos:
            n = p - dn_pos
    if p <= 0:
        d = n - p
        if d >= 0:
            if d > dn_neg:
                n = p + dn_neg
        elif d < -up_neg:
            n = p - up_neg
    return n


def _in(v, ranges):
    return any(a <= v <= b for a, b in ranges)


class R1:
    """Joint addresses, the PD law and a Unitree R1 firmware policy for one R1 EDU in a compiled model.

    Same interface as g1.G1: cmd (vx, vy, wz in m/s, rad/s), arm_override {motor index: target}, hand_target,
    place(), policy_step(), apply_pd(), q(), dq(), base_pos(), yaw()."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "", policy: str = "816_154", feed_cmd: bool = True,
                 hand_joints: list[str] = HAND_JOINTS):
        self.m = model
        self.prefix = prefix
        self.policy = policy
        cfg, main, aux = load_pack(policy)
        r = cfg["r1"]
        self.r = r
        assert [n.replace("_joint", "") for n in r["joint_names"]] == MOTORS, "pack joint order differs"
        self.nd = 24
        self.aidx = np.array(r["action_idx"], dtype=int)           # dof d -> Isaac slot aidx[d]
        self.def_i = np.array(r["default_joint_pos"], dtype=np.float32)
        self.scale_i = np.array(r["action_scale"], dtype=np.float32)
        self.default = self.def_i[self.aidx].astype(float)         # motor (dof) order
        self.kp = np.array(r["stiffness"], dtype=float)[self.aidx]
        self.kd = np.array(r["damping"], dtype=float)[self.aidx]
        self.mem = int(r.get("memory", 10))
        self.c = r.get("cmd") or {}
        self.run_r, self.turn_r = r.get("run_model"), r.get("turn_model")
        self.raw_max = r.get("raw_max")
        self.ctrl = r.get("control")
        self.n_act = len(self.ctrl["act"]) if self.ctrl else self.nd
        self.cmd_scale = (self.ctrl or {}).get("cmd_scale")
        if self.ctrl and not self.cmd_scale and feed_cmd:
            self.cmd_scale = [0.5, 0.4, 0.8]      # 816 on the 1.0.2.154 core: command forced to 0; fed anyway
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.net = ort.InferenceSession(main, opts)
        self.aux = {k: ort.InferenceSession(v, opts) for k, v in aux.items()}
        self.step_dt = float(cfg["control"]["step_dt"])
        if self.cmd_scale:
            m = self.cmd_scale
            self.vel_max = np.array(m, dtype=float)
        elif self.raw_max:
            self.vel_max = np.array(self.raw_max, dtype=float)
        elif self.ctrl:
            self.vel_max = np.zeros(3)
        else:
            self.vel_max = np.array([self.c["low"], self.c["vy"], self.c["pure_wz"]])
        self.high = False

        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + n)  # noqa: E731
        aid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n)  # noqa: E731
        self.qadr = np.array([model.jnt_qposadr[jid(n + "_joint")] for n in MOTORS])
        self.vadr = np.array([model.jnt_dofadr[jid(n + "_joint")] for n in MOTORS])
        self.act = np.array([aid(n) for n in MOTORS])
        self.lim = model.actuator_ctrlrange[self.act, 1].copy()
        self.hand = {}
        for side in ("left", "right") if jid("left_hand_thumb_0_joint") >= 0 else ():
            names = [f"{side}_hand_{j}" for j in hand_joints]
            self.hand[side] = (np.array([model.jnt_qposadr[jid(n + "_joint")] for n in names]),
                               np.array([model.jnt_dofadr[jid(n + "_joint")] for n in names]),
                               np.array([aid(n) for n in names]))
        root = jid("floating_base_joint")
        self.root_q = model.jnt_qposadr[root]
        self.root_v = model.jnt_dofadr[root]
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + "pelvis")
        self.feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + b) for b in FOOT_BODIES]
        self.pairs = []
        for (a, b), mm in ANKLE_PAIRS:
            det = mm[0] * mm[3] - mm[1] * mm[2]
            self.pairs.append((a, b, mm, (mm[3] / det, -mm[1] / det, -mm[2] / det, mm[0] / det)))
        self.hand_target = {"left": np.zeros(len(hand_joints)), "right": np.zeros(len(hand_joints))}
        self.target = self.default.copy()
        self.arm_override: dict[int, float] = {}
        # for manip.ArmIK: arms and waist (roll, yaw), and how far the waist may turn under an arm override
        self.arms = {"left": ARM_L, "right": ARM_R}
        self.waist = list(WAIST)
        self.waist_lo = [-0.05, -0.15]
        self.waist_hi = [0.05, 0.15]
        self.cmd = np.zeros(3)
        self.fw_cmd = np.zeros(3, dtype=np.float32)    # the command the net sees (after the firmware's shaping)
        self.model_name = "default"
        self.last = np.zeros(self.n_act, dtype=np.float32)
        self.hist: list[np.ndarray] = []
        self.reset_policy = True

    # ---- state ------------------------------------------------------------------------------------------------
    def q(self, d):
        return d.qpos[self.qadr]

    def dq(self, d):
        return d.qvel[self.vadr]

    def base_quat(self, d):
        return d.qpos[self.root_q + 3:self.root_q + 7]

    def base_pos(self, d):
        return d.qpos[self.root_q:self.root_q + 3]

    def yaw(self, d):
        w, x, y, z = self.base_quat(d)
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def place(self, d, x: float, y: float, yaw: float):
        """Stand the robot at (x, y) facing yaw at the policy's default pose, feet 2 cm above the floor (the
        browser sim's seat())."""
        d.qpos[self.root_q:self.root_q + 3] = [x, y, 1.0]
        d.qpos[self.root_q + 3:self.root_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[self.qadr] = self.default
        d.qvel[self.root_v:self.root_v + 6] = 0
        d.qvel[self.vadr] = 0
        mujoco.mj_kinematics(self.m, d)
        zmin = min(self._geom_min_z(d, g) for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in self.feet
                   and self.m.geom_contype[g])
        d.qpos[self.root_q + 2] += 0.02 - zmin
        mujoco.mj_kinematics(self.m, d)
        self.target = self.default.copy()
        self.reset_policy = True

    def _geom_min_z(self, d, g):
        c = self.m.geom_aabb[g, :3]
        h = self.m.geom_aabb[g, 3:]
        R = d.geom_xmat[g].reshape(3, 3)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
        return float((d.geom_xpos[g] + corners @ R.T)[:, 2].min())

    # ---- policy -----------------------------------------------------------------------------------------------
    def _frame(self, d) -> np.ndarray:
        quat = self.base_quat(d)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        grav = rot.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        gyro = d.qvel[self.root_v + 3:self.root_v + 6]
        f = np.zeros(9 + 2 * self.nd + self.n_act, dtype=np.float32)
        f[0:3] = gyro
        f[3:6] = grav
        f[6:9] = self.fw_cmd
        q, dq = self.q(d), self.dq(d)
        f[9 + self.aidx] = q - self.def_i[self.aidx]
        f[9 + self.nd + self.aidx] = dq
        f[9 + 2 * self.nd:] = self.last
        return f

    def _raw_cmd(self, ly, lx, rx):
        """r1_fw.ts rawCmd (sub_404418): sticks -> command, the low or high speed profile"""
        c = self.c
        f32 = np.float32
        vmax = c["high"] if self.high else c["low"]
        vx, vy = float(f32(ly * vmax)), float(f32(-lx * c["vy"]))
        vx = 0.0 if abs(vx) < 0.05 else vx
        vy = 0.0 if abs(vy) < 0.05 else vy
        if vx < 0:
            vx = float(f32(c["rev"] * ly)) if vx <= -0.3 else 0.0
        vlim = c["rev"] if vx < 0 else vmax
        if abs(vy) <= float(f32(c["lat_ratio"] * c["vy"])):
            if vlim > 1e-6 and abs(vx) > float(f32(c["lon_ratio"] * vlim)):
                vy = 0.0
        else:
            vx = 0.0
        wl = c["loco_wz"] if (abs(vx) > 1e-4 or abs(vy) > 1e-4) else c["pure_wz"]
        wz = float(f32(-rx * wl))
        wz = 0.0 if abs(wz) < 0.05 else wz
        return [vx, vy, wz]

    def _shape_cmd(self):
        cmd = np.where(np.isfinite(self.cmd), self.cmd, 0.0)
        if self.ctrl or self.raw_max:
            m = self.vel_max
            if not m.any():
                return np.zeros(3, dtype=np.float32)     # 816 on the shipping core: command 0
            return (np.clip(cmd / m, -1, 1) * m).astype(np.float32)
        c = self.c
        vmax = c["high"] if self.high else c["low"]
        ly = float(np.clip(cmd[0] / vmax, -1, 1))
        lx = float(np.clip(-cmd[1] / c["vy"], -1, 1))
        rx = float(np.clip(-cmd[2] / c["pure_wz"], -1, 1))
        raw, p = self._raw_cmd(ly, lx, rx), self.fw_cmd
        n = [_slew(raw[0], p[0], c["fwd_up"], c["fwd_down"], c["rev_up"], c["rev_down"]),
             _slew(raw[1], p[1], c["vy_up"], c["vy_down"], c["vy_up"], c["vy_down"]),
             _slew(raw[2], p[2], c["yaw_up"], c["yaw_down"], c["yaw_up"], c["yaw_down"])]
        wl = c["loco_wz"] if (abs(n[0]) > 1e-4 or abs(n[1]) > 1e-4) else c["pure_wz"]
        n[2] = float(np.clip(n[2], -wl, wl))
        return np.array(n, dtype=np.float32)

    def policy_step(self, d):
        if self.reset_policy:
            self.fw_cmd = np.zeros(3, dtype=np.float32)
            self.last = np.zeros(self.n_act, dtype=np.float32)
            self.model_name = "default"
            f0 = self._frame(d)
            self.hist = [f0] * self.mem
            self.reset_policy = False
        self.fw_cmd = self._shape_cmd()
        sess = self.net
        if not (self.ctrl or self.raw_max):
            sel = lambda rr: rr is not None and all(_in(float(v), rr[k]) for v, k in zip(self.fw_cmd, ("vx", "vy", "wz")))  # noqa: E731
            self.model_name = "turn" if sel(self.turn_r) and "turn" in self.aux else \
                "run" if sel(self.run_r) and "run" in self.aux else "default"
            sess = self.aux.get(self.model_name, self.net)
        f = self._frame(d)
        self.hist = (self.hist + [f])[-self.mem:]
        obs = np.concatenate(self.hist)[None].astype(np.float32)
        a = sess.run(None, {sess.get_inputs()[0].name: obs})[0][0]
        self.last = a[:self.n_act].astype(np.float32)
        tgt = self.default.copy()
        if self.ctrl:
            for k, (dof, i) in enumerate(zip(self.ctrl["dof"], self.ctrl["act"])):
                tgt[dof] = self.def_i[i] + self.last[k] * self.scale_i[i]
        else:
            tgt = (self.def_i[self.aidx] + self.last[self.aidx] * self.scale_i[self.aidx]).astype(float)
        self.target = tgt

    # ---- motors -----------------------------------------------------------------------------------------------
    def apply_pd(self, d):
        tgt = self.target.copy()
        for i, v in self.arm_override.items():
            tgt[i] = v
        q, dq = self.q(d), self.dq(d)
        kp, kd = self.kp.copy(), self.kd.copy()
        ff = np.zeros(len(tgt))
        arms = np.array([i for i in self.arm_override if i in ARM_L or i in ARM_R], dtype=int)
        if len(arms):
            # arm-SDK style gains plus gravity feed-forward on overridden arm joints, as g1.py does: the pack's own
            # arm gains (kp 15-31) sag under the arm and the G1 hand's weight and the hand stops 10 cm short
            kp[arms], kd[arms] = OVERRIDE_KP, OVERRIDE_KD
            ff[arms] = d.qfrc_bias[self.vadr[arms]]
        tau = kp * (tgt - q) - kd * dq + ff
        for a, b, mm, mi in self.pairs:
            # joint-space stiffness, motor-space damping (BaseDriver.pairPD)
            kd_a = self.kd[a] * mm[0] * mm[0] + self.kd[b] * mm[2] * mm[2]       # left to right, as Humanoid.applyPD in avp/native: kd * (m * m) rounds differently
            kd_b = self.kd[a] * mm[1] * mm[1] + self.kd[b] * mm[3] * mm[3]
            da = mi[0] * dq[a] + mi[1] * dq[b]
            db = mi[2] * dq[a] + mi[3] * dq[b]
            ta, tb = kd_a * da, kd_b * db
            tau[a] = self.kp[a] * (tgt[a] - q[a]) - (mi[0] * ta + mi[2] * tb)
            tau[b] = self.kp[b] * (tgt[b] - q[b]) - (mi[1] * ta + mi[3] * tb)
        d.ctrl[self.act] = np.clip(tau, -self.lim, self.lim)
        for side, (qa, va, aa) in self.hand.items():
            d.ctrl[aa] = HAND_KP * (self.hand_target[side] - d.qpos[qa]) - HAND_KD * d.qvel[va]
