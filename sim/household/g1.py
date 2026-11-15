"""Unitree G1 (29 joints + three-finger hands) in MuJoCo, walked by Unitree's own velocity policy.

Model: DeepMind Menagerie's `unitree_g1/g1_with_hands.xml` (a cleaned copy of Unitree's g1_29dof_rev_1_0, BSD-3).
Its position actuators are replaced by torque motors with Unitree's limits, and the PD law runs here at the physics
rate, the way Unitree's motor drivers (and unitree_mujoco's SDK bridge) do: tau = kp (q* - q) - kd dq.

Policy: unitree_rl_lab `deploy/robots/g1_29dof/config/policy/velocity/v0` (Apache-2.0), run exactly as Unitree's C++
deploy code runs it (include/isaaclab/manager/*.h, State_RLBase.cpp):

  obs (480) = 6 terms, each the last 5 frames oldest first (per-term history, not per-frame):
      base angular velocity (pelvis, body frame) x 0.2, projected gravity, command (vx, vy, wz),
      q - default, dq x 0.05, last action           -- all in the policy's (Isaac Lab) joint order
  target   = default + 0.25 action, sent to motor joint_ids_map[i]
  kp, kd   = deploy.yaml stiffness / damping, in the motor (SDK) order

Assets come from ~/.cache/r1ai/household (fetch.sh); nothing from Unitree is committed.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

CACHE = Path(os.environ.get("R1AI_HOUSEHOLD_CACHE", Path.home() / ".cache/r1ai/household"))
G1_XML = CACHE / "mujoco_menagerie/unitree_g1/g1_with_hands.xml"
POLICY_DIR = CACHE / "unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0"

# motor (SDK) order, the order of rt/lowcmd motor_cmd[0..28] on the G1
MOTORS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
ARM_L = list(range(15, 22))
ARM_R = list(range(22, 29))
HAND_JOINTS = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
# Unitree's effort limits (unitree_mujoco g1_29dof.xml, unitree_rl_lab UNITREE_G1_29DOF_CFG)
EFFORT = {"hip_pitch": 88, "hip_yaw": 88, "hip_roll": 139, "knee": 139, "ankle_pitch": 50, "ankle_roll": 50,
          "waist_yaw": 88, "waist_roll": 50, "waist_pitch": 50, "shoulder_pitch": 25, "shoulder_roll": 25,
          "shoulder_yaw": 25, "elbow": 25, "wrist_roll": 25, "wrist_pitch": 5, "wrist_yaw": 5}
TURN_CMD_MAX = 1.0
OVERRIDE_KP, OVERRIDE_KD = 80.0, 2.0   # arm joints under arm_override (apply_pd)

# The balance/walk controller under the arms: "unitree" (Unitree's velocity policy, which must not see arms it did not
# command: masked) or "groot" (NVIDIA's GR00T-WholeBodyControl lower-body policies, Balance and Walk, as LeRobot runs
# them on the G1: trained with the upper body moving freely, it sees the real arms and balances them; it commands the
# 12 leg joints and the waist; the arms are ours). R1AI_G1_POLICY picks it.
POLICY_KIND = os.environ.get("R1AI_G1_POLICY", "unitree")
GROOT_REPO = "https://huggingface.co/nepyope/GR00T-WholeBodyControl_g1/resolve/main/"
GROOT_FILES = ("GR00T-WholeBodyControl-Balance.onnx", "GR00T-WholeBodyControl-Walk.onnx")
GROOT_DEFAULT = np.zeros(29)
GROOT_DEFAULT[[0, 6]], GROOT_DEFAULT[[3, 9]], GROOT_DEFAULT[[4, 10]] = -0.1, 0.3, -0.2   # hip pitch, knee, ankle
# per joint (motor order) kp, kd: LeRobot g1_embodiments._DEFAULT_GAINS_BY_JOINT
# R1AI_ARM_GAIN: scale the arm-override gains (OVERRIDE_KP / OVERRIDE_KD, kp 80 / kd 2). The torques stay clipped to each
# motor's effort limit (ctrlrange), so a stiffer arm is still a real G1 arm; at 1.0 an outstretched arm dragged the
# 0.9 kg pillow 1-4 cm per 10 cm commanded (2026-11-07)
ARM_GAIN = float(os.environ.get("R1AI_ARM_GAIN", "1.0"))
GROOT_KP = np.array([150, 150, 150, 300, 40, 40] * 2 + [250, 250, 250] + [50, 50, 80, 80, 40, 40, 40] * 2, float)
GROOT_KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5, 5, 5] + [3, 3, 3, 3, 1.5, 1.5, 1.5] * 2, float)


def groot_policies():
    """The two ONNX policies, fetched once into the asset cache."""
    import urllib.request
    d = CACHE / "groot_wbc"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for f in GROOT_FILES:
        if not (d / f).exists():
            # whole or not at all: runs started side by side read each other's half-written file (InvalidProtobuf,
            # 9 of 12 runs on a fresh machine)
            tmp = d / f"{f}.{os.getpid()}.tmp"
            urllib.request.urlretrieve(GROOT_REPO + f, tmp)
            os.replace(tmp, d / f)
        out.append(d / f)
    return out
HAND_EFFORT = 2.45   # Dex3-1 finger joints
HAND_KP, HAND_KD = 2.0, 0.05
# hand poses (left hand; the right mirrors thumb_0/thumb_1 and the fingers' signs)
HAND_OPEN = np.zeros(7)
HAND_CLOSED_L = np.array([0.0, 0.6, 1.2, -1.2, -1.4, -1.2, -1.4])


def effort(motor: str) -> float:
    for k, v in EFFORT.items():
        if motor.endswith(k):
            return float(v)
    raise KeyError(motor)


def g1_spec() -> mujoco.MjSpec:
    """The G1 with hands, torque motors in place of Menagerie's position servos."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    for a in list(spec.actuators):
        spec.delete(a)
    for m in MOTORS:
        lim = effort(m)
        spec.add_actuator(name=m, target=m + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          ctrlrange=[-lim, lim], ctrllimited=True)
    for side in ("left", "right"):
        for j in HAND_JOINTS:
            spec.add_actuator(name=f"{side}_hand_{j}", target=f"{side}_hand_{j}_joint",
                              trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-HAND_EFFORT, HAND_EFFORT],
                              ctrllimited=True)
    return spec


class G1:
    """Joint addresses, the PD law, and Unitree's velocity policy for one G1 in a compiled model."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "", hand_joints: list[str] = HAND_JOINTS):
        """hand_joints: the hands' joints (`<side>_hand_<name>_joint`), hand_target's order: the Dex3's, or
        dex5.JOINTS for the five-finger hands."""
        self.m = model
        self.prefix = prefix
        cfg = yaml.safe_load((POLICY_DIR / "params/deploy.yaml").read_text())
        self.cfg = cfg
        self.ids_map = np.array(cfg["joint_ids_map"], dtype=int)           # policy i -> motor ids_map[i]
        self.kp = np.array(cfg["stiffness"], dtype=float)                   # motor order
        self.kd = np.array(cfg["damping"], dtype=float)
        self.default_pol = np.array(cfg["default_joint_pos"], dtype=float)  # policy order
        self.default = np.zeros(29)
        self.default[self.ids_map] = self.default_pol                       # motor order
        act = cfg["actions"]["JointPositionAction"]
        self.scale = np.array(act["scale"], dtype=float)
        self.offset = np.array(act["offset"], dtype=float)
        r = cfg["commands"]["base_velocity"]["ranges"]
        self.cmd_lo = np.array([r["lin_vel_x"][0], r["lin_vel_y"][0], r["ang_vel_z"][0]])
        self.cmd_hi = np.array([r["lin_vel_x"][1], r["lin_vel_y"][1], r["ang_vel_z"][1]])
        # deploy.yaml clips the turn command to +-0.2 rad/s, where this network hardly turns (0.018 rad/s measured);
        # it turns from about 0.5 up: 0.8 with a slow forward creep gives 0.24 rad/s and 0.1 m of drift in 3 s
        self.cmd_lo[2], self.cmd_hi[2] = -TURN_CMD_MAX, TURN_CMD_MAX
        self.obs_cfg = cfg["observations"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1   # a tiny net: threads only fight the other workers
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC   # avoids macOS PyTorch/ORT FusedGemm symbol clash
        self.sess = ort.InferenceSession(str(POLICY_DIR / "exported/policy.onnx"), so)
        self.step_dt = float(cfg["step_dt"])

        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + n)  # noqa: E731
        aid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + n)  # noqa: E731
        self.qadr = np.array([model.jnt_qposadr[jid(n + "_joint")] for n in MOTORS])
        self.vadr = np.array([model.jnt_dofadr[jid(n + "_joint")] for n in MOTORS])
        self.act = np.array([aid(n) for n in MOTORS])
        self.hand = {}
        for side in ("left", "right"):
            names = [f"{side}_hand_{j}" for j in hand_joints]
            self.hand[side] = (np.array([model.jnt_qposadr[jid(n + "_joint")] for n in names]),
                               np.array([model.jnt_dofadr[jid(n + "_joint")] for n in names]),
                               np.array([aid(n) for n in names]))
        root = jid("floating_base_joint")
        self.root_q = model.jnt_qposadr[root]
        self.root_v = model.jnt_dofadr[root]
        self.pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + "pelvis")
        self.hand_target = {"left": np.zeros(len(hand_joints)), "right": np.zeros(len(hand_joints))}
        self.target = self.default.copy()
        self.arm_override: dict[int, float] = {}   # motor index -> target, applied over the policy (arm-SDK style)
        self.cmd = np.zeros(3)
        self.mask_override = True
        # for manip.ArmIK: which motors are the arms and the waist, and how far the waist may bend under an arm
        # override (a 0.5 rad forward bend with the arms out tipped the G1 onto the bed: strip_bed)
        self.arms = {"left": ARM_L, "right": ARM_R}
        self.waist = [12, 13, 14]                  # yaw, roll, pitch
        # (yaw, roll, pitch). At pitch 0.25 and yaw 0.15 a reach across the bed tipped the standing G1 to a 10-16 deg
        # body tilt before it stepped, and it fell when the step began (measured, loop sheet trials)
        self.waist_lo = [-0.1, -0.05, -0.05]
        self.waist_hi = [0.1, 0.05, 0.15]
        self.policy_target = self.default.copy()
        self.reset_policy = True
        self.last_action = np.zeros(29)
        self.hist: dict[str, list[np.ndarray]] = {}
        self.kind = POLICY_KIND
        if self.kind == "groot":
            bal, walk = groot_policies()
            self.g_bal, self.g_walk = ort.InferenceSession(str(bal), so), ort.InferenceSession(str(walk), so)
            self.kp, self.kd = GROOT_KP.copy(), GROOT_KD.copy()
            self.default = GROOT_DEFAULT.copy()
            self.target = self.default.copy()
            self.policy_target = self.default.copy()
            self.g_action = np.zeros(15)
            self.g_hist: list[np.ndarray] = []
            self.g_height = 0.74
            self.g_rpy = np.zeros(3)      # torso roll, pitch, yaw command (LeRobot sends zeros)
            self.mask_override = False             # it was trained with the arms moving: it sees them as they are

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
        """Stand the robot at (x, y) facing yaw, joints at the policy's default pose."""
        d.qpos[self.root_q:self.root_q + 3] = [x, y, 0.79]
        d.qpos[self.root_q + 3:self.root_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[self.qadr] = self.default
        d.qvel[self.root_v:self.root_v + 6] = 0
        d.qvel[self.vadr] = 0
        self.target = self.default.copy()
        self.reset_policy = True

    # ---- policy -----------------------------------------------------------------------------------------------
    def _terms(self, d) -> dict[str, np.ndarray]:
        quat = self.base_quat(d)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        rot = rot.reshape(3, 3)
        ang_b = d.qvel[self.root_v + 3:self.root_v + 6]          # free joint: angular velocity in the body frame
        grav_b = rot.T @ np.array([0.0, 0.0, -1.0])
        q, dq = self.q(d).copy(), self.dq(d).copy()
        if self.arm_override and self.mask_override:
            # The policy commands all 29 joints and sees them all; arm positions it never commanded are outside what
            # it was trained on and it starts stepping (measured: 0.4 m of drift while an arm reached). So it is shown
            # its own targets for the overridden joints; the arms' real weight still reaches it through the body.
            ov = np.array(sorted(self.arm_override))
            q[ov] = self.policy_target[ov]
            dq[ov] = 0.0
        q_pol = q[self.ids_map]
        dq_pol = dq[self.ids_map]
        cmd = np.clip(self.cmd, self.cmd_lo, self.cmd_hi)
        return {"base_ang_vel": ang_b, "projected_gravity": grav_b, "velocity_commands": cmd,
                "joint_pos_rel": q_pol - self.default_pol, "joint_vel_rel": dq_pol, "last_action": self.last_action}

    def _groot_step(self, d):
        """One 50 Hz step of GR00T's lower-body policy, as LeRobot's GrootLocomotionController builds it: per frame
        command x (2, 2, 0.25), base height, torso orientation command, gyro x 0.25, gravity in the body frame, all 29
        joints (q - default, dq x 0.05) and its last 15 actions; six frames, oldest first."""
        quat = self.base_quat(d)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        grav = rot.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        ang = d.qvel[self.root_v + 3:self.root_v + 6]
        cmd = np.clip(self.cmd, self.cmd_lo, self.cmd_hi)
        o = np.concatenate([cmd * [2.0, 2.0, 0.25], [self.g_height], self.g_rpy, ang * 0.25, grav,
                            self.q(d) - GROOT_DEFAULT, self.dq(d) * 0.05, self.g_action]).astype(np.float32)
        if self.reset_policy or not self.g_hist:
            self.g_hist = [np.zeros(86, np.float32)] * 5 + [o]
        else:
            self.g_hist = (self.g_hist + [o])[-6:]
        self.reset_policy = False
        sess = self.g_bal if np.linalg.norm(cmd) < 0.05 else self.g_walk
        x = np.concatenate(self.g_hist)[None]
        self.g_action = sess.run(None, {sess.get_inputs()[0].name: x})[0].squeeze().astype(np.float64)
        self.target = GROOT_DEFAULT.copy()
        self.target[:15] = GROOT_DEFAULT[:15] + self.g_action * 0.25
        self.policy_target = self.target.copy()

    def policy_step(self, d):
        if self.kind == "groot":
            return self._groot_step(d)
        terms = self._terms(d)
        obs = []
        for name, tc in self.obs_cfg.items():
            v = np.asarray(terms[name], dtype=np.float64)
            if tc.get("clip"):
                v = np.clip(v, tc["clip"][0], tc["clip"][1])
            if tc.get("scale") is not None:
                v = v * np.asarray(tc["scale"])
            n = int(tc.get("history_length", 1))
            h = self.hist.get(name)
            if self.reset_policy or h is None:
                h = [v] * n
            else:
                h = (h + [v])[-n:]
            self.hist[name] = h
            obs.extend(np.concatenate(h))
        self.reset_policy = False
        x = np.asarray(obs, dtype=np.float32)[None]
        a = self.sess.run(None, {"obs": x})[0][0].astype(np.float64)
        self.last_action = a
        tgt_pol = a * self.scale + self.offset
        self.target = np.zeros(29)
        self.target[self.ids_map] = tgt_pol
        self.policy_target = self.target.copy()

    # ---- motors -----------------------------------------------------------------------------------------------
    def apply_pd(self, d):
        tgt = self.target.copy()
        kp, kd = self.kp.copy(), self.kd.copy()
        ff = np.zeros(29)
        if self.arm_override:
            # GR00T commands the waist itself: our waist requests are left out under it (the arms are ours)
            ov = np.array(sorted(i for i in self.arm_override if not (self.kind == "groot" and i < 15)))
        if self.arm_override and len(ov):
            tgt[ov] = [self.arm_override[i] for i in ov]
            # arm-SDK style: Unitree's G1 arm examples use kp 60, kd 1.5 plus a feed-forward torque; the policy's
            # own arm gains (kp 40, kd 10) sag 0.2-0.4 rad under gravity (measured in wipe_counter). Gravity and
            # Coriolis for those joints come from the model, as a robot-side controller would compute them.
            arms = ov[ov >= 15]
            kp[arms], kd[arms] = OVERRIDE_KP * ARM_GAIN, OVERRIDE_KD * ARM_GAIN
            ff[arms] = d.qfrc_bias[self.vadr[arms]]
        tau = kp * (tgt - self.q(d)) - kd * self.dq(d) + ff
        d.ctrl[self.act] = tau        # clipped to the effort limit by ctrlrange
        for side, (qa, va, aa) in self.hand.items():
            d.ctrl[aa] = HAND_KP * (self.hand_target[side] - d.qpos[qa]) - HAND_KD * d.qvel[va]


def hand_pose(side: str, closed: float) -> np.ndarray:
    """0 = open, 1 = closed pinch. Right hand: thumb_0 and the fingers flip sign."""
    p = closed * HAND_CLOSED_L
    if side == "right":
        p = p * np.array([-1, -1, -1, -1, -1, -1, -1])
    return p
