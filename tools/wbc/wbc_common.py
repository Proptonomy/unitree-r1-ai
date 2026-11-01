"""What the policy sees and does, shared by the MJX training env, play.py and a future on-robot runner.

No jax import here: functions take the array module (numpy or jax.numpy) as `xp`, so the training env and
the plain-MuJoCo / robot side build the exact same observation.

Policy, 50 Hz. Physics and PD, 500 Hz.

Action (12): leg joint position offsets, target = STAND_Q[:12] + ACTION_SCALE * action, clipped to the
soft joint range. The actions are unbounded (Gaussian policy, like legged_gym / HOMIE), so the policy can
reach the deep crouch (knee +1.4 rad from the standing pose) with a 0.5 rad/unit scale.

Policy observation (OBS_SIZE = 68), all from rt/lowstate + the operator's commands:
  gyro (3)                      pelvis IMU angular velocity, rad/s, IMU frame (sim: qvel[3:6])
  gravity (3)                   gravity direction in the IMU frame from the IMU quaternion (sim: qpos[3:7])
  q - STAND_Q (20)              legs then arms, URDF order (DDS slots 0-11, 15-18, 22-25)
  dq (20)
  last action (12)
  command (5)                   vx, vy (m/s, body frame), yaw rate (rad/s), pelvis height (m), lean (rad)
  gait clock (4)                cos(phase_l), cos(phase_r), sin(phase_l), sin(phase_r); both phases = pi
                                when standing (velocity command near zero)
  stand flag (1)                1.0 when the velocity command is near zero
No base linear velocity: the robot has no reliable one (the critic gets it).
"""

from __future__ import annotations

import math

import numpy as np

import r1_model

INFO = r1_model.load_info()
JOINTS = r1_model.JOINTS
N_LEG = 12
N_ARM = 8
CTRL_DT = 0.02
SIM_DT = 0.002

STAND_Q = np.array(INFO["stand_q"], dtype=np.float32)
STAND_PELVIS_Z = float(INFO["stand_pelvis_z"])
STAND_HEIGHT = float(INFO["stand_height"])

# Per-joint action scale (rad per unit action). Ankle roll has only +-0.26 rad of travel.
_SCALE_BY_KIND = {"hip_pitch": 0.5, "hip_roll": 0.5, "hip_yaw": 0.5, "knee": 0.5, "ankle_pitch": 0.5, "ankle_roll": 0.25}
ACTION_SCALE = np.array([_SCALE_BY_KIND[n.split("_", 1)[1]] for n in r1_model.LEG_JOINTS], dtype=np.float32)

# Command ranges. Walking: the AIR's own controller walks at about 0.4 m/s forward (docs/robot.md);
# sideways and turning as asked for the first milestone.
VX = (-0.4, 0.4)
VY = (-0.3, 0.3)
WZ = (-1.0, 1.0)
# Pelvis height above the floor: the leg IK reaches 0.44 (ankle dorsiflexion limit) to 0.74 m (straight
# legs); keep 2 cm / 1 cm away from both ends. Standing pose: STAND_HEIGHT (0.70 m).
HEIGHT = (round(INFO["height_min"] + 0.02, 3), round(INFO["height_max"] - 0.01, 3))
# Forward lean of the pelvis/torso (the AIR has no waist joint, so lean = hip flexion). The IK keeps the
# centre of mass over the soles up to 0.65 rad at full height and more when crouched; we cap at 0.5 rad
# (29 degrees) so the camera still sees the floor ahead and a fall stays recoverable.
PITCH = (0.0, 0.5)
# While walking, commands stay in the upper part of the height range and leans are small.
WALK_HEIGHT_MIN = 0.62
WALK_PITCH_MAX = 0.2
STAND_EPS = 0.05  # |v| below this (m/s or rad/s) means "stand still"

# Teleoperated arm targets: inside the URDF limits, ranges a person's arm motion maps to.
ARM_NEUTRAL = np.array([r1_model.ARM_NEUTRAL[n] for n in r1_model.ARM_JOINTS], dtype=np.float32)
ARM_LO = np.array([-2.6, -0.15, -1.2, -0.6, -2.6, -1.8, -1.2, -0.6], dtype=np.float32)
ARM_HI = np.array([0.8, 1.8, 1.2, 2.0, 0.8, 0.15, 1.2, 2.0], dtype=np.float32)

OBS_SIZE = 3 + 3 + 20 + 20 + N_LEG + 5 + 4 + 1


def projected_gravity(xp, quat):
    """Gravity unit vector in the IMU frame from the IMU quaternion (w, x, y, z), as rt/lowstate gives it.

    The IMU sits in pelvis_link with no rotation (R1_AIR.urdf), so in simulation this is the base quaternion
    qpos[3:7], and the gyro is the base angular velocity qvel[3:6] (MuJoCo's free joint uses the body frame).
    """
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    return -xp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def pitch_roll_from_gravity(xp, g):
    """Forward lean (+ = nose down) and roll from the projected gravity vector."""
    pitch = xp.arctan2(g[0], -g[2])
    roll = xp.arctan2(-g[1], -g[2])
    return pitch, roll


def is_standing(xp, command):
    return (xp.abs(command[0]) < STAND_EPS) & (xp.abs(command[1]) < STAND_EPS) & (xp.abs(command[2]) < 2 * STAND_EPS)


def policy_obs(xp, gyro, gravity, q, dq, last_action, command, phase, standing):
    """The 68-value policy observation. q, dq: 20 joints in JOINTS order. phase: (2,) radians."""
    clock = xp.concatenate([xp.cos(phase), xp.sin(phase)])
    stand = xp.reshape(xp.asarray(standing, dtype=q.dtype), (1,))
    return xp.concatenate([
        gyro,
        gravity,
        q - xp.asarray(STAND_Q),
        dq,
        last_action,
        command,
        clock,
        stand,
    ])


def leg_targets(xp, action):
    """Leg PD targets from a policy action (12), clipped to 0.05 rad inside the joint limits."""
    lo = xp.asarray(LEG_SOFT_LO)
    hi = xp.asarray(LEG_SOFT_HI)
    return xp.clip(xp.asarray(STAND_Q[:N_LEG]) + xp.asarray(ACTION_SCALE) * action, lo, hi)


def _soft_limits():
    m = r1_model.load_model()
    lo = np.array([m.joint(n + "_joint").range[0] for n in JOINTS]) + r1_model.SOFT_MARGIN
    hi = np.array([m.joint(n + "_joint").range[1] for n in JOINTS]) - r1_model.SOFT_MARGIN
    return lo.astype(np.float32), hi.astype(np.float32)


SOFT_LO, SOFT_HI = _soft_limits()
LEG_SOFT_LO, LEG_SOFT_HI = SOFT_LO[:N_LEG], SOFT_HI[:N_LEG]

# Reference leg pose for a commanded height (upright), from the IK table, for the hip roll/yaw posture cost.
_TABLE = INFO["height_table"][::-1]  # ascending heights
REF_HEIGHTS = np.array([r["height"] for r in _TABLE], dtype=np.float32)
REF_LEFT_LEG = np.array([r["left_leg"] for r in _TABLE], dtype=np.float32)  # (n, 6)
MIRROR = np.array([1, -1, -1, 1, 1, -1], dtype=np.float32)


def ref_leg_pose(xp, height):
    left = xp.stack([xp.interp(height, xp.asarray(REF_HEIGHTS), xp.asarray(REF_LEFT_LEG[:, j])) for j in range(6)])
    return xp.concatenate([left, left * xp.asarray(MIRROR)])


def gait_phase_init():
    return np.array([0.0, math.pi], dtype=np.float32)
