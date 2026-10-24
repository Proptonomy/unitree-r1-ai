"""Unitree R1 joint map, limits and arm_sdk gains.

Sources (all BSD-3-Clause, Unitree Robotics):
- IDL slot indices: unitree_sdk2 include/unitree/dds_wrapper/robots/r1/defines.h
- arm_sdk joint order: unitree_sdk2 include/unitree/dds_wrapper/robots/r1/r1_pub.h
- arm_sdk gains: unitree_sdk2 example/r1/high_level/r1_arm_sdk_dds_example.cpp
- joint limits: unitree_ros robots/r1_a5_description/r1_a5.urdf
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

# Slot in LowCmd_.motor_cmd / LowState_.motor_state (unitree_hg IDL).
# The R1 skips some G1 slots (14, 20, 21, 27, 28), so these are not contiguous.
IDL_INDEX: Dict[str, int] = {
    "left_hip_pitch": 0,
    "left_hip_roll": 1,
    "left_hip_yaw": 2,
    "left_knee": 3,
    "left_ankle_pitch": 4,
    "left_ankle_roll": 5,
    "right_hip_pitch": 6,
    "right_hip_roll": 7,
    "right_hip_yaw": 8,
    "right_knee": 9,
    "right_ankle_pitch": 10,
    "right_ankle_roll": 11,
    "waist_roll": 12,
    "waist_yaw": 13,
    "left_shoulder_pitch": 15,
    "left_shoulder_roll": 16,
    "left_shoulder_yaw": 17,
    "left_elbow": 18,
    "left_wrist_roll": 19,
    "right_shoulder_pitch": 22,
    "right_shoulder_roll": 23,
    "right_shoulder_yaw": 24,
    "right_elbow": 25,
    "right_wrist_roll": 26,
    "head_pitch": 29,
    "head_yaw": 30,
}

# Joints the "rt/arm_sdk" topic controls, in the order Unitree's ArmSdk uses.
# The legs stay with the robot's own balance controller.
ARM_SDK_JOINTS: List[str] = [
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "waist_yaw",
    "head_pitch",
    "head_yaw",
]

ARM_SDK_KP: Dict[str, float] = dict(
    zip(ARM_SDK_JOINTS, [50.0, 50.0, 40.0, 40.0, 30.0, 50.0, 50.0, 40.0, 40.0, 30.0, 50.0, 15.0, 15.0])
)
ARM_SDK_KD: Dict[str, float] = dict(
    zip(ARM_SDK_JOINTS, [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 1.0, 1.0])
)

# Hard joint limits in radians, from the URDF.
LIMITS: Dict[str, Tuple[float, float]] = {
    "waist_yaw": (-2.618, 2.618),
    "left_shoulder_pitch": (-3.1416, 2.0944),
    "left_shoulder_roll": (-0.22689, 2.4784),
    "left_shoulder_yaw": (-1.9199, 1.9199),
    "left_elbow": (-0.97564, 2.1852),
    "left_wrist_roll": (-1.9199, 1.9199),
    "right_shoulder_pitch": (-3.1416, 2.0944),
    "right_shoulder_roll": (-2.47849, 0.2268),
    "right_shoulder_yaw": (-1.9199, 1.9199),
    "right_elbow": (-0.97564, 2.1852),
    "right_wrist_roll": (-1.9199, 1.9199),
    "head_pitch": (-0.62832, 0.62832),
    "head_yaw": (-2.0071, 2.0071),
}

# What we let software command: 0.05 rad inside the hard limits, so the motors
# never drive into their end stops. The waist and head get a much smaller range
# than the hardware allows, because a fast waist swing shifts the robot's balance.
_STOP_MARGIN = 0.05
SOFT_LIMITS: Dict[str, Tuple[float, float]] = {n: (lo + _STOP_MARGIN, hi - _STOP_MARGIN) for n, (lo, hi) in LIMITS.items()}
SOFT_LIMITS.update(
    {
        "waist_yaw": (-0.6, 0.6),
        "head_pitch": (-0.5, 0.5),
        "head_yaw": (-1.2, 1.2),
    }
)

# A relaxed "arms by the sides" pose. Note that elbow = 0 is a 90 degree bend
# with the forearm pointing forward; the arm is straight near elbow = +pi/2.
NEUTRAL_POSE: Dict[str, float] = {
    "left_shoulder_pitch": 0.0,
    "left_shoulder_roll": 0.15,
    "left_shoulder_yaw": 0.0,
    "left_elbow": 1.2,
    "left_wrist_roll": 0.0,
    "right_shoulder_pitch": 0.0,
    "right_shoulder_roll": -0.15,
    "right_shoulder_yaw": 0.0,
    "right_elbow": 1.2,
    "right_wrist_roll": 0.0,
    "waist_yaw": 0.0,
    "head_pitch": 0.0,
    "head_yaw": 0.0,
}


def clamp_joint(name: str, q: float, soft: bool = True) -> float:
    # NaN would slip through min/max (every comparison is False) and later drive the joint into its stop
    if not math.isfinite(q):
        raise ValueError("joint target for %s is not a finite number: %r" % (name, q))
    lo, hi = (SOFT_LIMITS if soft else LIMITS)[name]
    return min(max(q, lo), hi)
