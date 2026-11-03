"""Unitree R1 over Wi-Fi, the way the Unitree app talks to it (WebRTC). Nothing is installed on the robot.

Uses unitree_webrtc_connect (MIT, github.com/legion1581/unitree_webrtc_connect), which supports
the R1 AIR, PRO and EDU. It needs the robot's per-device AES-128 key; get it once with
`unitree-fetch-aes-key --email <unitree account> --device-type R1`.

What this path gives: the head camera, walking, mode changes, the app's arm gestures and the
robot state (joints, tilt). What it does not give: direct arm-joint control (rt/arm_sdk), so the
webcam mimic and head look need the SDK over the Ethernet cable (backends/unitree.py, EDU only).

Only one WebRTC client can be connected at a time: close the Unitree app on your phone first.
The physical remote is a separate radio and keeps working, including the L2+B damping stop.

Walking: the R1 refuses SET_VELOCITY over WebRTC (code 127, seen 2026-10-24), so this backend
does what the app and the library's examples do: it streams joystick messages on
`rt/wirelesscontroller` (the same messages the physical remote sends) at 20 Hz for the command's
duration, then centres the sticks. A new command or stop() replaces the stream at once. The
full-scale speeds below are deliberately conservative guesses (the robot moves slower than asked,
never faster) until they are calibrated against the IMU.

Odometry: the robot's state_estimator_service (leg kinematics + IMU) publishes its pose on rt/lf/odommodestate
(~17 Hz) and rt/odommodestate (~90 Hz), SportModeState_ with position/velocity/yaw_speed/imu_state (measured on
the robot over SSH, docs/robot.md). Whether the robot's WebRTC bridge forwards those topics is not verified, so
this backend subscribes to both and also reads a position out of rt/lf/sportmodestate if one ever shows up there
(that one only once it has been seen to change: a constant position would freeze the map).
The ~17 Hz topic is preferred (memory ticks at 10 Hz; the 90 Hz one is a lot of JSON on the same Wi-Fi as the
video), so the 90 Hz subscription is dropped once the slow one has delivered for a second. state()["odom"] is
the freshest reading, or absent when there is none.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..camera import Camera
from ..custom_motions import PROPTONOMY_MOTIONS
from ..joints import IDL_INDEX
from ..performances import BY_FSM_ID, PERFORMANCES
from ..performances import refusal as performance_refusal
from .base import Backend, odom_reading

REQUEST_TIMEOUT = 2.0  # s for any request/response over the data channel
# Some gestures (wave) are only acknowledged once they have finished playing.
GESTURE_TIMEOUT = 8.0
UNCONFIRMED = -2  # the request went out but the robot didn't answer in time; it may well be playing

# Joystick calibration, measured on our R1 AIR over Wi-Fi on 2026-10-24 (env overrides for re-tuning):
# - turning: rx 0.3 for 2.0 s turned 68 deg against 69 planned, so full stick is about 2.0 rad/s;
# - forward: ly 0.3 did not start walking at all; ly 0.5 for 1.0 s walked about 0.3 m. So forward has a
#   dead zone: below MIN_FWD_STICK the robot stands still. Full stick is taken as 0.8 m/s (0.4 m/s at 0.5);
# - every command loses about 0.25 s while the robot ramps up (20 deg asked gave 11-13 deg), so the
#   stick is held STICK_LEAD_S longer than the planned duration.
# Sideways is not measured yet; 1.0 m/s full scale is a guess that errs on the slow side.
VX_FULL = float(os.environ.get("R1AI_VX_FULL", "0.8"))  # m/s
VY_FULL = float(os.environ.get("R1AI_VY_FULL", "1.0"))  # m/s
WZ_FULL = float(os.environ.get("R1AI_WZ_FULL", "2.0"))  # rad/s
MIN_FWD_STICK = float(os.environ.get("R1AI_MIN_FWD_STICK", "0.5"))
STICK_LEAD_S = 0.25
STICK_HZ = 20.0
STATE_FRESH_S = 2.5
ODOM_LF_TOPIC = "rt/lf/odommodestate"  # ~17 Hz: preferred
ODOM_HF_TOPIC = "rt/odommodestate"  # ~90 Hz: only until the slow one is seen to deliver
ODOM_TOPICS = (ODOM_LF_TOPIC, ODOM_HF_TOPIC)  # both from state_estimator_service: one frame, freely mixed
ODOM_SPORT_TOPIC = "rt/lf/sportmodestate"  # last resort; may be another estimator (another frame)
ODOM_STALE_S = 1.0  # state() leaves "odom" out once the newest reading is older (memory itself wants < 0.5 s)
ODOM_LF_PROVEN_S = 1.0
ODOM_SPORT_LIVE_M = 0.03  # the sport-state position counts only once it has moved this far (or reported a speed):
ODOM_SPORT_LIVE_MPS = 0.05  # a constant one (height only, x/y never integrated) would freeze the map

# Our gesture names -> the app's arm actions (ARM_ACTION ids in unitree_webrtc_connect.constants)
GESTURE_ACTIONS: Dict[str, str] = {
    "wave": "HighWave",
    "face_wave": "FaceWave",
    "shake_hand": "Handshake",
    "high_five": "HighFive",
    "clap": "Clap",
    "hug": "Hug",
    "hands_up": "HandsUp",
    "right_hand_up": "RightHandUp",
}
# Arm motions taught in the Unitree app ("teach mode"), saved on the robot by name. API ids from unitree_sdk2's
# g1_arm_action_api.hpp (the same "arm" service as the gestures): list, play by name, stop.
ARM_ACTION_LIST, ARM_CUSTOM_ACTION, ARM_CUSTOM_STOP = 7107, 7108, 7113
HOLD_GESTURES = {"shake_hand", "high_five", "hug"}  # poses that stay until released
HOLD_S = 3.0

# All 22 built-in upper-body actions in /unitree/module/r1_arm_example/config/actions_list.yaml on the R1 AIR
# (verified via SSH on 2026-10-25). Stock WebRTC exposes 8 via GESTURE_ACTIONS; rooted mode unlocks all 22.
UNITREE_ARM_ACTIONS: Dict[str, int] = {
    "blow_kiss_with_both_hands": 11,
    "blow_kiss_with_left_hand": 12,
    "blow_kiss_with_right_hand": 13,
    "both_hands_up": 15,
    "clamp": 17,
    "high_five": 18,
    "hug": 19,
    "refuse": 22,
    "right_hand_up": 23,
    "ultraman_ray": 24,
    "wave_under_head": 25,
    "wave_above_head": 26,
    "shake_hand": 27,
    "box_left_hand_win": 28,
    "box_right_hand_win": 29,
    "box_both_hand_win": 30,
    "extend_right_arm_forward": 31,
    "right_hand_on_heart": 33,
    "both_hands_up_deviate_right": 34,
    "emphasize": 35,
    "forward_push": 36,
    "release_arm": 99,
}

# Synthesized 17-DOF custom YAML motions matching /unitree/etc/r1_arm_example/<name>.yaml (MotionLoader format:
# hold, time, q where each row is [L_sh_pitch, L_sh_roll, L_sh_yaw, L_elbow, L_wrist_roll, 0, 0,
# R_sh_pitch, R_sh_roll, R_sh_yaw, R_elbow, R_wrist_roll, 0, 0, waist_yaw, head_pitch, head_yaw]).
CUSTOM_YAML_PRESETS: Dict[str, Dict[str, Any]] = {
    "ro_ro": {
        "label": "Ro, ro (Arm Rowing)",
        "hold": False,
        "time": [0.0, 0.8, 1.5, 2.3, 3.0, 3.8, 4.5, 5.3, 6.0, 6.8, 7.5, 8.3, 9.2],
        "q": [
            # Neutral start
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 1: reach forward with oars
            [-0.95, 0.12, -0.15, 0.25, 1.2, 0.0, 0.0, -0.95, -0.12, 0.15, 0.25, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 1: pull oars back to chest
            [0.35, 0.38, -0.05, 1.45, 1.2, 0.0, 0.0, 0.35, -0.38, 0.05, 1.45, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 2: reach forward
            [-0.95, 0.12, -0.15, 0.25, 1.2, 0.0, 0.0, -0.95, -0.12, 0.15, 0.25, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 2: pull back
            [0.35, 0.38, -0.05, 1.45, 1.2, 0.0, 0.0, 0.35, -0.38, 0.05, 1.45, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 3: reach forward
            [-0.95, 0.12, -0.15, 0.25, 1.2, 0.0, 0.0, -0.95, -0.12, 0.15, 0.25, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 3: pull back
            [0.35, 0.38, -0.05, 1.45, 1.2, 0.0, 0.0, 0.35, -0.38, 0.05, 1.45, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 4: reach forward
            [-0.95, 0.12, -0.15, 0.25, 1.2, 0.0, 0.0, -0.95, -0.12, 0.15, 0.25, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 4: pull back
            [0.35, 0.38, -0.05, 1.45, 1.2, 0.0, 0.0, 0.35, -0.38, 0.05, 1.45, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 5: reach forward
            [-0.95, 0.12, -0.15, 0.25, 1.2, 0.0, 0.0, -0.95, -0.12, 0.15, 0.25, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Stroke 5: pull back
            [0.35, 0.38, -0.05, 1.45, 1.2, 0.0, 0.0, 0.35, -0.38, 0.05, 1.45, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Victory hands up finish
            [-2.2, 0.3, -0.1, 0.3, 0.0, 0.0, 0.0, -2.2, -0.3, 0.1, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Back to neutral
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    },
    "boxing_combo": {
        "label": "Boxing Combo",
        "hold": False,
        "time": [0.0, 0.8, 1.2, 1.6, 2.0, 2.4, 3.0, 3.8],
        "q": [
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.162, 0.125, -0.176, 0.011, 0.116, 0.0, 0.0, -0.149, -0.242, 0.224, -0.102, 0.058, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.129, -0.008, -0.3, 0.229, 0.582, 0.0, 0.0, -0.95, -0.15, 0.05, 0.15, 0.145, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.95, 0.15, -0.05, 0.15, 0.591, 0.0, 0.0, -0.112, -0.001, 0.199, 0.379, -0.031, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.129, -0.008, -0.3, 0.229, 0.582, 0.0, 0.0, -0.95, -0.15, 0.05, 0.15, 0.145, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.95, 0.15, -0.05, 0.15, 0.591, 0.0, 0.0, -0.112, -0.001, 0.199, 0.379, -0.031, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-2.1, 0.35, 0.0, 0.4, 0.0, 0.0, 0.0, -2.1, -0.35, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    },
    "viking_cheer": {
        "label": "Viking Row & Cheer",
        "hold": False,
        "time": [0.0, 0.8, 1.5, 2.3, 3.0, 3.8, 4.6, 5.4, 6.2],
        "q": [
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.95, 0.12, -0.15, 0.25, 1.2, 0.0, 0.0, -0.95, -0.12, 0.15, 0.25, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.35, 0.38, -0.05, 1.45, 1.2, 0.0, 0.0, 0.35, -0.38, 0.05, 1.45, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.95, 0.12, -0.15, 0.25, 1.2, 0.0, 0.0, -0.95, -0.12, 0.15, 0.25, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.35, 0.38, -0.05, 1.45, 1.2, 0.0, 0.0, 0.35, -0.38, 0.05, 1.45, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-2.4, 0.35, 0.0, 0.2, 0.0, 0.0, 0.0, -2.4, -0.35, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.8, 0.8, 0.0, 0.8, 0.0, 0.0, 0.0, -1.8, -0.8, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-2.4, 0.35, 0.0, 0.2, 0.0, 0.0, 0.0, -2.4, -0.35, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    },
    "spin_wheel": {
        "label": "Spin the Wheel (Lykkehjul)",
        "hold": False,
        "time": [0.0, 0.9, 1.3, 1.65, 2.1, 3.0, 4.2, 5.2],
        "q": [
            # Neutral start
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 1. Wind-up: raise right arm high to top of wheel rim, left arm balances
            [0.2, 0.35, 0.0, 1.1, 0.0, 0.0, 0.0, -1.75, -0.18, 0.15, 0.55, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 2. Engage rim: press right rubber fist inward onto wheel pegs
            [0.2, 0.35, 0.0, 1.1, 0.0, 0.0, 0.0, -1.65, -0.04, 0.05, 0.75, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 3. Fast downward spin stroke (0.35 s sweep from top rim down past hip!)
            [0.2, 0.35, 0.0, 1.1, 0.0, 0.0, 0.0, 0.45, -0.12, 0.0, 1.45, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 4. Follow-through & clear outward so spinning spokes/pegs don't hit the arm
            [0.2, 0.35, 0.0, 1.1, 0.0, 0.0, 0.0, 0.55, -0.55, 0.2, 1.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 5. Celebrate while the wheel spins!
            [-2.2, 0.35, 0.0, 0.35, 0.0, 0.0, 0.0, -2.2, -0.35, 0.0, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.9, 0.65, 0.0, 0.65, 0.0, 0.0, 0.0, -1.9, -0.65, 0.0, 0.65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 6. Return to neutral
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    },
    "cartwheel": {
        "label": "Cartwheel 360° (Slå hjul)",
        "hold": False,
        "time": [0.0, 0.7, 1.3, 2.0, 2.7, 3.4, 4.2, 5.0],
        "q": [
            # 0. Neutral stand
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 1. Wind-up: raise both arms wide overhead into cartwheel star posture
            [-2.5, 0.65, 0.0, 1.35, 0.0, 0.0, 0.0, -2.5, -0.65, 0.0, 1.35, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 2. Plant lead (right) hand on ground (90° inverted)
            [-2.2, 1.15, 0.0, 1.45, 0.0, 0.0, 0.0, -2.85, -0.55, 0.0, 1.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 3. Full handstand (180° inverted: both arms straight overhead supporting body, legs split wide)
            [-2.95, 0.45, 0.0, 1.55, 0.0, 0.0, 0.0, -2.95, -0.45, 0.0, 1.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 4. Push off trailing (left) hand (270° rotation, legs swinging down)
            [-2.85, 0.55, 0.0, 1.55, 0.0, 0.0, 0.0, -2.2, -1.15, 0.0, 1.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 5. Land on feet (360° complete, arms out for balance)
            [-1.2, 0.85, 0.0, 1.1, 0.0, 0.0, 0.0, -1.2, -0.85, 0.0, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 6. Gymnast finish: arms high V
            [-2.3, 0.45, 0.0, 1.2, 0.0, 0.0, 0.0, -2.3, -0.45, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 7. Back to neutral
            [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
    },
}

# Shared by the real backend, simulator, and the viewer's /api/rooted catalog.
CUSTOM_YAML_PRESETS.update(PROPTONOMY_MOTIONS)

# FSM names -> our mode names. The R1 AIR (20 DOF) walks in Loco20Dof (830), not Run (811).
_MODE_LABELS: Dict[str, str] = {
    "Damping": "damp",
    "Lock": "stance",
    "Run": "locomotion",
    "Loco20Dof": "locomotion",
    "Walk": "locomotion",
    "AmpLocomotion": "locomotion",
    "LocoArmSdk": "locomotion",
    "ArmSdkLoco": "locomotion",
    "ZeroTorque": "zero_torque",
}

MODE_FSM_NAMES: Dict[str, str] = {
    "damp": "Damping",
    "stance": "Lock",
    "locomotion": "Run",
    "lie_to_stand": "StandUp",
    "stand_to_lie": "LieDown",
}


def _explain(e: BaseException) -> str:
    kind = type(e).__name__
    if kind == "AesKeyRejectedError":
        return "the robot rejected the AES key (wrong key, or the key of another robot)"
    if kind == "DataChannelTimeoutError":
        return "the robot didn't finish the Wi-Fi handshake; it may still hold a previous connection (wait 20 s) or the network is flaky"
    if kind == "RobotBusyError":
        return "another client is connected; close the Unitree app on every phone and try again"
    if isinstance(e, (TimeoutError, asyncio.TimeoutError)) or kind in ("TimeoutError", "ConnectTimeout", "ConnectionError"):
        return "no answer; is the robot on and on the same Wi-Fi/hotspot as this laptop?"
    return "%s: %s" % (kind, e)


class UnitreeR1WebRTC(Backend):
    name = "webrtc"

    def __init__(self, ip: Optional[str], aes_key: str, serial: Optional[str] = None, video: bool = True) -> None:
        try:
            from unitree_webrtc_connect.constants import ARM_ACTION, LOCO_API, R1_FSM, RTC_TOPIC
            from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
        except ImportError as e:  # pragma: no cover
            raise SystemExit("pip install unitree_webrtc_connect (macOS: brew install portaudio first). (%s)" % e)
        if not aes_key:
            raise SystemExit("the R1 needs its AES key: set UNITREE_AES_128_KEY (unitree-fetch-aes-key --device-type R1)")
        self._topic, self._api, self._fsm, self._actions = RTC_TOPIC, LOCO_API, R1_FSM, ARM_ACTION
        self.gestures: List[str] = [g for g, a in GESTURE_ACTIONS.items() if a in ARM_ACTION]
        # only routines whose id the library agrees with: a wrong id could start some other motion
        self.performances: List[str] = [n for n, p in PERFORMANCES.items() if R1_FSM.get(p.fsm) == p.fsm_id]

        def new_conn():
            if ip:
                return UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip=ip, aes_128_key=aes_key, device_type="R1")
            if serial:
                return UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, serialNumber=serial, aes_128_key=aes_key, device_type="R1")
            # laptop joined the robot's own Wi-Fi hotspot
            return UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP, aes_128_key=aes_key, device_type="R1")

        self._new_conn = new_conn
        self._conn = new_conn()

        self._lock = threading.Lock()
        self._low: Optional[Dict[str, Any]] = None
        self._low_t = 0.0
        self._fsm_id: Optional[int] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_t = 0.0
        self._stick_task: Optional[asyncio.Task] = None
        self._stick: Dict[str, Any] = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "until": 0.0, "centred": True}
        self._sport: Dict[str, Any] = {}
        self._odom: Dict[str, Tuple[Dict[str, float], float]] = {}  # topic -> (reading, monotonic time)
        self._odom_lf_first: Optional[float] = None
        self._odom_hf_on = False
        self._sport_pos0: Optional[Tuple[float, float]] = None
        self._sport_live = False
        self._bms: Dict[str, Any] = {}
        self._bms_t = 0.0
        self._taught_until = 0.0  # a taught arm motion plays until then (monotonic): STOP stops it too
        self._taught_active: Optional[Tuple[str, float, float]] = None
        self.rooted = False
        self.ssh_ready = False
        self.arm_swing = 0.0  # sent with the arm stream: the on-robot relay swings the arms with the steps
        self._robot_ip = ip
        self._arm_cmd: Dict[str, float] = {}
        self._arm_weight = 0.0
        if ip:
            threading.Thread(target=self._probe_ssh, name="r1-ssh-probe", daemon=True).start()

        # The H.264 decoder warns about every packet until the first keyframe arrives; that's normal.
        logging.getLogger("aiortc.codecs.h264").setLevel(logging.ERROR)
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="webrtc", daemon=True).start()
        for attempt in range(4):
            try:
                self._run(self._connect(video), timeout=30.0)
                break
            except Exception as e:
                # After a restart the robot keeps the old Wi-Fi peer for 10-20 s; wait it out.
                if type(e).__name__ in ("DataChannelTimeoutError", "RobotBusyError") and attempt < 3:
                    print("robot still holds the previous connection; retrying in 15 s (%d/3)" % (attempt + 1), flush=True)
                    time.sleep(15)
                    self._conn = self._new_conn()
                    continue
                self._loop.call_soon_threadsafe(self._loop.stop)
                raise SystemExit("could not connect to the robot%s: %s" % (" at " + ip if ip else "", _explain(e)))

    # -- asyncio plumbing ------------------------------------------------------
    def _run(self, coro, timeout: float = REQUEST_TIMEOUT):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout + 0.5)

    async def _connect(self, video: bool) -> None:
        await self._conn.connect()
        ps = self._conn.datachannel.pub_sub
        ps.subscribe(self._topic["LOW_STATE"], self._on_low)
        ps.subscribe(self._topic["LF_SPORT_MOD_STATE"], self._on_sport)
        ps.subscribe(self._topic.get("BMS_STATE", "rt/lf/bmsstate"), self._on_bms)
        for topic in ODOM_TOPICS:
            ps.subscribe(topic, functools.partial(self._on_odom, topic))
        self._odom_hf_on = True
        if video:
            self._conn.video.switchVideoChannel(True)
            self._conn.video.add_track_callback(self._on_track)

    def _on_low(self, msg: Dict[str, Any]) -> None:
        with self._lock:
            self._low = msg.get("data", msg)
            self._low_t = time.monotonic()

    def _on_bms(self, msg: Dict[str, Any]) -> None:
        data = msg.get("data") or {}
        with self._lock:
            self._bms = data
            self._bms_t = time.monotonic()

    def _on_sport(self, msg: Dict[str, Any]) -> None:
        data = msg.get("data") or {}
        fsm = data.get("fsm_id")
        if fsm is not None:
            self._fsm_id = int(fsm)
        with self._lock:
            self._sport = data
        if isinstance(data, dict) and "position" in data:
            self._take_odom(ODOM_SPORT_TOPIC, data)

    def _on_odom(self, topic: str, msg: Dict[str, Any]) -> None:
        data = msg.get("data") if isinstance(msg, dict) else None
        if self._take_odom(topic, data) and topic == ODOM_LF_TOPIC:
            now = time.monotonic()
            if self._odom_lf_first is None:
                self._odom_lf_first = now
            elif self._odom_hf_on and now - self._odom_lf_first >= ODOM_LF_PROVEN_S:
                self._odom_hf_on = False
                try:
                    unsub = getattr(self._conn.datachannel.pub_sub, "unsubscribe", None)
                    if unsub is not None:
                        unsub(ODOM_HF_TOPIC)
                except Exception:
                    pass  # it only costs bandwidth

    def _take_odom(self, topic: str, data: Any) -> bool:
        with self._lock:
            low, low_age = self._low, time.monotonic() - self._low_t
        rpy = None
        if low and low_age < STATE_FRESH_S:  # an odom message without its own IMU block borrows lowstate's yaw
            rpy = (low.get("imu_state") or {}).get("rpy")
        r = odom_reading(data, rpy)
        if r is None:
            return False
        with self._lock:
            if topic == ODOM_SPORT_TOPIC and not self._sport_live:
                if self._sport_pos0 is None:
                    self._sport_pos0 = (r["x"], r["y"])
                moved = ((r["x"] - self._sport_pos0[0]) ** 2 + (r["y"] - self._sport_pos0[1]) ** 2) ** 0.5
                speed = (r.get("vx", 0.0) ** 2 + r.get("vy", 0.0) ** 2) ** 0.5
                self._sport_live = moved >= ODOM_SPORT_LIVE_M or speed > ODOM_SPORT_LIVE_MPS
            self._odom[topic] = (r, time.monotonic())
        return True

    def odom(self) -> Optional[Dict[str, Any]]:
        """The freshest odometry reading with its age and source topic; None if none is younger than ODOM_STALE_S.
        The estimator's own topics win over a position found in the sport-mode state."""
        now = time.monotonic()
        with self._lock:
            got = dict(self._odom)
            if not self._sport_live:
                got.pop(ODOM_SPORT_TOPIC, None)
        for topics in (ODOM_TOPICS, (ODOM_SPORT_TOPIC,)):
            fresh = [(got[k][1], got[k][0], k) for k in topics if k in got and now - got[k][1] < ODOM_STALE_S]
            if fresh:
                t, r, k = max(fresh, key=lambda f: f[0])
                # one source name for the estimator's two topics: they share a frame, so switching between them is no jump
                return dict(r, age_s=round(now - t, 3), source="odommodestate" if k in ODOM_TOPICS else k)
        return None

    async def _on_track(self, track) -> None:
        try:
            while True:
                frame = await track.recv()
                img = frame.to_ndarray(format="rgb24")
                with self._lock:
                    self._frame, self._frame_t = img, time.monotonic()
        except Exception:
            return  # the track ends when the connection closes; frames just go stale

    async def _request(self, topic: str, api_id: int, parameter: Dict[str, Any], timeout: Optional[float] = None) -> int:
        resp = await asyncio.wait_for(
            self._conn.datachannel.pub_sub.publish_request_new(topic, {"api_id": api_id, "parameter": parameter}),
            timeout or REQUEST_TIMEOUT,
        )
        return int(((resp or {}).get("data", {}).get("header", {}).get("status", {}) or {}).get("code", -1))

    async def _request_data(self, topic: str, api_id: int, parameter: Dict[str, Any], timeout: float) -> Tuple[int, Any]:
        """Like _request, plus the reply's data (JSON-decoded when it is a JSON string)."""
        resp = await asyncio.wait_for(
            self._conn.datachannel.pub_sub.publish_request_new(topic, {"api_id": api_id, "parameter": parameter}), timeout)
        body = (resp or {}).get("data", {}) or {}
        code = int(((body.get("header", {}) or {}).get("status", {}) or {}).get("code", -1))
        data = body.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                pass
        return code, data

    def _call(self, topic_key: str, api_key: str, parameter: Dict[str, Any], timeout: Optional[float] = None, timeout_code: int = -1) -> int:
        t = timeout or REQUEST_TIMEOUT
        try:
            return self._run(self._request(self._topic[topic_key], self._api[api_key], parameter, t), timeout=t)
        except (asyncio.TimeoutError, TimeoutError, concurrent.futures.TimeoutError):
            return timeout_code
        except Exception:
            return -1  # closed channel or similar: reported as a failure, never as success

    # -- Backend ---------------------------------------------------------------
    # -- walking: emulate the remote's sticks -----------------------------------
    def _sticks(self, lx: float = 0.0, ly: float = 0.0, rx: float = 0.0) -> None:
        self._conn.datachannel.pub_sub.publish_without_callback(
            self._topic["WIRELESS_CONTROLLER"], {"lx": lx, "ly": ly, "rx": rx, "ry": 0.0, "keys": 0}
        )

    async def _stick_loop(self) -> None:
        """One long-running 20 Hz stream, like a real remote.

        walk() only updates the target and how long to hold it, so back-to-back commands (holding a key
        in the viewer) flow into each other without the sticks ever snapping to centre in between.
        When the hold time runs out the sticks are centred (a few times, in case one message is lost).
        """
        period = 1.0 / STICK_HZ
        st = self._stick
        while True:
            try:
                if self._loop.time() < st["until"]:
                    self._sticks(st["lx"], st["ly"], st["rx"])
                    st["centred"] = False
                elif not st["centred"]:
                    st["centred"] = True
                    for _ in range(5):
                        self._sticks()
                        await asyncio.sleep(period)
                    continue
            except Exception:
                pass  # channel hiccup: keep the loop alive; the robot stops on its own when messages stop
            await asyncio.sleep(period)

    async def _set_sticks(self, lx: float, ly: float, rx: float, hold: float) -> None:
        st = self._stick
        if hold > 0:
            st.update(lx=lx, ly=ly, rx=rx, until=self._loop.time() + hold)
        else:  # stop: centre right now, not at the next tick
            st.update(lx=0.0, ly=0.0, rx=0.0, until=0.0, centred=True)
            for _ in range(5):
                self._sticks()
                await asyncio.sleep(1.0 / STICK_HZ)
        if self._stick_task is None or self._stick_task.done():
            self._stick_task = asyncio.ensure_future(self._stick_loop())

    @staticmethod
    def _axis(v: float, full: float) -> float:
        return max(-1.0, min(1.0, v / full))

    @staticmethod
    def sticks_for(vx: float, vy: float, wz: float, duration: float) -> Tuple[float, float, float, float]:
        """Remote stick values and hold time for a velocity command.

        Axes: ly + forward, lx + strafe right, rx + turn clockwise (right). A forward stick inside the
        dead zone is raised to MIN_FWD_STICK and the time shortened by the same factor (all axes scaled
        together), so the robot covers the same distance and turn instead of not walking at all.
        """
        lx = -UnitreeR1WebRTC._axis(vy, VY_FULL)
        ly = UnitreeR1WebRTC._axis(vx, VX_FULL)
        rx = -UnitreeR1WebRTC._axis(wz, WZ_FULL)
        if 0 < abs(ly) < MIN_FWD_STICK and duration > 0:
            k = MIN_FWD_STICK / abs(ly)
            lx, ly, rx = (max(-1.0, min(1.0, a * k)) for a in (lx, ly, rx))
            duration /= k
        hold = duration + STICK_LEAD_S if duration > 0 else 0.0
        return lx, ly, rx, hold

    def walk(self, vx: float, vy: float, wz: float, duration: float) -> int:
        lx, ly, rx, hold = self.sticks_for(vx, vy, wz, duration)
        try:
            self._run(self._set_sticks(lx, ly, rx, hold))
            return 0
        except Exception:
            return -1

    stop_ends_routines = True  # stop() asks for Lock mid-routine

    def stop(self) -> int:
        try:
            self._run(self._set_sticks(0.0, 0.0, 0.0, 0.0))
        except Exception:
            return -1
        if time.monotonic() < self._taught_until:
            self._taught_until = 0.0
            self._taught_active = None
            self.stop_taught()
        if self._arm_weight > 0.0:
            self.write_arm_cmd({}, 0.0)
        if self._fsm_id in BY_FSM_ID:
            # a routine is playing: ask for Lock (stand still). Untested mid-routine; a refusal makes the
            # bridge tell the user to use the remote's emergency stop.
            return self._call("SPORT_MOD", "SET_FSM_ID", {"data": self._fsm["Lock"]})
        return 0

    def perform(self, name: str) -> int:
        if name not in self.performances:
            raise ValueError("unknown routine %r" % name)
        try:
            self._run(self._set_sticks(0.0, 0.0, 0.0, 0.0))
        except Exception:
            return -1
        return self._call("SPORT_MOD", "SET_FSM_ID", {"data": PERFORMANCES[name].fsm_id})

    def refusal(self, code: int) -> Optional[str]:
        return performance_refusal(code)

    def gesture(self, name: str) -> int:
        if name not in GESTURE_ACTIONS or GESTURE_ACTIONS[name] not in self._actions:
            raise ValueError("unknown gesture %r" % name)
        code = self._call(
            "ARM_REQUEST", "SET_ARM_TASK", {"data": self._actions[GESTURE_ACTIONS[name]]}, timeout=GESTURE_TIMEOUT, timeout_code=UNCONFIRMED
        )
        if code in (0, UNCONFIRMED) and name in HOLD_GESTURES:
            # poses like a handshake stay until released; give them back after a few seconds
            t = threading.Timer(HOLD_S, lambda: self._call("ARM_REQUEST", "SET_ARM_TASK", {"data": self._actions["Release"]}))
            t.daemon = True
            t.start()
        return code

    # -- taught arm motions (Unitree app teach mode) -------------------------------
    def taught_actions(self) -> Tuple[int, Any]:
        """(code, the robot's action list as it sends it). Read-only."""
        try:
            return self._run(self._request_data(self._topic["ARM_REQUEST"], ARM_ACTION_LIST, {}, REQUEST_TIMEOUT), timeout=REQUEST_TIMEOUT)
        except (asyncio.TimeoutError, TimeoutError, concurrent.futures.TimeoutError):
            return -1, None

    def play_taught(self, name: str, seconds: float = 60.0) -> int:
        """Play a taught motion by its exact saved name. The robot answers when it starts (measured 2026-10-25), so
        STOP counts it as playing for `seconds` (its length from the robot's list)."""
        dur = max(1.0, float(seconds))
        now = time.monotonic()
        self._taught_until = now + dur + 1.0
        self._taught_active = (name, now, dur)
        code = self._custom(name)
        if code not in (0, UNCONFIRMED):
            self._taught_until = 0.0
            self._taught_active = None
        return code

    def _custom(self, name: str) -> int:
        try:
            code, _ = self._run(self._request_data(self._topic["ARM_REQUEST"], ARM_CUSTOM_ACTION, {"action_name": name}, GESTURE_TIMEOUT),
                                timeout=GESTURE_TIMEOUT)
            return code
        except (asyncio.TimeoutError, TimeoutError, concurrent.futures.TimeoutError):
            return UNCONFIRMED

    def stop_taught(self) -> int:
        try:
            code, _ = self._run(self._request_data(self._topic["ARM_REQUEST"], ARM_CUSTOM_STOP, {}, REQUEST_TIMEOUT), timeout=REQUEST_TIMEOUT)
            return code
        except (asyncio.TimeoutError, TimeoutError, concurrent.futures.TimeoutError):
            return -1

    def release_arms(self) -> int:
        """The arm service's Release action (ARM_ACTION 99): what already ends a held handshake after HOLD_S."""
        if "Release" not in self._actions:
            return -1
        return self._call("ARM_REQUEST", "SET_ARM_TASK", {"data": self._actions["Release"]}, timeout=GESTURE_TIMEOUT, timeout_code=UNCONFIRMED)

    def restore_fsm(self, fsm_id: int) -> int:
        from ..stop_restore import HOME_FSMS

        if fsm_id not in HOME_FSMS or self._fsm.get(HOME_FSMS[fsm_id]) != fsm_id:
            raise ValueError("FSM %r is not one a stop may restore" % fsm_id)
        return self._call("SPORT_MOD", "SET_FSM_ID", {"data": fsm_id})

    def set_mode(self, name: str) -> int:
        if name not in MODE_FSM_NAMES:
            raise ValueError("mode %r is not allowed" % name)
        return self._call("SPORT_MOD", "SET_FSM_ID", {"data": self._fsm[MODE_FSM_NAMES[name]]})

    def state(self) -> Dict[str, object]:
        with self._lock:
            low, age = self._low, time.monotonic() - self._low_t
        fsm = self._fsm_id
        names = {v: k for k, v in self._fsm.items()}
        mode = _MODE_LABELS.get(names.get(fsm, ""), names.get(fsm)) if fsm is not None else None
        if fsm in BY_FSM_ID:
            mode = "performing"
        out: Dict[str, object] = {
            "backend": self.name,
            "fsm_id": fsm,
            "mode": mode,
            # rt/lf/lowstate is the low-frequency stream (about 1 Hz over Wi-Fi), so allow a gap
            "connected": low is not None and age < STATE_FRESH_S and bool(self._conn.isConnected),
            "gestures": self.gestures,
            "performing": BY_FSM_ID.get(fsm) if fsm is not None else None,
            # how old the newest lowstate packet is (rpy and joints come from it): lets a caller wait for a reading
            # taken after a move ended
            "state_age_s": round(age, 3) if low is not None else None,
        }
        with self._lock:
            sport = dict(self._sport)
            bms, bms_age = dict(self._bms), time.monotonic() - self._bms_t
        if bms:
            volts = bms.get("bmsvoltage") or []
            pack_mv = bms.get("pack_voltage", volts[0] if volts else None)
            out["battery"] = {
                "percent": bms.get("soc"),
                "current_ma": bms.get("current"),
                "voltage_v": round(pack_mv / 1000.0, 2) if isinstance(pack_mv, (int, float)) else None,
                "age_s": round(bms_age, 1),
            }
        if sport:
            # the robot's own motion estimate and obstacle ranges; kept raw except for the bulky arrays we don't need
            out["sport"] = {k: v for k, v in sport.items() if k not in ("foot_force", "foot_position_body", "foot_speed_body")}
        if low:
            imu = low.get("imu_state") or {}
            if imu.get("rpy"):
                out["rpy"] = [float(v) for v in imu["rpy"]]
            motors = low.get("motor_state") or []
            joints = {n: float(motors[i].get("q", 0.0)) for n, i in IDL_INDEX.items() if i < len(motors)}
            if self.rooted and self._arm_weight > 0.0:
                w = self._arm_weight
                for k, v in self._arm_cmd.items():
                    joints[k] = w * float(v) + (1.0 - w) * joints.get(k, 0.0)
            out["joints"] = joints
        now_m = time.monotonic()
        if self._taught_active is not None:
            tname, t0, tdur = self._taught_active
            if now_m - t0 <= tdur:
                out["taught_playing"] = {"name": tname, "elapsed_s": round(now_m - t0, 1), "duration_s": round(tdur, 1)}
            else:
                self._taught_active = None
        odom = self.odom()
        if odom is not None:
            out["odom"] = odom
        out["ssh_ready"] = self.ssh_ready
        if getattr(self, "_ssh_odom", None) is not None:
            out["ssh_odom"] = self._ssh_odom.status()
        return out

    def _probe_ssh(self) -> bool:
        if not self._robot_ip:
            return False
        import subprocess

        try:
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", f"root@{self._robot_ip}", "test -d /unitree/etc/r1_arm_example"],
                capture_output=True,
                timeout=3,
            )
            if r.returncode == 0:
                self.ssh_ready = True
                self.rooted = True
                self._start_ssh_odom()
                return True
        except Exception:
            pass
        self.ssh_ready = False
        return False

    def _start_ssh_odom(self) -> None:
        """The robot's odometry over ssh (ssh_odom.py): the AIR's WebRTC never forwards rt/lf/odommodestate, so without
        this the map and the planner run on dead reckoning. R1AI_SSH_ODOM=0 turns it off."""
        if getattr(self, "_ssh_odom", None) is not None or os.environ.get("R1AI_SSH_ODOM", "1") == "0":
            return
        from ..ssh_odom import SshOdom

        self._ssh_odom = SshOdom(lambda: self._robot_ip if self.ssh_ready else None,
                                 lambda data: self._take_odom(ODOM_LF_TOPIC, data))
        self._ssh_odom.start()

    def set_rooted(self, on: bool) -> bool:
        self.rooted = bool(on)
        if self.rooted and self._robot_ip and not self.ssh_ready:
            threading.Thread(target=self._probe_ssh, name="r1-ssh-probe", daemon=True).start()
        return self.rooted

    def unitree_arm_action(self, name: str) -> int:
        if not self.rooted:
            raise RuntimeError("extended firmware arm actions require Rooted mode")
        if name not in UNITREE_ARM_ACTIONS:
            raise ValueError("unknown unitree arm action %r" % name)
        action_id = UNITREE_ARM_ACTIONS[name]
        return self._call("ARM_REQUEST", "SET_ARM_TASK", {"data": action_id}, timeout=GESTURE_TIMEOUT, timeout_code=UNCONFIRMED)

    def create_custom_motion(self, name: str, preset_or_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.rooted:
            raise RuntimeError("creating custom YAML motions requires Rooted mode")
        spec = preset_or_data or CUSTOM_YAML_PRESETS.get(name)
        if not spec or "time" not in spec or "q" not in spec:
            raise ValueError("unknown motion preset %r" % name)
        dur = round(float(spec["time"][-1]), 1)
        if self._robot_ip:
            import subprocess
            import yaml

            doc = {"hold": bool(spec.get("hold", False)), "time": list(spec["time"]), "q": list(spec["q"])}
            y_str = yaml.safe_dump(doc, default_flow_style=False, allow_unicode=True)
            remote_cmd = (
                f"cat > /unitree/etc/r1_arm_example/{name}.yaml << 'EOF'\n{y_str}EOF\n"
                "python3 -c 'import yaml; p=\"/unitree/module/r1_arm_example/config/actions_list.yaml\"; "
                "d=yaml.safe_load(open(p)); c=[a for a in d.get(\"custom_actions\",[]) if a.get(\"name\")!=\"" + name + "\"]; "
                f"c.append({{\"name\":\"{name}\",\"time\":{dur}}}); d[\"custom_actions\"]=c; "
                "yaml.safe_dump(d, open(p,\"w\"), default_flow_style=False)'"
            )
            subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", f"root@{self._robot_ip}", remote_cmd], check=True, timeout=8)
        return {"name": name, "time": dur}

    def read_arm_q(self) -> Dict[str, float]:
        if not self.rooted:
            raise RuntimeError("arm/head streaming needs the SDK over the Ethernet cable (R1 EDU); not available over Wi-Fi")
        from ..joints import ARM_SDK_JOINTS, NEUTRAL_POSE

        st = self.state()
        joints = dict(NEUTRAL_POSE)
        joints.update({k: float(v) for k, v in (st.get("joints") or {}).items() if k in ARM_SDK_JOINTS})
        joints.update(self._arm_cmd)
        return joints

    def write_arm_cmd(self, q: Dict[str, float], weight: float) -> None:
        if not self.rooted:
            raise RuntimeError("arm/head streaming is not available over Wi-Fi")
        self._arm_cmd.update(q)
        self._arm_weight = max(0.0, min(1.0, float(weight)))
        if self._robot_ip:
            import socket
            from ..joints import NEUTRAL_POSE

            merged = dict(NEUTRAL_POSE)
            st_joints = (self._low or {}).get("motor_state") or []
            for name, idx in IDL_INDEX.items():
                if idx < len(st_joints):
                    merged[name] = float(st_joints[idx].get("q", 0.0))
            merged.update(self._arm_cmd)
            q17 = [
                merged.get("left_shoulder_pitch", 0.0),
                merged.get("left_shoulder_roll", 0.15),
                merged.get("left_shoulder_yaw", 0.0),
                merged.get("left_elbow", 1.2),
                merged.get("left_wrist_roll", 0.0),
                0.0,
                0.0,
                merged.get("right_shoulder_pitch", 0.0),
                merged.get("right_shoulder_roll", -0.15),
                merged.get("right_shoulder_yaw", 0.0),
                merged.get("right_elbow", 1.2),
                merged.get("right_wrist_roll", 0.0),
                0.0,
                0.0,
                merged.get("waist_yaw", 0.0),
                merged.get("head_pitch", 0.0),
                merged.get("head_yaw", 0.0),
            ]
            try:
                if not hasattr(self, "_udp_sock"):
                    self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                payload = json.dumps({"q": [round(float(v), 4) for v in q17], "weight": round(self._arm_weight, 3),
                                      "swing": round(float(self.arm_swing), 2)}).encode("utf-8")
                self._udp_sock.sendto(payload, (self._robot_ip, 8891))
            except Exception:
                pass

    def frame_age(self) -> Optional[float]:
        """Seconds since the newest video frame arrived (its capture was earlier still, by the stream's latency)."""
        with self._lock:
            return None if self._frame is None else time.monotonic() - self._frame_t

    def latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame is None or time.monotonic() - self._frame_t > 2.0:
                return None
            return self._frame

    def close(self) -> None:
        if getattr(self, "_ssh_odom", None) is not None:
            self._ssh_odom.shutdown()
        try:
            self.stop()
            self._run(self._conn.disconnect(), timeout=3.0)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)


class WebRTCCamera(Camera):
    """The head camera as streamed to the Unitree app."""

    def __init__(self, backend: UnitreeR1WebRTC) -> None:
        self.backend = backend

    def frame(self) -> Optional[np.ndarray]:
        return self.backend.latest_frame()

    def frame_age(self) -> Optional[float]:
        return self.backend.frame_age()
