"""What the bridge needs from a robot. SimRobot and UnitreeR1 both implement this."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

# High-level modes (Unitree loco FSM ids). Changing mode is not exposed to the AI.
MODES: Dict[str, int] = {
    "zero_torque": 0,  # motors go limp: the robot falls. Never offered over HTTP.
    "damp": 1,  # motors damped, robot sinks down slowly
    "stance": 4,  # stand still, balance on
    "locomotion": 811,  # walking controller; Unitree: robot hung up and in stance first
    "lie_to_stand": 701,
    "stand_to_lie": 702,
}
SAFE_MODE_NAMES: List[str] = ["damp", "stance", "locomotion", "lie_to_stand", "stand_to_lie"]

GESTURES: List[str] = ["wave", "wave_and_turn", "shake_hand"]


def odom_reading(data: Any, rpy_fallback: Any = None) -> Optional[Dict[str, float]]:
    """The robot's own pose estimate from one SportModeState_-shaped message (rt/odommodestate and friends):
    {"x", "y", "yaw"} in the robot's odometry frame, "z" (body height) and "roll", "pitch" (IMU, rad), plus "vx", "vy" (velocity, frame not assumed: use only its
    size) and "wz" (yaw rate) when the message carries them. None for anything malformed: a missing field, a
    non-finite number (JSON allows NaN), or an all-zero position (an unfilled message, not a pose: the body
    height alone is about 0.7 m)."""
    if not isinstance(data, dict):
        return None

    def nums(v: Any, n: int) -> Optional[List[float]]:
        if not isinstance(v, (list, tuple)) or len(v) < n:
            return None
        try:
            out = [float(a) for a in v[:n]]
        except (TypeError, ValueError):
            return None
        return out if all(math.isfinite(a) for a in out) else None

    pos = nums(data.get("position"), 3)
    if pos is None or not any(pos):
        return None
    imu = data.get("imu_state")
    rpy = nums(imu.get("rpy") if isinstance(imu, dict) else None, 3) or nums(rpy_fallback, 3)
    if rpy is None:
        return None
    out = {"x": pos[0], "y": pos[1], "yaw": rpy[2], "z": pos[2], "roll": rpy[0], "pitch": rpy[1]}
    vel = nums(data.get("velocity"), 2)
    if vel is not None:
        out["vx"], out["vy"] = vel
    try:
        wz = float(data.get("yaw_speed"))
        if math.isfinite(wz):
            out["wz"] = wz
    except (TypeError, ValueError):
        pass
    return out


class Backend:
    name = "base"
    gestures: List[str] = GESTURES  # what gesture() accepts on this backend
    performances: List[str] = []  # built-in whole-body routines perform() accepts (r1ai.performances)
    stop_ends_routines = False  # stop() itself asks for Lock mid-routine (then a STOP's restore sends no 2nd FSM)

    def walk(self, vx: float, vy: float, wz: float, duration: float) -> int:
        """Velocity command; the robot stops by itself after `duration` seconds. Returns an SDK code (0 = ok)."""
        raise NotImplementedError

    def stop(self) -> int:
        raise NotImplementedError

    def gesture(self, name: str) -> int:
        raise NotImplementedError

    def set_mode(self, name: str) -> int:
        raise NotImplementedError

    def perform(self, name: str) -> int:
        """Start one of the robot's own routines (a dance, kung fu). Returns the robot's answer code (0 = started)."""
        raise NotImplementedError

    def state(self) -> Dict[str, object]:
        """At least: mode (str or None), fsm_id, rpy [roll, pitch, yaw], joints {name: q}."""
        raise NotImplementedError

    # After a STOP (r1ai.stop_restore): both return the robot's answer code, -1 when the backend can't.
    def release_arms(self) -> int:
        """The arms back to the robot's neutral pose through its own arm service (never ReleaseMode)."""
        return -1

    def restore_fsm(self, fsm_id: int) -> int:
        """Back to Lock (stance) or a walking FSM (stop_restore.HOME_FSMS) after a routine; nothing else."""
        return -1

    def read_arm_q(self) -> Dict[str, float]:
        """Measured positions of the ARM_SDK_JOINTS."""
        raise NotImplementedError

    def write_arm_cmd(self, q: Dict[str, float], weight: float) -> None:
        """Send arm_sdk targets. weight 0..1 blends from the robot's own arm control to ours."""
        raise NotImplementedError

    def refusal(self, code: int) -> Optional[str]:
        """Why the last command came back with this non-zero code, in words for the user, if the backend knows."""
        return None

    def close(self) -> None:
        pass
