"""What the bridge needs from a robot. SimRobot and UnitreeR1 both implement this."""

from __future__ import annotations

from typing import Dict, List, Optional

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


class Backend:
    name = "base"
    gestures: List[str] = GESTURES  # what gesture() accepts on this backend
    performances: List[str] = []  # built-in whole-body routines perform() accepts (r1ai.performances)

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
