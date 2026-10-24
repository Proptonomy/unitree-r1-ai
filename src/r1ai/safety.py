"""Limits that every command passes through before it reaches a backend.

These live in code, not in a prompt: whatever an AI or a script asks for, the
bridge clamps it here.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Tuple


@dataclass
class Limits:
    max_vx: float = 0.3  # m/s forward/backward
    max_vy: float = 0.2  # m/s sideways
    max_wz: float = 0.6  # rad/s turning
    max_duration: float = 2.0  # s per walk command; the robot stops by itself after this
    max_arm_speed: float = 1.5  # rad/s per joint when streaming arm targets
    max_tilt: float = 0.6  # rad of body roll/pitch before we treat the robot as fallen
    arm_hold_timeout: float = 0.5  # s without arm targets before arms freeze
    arm_release_timeout: float = 2.0  # s without arm targets before arms are handed back
    arm_ramp: float = 1.0  # s to blend arm control in and out

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def _clip(v: float, m: float) -> float:
    if not math.isfinite(v):
        return 0.0  # NaN/inf must never become "full speed"
    return max(-m, min(m, v))


def clamp_walk(limits: Limits, vx: float, vy: float, wz: float, duration: float) -> Tuple[Tuple[float, float, float, float], bool]:
    """Clamp a velocity command. Returns the command and whether anything was clipped."""
    out = (
        _clip(vx, limits.max_vx),
        _clip(vy, limits.max_vy),
        _clip(wz, limits.max_wz),
        max(0.0, min(duration, limits.max_duration)) if math.isfinite(duration) else 0.0,
    )
    return out, out != (vx, vy, wz, duration)


def plan_move(limits: Limits, forward_m: float, left_m: float, turn_rad: float) -> Tuple[float, float, float, float, bool]:
    """Turn a relative move into one velocity command (vx, vy, wz, duration).

    The duration is set by whichever axis needs longest at max speed and is
    capped at max_duration, so a big request moves only part of the way.
    Returns the command and whether it was shortened.
    """
    if not all(math.isfinite(v) for v in (forward_m, left_m, turn_rad)):
        return 0.0, 0.0, 0.0, 0.0, False
    t = max(abs(forward_m) / limits.max_vx, abs(left_m) / limits.max_vy, abs(turn_rad) / limits.max_wz, 0.0)
    if t <= 1e-6:
        return 0.0, 0.0, 0.0, 0.0, False
    shortened = t > limits.max_duration
    if shortened:
        scale = limits.max_duration / t
        forward_m, left_m, turn_rad, t = forward_m * scale, left_m * scale, turn_rad * scale, limits.max_duration
    return forward_m / t, left_m / t, turn_rad / t, t, shortened
