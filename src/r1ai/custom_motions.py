"""Proptonomy's upper-body show motions for the R1 AIR MotionLoader.

Only the AIR's eight arm motors move. Unsupported wrist/waist/head slots stay
zero. Continuous choreography is sampled into 10 ms MotionLoader keyframes.
Export the exact presets locally with ``python -m r1ai.custom_motions <folder>``.
This module never connects to the robot.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

# (shoulder pitch, outward shoulder roll, shoulder yaw, elbow), radians.
# Right roll and yaw are mirrored when constructing the 17-slot YAML row.
Arm = Tuple[float, float, float, float]
REST: Arm = (0.3, 0.25, 0.0, 0.97)
YAML_JOINTS = {
    0: "left_shoulder_pitch", 1: "left_shoulder_roll",
    2: "left_shoulder_yaw", 3: "left_elbow",
    7: "right_shoulder_pitch", 8: "right_shoulder_roll",
    9: "right_shoulder_yaw", 10: "right_elbow",
}


def _pose(left: Arm = REST, right: Arm = REST) -> List[float]:
    lp, lr, ly, le = left
    rp, rr, ry, re = right
    return [lp, lr, ly, le, 0.0, 0.0, 0.0,
            rp, -rr, -ry, re, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _ease(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)


def _mix(a: List[float], b: List[float], amount: float) -> List[float]:
    return [x + (y - x) * amount for x, y in zip(a, b)]


def _window(t: float, start: float, end: float, ramp: float) -> float:
    return _ease((t - start) / ramp) * _ease((end - t) / ramp)


def _welcome(t: float) -> List[float]:
    # The left arm presents while the right draws a wave arc. Shoulder roll,
    # yaw and elbow are phase shifted; the hand never just slides sideways.
    wave = _window(t, 1.6, 6.3, 0.9)
    p = 2.0 * math.pi * 0.65 * (t - 1.6)
    left = (-0.45, 0.85 + 0.10 * math.sin(p * 0.35), -0.12, 1.25)
    right = (-1.1 - 0.12 * wave * math.cos(p),
             0.72 + 0.32 * wave * math.sin(p),
             -0.12 + 0.20 * wave * math.sin(p + 0.7),
             0.42 + 0.22 * wave * math.cos(p))
    return _pose(left, right)


def _disco(t: float) -> List[float]:
    # Opposing diagonals with circular shoulder paths and elbow follow-through.
    p = 2.0 * math.pi * 0.23 * t
    def arm(phase):
        return (-0.95 - 0.78 * math.sin(phase),
                0.75 + 0.28 * math.cos(phase),
                0.28 * math.sin(phase + 0.8),
                0.98 + 0.32 * math.sin(phase - 0.7))
    return _pose(arm(p), arm(p + math.pi))


def _ripple(t: float) -> List[float]:
    # Traveling wave: left elbow -> left shoulder -> right shoulder -> right
    # elbow. Each of the eight motors has a different phase, including yaw.
    p = 2.0 * math.pi * 0.30 * t
    left = (-0.65 - 0.45 * math.sin(p - 0.55),
            0.90 + 0.32 * math.sin(p - 1.15),
            0.28 * math.sin(p - 1.7),
            0.75 + 0.42 * math.sin(p))
    right = (-0.65 - 0.45 * math.sin(p - 2.0),
             0.90 + 0.32 * math.sin(p - 2.65),
             0.28 * math.sin(p - 3.1),
             0.75 + 0.42 * math.sin(p - 3.7))
    return _pose(left, right)


def _maestro(t: float) -> List[float]:
    # Right hand traces two conducting loops per left-hand phrase, then both
    # arms open for the cutoff. Continuous loops retain velocity at beat marks.
    p = 2.0 * math.pi * 0.45 * t
    left = (-0.65 + 0.28 * math.cos(p * 0.5),
            0.85 + 0.20 * math.sin(p * 0.5),
            -0.10 + 0.22 * math.cos(p * 0.5 + 0.8),
            0.78 + 0.26 * math.sin(p * 0.5 - 0.4))
    right = (-0.85 + 0.36 * math.cos(p),
             0.62 + 0.23 * math.sin(p),
             0.12 + 0.22 * math.sin(p - 0.5),
             0.63 + 0.25 * math.cos(p - 0.6))
    cutoff = _pose((-0.85, 1.15, -0.1, 1.2), (-0.85, 1.15, -0.1, 1.2))
    return _mix(_pose(left, right), cutoff, _ease((t - 5.5) / 1.2))


def _victory(t: float) -> List[float]:
    # Alternating bent-elbow fist pumps become synchronized for the finale.
    p = 2.0 * math.pi * 0.40 * t
    sync = _ease((t - 3.5) / 1.2)
    def arm(phase):
        return (-1.50 - 0.38 * math.sin(phase),
                0.72 + 0.12 * math.cos(phase),
                -0.12 + 0.12 * math.sin(phase + 0.5),
                0.55 - 0.28 * math.sin(phase - 0.3))
    right = tuple(x + (y - x) * sync for x, y in zip(arm(p + math.pi), arm(p)))
    return _pose(arm(p), right)


def _showtime(t: float) -> List[float]:
    # Four recognizable phrases, crossfaded while both phrases keep moving.
    # Unlike stopping at shared poses, this preserves momentum through the act.
    phrases = [_welcome(t), _ripple(t - 1.8), _disco(t - 4.0), _victory(t - 6.6)]
    result = phrases[0]
    for at, phrase in zip((2.0, 4.3, 7.2), phrases[1:]):
        result = _mix(result, phrase, _ease((t - at) / 1.3))
    curtain = _pose((-0.6, 1.2, -0.2, 1.3), (-0.6, 1.2, -0.2, 1.3))
    return _mix(result, curtain, _ease((t - 9.5) / 1.2))


def _motion(label: str, description: str, duration: float,
            dance: Callable[[float], List[float]]) -> Dict[str, Any]:
    # A single smooth entrance/exit, not a stop at every authored pose. Sample
    # at the real 100 Hz playback rate; MotionLoader still interpolates linearly.
    times = [round(i / 100.0, 2) for i in range(round(duration * 100) + 1)]
    rest = _pose()
    rows = []
    for t in times:
        weight = _window(t, 0.25, duration - 0.25, 1.9)
        rows.append([round(q, 6) for q in _mix(rest, dance(t), weight)])
    return {"label": label, "description": description, "hold": False, "time": times, "q": rows}


PROPTONOMY_MOTIONS: Dict[str, Dict[str, Any]] = {
    "proptonomy_welcome": _motion(
        "Proptonomy Welcome", "A presenting left arm and a flowing right-hand wave with elbow follow-through.",
        8.0, _welcome),
    "disco_spotlight": _motion(
        "Disco Spotlight", "Continuous opposing disco diagonals, round shoulder sweeps, and elbow accents.",
        9.0, _disco),
    "robot_ripple": _motion(
        "Robot Ripple", "A traveling eight-motor wave from left elbow through both shoulders to right elbow.",
        8.0, _ripple),
    "maestro": _motion(
        "Maestro", "Two right-hand conducting loops per left-hand phrase, followed by a broad cutoff.",
        8.0, _maestro),
    "victory_pulse": _motion(
        "Victory Pulse", "Alternating fist pumps build into a synchronized overhead celebration.",
        7.0, _victory),
    "proptonomy_showtime": _motion(
        "Proptonomy Showtime", "A flowing four-act greeting, ripple, disco, and victory show with a curtain pose.",
        12.0, _showtime),
}


def motion_yaml(spec: Dict[str, Any]) -> str:
    """MotionLoader-compatible YAML, with flow-style rows for easy joint inspection."""
    def flow(values):
        # PyYAML's YAML 1.1 loader reads JSON's `1e-06` as a string. Emit fixed
        # decimals so tiny eased angles stay numeric on the robot as well.
        return "[" + ", ".join(format(value, ".6f") for value in values) + "]"

    lines = ["# " + spec["label"], "# " + spec["description"],
             "# Radians; 17 slots. Upper body only; no leg, waist, head, or wrist commands.",
             "hold: false", "time: " + flow(spec["time"]), "q:"]
    lines.extend("  - " + flow(row) for row in spec["q"])
    return "\n".join(lines) + "\n"


def export_motions(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in PROPTONOMY_MOTIONS.items():
        (folder / (name + ".yaml")).write_text(motion_yaml(spec), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local output directory for the six YAML files")
    export_motions(parser.parse_args().folder)
