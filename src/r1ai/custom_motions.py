"""Proptonomy's upper-body show motions for the R1 AIR MotionLoader.

Only the AIR's eight arm motors move. Unsupported wrist/waist/head slots stay
zero. Unitree linearly interpolates YAML, so bake easing into 50 ms keyframes.
Export the exact presets locally with ``python -m r1ai.custom_motions <folder>``.
This module never connects to the robot.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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


def _motion(label: str, description: str, beats: Sequence[Tuple[float, List[float]]]) -> Dict[str, Any]:
    """Beat times are absolute seconds; quintic easing rests at every beat."""
    times, rows = [0.0], [list(beats[0][1])]
    for (t0, q0), (t1, q1) in zip(beats, beats[1:]):
        samples = math.ceil((t1 - t0) / 0.05)
        for i in range(1, samples + 1):
            u = i / samples
            blend = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
            times.append(round(t0 + (t1 - t0) * u, 6))
            rows.append([round(a + (b - a) * blend, 6) for a, b in zip(q0, q1)])
    return {"label": label, "description": description, "hold": False, "time": times, "q": rows}


_OPEN: Arm = (-0.6, 0.85, 0.0, 1.1)
_UP: Arm = (-1.65, 0.55, 0.0, 1.0)
_WAVE_IN: Arm = (-1.25, 0.55, -0.15, 0.65)
_WAVE_OUT: Arm = (-1.25, 0.95, 0.15, 0.65)
_FORWARD: Arm = (-0.7, 0.38, 0.0, 1.1)
_LOW: Arm = (0.05, 0.6, 0.0, 1.25)

PROPTONOMY_MOTIONS: Dict[str, Dict[str, Any]] = {
    "proptonomy_welcome": _motion(
        "Proptonomy Welcome", "Open-arm greeting, three right-arm waves, then a host's presentation.",
        [(0.0, _pose()), (0.5, _pose()), (2.0, _pose(_OPEN, _OPEN)),
         (3.3, _pose(_OPEN, _WAVE_IN)), (4.2, _pose(_OPEN, _WAVE_OUT)),
         (5.1, _pose(_OPEN, _WAVE_IN)), (6.0, _pose(_OPEN, _WAVE_OUT)),
         (6.9, _pose(_OPEN, _WAVE_IN)), (7.8, _pose(_OPEN, _WAVE_OUT)),
         (9.2, _pose(_OPEN, _OPEN)), (10.0, _pose(_OPEN, _OPEN)),
         (11.5, _pose()), (12.0, _pose())],
    ),
    "disco_spotlight": _motion(
        "Disco Spotlight", "Alternating diagonal disco poses with a double-arm finale.",
        [(0.0, _pose()), (0.5, _pose()), (2.0, _pose(_UP, _LOW)),
         (3.5, _pose(_LOW, _UP)), (5.0, _pose(_UP, _LOW)),
         (6.5, _pose(_LOW, _UP)), (8.0, _pose(_UP, _LOW)),
         (9.5, _pose(_LOW, _UP)), (11.0, _pose(_UP, _UP)),
         (11.8, _pose(_UP, _UP)), (13.5, _pose()), (14.0, _pose())],
    ),
    "robot_ripple": _motion(
        "Robot Ripple", "A staggered arm ripple: forward, open, lift, and cascade down.",
        [(0.0, _pose()), (0.5, _pose()), (1.5, _pose(_FORWARD)),
         (2.5, _pose(_FORWARD, _FORWARD)), (3.5, _pose(_OPEN, _FORWARD)),
         (4.5, _pose(_OPEN, _OPEN)), (5.7, _pose(_UP, _OPEN)),
         (6.9, _pose(_UP, _UP)), (8.2, _pose(_OPEN, _UP)),
         (9.5, _pose(_OPEN, _OPEN)), (10.7, _pose(REST, _OPEN)),
         (12.0, _pose()), (12.5, _pose())],
    ),
    "maestro": _motion(
        "Maestro", "An opening cue, alternating conducting beats, and a broad final cutoff.",
        [(0.0, _pose()), (0.5, _pose()), (1.8, _pose(_FORWARD, _FORWARD)),
         (2.9, _pose(_WAVE_OUT, _FORWARD)), (4.0, _pose(_FORWARD, _WAVE_OUT)),
         (5.1, _pose(_WAVE_OUT, _FORWARD)), (6.2, _pose(_FORWARD, _WAVE_OUT)),
         (7.3, _pose(_WAVE_OUT, _FORWARD)), (8.4, _pose(_FORWARD, _WAVE_OUT)),
         (9.8, _pose(_OPEN, _OPEN)), (10.5, _pose(_OPEN, _OPEN)),
         (12.0, _pose()), (12.5, _pose())],
    ),
    "victory_pulse": _motion(
        "Victory Pulse", "Three overhead celebration pulses, then a wide hero pose.",
        [(0.0, _pose()), (0.5, _pose()), (2.2, _pose(_UP, _UP)),
         (3.2, _pose(_WAVE_IN, _WAVE_IN)), (4.2, _pose(_UP, _UP)),
         (5.2, _pose(_WAVE_IN, _WAVE_IN)), (6.2, _pose(_UP, _UP)),
         (7.6, _pose(_OPEN, _OPEN)), (8.5, _pose(_OPEN, _OPEN)),
         (10.0, _pose()), (10.5, _pose())],
    ),
    "proptonomy_showtime": _motion(
        "Proptonomy Showtime", "A signature entrance: reveal, ripple, diagonal spotlight, victory finish.",
        [(0.0, _pose()), (0.5, _pose()), (2.0, _pose(_OPEN, _OPEN)),
         (2.8, _pose(_OPEN, _OPEN)), (4.0, _pose(_UP, _OPEN)),
         (5.2, _pose(_UP, _UP)), (6.7, _pose(_LOW, _UP)),
         (8.2, _pose(_UP, _LOW)), (9.7, _pose(_LOW, _UP)),
         (11.2, _pose(_UP, _LOW)), (12.7, _pose(_UP, _UP)),
         (13.7, _pose(_WAVE_IN, _WAVE_IN)), (14.7, _pose(_UP, _UP)),
         (16.0, _pose(_OPEN, _OPEN)), (17.0, _pose(_OPEN, _OPEN)),
         (18.5, _pose()), (19.0, _pose())],
    ),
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
