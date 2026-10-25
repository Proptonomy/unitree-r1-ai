"""Unitree's own whole-body routines on the R1: dances and martial-arts sets built into the firmware.

Each one is a state of the robot's motion state machine (FSM), started with SET_FSM_ID, the same call as a mode
change. Ids from unitree_webrtc_connect's R1_FSM table; none of them has been tried on our AIR yet. The robot
answers 1003 if its firmware doesn't have a routine and 1001 if it refuses the switch from the current state
(most are reachable only from Lock, i.e. standing still). No handstand or cartwheel is listed: if the firmware
has one, its id has to come from the robot itself (docs/advanced-motions.md).
Guessing ids over Wi-Fi is not an option: an unknown id may start any motion.

Off unless the bridge runs with --allow-performances, never reachable through the MCP tools, and only from
standing still. STOP asks the robot back to Lock; whether it accepts that mid-routine is not known yet, so the
remote's emergency stop (L2 + B) is the real way out.
"""

from typing import Dict, NamedTuple, Optional


class Performance(NamedTuple):
    fsm: str  # name in unitree_webrtc_connect's R1_FSM
    fsm_id: int
    label: str
    sim_s: float  # how long the simulator plays it (the real lengths are not measured)


PERFORMANCES: Dict[str, Performance] = {
    "dance1": Performance("Dance1", 601, "Dance 1", 20.0),
    "dance2": Performance("Dance2", 602, "Dance 2", 20.0),
    "dance3": Performance("Dance3", 603, "Dance 3", 20.0),
    "twist": Performance("Twist", 604, "Twist dance", 15.0),
    "kungfu": Performance("KungFu", 607, "Kung fu", 20.0),
    "jeet_kune_do": Performance("JeetKuneDo", 608, "Jeet Kune Do", 20.0),
}
BY_FSM_ID: Dict[int, str] = {p.fsm_id: name for name, p in PERFORMANCES.items()}

MIN_BATTERY_PCT = 30  # a routine is a minute of full-body effort; don't start one on a low battery
CLEAR_RADIUS_M = 3.0  # what the viewer asks you to confirm is empty around the robot

# SET_FSM_ID answers, in words
REFUSALS: Dict[int, str] = {
    1001: "the robot refused to switch from its current state (most routines start only from standing still, mode stance)",
    1002: "the robot refused to switch from its current state",
    1003: "this robot's firmware doesn't have that routine",
}


def refusal(code: int) -> Optional[str]:
    return REFUSALS.get(code)
