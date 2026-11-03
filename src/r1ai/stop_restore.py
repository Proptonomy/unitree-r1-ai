"""After a STOP the bridge handled itself: the arms back to neutral, and the walking FSM back if our own routine left it.

STOP itself is unchanged and comes first (sticks centred, pilot / sequence / task / routine ended, queued walks
dropped). Then, only if the bridge itself put the robot somewhere else since the last stop, this brings it back:

- arms: the arm service's own `Release` action (ARM_ACTION 99, the one that already ends a held handshake), when a
  gesture, taught motion or firmware arm action the bridge sent may still be playing (sent less than its length
  ago); not after one that has long finished. Never MotionSwitcher ReleaseMode, never zero torque;
- walking FSM: when a routine the bridge started (`/api/perform`) is still showing, the FSM the robot was in when
  the first of those commands started (recorded then), which can only be Lock (stance) or a walking FSM. On the
  AIR and its sim the stop itself already asks for Lock mid-routine (webrtc.py stop), so the restore sends no second
  SET_FSM_ID there: it checks that the robot left the routine and says so if it didn't.

It never stands the robot up or changes its mode from a state the bridge didn't put it in: seated (SitDown
reports FSM 830 over WebRTC; the joints tell), lying, damped, zero torque, tilted past max_tilt, no fresh state,
or an FSM it doesn't know: then STOP only stops, and `reason` says why nothing was restored.

On by default; `r1ai bridge --no-restore-on-stop` turns it off. Not reachable from the MCP mode tools: only the
bridge's own /api/stop runs it.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional

# FSMs a restore may go back to: Lock (stance) and the walking controllers (unitree_webrtc_connect's R1_FSM).
# Not the arm-SDK walking FSMs, not damping, sitting, lying or zero torque.
HOME_FSMS: Dict[int, str] = {4: "Lock", 811: "Run", 814: "Walk", 815: "AmpLocomotion", 830: "Loco20Dof"}
HOME_MODES = ("locomotion", "stance")

# Seated (SitDown) on the AIR: FSM stays 830, but left_knee ~1.73 and left_hip_pitch ~-1.37 (CLAUDE.md). Walking
# swings the knee to ~1.1 at most and the hip pitch to ~-0.7, so these leave a wide margin either way.
SEATED_KNEE = 1.4
SEATED_HIP_PITCH = -1.0
# how long after it was sent an arm action may still be playing: gestures take 4-9 s on the AIR, held poses
# (handshake, high five, hug) 3 s more until their own Release
ARMS_BUSY_S = 13.0


def looks_seated(state: Dict[str, Any]) -> bool:
    j = state.get("joints") or {}
    knee, hip = j.get("left_knee"), j.get("left_hip_pitch")
    return (isinstance(knee, (int, float)) and isinstance(hip, (int, float))
            and knee > SEATED_KNEE and hip < SEATED_HIP_PITCH)


def tilt(state: Dict[str, Any]) -> float:
    rpy = state.get("rpy") or [0.0, 0.0, 0.0]
    try:
        return max(abs(float(rpy[0])), abs(float(rpy[1])))
    except (TypeError, ValueError, IndexError):
        return math.inf


def why_not(state: Dict[str, Any], max_tilt: float) -> Optional[str]:
    """Why this robot state must not be restored, or None when it may."""
    if not state.get("connected"):
        return "no fresh robot state"
    if state.get("fallen"):
        return "the robot looks tipped over"
    if looks_seated(state):
        return "the robot looks seated (SitDown)"
    mode = state.get("mode")
    if mode not in HOME_MODES and mode != "performing":
        return "the robot is in mode %s, which the bridge didn't put it in" % (mode or "unknown")
    t = tilt(state)
    if not t <= max_tilt:
        return "the robot is tilted %.0f deg (limit %.0f)" % (math.degrees(t), math.degrees(max_tilt))
    return None


class StopRestore:
    """What the bridge started since the last stop (arm actions, routines, and the FSM before them), and what a
    STOP should bring back. Thread-safe; the bridge calls note() when it sends a command and plan() on /api/stop."""

    def __init__(self, enabled: bool = True, max_tilt: float = 0.6) -> None:
        self.enabled = enabled
        self.max_tilt = max_tilt
        self._lock = threading.Lock()
        self._arms_until = 0.0  # monotonic time until which an arm action the bridge sent may still be playing
        self._routine = False  # a routine went out since the last stop
        self._home: Optional[int] = None  # the FSM the first routine since the last stop started from, if a home FSM
        self._home_known = False
        self.last: Dict[str, Any] = {}  # the last stop's restore, for /api/state

    def note(self, kind: str, state: Dict[str, Any], busy_s: float = ARMS_BUSY_S, now: Optional[float] = None) -> None:
        """A gesture, taught motion or arm action ("arms", playing for up to busy_s) or a routine ("routine") is
        about to go out; state is the robot's just before it."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if kind == "routine":
                if not self._routine:  # the first routine since the last stop: the FSM it starts from
                    fsm = state.get("fsm_id")
                    ok = (isinstance(fsm, int) and fsm in HOME_FSMS and state.get("mode") in HOME_MODES
                          and why_not(state, self.max_tilt) is None)
                    self._home, self._home_known = (fsm if ok else None), True
                self._routine = True
            else:
                self._arms_until = max(self._arms_until, now + max(0.0, busy_s))

    def plan(self, state: Dict[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
        """What to do after this stop (and forget what was recorded). Keys: arms (bool), fsm (int or None),
        reason (why something was not restored, or None)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            arms, routine, home, known = now < self._arms_until, self._routine, self._home, self._home_known
            self._arms_until = 0.0
            self._routine = self._home_known = False
            self._home = None
        out: Dict[str, Any] = {"arms": False, "fsm": None, "reason": None}
        if not (arms or routine):
            return out
        if not self.enabled:
            out["reason"] = "restore on stop is off (--no-restore-on-stop)"
            return out
        bad = why_not(state, self.max_tilt)
        if bad:
            out["reason"] = bad + "; STOP only stopped it"
            return out
        out["arms"] = arms
        fsm = state.get("fsm_id")
        if routine and (state.get("mode") == "performing" or fsm != home):
            if home is None:
                out["reason"] = ("the FSM before the routine is unknown" if known else "no FSM was recorded") + "; not changing modes"
            elif state.get("mode") == "performing" or fsm not in HOME_FSMS:
                out["fsm"] = home
            # else the robot already went back to a home FSM by itself (the stop's own Lock): leave it there
        return out
