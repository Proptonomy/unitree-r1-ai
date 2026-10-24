"""Run a JSON list of robot commands, one after the other, in the background.

    [
      {"gesture": "wave"},
      {"wait": 2},
      {"move": {"turn_deg": 30}},
      {"move": {"forward_m": 0.3, "left_m": 0, "turn_deg": 0}},
      {"stop": true}
    ]

Every step goes through the bridge's normal command path (speed caps, fresh-state and tilt checks,
STOP precedence). A STOP from anywhere aborts the running sequence. Moves wait for their own
duration before the next step starts. Sequences are validated completely before the first step runs.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional

MAX_STEPS = 100
MAX_WAIT_S = 30.0
SETTLE_S = 0.4  # pause after a move, so the robot is still before the next step


class SequenceError(ValueError):
    pass


def validate(steps: Any, gestures: List[str]) -> List[Dict[str, Any]]:
    """Check a sequence completely before anything runs. Returns the steps, normalised."""
    if not isinstance(steps, list) or not steps:
        raise SequenceError("a sequence is a non-empty JSON list of steps")
    if len(steps) > MAX_STEPS:
        raise SequenceError("at most %d steps" % MAX_STEPS)
    out = []
    for i, step in enumerate(steps):
        where = "step %d" % (i + 1)
        if not isinstance(step, dict) or len(step) != 1:
            raise SequenceError("%s: each step is an object with exactly one key (move, gesture, wait, stop)" % where)
        kind, arg = next(iter(step.items()))
        if kind == "move":
            if not isinstance(arg, dict) or not set(arg) <= {"forward_m", "left_m", "turn_deg"} or not arg:
                raise SequenceError("%s: move takes forward_m, left_m and/or turn_deg" % where)
            vals = {k: float(v) for k, v in arg.items()}
            if not all(math.isfinite(v) for v in vals.values()):
                raise SequenceError("%s: move values must be finite numbers" % where)
            out.append({"move": vals})
        elif kind == "gesture":
            if arg not in gestures:
                raise SequenceError("%s: gesture must be one of %s" % (where, ", ".join(gestures)))
            out.append({"gesture": arg})
        elif kind == "wait":
            try:
                s = float(arg)
            except (TypeError, ValueError):
                raise SequenceError("%s: wait takes seconds" % where)
            if not (math.isfinite(s) and 0 <= s <= MAX_WAIT_S):
                raise SequenceError("%s: wait is 0-%d seconds" % (where, MAX_WAIT_S))
            out.append({"wait": s})
        elif kind == "stop":
            out.append({"stop": True})
        else:
            raise SequenceError("%s: unknown step %r (use move, gesture, wait, stop)" % (where, kind))
    return out


class SequenceRunner:
    """One sequence at a time, in a background thread. `cancelled` is checked between and during steps."""

    def __init__(
        self,
        move: Callable[[Dict[str, float]], float],  # runs a move, returns its duration in seconds
        gesture: Callable[[str], None],
        stop: Callable[[], None],
        gesture_time_s: float = 4.0,
    ) -> None:
        self._move, self._gesture, self._stop = move, gesture, stop
        self.gesture_time_s = gesture_time_s
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status: Dict[str, Any] = {"running": False, "step": 0, "total": 0, "error": None, "done": False}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def start(self, steps: List[Dict[str, Any]]) -> None:
        with self._lock:
            if self._status["running"]:
                raise SequenceError("a sequence is already running; stop it first")
            self._cancel.clear()
            self._status = {"running": True, "step": 0, "total": len(steps), "error": None, "done": False, "current": None}
        self._thread = threading.Thread(target=self._run, args=(steps,), name="sequence", daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def _sleep(self, seconds: float) -> bool:
        """Sleep unless cancelled. Returns False when cancelled."""
        return not self._cancel.wait(seconds)

    def _run(self, steps: List[Dict[str, Any]]) -> None:
        error = None
        try:
            for i, step in enumerate(steps):
                if self._cancel.is_set():
                    error = "stopped"
                    break
                with self._lock:
                    self._status.update(step=i + 1, current=step)
                kind, arg = next(iter(step.items()))
                if kind == "move":
                    duration = self._move(arg)
                    if not self._sleep(duration + SETTLE_S):
                        error = "stopped"
                        break
                elif kind == "gesture":
                    self._gesture(arg)
                    if not self._sleep(self.gesture_time_s):
                        error = "stopped"
                        break
                elif kind == "wait":
                    if not self._sleep(arg):
                        error = "stopped"
                        break
                elif kind == "stop":
                    self._stop()
        except Exception as e:  # a refused step (tipped over, no state, robot said no) ends the sequence
            error = "step %d failed: %s" % (self._status.get("step", 0), getattr(e, "detail", None) or e)
            try:
                self._stop()
            except Exception:
                pass
        with self._lock:
            self._status.update(running=False, done=error is None, error=error, current=None)
