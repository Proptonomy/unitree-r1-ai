"""Run a JSON list of robot commands, one after the other, in the background.

    [
      {"gesture": "wave"},
      {"wait": 2},
      {"move": {"turn_deg": 30}},
      {"move": {"forward_m": 0.3, "left_m": 0, "turn_deg": 0}},
      {"stop": true}
    ]

Every step goes through the bridge's normal command path (speed caps, fresh-state and tilt checks,
STOP precedence). A STOP from anywhere aborts the running sequence at once, also in the middle of a
step: a step's robot call runs in a thread of its own, so a gesture the robot acknowledges only when it
has finished (several seconds) never holds the stop. The sequence reports "stopped" right away and starts
no further step; the bridge's own STOP ends what the robot was doing. Moves wait for their own duration
before the next step starts. Sequences are validated completely before the first step runs.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional

MAX_STEPS = 100
MAX_WAIT_S = 30.0
SETTLE_S = 0.4  # pause after a move, so the robot is still before the next step
POLL_S = 0.02  # how often a step's wait looks at the stop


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
    """One sequence at a time, in a background thread. A stop (`cancel`) is checked before each step and
    during each step, including while the robot call of a move or gesture is still running.

    `start(steps, since)` hands `since` (the bridge's stop count when the sequence was started) to every move
    and gesture call, so the bridge can drop a call that would otherwise slip out after a stop."""

    def __init__(
        self,
        move: Callable[[Dict[str, float], Any], float],  # runs a move, returns its duration in seconds
        gesture: Callable[[str, Any], None],
        stop: Callable[[], None],
        gesture_time_s: float = 4.0,
    ) -> None:
        self._move, self._gesture, self._stop = move, gesture, stop
        self.gesture_time_s = gesture_time_s
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._run_id = 0  # a run left behind by a stop never writes over a newer run's status
        self._status: Dict[str, Any] = {"running": False, "step": 0, "total": 0, "error": None, "done": False}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def start(self, steps: List[Dict[str, Any]], since: Any = None) -> None:
        with self._lock:
            if self._status["running"]:
                raise SequenceError("a sequence is already running; stop it first")
            self._cancel = threading.Event()  # a fresh one: a run left behind keeps seeing its own stop
            self._run_id += 1
            self._status = {"running": True, "step": 0, "total": len(steps), "error": None, "done": False, "current": None}
            run = (self._run_id, self._cancel)
        self._thread = threading.Thread(target=self._run, args=(steps, since, run), name="sequence", daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        """Stop the running sequence. Its status says so at once; its thread leaves within POLL_S and starts no
        further step."""
        with self._lock:
            self._cancel.set()
            if self._status["running"]:
                self._status.update(running=False, done=False, error="stopped", current=None)

    @staticmethod
    def _call(cancel: threading.Event, fn: Callable[..., Any], *args: Any) -> "tuple[bool, Any]":
        """Run one robot call in a thread of its own and wait for it, unless a stop comes first.
        Returns (stopped, result); a call that raised raises here. A call left behind by a stop finishes
        on its own: the bridge already sent the robot its STOP, and nothing waits for the call any more."""
        box: Dict[str, Any] = {}
        done = threading.Event()

        def target() -> None:
            try:
                box["value"] = fn(*args)
            except BaseException as e:  # handed to the sequence below
                box["error"] = e
            finally:
                done.set()

        threading.Thread(target=target, name="sequence-step", daemon=True).start()
        while not done.wait(POLL_S):
            if cancel.is_set():
                return True, None
        if cancel.is_set():
            return True, None
        if "error" in box:
            raise box["error"]
        return False, box.get("value")

    def _run(self, steps: List[Dict[str, Any]], since: Any, run: "tuple[int, threading.Event]") -> None:
        run_id, cancel = run

        def sleep(seconds: float) -> bool:  # False when stopped
            return not cancel.wait(seconds)

        def update(**kw: Any) -> None:  # only this run's status, and nothing once a stop has ended it
            with self._lock:
                if self._run_id == run_id and (self._status["running"] or not kw.get("running", True)):
                    self._status.update(**kw)

        error = None
        step_no = 0
        try:
            for i, step in enumerate(steps):
                if cancel.is_set():
                    error = "stopped"
                    break
                step_no = i + 1
                update(step=step_no, current=step)
                kind, arg = next(iter(step.items()))
                if kind == "move":
                    stopped, duration = self._call(cancel, self._move, arg, since)
                    if stopped or not sleep(duration + SETTLE_S):
                        error = "stopped"
                        break
                elif kind == "gesture":
                    stopped, _ = self._call(cancel, self._gesture, arg, since)
                    if stopped or not sleep(self.gesture_time_s):
                        error = "stopped"
                        break
                elif kind == "wait":
                    if not sleep(arg):
                        error = "stopped"
                        break
                elif kind == "stop":
                    self._stop()
        except Exception as e:  # a refused step (tipped over, no state, robot said no) ends the sequence
            error = "stopped" if cancel.is_set() else "step %d failed: %s" % (step_no, getattr(e, "detail", None) or e)
            if not cancel.is_set():
                try:
                    self._stop()
                except Exception:
                    pass
        if cancel.is_set():
            error = "stopped"
        update(running=False, done=error is None, error=error, current=None)
