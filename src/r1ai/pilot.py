"""AI pilot: walk toward a goal described in words ("the glass door", "the red banner").

Each step: one fresh camera look by the vision model (where is the goal, what is in the way), then
fixed rules decide the move, and the model cannot override them:
- a person within PERSON_STOP_M: no walking forward (turning away or waiting only);
- forward only when at least FORWARD_CLEAR_M looks clear, at most STEP_M per step, and never so far
  that less than STOP_SHORT_M would remain to whatever is ahead;
- never backwards (the camera only looks forward);
- turns are clamped to TURN_MIN..TURN_MAX degrees; "scan" turns SCAN_DEG, keeping one direction;
- the run ends when the model says the goal is reached, at the step or forward budget, on STOP, on
  any refused command, or after two failed looks in a row.
Every step is logged (what the model saw, what the rules decided) for the viewer.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

PERSON_STOP_M = 1.5
FORWARD_CLEAR_M = 1.0
STEP_M = 0.4
STOP_SHORT_M = 0.7
TURN_MIN, TURN_MAX = 10.0, 60.0
SCAN_DEG = 45.0
WAIT_S = 2.0


def decide(a: Dict[str, Any], forward_left: float, scan_sign: float) -> Tuple[Optional[Dict[str, float]], str, bool]:
    """(move or None, why, finished). Pure function: the rules above, applied to one look."""
    action = a.get("action", "wait")
    near = a.get("nearest_person_m")
    clear = a.get("path_ahead_clear_m") or 0.0
    if action == "done" or a.get("goal_reached"):
        return None, "goal reached", True
    if action in ("turn_left", "turn_right"):
        deg = min(max(abs(a.get("turn_deg") or 30.0), TURN_MIN), TURN_MAX)
        return {"turn_deg": deg if action == "turn_left" else -deg}, "turning %s %.0f deg (%s)" % (action[5:], deg, a.get("goal_bearing")), False
    if action == "scan":
        return {"turn_deg": SCAN_DEG * scan_sign}, "goal not visible: scanning %s" % ("left" if scan_sign > 0 else "right"), False
    if near is not None and near < PERSON_STOP_M:
        return None, "person at %.1f m: waiting" % near, False
    if action == "forward":
        if forward_left <= 0.05:
            return None, "forward budget used up", True
        if clear < FORWARD_CLEAR_M:
            return None, "model said forward but only %.1f m clear: waiting" % clear, False
        step = min(STEP_M, clear - STOP_SHORT_M, forward_left)
        goal_d = a.get("goal_distance_m")
        if goal_d is not None:
            step = min(step, max(goal_d - STOP_SHORT_M, 0.0))
        if step < 0.1:
            return None, "too close to step further: treating as reached", True
        return {"forward_m": round(step, 2)}, "forward %.2f m (%.1f m clear)" % (step, clear), False
    return None, "model says %s" % action, False


class PilotRunner:
    def __init__(
        self,
        look: Callable[[str, List[str]], Dict[str, Any]],  # (goal, history) -> {"analysis": {...}, ...}
        move: Callable[[Dict[str, float]], float],  # runs a move through the bridge, returns its duration
        stop: Callable[[], None],
        ready: Callable[[], bool],
        settle_s: float = 1.0,
    ) -> None:
        self._look, self._move, self._stop, self._ready = look, move, stop, ready
        self.settle_s = settle_s
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._status: Dict[str, Any] = {"running": False, "goal": None, "step": 0, "log": [], "result": None}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._status)
            st["log"] = list(st["log"])
            return st

    def start(self, goal: str, max_steps: int = 15, max_forward_m: float = 3.0, look: Optional[Callable] = None, engine: str = "", scan: str = "left") -> None:
        goal = (goal or "").strip()
        if not goal:
            raise ValueError("give the pilot a goal, e.g. 'the glass door'")
        if len(goal) > 200:
            raise ValueError("keep the goal under 200 characters")
        if not (1 <= max_steps <= 40) or not (0 <= max_forward_m <= 5):
            raise ValueError("max_steps 1-40, max_forward_m 0-5")
        with self._lock:
            if self._status["running"]:
                raise ValueError("the pilot is already running; stop it first")
            self._cancel.clear()
            self._status = {"running": True, "goal": goal, "step": 0, "log": [], "result": None, "engine": engine,
                            "phase": "starting", "phase_since": time.time()}
            self._run_look = look or self._look
            self._first_scan = -1.0 if scan == "right" else 1.0
        threading.Thread(target=self._run, args=(goal, max_steps, max_forward_m), name="pilot", daemon=True).start()

    def cancel(self) -> None:
        self._cancel.set()

    def _phase(self, phase: str) -> None:
        """looking (waiting on the vision model), moving, waiting, or idle: shown live in the viewer."""
        with self._lock:
            self._status["phase"], self._status["phase_since"] = phase, time.time()

    def activity(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._status.get("running") and self._status.get("phase") == "looking":
                return {"what": "AI pilot look", "model": self._status.get("engine") or "", "since": round(self._status["phase_since"], 2),
                        "step": self._status.get("step")}
        return None

    def _log(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._status["log"].append(entry)
            self._status["log"] = self._status["log"][-40:]

    def _run(self, goal: str, max_steps: int, max_forward_m: float) -> None:
        forward_left = max_forward_m
        history: List[str] = []
        failed = 0
        scan_sign = self._first_scan
        result = "step budget used"
        try:
            for step in range(1, max_steps + 1):
                if self._cancel.is_set():
                    result = "stopped"
                    break
                with self._lock:
                    self._status["step"] = step
                if not self._ready():
                    result = "robot not ready (connection, mode or tilt)"
                    break
                self._phase("looking")
                try:
                    look = self._run_look(goal, history)
                except Exception as e:
                    failed += 1
                    self._log({"step": step, "error": "look failed: %s" % str(e)[:160]})
                    if failed >= 2:
                        result = "two failed looks in a row"
                        break
                    continue
                failed = 0
                if self._cancel.is_set():
                    result = "stopped"
                    break
                a = look["analysis"]
                # scan toward where the goal was last seen, so a goal that slipped out of view is found again quickly
                if a.get("goal_bearing") in ("left", "slightly_left"):
                    scan_sign = 1.0
                elif a.get("goal_bearing") in ("right", "slightly_right"):
                    scan_sign = -1.0
                move, why, finished = decide(a, forward_left, scan_sign)
                self._log({"step": step, "at": look.get("at"), "seconds": look.get("seconds"), "summary": a.get("summary"),
                           "model": look.get("model"), "fallback": look.get("fallback"),
                           "probabilities": a.get("probabilities"),
                           "goal": "%s, %s m" % (a.get("goal_bearing"), a.get("goal_distance_m")), "decision": why, "move": move})
                history.append("%s -> %s" % (a.get("action"), why))
                if finished:
                    result = why
                    break
                if move is None:
                    self._phase("waiting")
                    if self._cancel.wait(WAIT_S):
                        result = "stopped"
                        break
                    continue
                self._phase("moving")
                duration = self._move(move)
                forward_left -= move.get("forward_m", 0.0)
                if self._cancel.wait(duration + self.settle_s):
                    result = "stopped"
                    break
        except Exception as e:  # a refused move (person, tilt, no state) ends the run
            result = "step %d: %s" % (self._status.get("step", 0), getattr(e, "detail", None) or e)
            try:
                self._stop()
            except Exception:
                pass
        with self._lock:
            self._status.update(running=False, result=result, phase="idle", phase_since=time.time())
