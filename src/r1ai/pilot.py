"""AI pilot: walk toward a goal described in words ("the glass door", "the red banner").

Each step: one fresh camera look by the vision model (where is the goal, what is in the way), then
fixed rules decide the move, and the model cannot override them:
- a person within PERSON_STOP_M: no walking forward (turning away or waiting only);
- forward only when at least FORWARD_CLEAR_M looks clear, and never so far that less than STOP_SHORT_M
  would remain to whatever is ahead; the step grows with the open space: STEP_M normally, LONG_STEP_M
  when OPEN_CLEAR_M is clear and nobody is within OPEN_PERSON_M, FAR_STEP_M when FAR_CLEAR_M is clear too
  (a long step is sent as several commands of at most CHUNK_M, with STOP checked between them);
- never backwards (the camera only looks forward);
- turns are clamped to TURN_MIN..TURN_MAX degrees; "scan" turns SCAN_DEG, keeping one direction;
- the run ends when the model says the goal is reached, at the step or forward budget, on STOP, on
  any refused command, or after two failed looks in a row.
Mode "find" only turns: toward the goal when it is in view, FIND_SCAN_DEG at a time when it is not; it
ends when the goal is straight ahead, or "not found" after a full turn without a sighting. It never
steps forward, so it is the safe way to "turn and locate a person".
"stop_when" (Jev only) is a yes/no question asked on every look ("the person is waving"): once its
probability reaches P_STOP_WHEN the run ends, before any other rule.
Every step is logged (what the model saw, what the rules decided) for the viewer.
"""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .obstacle import PolarScan, plan_avoidance

_COMPOUND_GOAL_RE = re.compile(
    r"^(?:(?:go|walk|move)\s+(?:to|toward|near)\s+)?(?P<walk>.+?)\s+"
    r"(?:and\s+then|then|and)\s+"
    r"(?:(?P<photo>take\s+a?\s*(?:photo|picture|pic|shot)\s+of|photograph|snap\s+a?\s*(?:photo|picture|shot)\s+of)|(?:look\s+at|face|find))\s+"
    r"(?P<find>.+)$",
    re.IGNORECASE,
)
_SINGLE_PHOTO_RE = re.compile(
    r"^(?:(?:go|walk|move)\s+(?:to|toward|near)\s+)?(?P<walk>.+?)\s+"
    r"(?:and\s+then|then|and)\s+take\s+a?\s*(?:photo|picture|pic|shot)(?:\s+of\s+it)?$",
    re.IGNORECASE,
)


def parse_compound_goal(goal: str) -> Tuple[str, str, bool]:
    """Parse a natural-language compound instruction into (walk_goal, then_find_goal, take_photo).

    Example: 'go to the thing in the corner and take a photo of the coffee machine'
          -> ('the thing in the corner', 'the coffee machine', True)
    """
    text = (goal or "").strip()
    m = _COMPOUND_GOAL_RE.match(text)
    if m:
        return m.group("walk").strip(), m.group("find").strip(), bool(m.group("photo"))
    m2 = _SINGLE_PHOTO_RE.match(text)
    if m2:
        return m2.group("walk").strip(), "", True
    return text, "", False

PERSON_STOP_M = 1.5
FORWARD_CLEAR_M = 1.0
STEP_M = 0.4
LONG_STEP_M = 0.8  # when the look says the way is open: nobody within ~3 m, nothing close, path clear
OPEN_CLEAR_M, OPEN_PERSON_M = 2.5, 3.0
# Speed: with 4 m or more clear ahead, 1.5 m per look. On 48 venue-sim frames with a known clear distance
# (2026-10-25), Gemini's "path_ahead_clear_m" >= 4 always had >= 2.9 m truly clear, and Jev's "free for 4 m"
# >= 0.85 always >= 3.9 m, so a 1.5 m step leaves at least 1.4 m.
FAR_CLEAR_M, FAR_STEP_M = 4.0, 1.5
# Those numbers are from the sim's camera only, so on a real robot the bridge caps a step at
# REAL_MAX_STEP_M (r1ai bridge --pilot-max-step) until the AI has been checked on real frames.
REAL_MAX_STEP_M = 0.8
CHUNK_M = 0.5  # one walk command; the bridge caps a command at max_vx * max_duration (0.6 m by default)
STOP_SHORT_M = 0.7
# a goal on a wall (an elevator, a door, a panel) is itself what blocks the way: in view, within GOAL_AHEAD_DEG, with
# the camera's obstacle scan blocked at GOAL_BLOCK_M or less in its direction, it counts as reached instead of being
# steered around (which looped: 25 steps of "obstacle ahead, steering left" in front of the sim's elevator). Only when
# the look gives no distance to the goal (Jev's don't); with one, the rules below stop STOP_SHORT_M short of it
GOAL_BLOCK_M = 1.6  # raw scan range (the avoidance messages quote the inflated one, ~0.3 m less)
GOAL_AHEAD_DEG = 45.0
TURN_MIN, TURN_MAX = 10.0, 60.0
SCAN_DEG = 60.0  # the camera sees ~146 deg, so 60 deg steps still overlap; 45 wasted looks
WAIT_S = 1.0
FIND_SCAN_DEG = 60.0  # the head camera sees ~146 deg, so 60 deg steps still overlap
FIND_SLIGHT_DEG = 15.0  # "slightly left/right" without a measured bearing
P_STOP_WHEN = 0.6
# a turn that reverses the previous turn is halved (and halved again on each further reversal), so a
# model whose left/right answers contradict each other makes the robot settle instead of swinging
REVERSE_DAMPING = 0.5


def decide(a: Dict[str, Any], forward_left: float, scan_sign: float, max_step: float = FAR_STEP_M,
           avoid_side: float = 0.0) -> Tuple[Optional[Dict[str, float]], str, bool]:
    """(move or None, why, finished). Pure function: the rules above, applied to one look."""
    action = a.get("action", "wait")
    near = a.get("nearest_person_m")
    clear = a.get("path_ahead_clear_m") or 0.0
    if action == "done" or a.get("goal_reached"):
        return None, "goal reached", True

    scan_raw = a.get("obstacle_scan")
    scan = PolarScan.from_dict(scan_raw) if isinstance(scan_raw, dict) else (scan_raw if isinstance(scan_raw, PolarScan) else None)
    g_seen = a.get("goal_bearing_deg")
    if (scan is not None and a.get("goal_visible") and isinstance(g_seen, (int, float)) and abs(g_seen) <= GOAL_AHEAD_DEG
            and scan.raw_at(float(g_seen)) <= GOAL_BLOCK_M
            and not isinstance(a.get("goal_distance_m"), (int, float))):  # a known distance: the rules below stop short of it
        return None, "goal reached: it is what's ahead (%.1f m at %+.0f deg)" % (scan.raw_at(float(g_seen)), g_seen), True
    if scan is not None and (near is None or near >= PERSON_STOP_M) and not a.get("low_obstacle") and action in ("forward", "turn_left", "turn_right"):
        if isinstance(a.get("goal_bearing_deg"), (int, float)):
            g_deg: Optional[float] = float(a["goal_bearing_deg"])
        elif action == "turn_left":
            g_deg = float(abs(a.get("turn_deg") or 30.0))
        elif action == "turn_right":
            g_deg = -float(abs(a.get("turn_deg") or 30.0))
        else:
            g_deg = 0.0
        cur_side = float(a.get("_avoid_side", avoid_side))
        goal_d = a.get("goal_distance_m")
        if forward_left > 0.05:
            avoid = plan_avoidance(
                scan,
                g_deg,
                goal_distance_m=goal_d,
                avoid_side=cur_side,
                forward_clear_m=FORWARD_CLEAR_M,
                stop_short_m=STOP_SHORT_M,
                turn_min_deg=TURN_MIN,
                turn_max_deg=TURN_MAX,
                max_step_m=min(max_step, forward_left),
            )
            if avoid is not None:
                avoid_move, avoid_why, new_side = avoid
                a["_avoid_side"] = new_side
                return avoid_move, avoid_why, False
            a["_avoid_side"] = 0.0 if action == "forward" else (math.copysign(1.0, cur_side) if cur_side != 0.0 else 0.0)
        if action == "forward" and (goal_d is None or goal_d > scan.forward_clear_m + 0.35):
            clear = min(clear, scan.forward_clear_m)

    if action in ("turn_left", "turn_right"):
        max_t = 30.0 if (scan is not None and avoid_side != 0.0) else TURN_MAX
        deg = min(max(abs(a.get("turn_deg") or 30.0), TURN_MIN), max_t)
        return {"turn_deg": deg if action == "turn_left" else -deg}, "turning %s %.0f deg (%s)" % (action[5:], deg, a.get("goal_bearing")), False
    if action == "scan":
        return {"turn_deg": SCAN_DEG * scan_sign}, "goal not visible: scanning %s" % ("left" if scan_sign > 0 else "right"), False
    if near is not None and near < PERSON_STOP_M:
        return None, "person at %.1f m: waiting" % near, False
    if action == "forward" and a.get("low_obstacle"):
        return None, "%s: waiting" % a["low_obstacle"], False
    if action == "forward":
        if forward_left <= 0.05:
            return None, "forward budget used up", True
        if clear < FORWARD_CLEAR_M:
            return None, "model said forward but only %.1f m clear: waiting" % clear, False
        if "open_ahead" in a:  # Jev: its yes/no answers already decided whether the way is open
            open_ = bool(a["open_ahead"])
        else:
            open_ = clear >= OPEN_CLEAR_M and (near is None or near >= OPEN_PERSON_M)
        cap = (FAR_STEP_M if clear >= FAR_CLEAR_M else LONG_STEP_M) if open_ else STEP_M
        step = min(cap, max_step, clear - STOP_SHORT_M, forward_left)
        goal_d = a.get("goal_distance_m")
        if goal_d is not None:
            step = min(step, max(goal_d - STOP_SHORT_M, 0.0))
        if step < 0.1:
            return None, "too close to step further: treating as reached", True
        return {"forward_m": round(step, 2)}, "forward %.2f m (%.1f m clear)" % (step, clear), False
    return None, "model says %s" % action, False


def decide_find(a: Dict[str, Any], scan_sign: float) -> Tuple[Optional[Dict[str, float]], str, bool]:
    """(move or None, why, finished) for mode "find": turn toward the goal, never forward."""
    side = a.get("goal_bearing") or "not_visible"
    if not a.get("goal_visible") or side == "not_visible":
        return {"turn_deg": FIND_SCAN_DEG * scan_sign}, "not in view: scanning %s" % ("left" if scan_sign > 0 else "right"), False
    if side == "ahead":
        return None, "found: facing it", True
    deg = abs(a.get("goal_bearing_deg") or a.get("turn_deg") or 0.0)
    if not deg:
        deg = FIND_SLIGHT_DEG if side.startswith("slightly") else 30.0
    deg = min(max(deg, TURN_MIN), TURN_MAX)
    left = side in ("left", "slightly_left")
    return {"turn_deg": deg if left else -deg}, "in view %s: turning %.0f deg toward it" % (side.replace("_", " "), deg), False


class PilotRunner:
    def __init__(
        self,
        look: Callable[[str, List[str]], Dict[str, Any]],  # (goal, history) -> {"analysis": {...}, ...}
        move: Callable[[Dict[str, float]], float],  # runs a move through the bridge, returns its duration
        stop: Callable[[], None],
        ready: Callable[[], bool],
        settle_s: float = 0.5,  # camera latency is ~0.15 s on the sim, estimated 0.3-0.5 s on the robot
        max_step_m: float = FAR_STEP_M,  # longest forward step per look
        sense: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,  # the robot's own readings, logged with each look
        scanner: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,  # camera polar obstacle scan per step
        snap: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,  # save a photo when a compound mission finishes
        reflex: Optional[Callable[[], Optional[str]]] = None,  # 10 Hz mid-step emergency brake check while moving
    ) -> None:
        self._look, self._move, self._stop, self._ready = look, move, stop, ready
        self.settle_s, self.max_step_m, self._sense, self._scanner, self._snap, self._reflex = settle_s, max_step_m, sense, scanner, snap, reflex
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._status: Dict[str, Any] = {"running": False, "goal": None, "step": 0, "log": [], "result": None, "max_step_m": max_step_m}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._status)
            st["log"] = list(st["log"])
            return st

    def start(self, goal: str, max_steps: int = 15, max_forward_m: float = 3.0, look: Optional[Callable] = None, engine: str = "", scan: str = "left",
              mode: str = "walk", stop_when: str = "", then_find: str = "", take_photo: bool = False) -> None:
        goal = (goal or "").strip()
        if not goal:
            raise ValueError("give the pilot a goal, e.g. 'the glass door'")
        if len(goal) > 200:
            raise ValueError("keep the goal under 200 characters")
        if not (1 <= max_steps <= 200) or not (0 <= max_forward_m <= 50):
            raise ValueError("max_steps 1-200, max_forward_m 0-50")
        if mode not in ("walk", "find", "roam"):
            raise ValueError("mode must be 'walk', 'find' or 'roam'")
        stop_when = (stop_when or "").strip()
        if len(stop_when) > 200:
            raise ValueError("keep stop_when under 200 characters")
        parsed_walk, parsed_find, parsed_photo = parse_compound_goal(goal) if (mode == "walk" and not then_find) else (goal, then_find.strip(), take_photo)
        walk_goal = parsed_walk or goal
        find_goal = (then_find or parsed_find).strip()
        do_photo = bool(take_photo or parsed_photo)
        with self._lock:
            if self._status["running"]:
                raise ValueError("the pilot is already running; stop it first")
            self._cancel.clear()
            self._status = {"running": True, "goal": walk_goal, "then_find": find_goal or None, "take_photo": do_photo,
                            "photo": None, "step": 0, "log": [], "result": None, "engine": engine, "max_step_m": self.max_step_m,
                            "mode": mode, "stop_when": stop_when or None, "phase": "starting", "phase_since": time.time()}
            self._mode, self._stop_when = mode, stop_when
            self._then_find, self._take_photo = find_goal, do_photo
            self._run_look = look or self._look
            self._first_scan = -1.0 if scan == "right" else 1.0
        threading.Thread(target=self._run, args=(walk_goal, max_steps, max_forward_m), name="pilot", daemon=True).start()

    def cancel(self) -> None:
        self._cancel.set()

    def _look_unless_cancelled(self, goal: str, history: List[str]) -> Optional[Dict[str, Any]]:
        """The look, or None as soon as STOP is pressed: a look takes 4-10 s, and the run must not keep showing
        "running" that long after STOP. An abandoned look finishes in the background and is ignored."""
        done, box = threading.Event(), {}
        fn, stop_when = self._run_look, self._stop_when

        def work() -> None:
            try:
                box["look"] = fn(goal, list(history), stop_when=stop_when) if stop_when else fn(goal, list(history))
            except Exception as e:
                box["error"] = e
            finally:
                done.set()

        threading.Thread(target=work, name="pilot-look", daemon=True).start()
        while not done.wait(0.05):
            if self._cancel.is_set():
                return None
        if "error" in box:
            raise box["error"]
        return box["look"]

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

    def _sensors(self) -> Optional[Dict[str, Any]]:
        if self._sense is None:
            return None
        try:
            return self._sense()
        except Exception:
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
        scanned = 0.0  # find mode: degrees turned while the goal was out of view
        last_turn, reversals = 0.0, 0
        turn_gain = 1.0  # online calibration: measured bearing change / commanded turn
        prev_bearing: Optional[float] = None
        avoid_side = 0.0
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
                    look = self._look_unless_cancelled(goal, history)
                    if look is None:
                        result = "stopped"
                        break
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
                a = dict(look["analysis"])
                if self._mode == "walk" and self._scanner is not None and "obstacle_scan" not in a:
                    try:
                        sc = self._scanner()
                        if sc is not None:
                            a["obstacle_scan"] = sc
                    except Exception:
                        pass
                cur_bearing = a.get("goal_bearing_deg")
                if self._mode == "walk" and not a.get("planned_path") and last_turn and prev_bearing is not None and isinstance(cur_bearing, (int, float)):
                    measured_shift = prev_bearing - float(cur_bearing)
                    if last_turn * measured_shift > 0 and abs(last_turn) >= 8.0 and prev_bearing * float(cur_bearing) > 0:
                        obs_gain = min(max(measured_shift / last_turn, 0.6), 1.5)
                        turn_gain = 0.75 * turn_gain + 0.25 * obs_gain
                prev_bearing = float(cur_bearing) if (isinstance(cur_bearing, (int, float)) and not a.get("planned_path")) else None
                # scan toward where the goal was last seen, so a goal that slipped out of view is found again quickly
                if a.get("goal_bearing") in ("left", "slightly_left"):
                    scan_sign = 1.0
                elif a.get("goal_bearing") in ("right", "slightly_right"):
                    scan_sign = -1.0
                stop_p = (a.get("probabilities") or {}).get("stop_when")
                if self._stop_when and stop_p is not None and stop_p >= P_STOP_WHEN:
                    move, why, finished = None, "stop condition met: %s (p=%.2f)" % (self._stop_when, stop_p), True
                elif self._mode == "find":
                    if a.get("goal_visible") and (a.get("goal_bearing") or "not_visible") != "not_visible":
                        scanned = 0.0
                    move, why, finished = decide_find(a, scan_sign)
                    if move is not None and "scanning" in why:
                        scanned += abs(move["turn_deg"])
                        if scanned >= 360.0 - 1e-6:  # this turn would complete the circle: everything has been in view once
                            move, why, finished = None, "not found after a full turn", True
                else:
                    move, why, finished = decide(a, forward_left, scan_sign, self.max_step_m, avoid_side=avoid_side)
                    avoid_side = float(a.get("_avoid_side", 0.0))
                    if move and move.get("turn_deg") and abs(turn_gain - 1.0) > 0.04 and "scanning" not in why:
                        cal_deg = min(max(abs(move["turn_deg"]) / turn_gain, TURN_MIN), TURN_MAX)
                        move = dict(move, turn_deg=round(cal_deg if move["turn_deg"] > 0 else -cal_deg, 1))
                        why += " (cal %.2fx)" % turn_gain
                turn = (move or {}).get("turn_deg", 0.0)
                if turn and last_turn and turn * last_turn < 0 and "obstacle" not in why and not a.get("planned_path"):
                    reversals += 1
                    damped = max(TURN_MIN, abs(turn) * REVERSE_DAMPING ** reversals)
                    if damped < abs(turn):
                        move = dict(move, turn_deg=damped if turn > 0 else -damped)
                        why += " (direction reversed: damped to %.0f deg)" % damped
                elif (move or {}).get("forward_m"):
                    reversals = 0
                # only turns toward a goal in view count: a scan followed by the first turn back is not a contradiction
                seen_now = bool(a.get("goal_visible")) and (a.get("goal_bearing") or "not_visible") != "not_visible" and "obstacle" not in why
                last_turn = turn if (turn and seen_now) else 0.0
                log_entry = {"step": step, "at": look.get("at"), "seconds": look.get("seconds"), "summary": a.get("summary"),
                             "model": look.get("model"), "fallback": look.get("fallback"),
                             "probabilities": a.get("probabilities"),
                             "goal": a.get("goal_bearing") if a.get("goal_distance_m") is None else "%s, %s m" % (a.get("goal_bearing"), a.get("goal_distance_m")), "decision": why, "move": move,
                             "sensors": self._sensors()}
                if "stop_check" in a:  # explore's own check of its stop condition (bridge roam_look)
                    log_entry["stop_check"] = a["stop_check"]
                if "obstacle_scan" in a:
                    sc_val = a["obstacle_scan"]
                    log_entry["obstacle_scan"] = sc_val.as_dict() if hasattr(sc_val, "as_dict") else sc_val
                if "planned_path" in a:
                    log_entry["planned_path"] = a["planned_path"]
                    with self._lock:
                        self._status["planned_path"] = a["planned_path"]
                self._log(log_entry)
                history.append("%s -> %s" % (a.get("action"), why))
                if finished:
                    if self._mode == "walk" and "reached" in why and getattr(self, "_then_find", ""):
                        next_goal = self._then_find
                        self._then_find = ""
                        self._mode = "find"
                        scanned = 0.0
                        last_turn, reversals = 0.0, 0
                        history.clear()
                        with self._lock:
                            self._status["goal"] = next_goal
                            self._status["mode"] = "find"
                        self._log({"step": step, "decision": "reached %s; now turning to find %s" % (goal, next_goal), "move": None})
                        goal = next_goal
                        continue
                    result = why
                    if getattr(self, "_take_photo", False) and self._snap is not None and ("reached" in why or why.startswith("found")):
                        try:
                            ph = self._snap(goal)
                            if ph is not None:
                                with self._lock:
                                    self._status["photo"] = ph
                                result = "%s; photo saved" % why
                        except Exception:
                            pass
                    break
                if move is None:
                    self._phase("waiting")
                    if self._cancel.wait(WAIT_S):
                        result = "stopped"
                        break
                    continue
                self._phase("moving")
                fwd = move.get("forward_m", 0.0)
                parts = [dict(move)] if fwd <= CHUNK_M + 1e-9 else [{"forward_m": round(fwd / n, 3)} for n in [math.ceil(fwd / CHUNK_M - 1e-9)] for _ in range(n)]
                cancelled = False
                for i, part in enumerate(parts):
                    duration = self._move(part)
                    forward_left -= part.get("forward_m", 0.0)
                    # Poll at 10 Hz during forward movement so an unexpected object or person triggers an immediate stop
                    settle_tail = self.settle_s if i == len(parts) - 1 else 0.0
                    move_end = time.monotonic() + duration
                    total_end = move_end + settle_tail
                    emerg_stop = None
                    while True:
                        now_m = time.monotonic()
                        rem = total_end - now_m
                        if rem <= 0:
                            break
                        if self._cancel.wait(min(0.10, rem)):
                            cancelled = True
                            break
                        if part.get("forward_m", 0.0) > 0 and self._reflex is not None and time.monotonic() < move_end:
                            try:
                                emerg_stop = self._reflex()
                            except Exception:
                                emerg_stop = None
                            if emerg_stop:
                                try:
                                    self._stop()
                                except Exception:
                                    pass
                                self._log({"step": step, "decision": emerg_stop, "move": {"emergency_stop": True}})
                                break
                    if cancelled or emerg_stop:
                        break
                if cancelled:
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
