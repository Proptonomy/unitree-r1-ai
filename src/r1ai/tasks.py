"""Tasks: a sentence turned into a short chain of skills, run one after the other.

    "Find the elevator and press the call button (light in circle means success)"
    -> walk_to "the elevator" -> reach "the elevator call button" -> press it -> check "the light ring around the
       elevator call button is lit" (one retry of reach + press if it isn't)

Skills (every one bounded; STOP or a refused command ends the whole task):
- find <target>: turn in place until the target is straight ahead (the pilot's find mode);
- walk_to <target>: walk until close to it (the pilot's walk mode; a remembered landmark of that name helps);
- reach <target>: small steps until the target (a button, a switch) is inside the right arm's reach, measured in 3D
  from the camera (the vision model's box + monocular depth);
- press <target>: an arm motion aimed at the target's measured position (needs reach just before it);
- check <question>: a yes/no question about the camera image; the task's success test;
- gesture <name>, photo <subject>, wait <seconds>.

plan_rules() covers the common phrasings without a model call; anything else goes to the vision model's planner
(SceneAnalyzer.plan_task), and every plan, whoever wrote it, goes through validate() before a step runs.
The skills themselves are callables the bridge passes in (TaskRunner(skills=...)), so this module never moves the
robot on its own and the tests run without one.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

SKILLS = ("find", "walk_to", "reach", "press", "check", "gesture", "photo", "wait")
MAX_STEPS = 12
MAX_TARGET = 80
MAX_WAIT_S = 20.0
CHECK_RETRIES = 1  # a failed check right after a press: reach + press once more, then check again


class TaskError(ValueError):
    pass


def validate(steps: Any, gestures: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """A clean copy of the plan, or TaskError: known skills only, short text fields, press only right after reach."""
    if not isinstance(steps, list) or not steps:
        raise TaskError("a task needs a list of steps")
    if len(steps) > MAX_STEPS:
        raise TaskError("at most %d steps" % MAX_STEPS)
    out: List[Dict[str, Any]] = []
    for i, s in enumerate(steps):
        if not isinstance(s, dict) or s.get("skill") not in SKILLS:
            raise TaskError("step %d: skill must be one of %s" % (i + 1, ", ".join(SKILLS)))
        skill = s["skill"]
        step: Dict[str, Any] = {"skill": skill}
        if skill in ("find", "walk_to", "reach", "press", "photo"):
            target = str(s.get("target") or "").strip()
            if not target and skill != "photo":
                raise TaskError("step %d (%s): what to %s?" % (i + 1, skill, skill.replace("_", " ")))
            step["target"] = target[:MAX_TARGET]
        elif skill == "check":
            q = str(s.get("question") or s.get("target") or "").strip()
            if not q:
                raise TaskError("step %d (check): which yes/no question?" % (i + 1))
            step["question"] = q[:160]
        elif skill == "gesture":
            name = str(s.get("name") or s.get("target") or "").strip()
            if gestures is not None and name not in gestures:
                raise TaskError("step %d: unknown gesture %r" % (i + 1, name))
            step["name"] = name
        elif skill == "wait":
            try:
                sec = float(s.get("seconds", 1.0))
            except (TypeError, ValueError):
                raise TaskError("step %d (wait): seconds must be a number" % (i + 1))
            if not (sec == sec) or sec < 0 or sec > MAX_WAIT_S:  # NaN fails the first test
                raise TaskError("step %d (wait): 0-%.0f s" % (i + 1, MAX_WAIT_S))
            step["seconds"] = sec
        if skill == "press" and (not out or out[-1]["skill"] != "reach"):
            out.append({"skill": "reach", "target": step["target"]})  # the arm needs a fresh 3D fix right before
        out.append(step)
    if len(out) > MAX_STEPS:
        raise TaskError("at most %d steps" % MAX_STEPS)
    return out


# -- rules for the common phrasings --------------------------------------------------------------------------------
# "(light in circle means success)", "success is ...": the check at the end. Not "until ...": that is the pilot's own stop
# condition (vision.parse_command), so such sentences are left to it
_SUCCESS = re.compile(r"\(([^)]*)\)\s*$|[,;:]?\s*(?:success\s+(?:is|means|when)|it worked if)\s+(.+)$", re.I)
_SPLIT = re.compile(r"\s*(?:,\s*)?(?:\band then\b|\bthen\b|\band\b|;)\s*|\s*,\s*", re.I)
# what people call an elevator's call button: the name a vision model knows best
_CALL_BUTTON = re.compile(r"\b(?:fetch|summon|hall|hail|lift call|elevator call)\s+button\b", re.I)
_VERBS = [
    ("press", re.compile(r"^(?:press|push|click|hit|tap)\s+(?:on\s+)?(.+)$", re.I)),
    ("walk_to", re.compile(r"^(?:go|walk|move|head|drive)\s+(?:over\s+)?(?:to|toward|towards|up to)\s+(.+)$", re.I)),
    ("find", re.compile(r"^(?:find|locate|look for|search for|search|turn to|face)\s+(.+)$", re.I)),
    ("photo", re.compile(r"^(?:take|snap)\s+an?\s*(?:photo|picture|pic|shot)(?:\s+of\s+(.+))?$", re.I)),
    ("wait", re.compile(r"^wait\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?$", re.I)),
]


def _noun(s: str) -> str:
    s = re.sub(r"\s+(?:please|now)$", "", s.strip().rstrip(".!"), flags=re.I)
    s = _CALL_BUTTON.sub("call button", s)
    return s if re.match(r"^(?:the|a|an|that|this|my|your)\b", s, re.I) else "the " + s


def _check_question(success: str, press_target: str) -> str:
    """'light in circle means success' -> a yes/no statement about the image."""
    s = success.strip().rstrip(".")
    s = re.sub(r"\s+(?:means|=|is)\s+(?:success|done|it worked)$", "", s, flags=re.I)
    s = re.sub(r"^(?:success\s+(?:is|means|when)\s+)", "", s, flags=re.I)
    if re.search(r"\blight|\blit\b|\bglow", s, re.I) and press_target:
        if re.search(r"circle|ring|around", s, re.I):
            return "the light ring around %s is lit" % press_target
        return "%s is lit" % press_target
    return s


def plan_rules(text: str, gestures: Optional[List[str]] = None) -> Optional[List[Dict[str, Any]]]:
    """A plan for 'find X and press Y (Z means success)' and similar chains, or None (then the model plans)."""
    t = text.strip().rstrip(".!")
    if re.search(r"\s(?:until|till|stop when)\s", t, re.I):
        return None
    success = ""
    m = _SUCCESS.search(t)
    if m:
        success = (m.group(1) or m.group(2) or "").strip()
        t = t[:m.start()].strip().rstrip(",;")
    clauses = [c for c in _SPLIT.split(t) if c and c.strip()]
    if len(clauses) < 2 and not success and not _VERBS[0][1].match(t):
        return None  # one plain command (not a press): the chat's own parser handles it
    steps: List[Dict[str, Any]] = []
    press_target = ""
    for c in clauses:
        for skill, rx in _VERBS:
            mm = rx.match(c.strip())
            if mm:
                if skill == "wait":
                    steps.append({"skill": "wait", "seconds": float(mm.group(1))})
                elif skill == "photo":
                    steps.append({"skill": "photo", "target": _noun(mm.group(1)) if mm.group(1) else ""})
                else:
                    target = _noun(mm.group(1))
                    if skill == "press":
                        # "the fetch/call button" right after "the elevator" is the elevator's button
                        prev = next((s["target"] for s in reversed(steps) if s["skill"] in ("find", "walk_to")), "")
                        base = re.sub(r"^the\s+", "", prev, flags=re.I)
                        if base and base.lower() not in target.lower() and re.search(r"\bbutton\b|\bswitch\b", target, re.I):
                            target = "the %s %s" % (base, re.sub(r"^the\s+", "", target, flags=re.I))
                        press_target = target
                    steps.append({"skill": skill, "target": target})
                break
        else:
            g = c.strip().lower().replace(" ", "_")
            if gestures and g in gestures:
                steps.append({"skill": "gesture", "name": g})
            else:
                return None  # a clause the rules don't know: let the model plan the whole sentence
    # pressing means getting close: a find before a press becomes a walk
    for i, s in enumerate(steps):
        if s["skill"] == "find" and any(x["skill"] == "press" for x in steps[i + 1:]):
            s["skill"] = "walk_to"
    if success:
        steps.append({"skill": "check", "question": _check_question(success, press_target)})
    return steps


def describe(steps: List[Dict[str, Any]]) -> str:
    """One line per plan for the chat: 'walk to the elevator → reach … → press … → check: …'."""
    def one(s: Dict[str, Any]) -> str:
        k = s["skill"]
        if k == "check":
            return "check: " + s["question"]
        if k == "gesture":
            return s["name"].replace("_", " ")
        if k == "wait":
            return "wait %g s" % s["seconds"]
        return ("%s %s" % (k.replace("_", " "), s.get("target", ""))).strip()
    return " → ".join(one(s) for s in steps)


# -- running a plan --------------------------------------------------------------------------------------------------
Skill = Callable[..., Dict[str, Any]]


class TaskRunner:
    """Runs one validated plan at a time in the background. skills maps a skill name to a callable
    (step dict, cancel Event) -> {"ok": bool, "detail": str, ...}; each must give up quickly once cancel is set."""

    def __init__(self, skills: Dict[str, Skill], stop: Optional[Callable[[], Any]] = None) -> None:
        self.skills = skills
        self._stop = stop
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status: Dict[str, Any] = {"running": False, "text": "", "plan": [], "step": 0, "log": [], "result": None,
                                        "ok": None}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status, plan=list(self._status["plan"]), log=list(self._status["log"]))

    def start(self, steps: List[Dict[str, Any]], text: str = "", planner: str = "") -> Dict[str, Any]:
        missing = sorted({s["skill"] for s in steps} - set(self.skills))
        if missing:
            raise TaskError("this bridge can't %s" % ", ".join(missing))
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise TaskError("a task is already running; stop it first")
            self._cancel.clear()
            self._status = {"running": True, "text": text, "plan": steps, "planner": planner, "step": 0, "log": [],
                            "result": None, "ok": None, "started": time.time(), "summary": describe(steps)}
            self._thread = threading.Thread(target=self._run, args=(steps,), daemon=True, name="task")
            self._thread.start()
        return self.status()

    def cancel(self) -> None:
        self._cancel.set()

    def _log(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._status["log"].append(dict(entry, at=time.strftime("%H:%M:%S")))
            del self._status["log"][:-40]

    def _do(self, i: int, step: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._status["step"] = i + 1
        t0 = time.time()
        try:
            r = self.skills[step["skill"]](step, self._cancel) or {}
        except Exception as e:  # a refused move, no camera, a model error: the task ends here
            r = {"ok": False, "detail": "%s: %s" % (type(e).__name__, getattr(e, "detail", None) or e)}
        r = dict(r, ok=bool(r.get("ok")))
        self._log(dict(step=i + 1, skill=step["skill"], what=describe([step]), seconds=round(time.time() - t0, 1),
                       **{k: v for k, v in r.items() if k in ("ok", "detail", "p", "point_body", "height_m", "trace")}))
        return r

    def _run(self, steps: List[Dict[str, Any]]) -> None:
        ok, result = True, "done"
        retries = 0
        i = 0
        last_press = -1
        try:
            while i < len(steps):
                if self._cancel.is_set():
                    ok, result = False, "stopped"
                    break
                step = steps[i]
                r = self._do(i, step)
                if self._cancel.is_set():
                    ok, result = False, "stopped"
                    break
                if step["skill"] == "press" and r["ok"]:
                    last_press = i
                if not r["ok"]:
                    # a failed check right after a press: the press may have missed; reach and press once more
                    if step["skill"] == "check" and last_press == i - 1 and retries < CHECK_RETRIES:
                        retries += 1
                        self._log({"step": i + 1, "skill": "retry", "what": "not yet: reaching and pressing again", "ok": True})
                        i = last_press - 1  # the reach right before the press
                        continue
                    ok = False
                    result = "%s: %s" % (describe([step]), r.get("detail") or "no reason given")
                    break
                i += 1
            else:
                result = "done: " + (r.get("detail") or describe([steps[-1]])) if steps else "done"
        finally:
            if not ok and self._stop is not None:
                try:
                    self._stop()
                except Exception:
                    pass
            with self._lock:
                self._status.update(running=False, ok=ok, result=result, finished=time.time())
