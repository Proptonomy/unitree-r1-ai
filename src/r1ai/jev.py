"""Fast yes/no and "where is it" decisions on the robot's camera with Jev (TypeSafe, via OpenRouter).

Jev is a structured decision model: instead of free text it answers typed questions with
probabilities (`noul` = probability of yes, `choice`, `score`) and, from Jev 1.14, a bounding box for
a described target (`box`). Measured on our robot's frames on 2026-10-24: six questions about one
image in 0.7-1.1 s for about $0.00004, with correct answers for "person within 1.5 m" and "way ahead
clear" on all test frames. Gemini needs 6-9 s for a comparable look, so Jev is the pilot's default.

API: POST https://openrouter.ai/api/alpha/decisions (not chat/completions), image in `state`.
Key: OPENROUTER_API_KEY. Image input and `box` are marked early features by TypeSafe: shapes may change.
"""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_STALE_WHERE_RE = re.compile(
    r"\s+(?:straight ahead|slightly (?:left|right) of center|on the (?:left|right)|far to the (?:left|right))$",
    re.IGNORECASE,
)


def normalize_goal_after_turn(goal: str, history: List[str]) -> str:
    """After the robot has already turned or moved (step 2+), strip an initial 'on the left/right' suffix added by
    Walk-to so the vision model still recognises the target once it is centred in front of the robot."""
    if not history:
        return goal
    cleaned = _STALE_WHERE_RE.sub("", goal).strip()
    return cleaned or goal

MODEL = os.environ.get("R1AI_JEV_MODEL", "typesafe/jev-1.14")
URL = "https://openrouter.ai/api/alpha/decisions"
HFOV_DEG = 146.0  # R1 head camera, horizontal; fisheye, so bearings from x are approximate

# probability thresholds for the yes/no answers
P_GOAL_VISIBLE = 0.5
P_REACHED = 0.7
P_PERSON_CLOSE = 0.5
P_PATH_CLEAR = 0.6
# Dogs and other low things: the person question ignores them (0.03-0.05 for a dog at 0.7 m on the
# venue sim). Two extra yes/no questions, measured on sim frames, a real phone frame and 11 frames
# without a dog (2026-10-24): "animal within 1.5 m" 0.75-0.79 at 0.7 m, 0.76 at ~1 m (real),
# 0.35 at 2 m, <= 0.06 without one; "animal, small child or low object within 1 m in front"
# 0.73 at 0.7 m, 0.50-0.55 at ~1 m (real), 0.19 at 2 m, <= 0.20 without one.
P_ANIMAL_CLOSE = 0.5
# Long steps (speed): only when nobody is within ~3 m and nothing else is close. "person within 3 m" read
# 0.28-0.42 for a person at 2 m, 0.07-0.09 at 4 m, 0.06-0.07 with nobody (sim lobby/plaza, 2026-10-24).
P_OPEN_PERSON_3M = 0.15
P_OPEN_OTHER = 0.2
P_OPEN_PATH = 0.85
P_LOW_CLOSE = 0.4
# Long steps: "free for at least 4 m" on 48 venue-sim frames with a known clear distance (2026-10-25): >= 0.85 only
# with >= 3.9 m truly clear (7.0 m mostly); frames 1.2-2.1 m clear read up to 0.68, so lower cut-offs aren't safe.
P_FAR_PATH = 0.85
TURN_DEADBAND_DEG = 12.0
# Jev's box sometimes lands on a similar object (asked for the green pillar, it boxed the red one in 3
# of 5 tries on one sim frame) while its yes/no "is it in the right half?" stayed right (0.99). When the
# two disagree the box is dropped and the pilot turns SIDE_TURN_DEG toward the side the yes/no answer gives.
P_SIDE = 0.8
SIDE_TURN_DEG = 30.0


def questions(goal: str, stop_when: str = "") -> Dict[str, Dict[str, Any]]:
    """One request answers everything a pilot step needs (plus the run's own yes/no stop question, if any)."""
    qs = {
        "goal_visible": {
            "type": "noul",
            "instructions": "Is %s visible in the robot's camera image?" % goal,
            "criteria": {"true": "%s is visible" % goal, "false": "%s is not visible" % goal},
        },
        "goal_box": {"type": "box", "instructions": "%s in the robot camera image" % goal},
        "goal_right": {
            "type": "noul",
            "instructions": "Is %s in the right half of the image (right of the vertical centre line)?" % goal,
            "criteria": {"true": "its centre is right of the image centre", "false": "its centre is left of the image centre, or it is not visible"},
        },
        "goal_reached": {
            "type": "noul",
            "instructions": "Is the robot right at %s: within about 0.7 metres and facing it, so that it fills a large part of the image?" % goal,
            "criteria": {"true": "the robot has reached it", "false": "it is still some distance away or not in view"},
        },
        "person_close": {
            "type": "noul",
            "instructions": "Is a person within about 1.5 metres of the robot? The camera is a wide fisheye about 1 m above the floor; a person that close looks tall, filling most of the image height.",
            "criteria": {"true": "a person is within about 1.5 m", "false": "nobody is that close"},
        },
        "animal_close": {
            "type": "noul",
            "instructions": "Is there an animal (for example a dog) within about 1.5 metres of the robot?",
            "criteria": {"true": "an animal is within about 1.5 m", "false": "no animal is that close"},
        },
        "low_close": {
            "type": "noul",
            "instructions": "Is an animal (such as a dog or cat), a small child, or any low object on the floor within about 1 metre in front of "
                            "the robot? The camera is a wide fisheye about 1 m above the floor; something that close appears in the lower part of the image.",
            "criteria": {"true": "an animal, small child or low object is within about 1 m in front", "false": "nothing low is that close in front"},
        },
        "person_3m": {
            "type": "noul",
            "instructions": "Is any person within about 3 metres of the robot? The camera is a wide fisheye about 1 m above the floor; "
                            "people at 3 m look much smaller than you'd expect.",
            "criteria": {"true": "a person is within about 3 m", "false": "nobody is within about 3 m"},
        },
        "path_4m": {
            "type": "noul",
            "instructions": "Is the floor straight ahead of the robot free to walk for at least 4 metres, with no person, animal, wall, glass, "
                            "pillar, furniture or other obstacle in the way? The camera is a wide fisheye about 1 m above the floor; "
                            "things a few metres away look much smaller than you'd expect.",
            "criteria": {"true": "free floor straight ahead for at least 4 m", "false": "something or someone is in the way within 4 m, or it cannot be seen that far"},
        },
        "path_clear": {
            "type": "noul",
            "instructions": "Is the floor straight ahead of the robot free to walk for at least 1 metre?",
            "criteria": {"true": "free floor ahead for at least 1 m", "false": "something or someone is in the way within 1 m"},
        },
    }
    if stop_when:
        qs["stop_when"] = {
            "type": "noul",
            "instructions": "Looking at the robot's camera image, is this true: %s?" % stop_when,
            "criteria": {"true": "yes, this is true in the image", "false": "no, or it cannot be seen"},
        }
    return qs


def to_goal_step(goal: str, answers: Dict[str, Any]) -> Dict[str, Any]:
    """Turn Jev's answers into the pilot's look format (same fields as vision.GoalStep), with the action chosen by rules."""
    p = lambda k: float((answers.get(k) or {}).get("noul", 0.0))
    visible, reached, close, clear = p("goal_visible"), p("goal_reached"), p("person_close"), p("path_clear")
    probs = {"goal_visible": visible, "goal_reached": reached, "person_close": close, "path_clear": clear}
    low = None
    if "animal_close" in answers or "low_close" in answers:
        animal, low_p = p("animal_close"), p("low_close")
        probs.update(animal_close=animal, low_close=low_p)
        if animal >= P_ANIMAL_CLOSE:
            low = "an animal within about 1.5 m (p=%.2f)" % animal
        elif low_p >= P_LOW_CLOSE:
            low = "an animal, small child or low object within about 1 m (p=%.2f)" % low_p
    if "stop_when" in answers:
        probs["stop_when"] = p("stop_when")
    open_ahead = False
    if "person_3m" in answers:
        probs["person_3m"] = p("person_3m")
        open_ahead = (low is None and probs["person_3m"] < P_OPEN_PERSON_3M and close < P_OPEN_OTHER and clear >= P_OPEN_PATH
                      and probs.get("animal_close", 0.0) < P_OPEN_OTHER and probs.get("low_close", 0.0) < P_OPEN_OTHER)
    far_ahead = False
    if "path_4m" in answers:
        probs["path_4m"] = p("path_4m")
        far_ahead = open_ahead and probs["path_4m"] >= P_FAR_PATH
    box = (answers.get("goal_box") or {}).get("box") or {}
    bearing = None
    box_rejected = None
    if visible >= P_GOAL_VISIBLE and box:
        cx = (float(box.get("left", 0.5)) + float(box.get("right", 0.5))) / 2.0
        bearing = (0.5 - cx) * HFOV_DEG  # left of centre = positive (turn left)
        if "goal_right" in answers:
            right = p("goal_right")
            probs["goal_right"] = right
            if (right >= P_SIDE and cx < 0.45) or (right <= 1.0 - P_SIDE and cx > 0.55):
                box_rejected, box = box, {}
                bearing = -SIDE_TURN_DEG if right >= P_SIDE else SIDE_TURN_DEG
    # When walking to a person (or object), the safety rule stops at ~1.5 m (person_close >= 0.5 or path_clear < 0.6),
    # whereas Jev's goal_reached asks for 0.7 m. If the target is visible straight ahead (within TURN_DEADBAND_DEG) and
    # we are already at the 1.5 m safety stop (close >= P_PERSON_CLOSE or (probs.get("person_3m", 0) >= 0.75 and clear < P_PATH_CLEAR)
    # or reached >= 0.25 with close >= 0.4), count the goal as reached so the pilot finishes cleanly instead of waiting forever.
    at_target_stop = (
        bearing is not None
        and abs(bearing) <= TURN_DEADBAND_DEG
        and (
            (close >= P_PERSON_CLOSE and ("person" in goal.lower() or reached >= 0.18))
            or (reached >= 0.22 and clear < P_PATH_CLEAR and probs.get("person_3m", 0.0) >= 0.7)
        )
    )
    if (reached >= P_REACHED and visible >= P_GOAL_VISIBLE) or at_target_stop:
        action, turn = "done", 0.0
    elif bearing is None and visible >= 0.35 and box:
        # Jev boxed the target with moderate confidence (0.35..0.50); use the box bearing rather than scanning 60 deg away
        cx = (float(box.get("left", 0.5)) + float(box.get("right", 0.5))) / 2.0
        bearing = (0.5 - cx) * HFOV_DEG
        action, turn = (("turn_left" if bearing > 0 else "turn_right"), abs(bearing)) if abs(bearing) > TURN_DEADBAND_DEG else ("forward", 0.0)
    elif bearing is None:
        action, turn = "scan", 0.0
    elif abs(bearing) > TURN_DEADBAND_DEG:
        action, turn = ("turn_left" if bearing > 0 else "turn_right"), abs(bearing)
    else:
        action, turn = "forward", 0.0
    side = "not_visible" if bearing is None else ("ahead" if abs(bearing) <= TURN_DEADBAND_DEG else ("left" if bearing > 0 else "right"))
    summary = "%s %s (p=%.2f%s); person within 1.5 m p=%.2f; way ahead clear p=%.2f" % (
        goal, "visible" if bearing is not None else "not seen", visible,
        "" if bearing is None else (", %+.0f deg" % bearing if box_rejected is None else
                                    ", box was on something else: turning toward the %s" % ("right" if bearing < 0 else "left")),
        close, clear) + ("" if low is None else "; " + low)
    return {
        "summary": summary,
        "goal_visible": bearing is not None,
        "goal_bearing": side,
        "goal_bearing_deg": None if bearing is None else round(bearing, 1),
        "goal_distance_m": None,
        "goal_reached": action == "done",
        "people_count": None,
        # the pilot's rules work in metres; map the probabilities onto them conservatively
        "nearest_person_m": 1.0 if close >= P_PERSON_CLOSE else None,
        "path_ahead_clear_m": 4.0 if far_ahead else (2.5 if open_ahead else (1.5 if clear >= P_PATH_CLEAR and low is None else 0.5)),
        "open_ahead": open_ahead,
        "low_obstacle": low,
        "action": action,
        "turn_deg": round(turn, 1),
        "reason": "rules on Jev probabilities",
        "probabilities": probs,
        "box": box or None,
        "box_rejected": box_rejected,
    }


def openrouter_key() -> Optional[str]:
    """The OpenRouter key, as scripts/robot.sh finds it: OPENROUTER_API_KEY, else the macOS Keychain item
    `openrouter-api-key`, else the Proptonomy dev settings on this laptop. Read into this process only, never written or
    logged. Without it the pilot falls back to Gemini (6-9 s a look instead of ~1 s), which a bridge started without
    robot.sh used to do silently."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    if os.environ.get("R1AI_NO_KEY_LOOKUP") == "1":  # tests: no key from this machine
        return None
    import subprocess
    import sys

    if sys.platform == "darwin":
        try:
            r = subprocess.run(["security", "find-generic-password", "-s", "openrouter-api-key", "-w"], capture_output=True,
                               text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    settings = Path.home() / "Documents/GitHub/Proptonomy/Proptonomy.Backend/src/appsettings.Development.json"
    try:
        m = re.search(r'"OpenRouter"\s*:\s*\{[^}]*?"ApiKey"\s*:\s*"([^"]+)', settings.read_text(), re.S)
        return m.group(1) if m else None
    except OSError:
        return None


class JevLooker:
    def __init__(self, camera, api_key: Optional[str] = None, timeout: float = 10.0) -> None:
        self.camera = camera
        self.api_key = api_key or openrouter_key()
        self.timeout = timeout
        self._http = None
        self.target_crop_b64: Optional[str] = None
        self.target_hint: str = ""

    def set_target_reference(self, crop_jpeg: Optional[bytes], hint: str = "") -> None:
        self.target_crop_b64 = base64.b64encode(crop_jpeg).decode() if crop_jpeg else None
        self.target_hint = hint

    def available(self) -> bool:
        return bool(self.api_key)

    def ask(self, qs: Dict[str, Any], width: int = 512, ref_crop_b64: Optional[str] = None, path_hint: str = "") -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("no OPENROUTER_API_KEY for Jev")
        if self.camera is None:
            raise RuntimeError("the bridge has no camera")
        jpeg = self.camera.jpeg(width=width, quality=80)
        if jpeg is None:
            raise RuntimeError("no fresh camera frame")
        if self._http is None:
            import httpx

            self._http = httpx.Client(timeout=self.timeout)
        caption = "Robot head camera image"
        hint = path_hint or self.target_hint
        if hint:
            caption += f" ({hint})"
        body = {
            "model": MODEL,
            "state": [
                caption + ":",
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
            ],
            "questions": qs,
        }
        t0 = time.time()
        r = self._http.post(URL, json=body, headers={"Authorization": "Bearer " + self.api_key})
        if r.status_code != 200:
            raise RuntimeError("Jev %s: %s" % (r.status_code, r.text[:200]))
        j = r.json()
        return {"answers": j["answers"], "seconds": round(time.time() - t0, 2), "model": j.get("model", MODEL), "cost": (j.get("usage") or {}).get("cost")}

    def locate_target(self, label: str, ref_crop_b64: Optional[str] = None, expected_bearing_deg: Optional[float] = None,
                      expected_distance_m: Optional[float] = None) -> Dict[str, Any]:
        """Locate the specific target object/person in the current camera frame using its reference crop and path estimate."""
        hint_parts = []
        exp_cx = None
        if expected_bearing_deg is not None:
            exp_cx = max(0.05, min(0.95, 0.5 - expected_bearing_deg / HFOV_DEG))
            side_desc = "near the center" if abs(expected_bearing_deg) < 12 else ("left of center" if expected_bearing_deg > 0 else "right of center")
            hint_parts.append("expected target bearing %+.0f deg (%s, around x=%.2f)" % (expected_bearing_deg, side_desc, exp_cx))
        if expected_distance_m is not None:
            hint_parts.append("expected distance ~%.1f m" % expected_distance_m)
        path_hint = ", ".join(hint_parts)
        pos_clause = f" around horizontal position x={exp_cx:.2f}" if exp_cx is not None else ""
        desc = f"the target {label}{pos_clause}"
        qs = {
            "visible": {
                "type": "noul",
                "instructions": f"Is {desc} visible in the robot head camera image?",
                "criteria": {"true": "visible in the camera image", "false": "not visible"},
            },
            "box": {"type": "box", "instructions": f"{desc} in the robot head camera image"},
        }
        res = self.ask(qs, ref_crop_b64=ref_crop_b64, path_hint=path_hint)
        ans = res["answers"]
        vis = float((ans.get("visible") or {}).get("noul", 0.0))
        raw_box = (ans.get("box") or {}).get("box") or {}
        box = None
        if vis >= 0.4 and raw_box and "left" in raw_box and "right" in raw_box:
            x0, x1 = float(raw_box.get("left", 0.0)), float(raw_box.get("right", 0.0))
            y0, y1 = float(raw_box.get("top", 0.0)), float(raw_box.get("bottom", 0.0))
            if x1 > x0 and y1 > y0:
                box = {"x": round(x0, 4), "y": round(y0, 4), "w": round(x1 - x0, 4), "h": round(y1 - y0, 4)}
        return {"visible": vis >= 0.4 and box is not None, "probability": round(vis, 3), "box": box, "seconds": res["seconds"]}

    def pilot_step(self, goal: str, history: List[str], stop_when: str = "") -> Dict[str, Any]:
        eff_goal = normalize_goal_after_turn(goal, history)
        res = self.ask(questions(eff_goal, stop_when), path_hint=self.target_hint)
        return {"analysis": to_goal_step(eff_goal, res["answers"]), "at": time.strftime("%H:%M:%S"),
                "seconds": res["seconds"], "model": res["model"], "cost": res["cost"]}
