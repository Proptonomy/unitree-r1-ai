"""AI analysis of the robot's camera view, shown in the browser viewer.

Sends the current head-camera frame to Gemini on Vertex AI and gets back a
structured read of the scene: people and how close they are, obstacles, how far ahead is free, and
one suggested next move. The suggestion is advice for the person driving; nothing here moves the
robot.

Two models (Proptonomy media-analyzer benchmark, 2026-10-21; Vertex bills the Google Cloud credits):
- "Analyze now" (manual): Gemini 3.8 Flash, the best-scoring model, ~4 s median, $4.50 per 1000.
- Auto mode: Gemini 3.1 Flash-Lite, the fastest, ~1.7 s median, $1.32 per 1000.
That benchmark measured reading text off photos, not judging scenes, so treat distances as rough.

Setup: the `ai` extra (Python 3.10+) and Google application-default credentials
(`gcloud auth application-default login`). Project: R1AI_VERTEX_PROJECT, else GOOGLE_CLOUD_PROJECT,
else the ADC quota project. Note: frames (with any people in them) go to Vertex's `global` endpoint.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

MODELS = {
    "manual": os.environ.get("R1AI_VISION_MODEL", "gemini-3.8-flash"),
    "auto": os.environ.get("R1AI_VISION_MODEL_AUTO", "gemini-3.1-flash-lite"),
}
LOCATION = os.environ.get("R1AI_VERTEX_LOCATION", "global")
MIN_INTERVAL_S = 2.0  # never analyse more often than this, however often the viewer asks

SYSTEM = """\
You look through the head camera of a Unitree R1 humanoid robot (about 1.2 m tall) and describe what it sees for the person driving it.
The lens is a wide fisheye: things at the edges look bent and further away than they are. The camera tilts slightly down, so the floor at the bottom of the image is about 0.5-1 m in front of the robot's feet.
Be concrete and short. Estimate distances in metres (rough is fine). Mention people first: nobody may be within reach of a moving robot.
Suggest exactly one next move, and prefer the cautious one when unsure."""


class SceneAnalysis(BaseModel):
    summary: str = Field(description="One or two sentences: where the robot is and what it sees.")
    people_count: int = Field(description="People visible.")
    nearest_person_m: Optional[float] = Field(description="Rough distance to the nearest person in metres; null if none visible.")
    obstacles: List[str] = Field(description="Obstacles near the robot's path, each with a rough position, e.g. 'table 2 m ahead, left'.")
    path_ahead_clear_m: float = Field(description="How far straight ahead looks free to walk, in metres (0 if blocked).")
    hazards: List[str] = Field(description="Anything risky: people close by, steps, cables, glass, drops. Empty if none.")
    suggested_action: str = Field(description="One of: stop, wait, turn_left, turn_right, forward_small, back_up.")
    reason: str = Field(description="Why that action, in one sentence.")


class GoalStep(BaseModel):
    summary: str = Field(description="One sentence: what the robot sees right now.")
    goal_visible: bool = Field(description="Whether the goal is visible in this image.")
    goal_bearing: str = Field(description="Where the goal is: left, slightly_left, ahead, slightly_right, right, or not_visible.")
    goal_distance_m: Optional[float] = Field(description="Rough distance to the goal in metres; null if not visible.")
    goal_reached: bool = Field(description="True only if the robot is at the goal (within about 0.7 m and facing it).")
    people_count: int = Field(description="People visible.")
    nearest_person_m: Optional[float] = Field(description="Rough distance to the nearest person in metres; null if none.")
    path_ahead_clear_m: float = Field(description="How far straight ahead looks free to walk, in metres (0 if blocked).")
    action: str = Field(description="One of: forward, turn_left, turn_right, scan, wait, done.")
    turn_deg: float = Field(description="For turns: how many degrees (10-90) to face the goal or a free path; 0 otherwise.")
    reason: str = Field(description="Why this action, in one sentence.")


class ChatTurn(BaseModel):
    kind: str = Field(description="'command' if the person wants the robot to go somewhere, find, follow, explore, stop or do something; 'question' if they only ask something.")
    answer: str = Field(description="For a question: the answer, one to three short sentences. Empty for a command.")
    action: str = Field(description="For a command, one of: walk (go to something), find (only turn until it is straight ahead), "
                        "explore (walk around the rooms), gesture (one of the robot's gestures), stop, task (several steps in a "
                        "row, or anything that needs the arm: pressing a button or switch, checking a result). Empty for a question.")
    goal: str = Field(description="For walk, find or explore: what to walk to or look for, as a short noun phrase (e.g. 'the glass door'); "
                      "empty to just explore. Empty otherwise.")
    until: str = Field(description="A condition that should end the run, as a short yes/no statement about the camera image "
                       "(e.g. 'a person is in view'), if the person gave one; empty otherwise.")
    gesture: str = Field(description="For a gesture: its name, exactly as in the robot's gesture list. Empty otherwise.")


class TaskStepModel(BaseModel):
    skill: str = Field(description="One of: find, walk_to, reach, press, check, gesture, photo, wait.")
    target: str = Field(description="For find, walk_to, reach, press, photo: what, as a short noun phrase a camera can "
                        "recognise (e.g. 'the elevator call button'). Empty otherwise.")
    question: str = Field(description="For check: a yes/no statement about the camera image that is true on success "
                          "(e.g. 'the light ring around the elevator call button is lit'). Empty otherwise.")
    name: str = Field(description="For gesture: its name, exactly as in the robot's gesture list. Empty otherwise.")
    seconds: float = Field(description="For wait: seconds (0-20). 0 otherwise.")


class TaskPlanModel(BaseModel):
    steps: List[TaskStepModel] = Field(description="The steps in order, at most 10.")
    note: str = Field(description="If the robot can't do this (its skills don't cover it), one short sentence why; else empty.")


TASK_PROMPT = """Plan a task for a small humanoid robot (Unitree R1, 1.2 m tall, one head camera, two arms without hands
or fingers: it can push a button with its fist but can't grip). Its skills:
- find <target>: turn on the spot until the target is straight ahead
- walk_to <target>: walk until close to the target (searching for it on the way)
- reach <target>: small steps until a button or switch is within arm's reach (always right before press)
- press <target>: push a button or switch with the right fist (target height 0.8-1.15 m)
- check <question>: a yes/no statement about the camera image; use it as the success test at the end
- gesture <name>: one of: {gestures}
- photo <target>: take a photo
- wait <seconds>
Use walk_to before reach when the target is somewhere else. Name targets the way a camera would recognise them
("the elevator call button", not "the fetch button"). If the person says what success looks like, end with check.
If the robot can't do part of it (grip, open doors, climb stairs, talk), leave that part out and say so in note.

What the robot knows:
{context}

The person writes: {text}"""


class ObjectDescription(BaseModel):
    name: str = Field(description="What it is, in a few words.")
    description: str = Field(description="One or two sentences: what it looks like and anything useful about it (text on it, its state, what it is for).")


# The chat: one message from the person driving, while the robot may be walking. A command replaces the pilot's run;
# a question is answered from what the robot knows (its memory, its runs, the current frame) and the run carries on.
CHAT_SYSTEM = """You are the voice of a small humanoid robot (Unitree R1, about 1.2 m tall) in a chat with the person driving it.
Decide whether their message is a command (go, walk, find, look for, follow, explore, come back, stop, turn, wave or another
gesture: anything the robot should do, also when asked politely like "can you go to the kitchen?") or a question (how many, what, where, did you,
have you, why: they want to know something). Answer questions briefly and honestly. What you have seen while walking
("how many people have you seen", "where was the chair") comes from the memory map in the facts, not from the image:
the image is only what the head camera sees right now. Say when the facts don't cover it, and never invent sightings,
counts or places. Give positions as the map's x, y in metres. For a command, say what to do: walk to a thing, find it (turn
on the spot only), explore, one of the listed gestures, or stop; and the condition that should end the run, if they gave one
("explore until you see a person" -> explore, until "a person is in view")."""
CHAT_PROMPT = """What the robot knows:
{context}

The robot's gestures: {gestures}.

The person writes: {text}"""
_QUESTION = re.compile(r"^(how|what|where|when|which|who|whom|why|did|do|does|have|has|had|is|are|was|were|am)\b", re.I)
_COMMAND = re.compile(r"\b(go|walk|find|look for|search|follow|explore|come|return|stop|turn|move|drive|head|take)\b", re.I)


def guess_chat_kind(text: str) -> str:
    """Without the model: a message that opens like a question and asks for no action is a question."""
    t = text.strip()
    return "question" if _QUESTION.match(t) and not _COMMAND.search(t) else "command"


# Plain commands are read here, without the model (instant): a gesture's name, stop, "walk to ...", "find ...",
# "explore ...", each with an optional "... until <condition>".
_POLITE = re.compile(r"^(?:(?:hey |hi |ok |okay )?(?:r1|robot)[,!:]?\s+)?(?:please\s+|(?:can|could|would|will) you\s+)?", re.I)
_UNTIL = re.compile(r"\s+(?:until|till|and stop when|stop when)\s+", re.I)
_STOP = re.compile(r"^(?:stop|halt|cancel|freeze|stand still)\b", re.I)
_EXPLORE = re.compile(r"^(?:explore|roam|wander(?: around)?|walk around|look around)\b", re.I)
_FIND = re.compile(r"^(?:find(?! out)|look for|search for|search|locate|turn to(?:wards?)?|face)\b", re.I)
_WALK = re.compile(r"^(?:(?:walk|go|head|move|drive|come|run)\s+(?:over\s+)?(?:to(?:wards?)?|up to|into)|approach)\b", re.I)
GESTURE_WORDS = {"handshake": "shake_hand", "shake hands": "shake_hand", "shake my hand": "shake_hand", "highfive": "high_five",
                 "raise your hands": "hands_up", "raise your right hand": "right_hand_up", "give me a hug": "hug", "wave hello": "wave",
                 "wave at me": "wave", "wave to me": "wave", "say hi": "wave", "say hello": "wave", "clap your hands": "clap"}


def parse_command(text: str, gestures: List[str]) -> Optional[Dict[str, str]]:
    """A plain command as {action, goal, until, gesture}, or None when it takes the model to tell (questions, free text)."""
    t = _POLITE.sub("", text.strip().rstrip("?!. ")).strip()
    t = re.sub(r"[,\s]+please$", "", t, flags=re.I)
    words = re.sub(r"[^a-z ]", " ", t.lower().replace("-", " ")).split()
    flat = " ".join(words)
    names = {g.replace("_", " "): g for g in gestures}
    g = names.get(flat) or GESTURE_WORDS.get(flat)
    if g in gestures:
        return {"action": "gesture", "goal": "", "until": "", "gesture": g}
    if _STOP.match(t):
        return {"action": "stop", "goal": "", "until": "", "gesture": ""}
    head, until = (_UNTIL.split(t, maxsplit=1) + [""])[:2]
    for action, rx in (("explore", _EXPLORE), ("find", _FIND), ("walk", _WALK)):
        m = rx.match(head)
        if m:
            return {"action": action, "goal": head[m.end():].strip(" ,"), "until": until.strip(), "gesture": ""}
    return None


# Describe gets its own system prompt: the scene prompt asks for distances, and a crop from a fisheye can't give one
# (a man ~5 m away came back as "approximately 1.5 metres away"). The viewer shows its own rough, labelled distance.
DESCRIBE_SYSTEM = """You look at a crop from the wide fisheye head camera of a small robot, around one thing the person driving clicked on.
Say what it is and describe it briefly and concretely.
Never estimate distance, size, height or position in metres, feet or steps: a crop like this can't tell you, and a wrong number is dangerous."""
DESCRIBE_PROMPT = """The on-screen detector's label: {label}.
Name it and describe it briefly. If it is a person: describe only clothing, what they hold and what they are doing; never guess who they are."""
_DISTANCE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:-\s*\d+(?:[.,]\d+)?\s*)?(?:m|cm|metres?|meters?|ft|feet|foot|steps?|paces?)\b|\b(?:metres?|meters?|feet) (?:away|from)\b", re.I)


def drop_distances(text: str) -> str:
    """Remove sentences that state a distance or size anyway (the model sometimes does despite being told not to)."""
    kept = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x and not _DISTANCE.search(x)]
    return " ".join(kept)


PILOT_PROMPT = """Goal: {goal}
Recent steps (oldest first): {history}
Look at the image and choose the robot's next single action toward the goal.
- forward: only if the goal (or the way to it) is roughly ahead and the floor ahead is free.
- turn_left / turn_right with turn_deg: to face the goal, or to go around something in the way.
- scan: the goal is not visible; the robot will turn to look elsewhere (avoid scanning the same way forever).
- wait: people are in the way or too close.
- done: the goal is reached (within about 0.7 m and facing it)."""


def _project() -> Optional[str]:
    p = os.environ.get("R1AI_VERTEX_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if p:
        return p
    adc = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    try:
        return json.loads(adc.read_text()).get("quota_project_id")
    except (OSError, ValueError):
        return None


def _transient(e: Exception) -> bool:
    """Server-side or timeout errors worth one retry (not bad requests or auth problems)."""
    text = "%s %s" % (type(e).__name__, e)
    return any(k in text for k in ("ServerError", "504", "503", "500", "429", "DEADLINE", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "Timeout", "timed out"))


class SceneAnalyzer:
    """Runs at most one analysis at a time and keeps the latest result for the viewer."""

    def __init__(self, camera) -> None:
        self.camera = camera
        self._lock = threading.Lock()
        self._busy = False
        self._last: Optional[Dict[str, Any]] = None
        self._last_t = 0.0
        self._client = None
        self._error: Optional[str] = None
        self._busy_since = 0.0
        self._busy_model = ""
        self._describing = threading.Lock()

    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
            except ImportError:
                raise RuntimeError("the Google Gen AI SDK isn't installed: uv sync --extra ai (Python 3.10+)")
            project = _project()
            if not project:
                raise RuntimeError("no Google Cloud project: set R1AI_VERTEX_PROJECT or run gcloud auth application-default login")
            from google.genai import types

            # hard ceiling per call (ms): a stuck request must not block the panel
            self._client = genai.Client(
                vertexai=True, project=project, location=LOCATION, http_options=types.HttpOptions(timeout=20000)
            )
        return self._client

    def activity(self) -> Optional[Dict[str, Any]]:
        """The call in flight right now, for the viewer's 'waiting on the AI' indicator."""
        with self._lock:
            if not self._busy:
                return None
            return {"what": "AI view", "model": self._busy_model, "since": round(self._busy_since, 2)}

    def latest_unlocked(self) -> Dict[str, Any]:
        return {"busy": self._busy, "result": self._last, "error": self._error, "models": MODELS}

    def latest(self) -> Dict[str, Any]:
        with self._lock:
            return {"busy": self._busy, "result": self._last, "error": self._error, "models": MODELS}

    def analyze(self, mode: str = "manual") -> Dict[str, Any]:
        """Analyse the current frame now, unless one is running or the last one is very recent.

        mode "manual" (the button) uses the stronger model; "auto" the faster one.
        """
        model = MODELS["auto" if mode == "auto" else "manual"]
        with self._lock:
            # the interval guards auto mode; a button press always gets a fresh answer unless one is running
            recent = self._last is not None and time.time() - self._last_t < MIN_INTERVAL_S
            if self._busy or (mode == "auto" and recent):
                out = self.latest_unlocked()
                out["skipped"] = True
                return out
            self._busy = True
            self._busy_since, self._busy_model = time.time(), model
        try:
            result = self._run(model, mode)
            with self._lock:
                self._last, self._last_t, self._error = result, time.time(), None
        except Exception as e:  # shown in the viewer; the bridge keeps running
            with self._lock:
                self._error = "%s: %s" % (type(e).__name__, str(e)[:240])
        finally:
            with self._lock:
                self._busy = False
        return self.latest()

    def _generate(self, model: str, width: int, prompt: str, schema, minimal_thinking: bool = False, jpeg: Optional[bytes] = None,
                  system: str = SYSTEM, thinking_level: Optional[str] = None, max_output_tokens: int = 2000):
        if jpeg is None:
            if self.camera is None:
                raise RuntimeError("the bridge has no camera")
            jpeg = self.camera.jpeg(width=width, quality=80)
            if jpeg is None:
                raise RuntimeError("no fresh camera frame")
        from google.genai import types

        cfg = dict(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.2,
            max_output_tokens=max_output_tokens,
        )
        if minimal_thinking:  # only the Flash-Lite models accept "minimal" (3.8 Flash returns 400)
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        elif thinking_level:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        t0 = time.time()
        response = self._get_client().models.generate_content(
            model=model,
            contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt],
            config=types.GenerateContentConfig(**cfg),
        )
        parsed = response.parsed
        if parsed is None:
            finish = getattr((response.candidates or [None])[0], "finish_reason", None)
            raise RuntimeError("the model returned no usable answer (finish %s): %r" % (getattr(finish, "name", finish), (response.text or "")[:200]))
        if isinstance(parsed, dict):
            parsed = schema(**parsed)
        usage = response.usage_metadata
        meta = {
            "at": time.strftime("%H:%M:%S"),
            "seconds": round(time.time() - t0, 1),
            "model": model,
            "tokens_in": getattr(usage, "prompt_token_count", None),
            "tokens_out": getattr(usage, "candidates_token_count", None),
        }
        return parsed, meta

    def _run(self, model: str, mode: str) -> Dict[str, Any]:
        # Auto mode: a 512 px frame and minimal thinking. Gemini scales images itself, so a smaller
        # upload costs the same tokens but is much quicker over a phone hotspot (measured 2.5 s -> 1.5 s).
        auto = mode == "auto"
        parsed, meta = self._generate(
            model, 512 if auto else 1024, "What does the robot see right now, and what should it do next?", SceneAnalysis,
            minimal_thinking=auto and "lite" in model,
        )
        return dict(meta, analysis=parsed.model_dump(), mode=mode)

    def pilot_step(self, goal: str, history: List[str]) -> Dict[str, Any]:
        """One look toward a goal, with the stronger model. Not rate-limited: the pilot calls it once per step."""
        prompt = PILOT_PROMPT.format(goal=goal, history="; ".join(history[-6:]) or "none yet")
        try:
            # "low" thinking: with the default, 3.8 Flash thought for up to ~1500 tokens and 5-17 s per look, and a long think
            # could use up the output budget so the JSON came back cut off ("no usable answer", seen on 2026-10-25).
            # Low measured 4.7-8.7 s on 8 sim looks, all parsed; the bigger budget keeps a long think from cutting the answer.
            parsed, meta = self._generate(MODELS["manual"], 768, prompt, GoalStep, thinking_level="low", max_output_tokens=8192)
        except Exception as e:
            # Vertex occasionally answers 504 DEADLINE_EXCEEDED / 503 / 429 (seen twice on 2026-10-24), or an answer that
            # doesn't parse. One hiccup shouldn't end a walk: retry the same look once with the faster model.
            if not (_transient(e) or "no usable answer" in str(e)):
                raise
            parsed, meta = self._generate(MODELS["auto"], 512, prompt, GoalStep, minimal_thinking="lite" in MODELS["auto"])
            meta["fallback"] = "retried on %s after %s" % (MODELS["auto"], type(e).__name__)
        return dict(meta, analysis=parsed.model_dump(), mode="pilot")

    def plan_task(self, text: str, context: str, gestures: Optional[List[str]] = None) -> Dict[str, Any]:
        """A sentence as a plan of skills (tasks.SKILLS), with the fast model and the current frame. Not validated here:
        the caller runs tasks.validate on it."""
        model = MODELS["auto"]
        prompt = TASK_PROMPT.format(context=context, text=text, gestures=", ".join(gestures or []) or "none")
        parsed, meta = self._generate(model, 512, prompt, TaskPlanModel, minimal_thinking="lite" in model, system=CHAT_SYSTEM,
                                      max_output_tokens=800)
        steps = [{k: v for k, v in st.model_dump().items() if v not in ("", 0, 0.0) or k == "skill"} for st in parsed.steps]
        return dict(meta, steps=steps, note=parsed.note.strip())

    def chat(self, text: str, context: str, gestures: Optional[List[str]] = None) -> Dict[str, Any]:
        """A chat message: command or question, and the answer to a question, with the fast model and the current frame.
        A command comes back with what to do: action (walk, find, explore, gesture, stop, task), goal, until, gesture.
        For "task" the caller plans the steps (plan_task)."""
        model = MODELS["auto"]
        gestures = list(gestures or [])
        prompt = CHAT_PROMPT.format(context=context, text=text, gestures=", ".join(gestures) or "none")
        parsed, meta = self._generate(model, 512, prompt, ChatTurn, minimal_thinking="lite" in model, system=CHAT_SYSTEM,
                                      max_output_tokens=600)
        out = parsed.model_dump()
        kind = out["kind"] if out["kind"] in ("command", "question") else guess_chat_kind(text)
        if kind == "question":
            return dict(meta, kind=kind, answer=out["answer"].strip())
        action = out["action"] if out["action"] in ("walk", "find", "explore", "gesture", "stop", "task") else "walk"
        if action == "gesture" and out["gesture"] not in gestures:
            action = "walk"
        return dict(meta, kind=kind, answer="", action=action, goal=out["goal"].strip() if action != "gesture" else "",
                    until=out["until"].strip(), gesture=out["gesture"] if action == "gesture" else "")

    def describe(self, jpeg: bytes, label: str = "") -> Dict[str, Any]:
        """Name and describe one clicked object (a crop of the frame), with the fast model. One at a time."""
        if not self._describing.acquire(blocking=False):
            raise RuntimeError("busy: a description is already running")
        try:
            model = MODELS["auto"]
            prompt = DESCRIBE_PROMPT.format(label=label or "none")
            parsed, meta = self._generate(model, 0, prompt, ObjectDescription, minimal_thinking="lite" in model, jpeg=jpeg,
                                          system=DESCRIBE_SYSTEM)
            out = parsed.model_dump()
            out["description"] = drop_distances(out["description"]) or "(no description without a distance)"
            out["name"] = drop_distances(out["name"]) or (label or "object")
            return dict(meta, description=out)
        finally:
            self._describing.release()
