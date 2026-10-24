"""Webcam poses -> the robot's built-in gestures (for robots without arm joint control, like the R1 AIR).

`PoseClassifier` turns MediaPipe world landmarks into a pose label, `GestureTrigger` decides when a
label has been held long enough to fire (debounce, cooldown, back-to-neutral), and `GestureSender`
posts the gesture to the bridge. Only POST /api/gesture with a name from the bridge's /api/state
`gestures` is ever sent: no walking, no arm streaming.

Poses, all measured in the person's torso frame (x forward, y left, z up, origin between the
shoulders, lengths in shoulder widths), so they work at any distance and with the hips out of view:

  hands_up       both wrists above the head (a straight arm ~35 degrees up or more), held still
  right_hand_up  the robot's right hand: your right wrist above your head (your left with --mirror),
                 the other hand down, held still. A raised other hand alone does nothing
  wave           a hand at or above shoulder height, forearm pointing up, swinging side to side at
                 about the same height (two reversals of about 10 cm or more within 1.5 s)
  shake_hand     one arm reaching forward at chest height, fairly straight, the other hand down
  clap           both hands well in front of the chest, each on its own side, coming together (or
                 held together). Crossed arms put the wrists on top of each other: not a clap
  hug            both arms spread wide at shoulder height

Not detected on purpose: high_five (it differs from right_hand_up and shake_hand only by how far
forward the hand is, which a single camera measures poorly) and face_wave.

Every gesture must be held for `hold_s` (wave: `wave_hold_s`), then nothing fires for `cooldown_s`
(the robot takes 4-8 s to play one) nor before the bridge has answered, and the same gesture fires
again only after you return to a neutral pose (both hands down).
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .retarget import L_ELBOW, L_EAR, L_SHOULDER, L_WRIST, NOSE, R_EAR, R_ELBOW, R_SHOULDER, R_WRIST, torso_frame

GESTURES = ("hands_up", "right_hand_up", "wave", "shake_hand", "clap", "hug")
NEUTRAL = "neutral"

# Thresholds in shoulder widths (about 0.35 m on an adult).
ABOVE_HEAD = 0.35  # a straight arm with the wrist this far above the nose: raised over the head
ABOVE_HEAD_BENT = 0.6  # ...or any arm with the wrist this high (a hand resting on the head stays below)
DOWN = -0.3  # wrist below the shoulders by this much: not raised
NEUTRAL_Z = -0.5  # both wrists this far below the shoulders: neutral
STILL = 0.3  # wrist range over the stillness window, for poses that must be held still
WAVE_AMPLITUDE = 0.3  # side-to-side swing of the hand (relative to the elbow) that counts as one reversal
CLAP_TOGETHER = 0.75  # wrist-to-wrist distance for "hands together" (palms touching: ~0.5, wrists are behind the palms)
CLAP_FORWARD = 0.65  # both wrists at least this far in front of the shoulders (crossed arms stay closer)
WAVE_MAX_RISE = 0.6  # a waving hand stays at about the same height (range over the wave window)
FOREARM_UP = 0.3  # a waving forearm points up at least this much (cosine to vertical); real waves measured 0.5-0.7


@dataclass
class PoseOptions:
    mirror: bool = False  # robot copies you like a mirror image: your left hand -> its right_hand_up
    min_visibility: float = 0.5
    still_window_s: float = 0.5
    wave_window_s: float = 1.5
    clap_window_s: float = 0.4


@dataclass
class _Arm:
    shoulder: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    visible: bool  # elbow and wrist seen; positions are MediaPipe's guess otherwise

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.elbow - self.shoulder) + np.linalg.norm(self.wrist - self.elbow))

    @property
    def straightness(self) -> float:
        """Shoulder-to-wrist distance over the arm's length: 1 = straight, ~0.7 = elbow bent 90 degrees."""
        return float(np.linalg.norm(self.wrist - self.shoulder)) / max(self.length, 1e-6)


def _frame(lm: np.ndarray, vis: np.ndarray, opts: PoseOptions) -> Optional[Tuple[Dict[str, _Arm], float]]:
    """Arms keyed by the ROBOT's side, in torso coordinates / shoulder widths, plus the head height."""
    rot = torso_frame(lm, vis, opts.min_visibility)
    if rot is None:
        return None
    origin = (lm[L_SHOULDER] + lm[R_SHOULDER]) / 2
    width = float(np.linalg.norm(lm[L_SHOULDER] - lm[R_SHOULDER]))
    if width < 1e-3:
        return None

    def p(i: int) -> np.ndarray:
        v = rot.T @ (lm[i] - origin) / width
        return np.array([v[0], -v[1], v[2]]) if opts.mirror else v

    human = {"left": (L_SHOULDER, L_ELBOW, L_WRIST), "right": (R_SHOULDER, R_ELBOW, R_WRIST)}
    arms = {}
    for robot_side in ("left", "right"):
        side = robot_side if not opts.mirror else ("right" if robot_side == "left" else "left")
        s, e, w = human[side]
        arms[robot_side] = _Arm(p(s), p(e), p(w), bool(min(vis[e], vis[w]) >= opts.min_visibility))
    if vis[NOSE] >= opts.min_visibility:
        head = float(p(NOSE)[2])
    elif min(vis[L_EAR], vis[R_EAR]) >= opts.min_visibility:
        head = float((p(L_EAR)[2] + p(R_EAR)[2]) / 2)
    else:
        head = 0.5
    return arms, head


def _upright(a: _Arm) -> bool:
    """Forearm pointing up rather than sideways or down, as in a wave (even a low, forward one)."""
    fore = a.wrist - a.elbow
    return bool(fore[2] > FOREARM_UP * np.linalg.norm(fore))


def _reversals(ys: Iterable[float], amplitude: float) -> int:
    """Direction changes of a 1-D signal, ignoring wiggles smaller than `amplitude` (hysteresis)."""
    it = iter(ys)
    try:
        lo = hi = ext = next(it)
    except StopIteration:
        return 0
    direction, count = 0, 0
    for y in it:
        if direction == 0:
            lo, hi = min(lo, y), max(hi, y)
            if y - lo >= amplitude:
                direction, ext = 1, y
            elif hi - y >= amplitude:
                direction, ext = -1, y
        elif direction * (y - ext) > 0:
            ext = y  # still going the same way
        elif abs(y - ext) >= amplitude:
            direction, ext, count = -direction, y, count + 1
    return count


class PoseClassifier:
    """Per-frame pose label from MediaPipe world landmarks: a gesture name, "neutral", or None (unclear)."""

    def __init__(self, opts: Optional[PoseOptions] = None) -> None:
        self.opts = opts or PoseOptions()
        self._hist: Deque[Tuple[float, Dict[str, _Arm]]] = deque()

    def reset(self) -> None:
        self._hist.clear()

    def update(self, lm, vis, now: float) -> Optional[str]:
        lm = np.asarray(lm, dtype=float)
        vis = np.asarray(vis, dtype=float)
        got = _frame(lm, vis, self.opts)
        if got is None:
            self._hist.clear()  # person lost: motion history no longer means anything
            return None
        arms, head = got
        self._hist.append((now, arms))
        keep = max(self.opts.still_window_s, self.opts.wave_window_s, self.opts.clap_window_s)
        while self._hist and now - self._hist[0][0] > keep:
            self._hist.popleft()
        return self._label(arms, head, now)

    def _window(self, now: float, seconds: float) -> List[Dict[str, _Arm]]:
        """Frames from the last `seconds`; empty unless the history really covers that span."""
        if not self._hist or now - self._hist[0][0] < seconds * 0.8:
            return []
        return [a for t, a in self._hist if now - t <= seconds]

    def _still(self, side: str, now: float) -> bool:
        frames = self._window(now, self.opts.still_window_s)
        if len(frames) < 3:
            return False
        w = np.array([f[side].wrist for f in frames])
        w = (w[:-2] + w[1:-1] + w[2:]) / 3  # 3-frame average against landmark noise
        return bool(np.all(w.max(axis=0) - w.min(axis=0) < STILL))

    def _waving(self, side: str, now: float) -> bool:
        frames = self._window(now, self.opts.wave_window_s)
        if len(frames) < 6:
            return False
        raised = [f[side].visible and f[side].wrist[2] > 0.0 and _upright(f[side]) for f in frames]
        if sum(raised) < 0.7 * len(frames):
            return False
        # the hand relative to the elbow, so body sway and shoulder jitter mostly cancel; then a
        # 3-frame average against per-frame landmark noise
        ys = np.array([f[side].wrist[1] - f[side].elbow[1] for f, r in zip(frames, raised) if r])
        zs = np.array([f[side].wrist[2] for f, r in zip(frames, raised) if r])
        if np.ptp(zs) > WAVE_MAX_RISE:
            return False  # the hand is going up or down (raising the arms), not waving at one height
        ys = np.convolve(ys, np.ones(3) / 3, mode="valid")
        return _reversals(ys, WAVE_AMPLITUDE) >= 2

    def _clapping(self, now: float) -> bool:
        frames = self._window(now, self.opts.clap_window_s) or [self._hist[-1][1]]
        d = min(float(np.linalg.norm(f["left"].wrist - f["right"].wrist)) for f in frames)
        return d < CLAP_TOGETHER

    def _label(self, arms: Dict[str, _Arm], head: float, now: float) -> Optional[str]:
        left, right = arms["left"], arms["right"]
        both_visible = left.visible and right.visible

        def above_head(a: _Arm) -> bool:
            high = a.wrist[2] - head
            return a.visible and (high > ABOVE_HEAD_BENT or (high > ABOVE_HEAD and a.straightness > 0.9))

        def down(a: _Arm) -> bool:
            # an unseen wrist counts by MediaPipe's guess (hands below the frame at a laptop), but the
            # elbow must agree, so a hand raised out of the top of the frame is not "down"
            return a.wrist[2] < DOWN and a.elbow[2] < 0.0

        if any(self._waving(s, now) for s in ("left", "right")):
            return "wave"
        if above_head(left) and above_head(right):
            return "hands_up" if self._still("left", now) and self._still("right", now) else None
        if above_head(right) and down(left):
            return "right_hand_up" if self._still("right", now) else None
        if above_head(left) and down(right):
            return None  # there is no left_hand_up gesture
        if both_visible and all(
            abs(a.wrist[1]) > 1.5 and abs(a.wrist[2]) < 0.6 and a.straightness > 0.8 for a in (left, right)
        ):
            return "hug" if self._still("left", now) and self._still("right", now) else None
        in_front = all(a.wrist[0] > CLAP_FORWARD and -1.2 < a.wrist[2] < 0.4 for a in (left, right))
        # each hand on its own side: with crossed arms the wrists sit on top of each other in the middle
        own_side = left.wrist[1] > 0.05 and right.wrist[1] < -0.05
        if both_visible and in_front and own_side:
            if float(np.linalg.norm(left.wrist - right.wrist)) < 1.2 and self._clapping(now):
                return "clap"
        for side, other in (("right", "left"), ("left", "right")):
            a, b = arms[side], arms[other]
            reach = a.visible and a.wrist[0] > 0.6 * a.length and a.straightness > 0.8 and -1.0 < a.wrist[2] < 0.25
            if reach and down(b) and b.wrist[0] < 0.4 * b.length:
                return "shake_hand" if self._still(side, now) else None
        if left.wrist[2] < NEUTRAL_Z and right.wrist[2] < NEUTRAL_Z and down(left) and down(right):
            return NEUTRAL
        return None


@dataclass
class TriggerStatus:
    candidate: Optional[str]  # gesture currently being held
    progress: float  # 0..1 of the hold time
    cooldown_left: float  # seconds until any gesture may fire
    blocked: bool  # candidate already fired; return to neutral first
    allowed: bool  # candidate is one of the robot's gestures


class GestureTrigger:
    """Debounce + cooldown + back-to-neutral. Feed it one label per frame with the frame's time."""

    def __init__(
        self,
        allowed: Iterable[str] = GESTURES,
        hold_s: float = 0.8,
        wave_hold_s: float = 0.4,
        cooldown_s: float = 8.0,
        neutral_s: float = 0.3,
        grace_s: float = 0.25,
    ) -> None:
        self.allowed = set(allowed)
        self.hold_s, self.wave_hold_s, self.cooldown_s = hold_s, wave_hold_s, cooldown_s
        self.neutral_s, self.grace_s = neutral_s, grace_s
        self._candidate: Optional[str] = None
        self._since = self._last_seen = 0.0
        self._cooldown_until = float("-inf")
        self._neutral_since: Optional[float] = None
        self._fired: set = set()  # gestures that need a neutral pose before they fire again

    def _hold(self, name: str) -> float:
        return self.wave_hold_s if name == "wave" else self.hold_s

    def update(self, label: Optional[str], now: float) -> Optional[str]:
        """Returns the gesture to send now, or None."""
        if label == NEUTRAL:
            if self._neutral_since is None:
                self._neutral_since = now
            if now - self._neutral_since >= self.neutral_s:
                self._fired.clear()
        else:
            self._neutral_since = None

        gesture = label if label in GESTURES else None
        if gesture is not None:
            if gesture != self._candidate:
                self._candidate, self._since = gesture, now
            self._last_seen = now
        elif self._candidate is not None and now - self._last_seen > self.grace_s:
            self._candidate = None  # brief dropouts (a missed frame, a blink of jitter) are forgiven

        g = self._candidate
        if g is None or gesture != g or g in self._fired or g not in self.allowed or now < self._cooldown_until:
            return None
        if now - max(self._since, self._cooldown_until) < self._hold(g):
            return None
        self._cooldown_until = now + self.cooldown_s
        self._fired.add(g)
        self._candidate = None
        return g

    def hold_off(self, until: float) -> None:
        """Extend the cooldown (e.g. while the robot hasn't answered the last gesture yet)."""
        self._cooldown_until = max(self._cooldown_until, until)

    def status(self, now: float) -> TriggerStatus:
        g = self._candidate
        progress = 0.0
        if g is not None and g not in self._fired and now >= self._cooldown_until:
            progress = min(1.0, (now - max(self._since, self._cooldown_until)) / self._hold(g))
        return TriggerStatus(g, progress, max(0.0, self._cooldown_until - now), g in self._fired, g in self.allowed)


class GestureSender:
    """Posts gestures to the bridge from a background thread, one at a time; nothing else is ever sent.

    The bridge may take ~8 s to answer (some gestures are acknowledged only when finished), so
    requests run off the webcam loop. While one is in flight, new ones are dropped.
    """

    def __init__(self, url: str, token: Optional[str], dry_run: bool = False, client=None) -> None:
        import httpx

        self.dry_run = dry_run
        self._http = client or httpx.Client(base_url=url.rstrip("/"), headers={"X-R1-Token": token} if token else {}, timeout=15.0)
        self.allowed: Optional[List[str]] = None  # the robot's gestures, from GET /api/state
        self.result = ("", "")  # (kind, text); kind: sending / sent / unconfirmed / refused / error / dry-run
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def fetch_allowed(self) -> Optional[List[str]]:
        """Read the robot's gesture list (GET only). Keeps the old list if the bridge is unreachable."""
        try:
            r = self._http.get("/api/state", timeout=3.0)
            if r.status_code < 400:
                self.allowed = [str(g) for g in r.json().get("gestures", [])]
            else:
                self.result = ("error", "state: %s" % _detail(r))
        except Exception as e:
            self.result = ("error", "state: %s" % str(e)[:80])
        return self.allowed

    def send(self, name: str) -> bool:
        """Start sending `name`. False (and nothing sent) if it is not a robot gesture or one is in flight."""
        if name not in GESTURES or self.allowed is None or name not in self.allowed:
            self.result = ("refused", "%s is not one of this robot's gestures" % name)
            return False
        if self.dry_run:
            self.result = ("dry-run", "would send %s" % name)
            return True
        with self._lock:
            if self.busy:
                return False
            self.result = ("sending", name)
            self._thread = threading.Thread(target=self._post, args=(name,), name="gesture-sender", daemon=True)
            self._thread.start()
        return True

    def _post(self, name: str) -> None:
        try:
            r = self._http.post("/api/gesture", json={"name": name})
            if r.status_code >= 400:
                self.result = ("refused", "%s: %s" % (name, _detail(r)))
            elif r.json().get("confirmed", True):
                self.result = ("sent", name)
            else:
                self.result = ("unconfirmed", "%s (sent; some confirm only when done)" % name)
        except Exception as e:
            self.result = ("error", "%s: %s" % (name, str(e)[:80]))

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def close(self) -> None:
        self.join(1.0)  # a gesture already sent plays out on the robot either way
        self._http.close()


def _detail(r) -> str:
    try:
        return str(r.json().get("detail", r.text))[:100]
    except Exception:
        return r.text[:100]
