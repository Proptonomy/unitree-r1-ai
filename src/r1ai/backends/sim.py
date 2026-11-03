"""A small simulated R1 for developing without the robot (profile `ideal`).

This is the `ideal` profile: perfect kinematics, instant state, a pinhole camera. The default for
`r1ai bridge --backend sim` is the `r1air` profile (backends/sim_r1air.py), which behaves and looks
like our real R1 AIR; make_sim() picks between them.

The robot walks around a flat 8 x 6 m room with coloured pillars, a door and a
tiled floor (1 m tiles). The head camera is rendered with a raycaster, so an
AI can practise "find the red pillar and walk to it". Arms, waist and head
follow arm_sdk commands exactly (no dynamics), which is enough to check the
webcam mimic retargeting in the viewer.
"""

from __future__ import annotations

import io
import math
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..joints import ARM_SDK_JOINTS, NEUTRAL_POSE
from .base import GESTURES, MODES, Backend

ROOM = (-4.0, 4.0, -3.0, 3.0)  # xmin, xmax, ymin, ymax
ROBOT_RADIUS = 0.25
CAMERA_HEIGHT = 1.05
CAMERA_PITCH = 0.349066  # fixed downward tilt of the camera in the head (URDF camera_joint)
WALL_HEIGHT = 2.2

PILLARS: List[Dict[str, object]] = [
    {"name": "red pillar", "pos": (2.6, 1.6), "r": 0.25, "h": 1.4, "rgb": (205, 45, 45)},
    {"name": "green pillar", "pos": (2.2, -1.9), "r": 0.25, "h": 1.4, "rgb": (50, 160, 70)},
    {"name": "blue pillar", "pos": (-1.0, 2.2), "r": 0.25, "h": 1.4, "rgb": (50, 90, 200)},
    {"name": "yellow box", "pos": (0.6, -0.4), "r": 0.3, "h": 0.6, "rgb": (225, 190, 40)},
]
WALL_RGB = (200, 196, 188)
DOOR = {"name": "door", "x": ROOM[1], "y0": -0.5, "y1": 0.5, "h": 2.0, "rgb": (110, 70, 40)}


def _walls() -> List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[int, int, int], float]]:
    x0, x1, y0, y1 = ROOM
    return [
        ((x0, y0), (x1, y0), WALL_RGB, WALL_HEIGHT),
        ((x1, y0), (x1, y1), WALL_RGB, WALL_HEIGHT),
        ((x1, y1), (x0, y1), WALL_RGB, WALL_HEIGHT),
        ((x0, y1), (x0, y0), WALL_RGB, WALL_HEIGHT),
    ]


class SimRobot(Backend):
    name = "sim"

    def __init__(self, x: float = -2.5, y: float = 0.0, heading: float = 0.0, rate_hz: float = 50.0, start_thread: bool = True) -> None:
        self._lock = threading.Lock()
        self.x, self.y, self.heading = x, y, heading
        self._v = (0.0, 0.0, 0.0)
        self._until = 0.0
        self.bumped = False
        self.mode = "locomotion"
        self._arm_cmd: Dict[str, float] = dict(NEUTRAL_POSE)
        self._arm_weight = 0.0
        self._gesture: Optional[str] = None
        self._gesture_t0 = 0.0
        self._dt = 1.0 / rate_hz
        self._stop = threading.Event()
        self._last = time.monotonic()
        if start_thread:
            threading.Thread(target=self._run, name="sim", daemon=True).start()

    # -- physics ---------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            self.advance(now - self._last, now)
            self._last = now
            time.sleep(self._dt)

    def advance(self, dt: float, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            if now >= self._until:
                self._v = (0.0, 0.0, 0.0)
            vx, vy, wz = self._v
            if vx == vy == wz == 0.0:
                return
            c, s = math.cos(self.heading), math.sin(self.heading)
            nx = self.x + (c * vx - s * vy) * dt
            ny = self.y + (s * vx + c * vy) * dt
            self.heading = (self.heading + wz * dt + math.pi) % (2 * math.pi) - math.pi
            if self._collides(nx, ny):
                self.bumped = True
                self._v = (0.0, 0.0, wz)
            else:
                self.x, self.y = nx, ny

    @staticmethod
    def _collides(x: float, y: float) -> bool:
        x0, x1, y0, y1 = ROOM
        if not (x0 + ROBOT_RADIUS <= x <= x1 - ROBOT_RADIUS and y0 + ROBOT_RADIUS <= y <= y1 - ROBOT_RADIUS):
            return True
        for p in PILLARS:
            px, py = p["pos"]  # type: ignore[misc]
            if math.hypot(x - px, y - py) < ROBOT_RADIUS + float(p["r"]):  # type: ignore[arg-type]
                return True
        return False

    # -- Backend ---------------------------------------------------------------
    def walk(self, vx: float, vy: float, wz: float, duration: float) -> int:
        with self._lock:
            if self.mode != "locomotion":
                return 1  # the real robot also ignores velocity outside locomotion mode
            self.bumped = False
            self._v = (vx, vy, wz)
            self._until = time.monotonic() + duration
        return 0

    def stop(self) -> int:
        with self._lock:
            self._v = (0.0, 0.0, 0.0)
            self._until = 0.0
        return 0

    def gesture(self, name: str) -> int:
        if name not in GESTURES:
            raise ValueError("unknown gesture %r" % name)
        with self._lock:
            self._gesture, self._gesture_t0 = name, time.monotonic()
        return 0

    def release_arms(self) -> int:
        with self._lock:
            self._gesture = None
        return 0

    def restore_fsm(self, fsm_id: int) -> int:
        modes = {MODES["stance"]: "stance", MODES["locomotion"]: "locomotion"}
        if fsm_id not in modes:
            raise ValueError("FSM %r is not one a stop may restore" % fsm_id)
        with self._lock:
            self.mode = modes[fsm_id]
        return 0

    def set_mode(self, name: str) -> int:
        if name == "zero_torque":
            raise ValueError("zero_torque is not allowed from software: the robot would collapse")
        if name not in MODES:
            raise ValueError("unknown mode %r" % name)
        self.stop()
        with self._lock:
            self.mode = name
        return 0

    def _base_arm_pose(self) -> Dict[str, float]:
        """What the robot's own controller does with the arms (neutral, or a gesture)."""
        q = dict(NEUTRAL_POSE)
        if self._gesture is not None:
            t = time.monotonic() - self._gesture_t0
            if t > 4.0:
                self._gesture = None
            else:
                env = math.sin(math.pi * min(t / 4.0, 1.0))
                if self._gesture == "shake_hand":
                    q.update({"right_shoulder_pitch": -0.9 * env, "right_elbow": 1.2 + 0.1 * math.sin(8 * t)})
                else:
                    q.update(
                        {
                            "right_shoulder_pitch": -0.6 * env,
                            "right_shoulder_roll": -1.9 * env,
                            "right_elbow": 1.2 - 1.6 * env,
                            "right_shoulder_yaw": 0.5 * env * math.sin(6 * t),
                        }
                    )
        return q

    def read_arm_q(self) -> Dict[str, float]:
        with self._lock:
            base = self._base_arm_pose()
            w = self._arm_weight
            return {n: w * self._arm_cmd.get(n, base[n]) + (1 - w) * base[n] for n in ARM_SDK_JOINTS}

    def write_arm_cmd(self, q: Dict[str, float], weight: float) -> None:
        with self._lock:
            self._arm_cmd.update(q)
            self._arm_weight = max(0.0, min(1.0, weight))

    def state(self) -> Dict[str, object]:
        joints = self.read_arm_q()
        with self._lock:
            return {
                "backend": self.name,
                "mode": self.mode,
                "fsm_id": MODES[self.mode],
                "connected": True,
                "rpy": [0.0, 0.0, self.heading],
                "joints": joints,
                "pose": {"x": round(self.x, 3), "y": round(self.y, 3), "heading_deg": round(math.degrees(self.heading), 1)},
                "moving": self._v != (0.0, 0.0, 0.0),
                "battery": {"percent": getattr(self, "battery_pct", 87), "current_ma": None, "voltage_v": None, "age_s": 0.0},
                "bumped": self.bumped,
            }

    def charge(self, percent: float = 100.0) -> Dict[str, object]:
        """Simulator only. The ideal robot's battery never drains; this just sets the number it reports."""
        self.battery_pct = max(0.0, min(100.0, float(percent)))
        return {"percent": self.battery_pct, "mode": self.mode}

    def close(self) -> None:
        self._stop.set()

    # -- camera ----------------------------------------------------------------
    def render(self, width: int = 480, height: int = 320, fov_deg: float = 100.0) -> np.ndarray:
        joints = self.read_arm_q()
        with self._lock:
            ox, oy = self.x, self.y
            yaw = self.heading + joints["waist_yaw"] + joints["head_yaw"]
        pitch_down = CAMERA_PITCH + joints["head_pitch"]
        return render_view(ox, oy, yaw, pitch_down, width, height, fov_deg)

    def jpeg(self, width: int = 480, height: int = 320) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.render(width, height)).save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    @staticmethod
    def world() -> Dict[str, object]:
        return {
            "room": ROOM,
            "pillars": [{"name": p["name"], "pos": p["pos"], "r": p["r"], "rgb": p["rgb"]} for p in PILLARS],
            "door": DOOR,
        }


def render_view(ox: float, oy: float, yaw: float, pitch_down: float, width: int, height: int, fov_deg: float) -> np.ndarray:
    """First-person view from (ox, oy) looking along `yaw`, camera tilted down by `pitch_down` (shear approximation)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return _render(ox, oy, yaw, pitch_down, width, height, fov_deg)


def _render(ox: float, oy: float, yaw: float, pitch_down: float, width: int, height: int, fov_deg: float) -> np.ndarray:
    w, h = width, height
    f = (w / 2) / math.tan(math.radians(fov_deg) / 2)
    cols = np.arange(w) + 0.5
    off = np.arctan((cols - w / 2) / f) * -1.0  # left of image = positive angle (left)
    ang = yaw + off
    dx, dy = np.cos(ang), np.sin(ang)
    cos_off = np.cos(off)
    horizon = h / 2 - f * math.tan(pitch_down)
    rows = np.arange(h)[:, None] + 0.5

    img = np.zeros((h, w, 3), dtype=np.float32)
    # sky / ceiling
    img[:] = np.array([235, 238, 242], dtype=np.float32)
    # floor: checker of 1 m tiles, found by casting each pixel below the horizon to the ground
    below = rows > horizon + 0.5
    zf = np.where(below, CAMERA_HEIGHT * f / np.maximum(rows - horizon, 1e-3), np.inf)  # depth along view axis
    t = zf / cos_off[None, :]
    fx = ox + dx[None, :] * t
    fy = oy + dy[None, :] * t
    checker = ((np.floor(fx) + np.floor(fy)) % 2 == 0)
    floor_rgb = np.where(checker[..., None], np.array([150, 140, 125]), np.array([120, 112, 100])).astype(np.float32)
    fade = (1.0 / (1.0 + 0.12 * np.minimum(t, 50)))[..., None]
    floor_rgb = floor_rgb * (0.55 + 0.45 * fade)
    img = np.where(below[..., None], floor_rgb, img)

    def column_band(dist: np.ndarray, top_h: float, bottom_h: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        z = np.maximum(dist * cos_off, 1e-3)
        y_top = horizon - f * (top_h - CAMERA_HEIGHT) / z
        y_bot = horizon - f * (bottom_h - CAMERA_HEIGHT) / z
        return y_top, y_bot

    def paint(mask_cols: np.ndarray, dist: np.ndarray, rgb: Tuple[int, int, int], top_h: float, shade_extra: Optional[np.ndarray] = None) -> None:
        y_top, y_bot = column_band(dist, top_h)
        inside = (rows >= y_top[None, :]) & (rows <= y_bot[None, :]) & mask_cols[None, :]
        shade = 1.0 / (1.0 + 0.1 * dist)
        if shade_extra is not None:
            shade = shade * shade_extra
        col = np.array(rgb, dtype=np.float32)[None, :] * (0.45 + 0.55 * shade)[:, None]
        img[inside] = np.broadcast_to(col[None, :, :], (h, w, 3))[inside]

    # walls (and the door on the far wall), nearest hit per column
    wall_t = np.full(w, np.inf)
    wall_shade = np.ones(w)
    door_mask = np.zeros(w, dtype=bool)
    for (x1, y1), (x2, y2), _, _ in _walls():
        ex, ey = x2 - x1, y2 - y1
        denom = dx * ey - dy * ex
        tt = ((x1 - ox) * ey - (y1 - oy) * ex) / denom
        ss = ((x1 - ox) * dy - (y1 - oy) * dx) / denom
        hit = (np.abs(denom) > 1e-9) & (tt > 1e-4) & (ss >= 0) & (ss <= 1)
        closer = hit & (tt < wall_t)
        wall_t = np.where(closer, tt, wall_t)
        # walls along x look a little darker than walls along y, so corners read
        wall_shade = np.where(closer, 0.85 if abs(ey) < 1e-9 else 1.0, wall_shade)
        if x1 == x2 == DOOR["x"]:
            hy = oy + dy * tt
            door_mask = np.where(closer, (hy >= DOOR["y0"]) & (hy <= DOOR["y1"]), door_mask & ~closer)
    paint(np.isfinite(wall_t), wall_t, WALL_RGB, WALL_HEIGHT, wall_shade)
    paint(np.isfinite(wall_t) & door_mask, wall_t, DOOR["rgb"], DOOR["h"], wall_shade)  # type: ignore[arg-type]

    # pillars, far to near so near ones paint over
    hits = []
    for p in PILLARS:
        cx, cy = p["pos"]  # type: ignore[misc]
        r = float(p["r"])  # type: ignore[arg-type]
        lx, ly = cx - ox, cy - oy
        b = dx * lx + dy * ly
        disc = b * b - (lx * lx + ly * ly - r * r)
        ok = disc >= 0
        tt = np.where(ok, b - np.sqrt(np.maximum(disc, 0)), np.inf)
        ok &= (tt > 1e-4) & (tt < wall_t)
        # light from the upper left: shade by the surface normal
        hx, hy = ox + dx * tt, oy + dy * tt
        nx, ny = (hx - cx) / r, (hy - cy) / r
        lam = np.clip(0.6 + 0.4 * (nx * -0.6 + ny * 0.8), 0.3, 1.0)
        hits.append((float(np.nanmin(np.where(ok, tt, np.nan))) if ok.any() else np.inf, ok, tt, p, lam))
    for _, ok, tt, p, lam in sorted(hits, key=lambda x: -x[0]):
        if ok.any():
            paint(ok, np.where(ok, tt, 1.0), p["rgb"], float(p["h"]), lam)  # type: ignore[arg-type]

    return np.clip(img, 0, 255).astype(np.uint8)


PROFILES = ("r1air", "ideal")


def make_sim(profile: str = "r1air", seed: Optional[int] = None, battery_pct: Optional[float] = None, scene=None,
             camera_clean: bool = False) -> Backend:
    """The simulator for `--sim-profile`: "r1air" (as measured on our robot) or "ideal" (the old perfect one).
    scene: a map's name or path, or an already loaded Scene (the bridge keeps the loaded one when it swaps backends:
    passing it on as a path raised a TypeError, so switching back from webrtc to the sim was a 500).
    camera_clean: the r1air camera without the real camera's artifacts (simworld/camera_fx.py)."""
    if profile == "ideal":
        return SimRobot()
    if profile == "r1air":
        from ..simworld.scene import Scene, load
        from .sim_r1air import R1AirSim

        return R1AirSim(scene=scene if isinstance(scene, Scene) else load(scene), seed=seed, battery_pct=battery_pct,
                        camera_clean=camera_clean)
    raise ValueError("unknown simulator profile %r (one of %s)" % (profile, ", ".join(PROFILES)))
