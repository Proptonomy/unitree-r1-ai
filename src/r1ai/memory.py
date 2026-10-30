"""The robot's memory of a walk: where it went (estimated), what it saw, and keyframes for 3D.

- Pose: dead reckoning. Heading comes from the IMU yaw whenever a fresh one is available (about once a
  second over Wi-Fi) and is integrated from the commanded turn rate in between; position is integrated
  from the commanded velocity of each executed walk. Our calibration makes commanded distance and
  turned angle match reality to roughly 10-30 %, so the map drifts over a long walk; the 3D
  reconstruction (MapAnything on the keyframes) is what fixes geometry properly.
- Keyframes: while recording, the current camera frame plus pose and time is saved about once a second
  while moving (every few seconds when standing still) to ~/.r1ai/sessions/<session>/:
      frames/000001.jpg ...           camera images
      poses.jsonl                     one line per frame: {"i", "t", "file", "x", "y", "yaw", "moving"}
      landmarks.json                  the landmark list (rewritten on change)
      session.json                    {"backend", "profile"}: which camera took the frames
  Nothing leaves the laptop from here; the 3D step decides what to upload.
- Landmarks: labelled things placed on the map from a bearing and a rough distance (from the detector
  in the browser, the AI pilot, or by hand). The same label within MERGE_M is treated as the same thing.

The map frame: x forward and y left as the robot stood when the session started, yaw 0 = that heading.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .obstacle import OccupancyGrid, PolarScan

ROOT = Path.home() / ".r1ai" / "sessions"
TICK_S = 0.1
KEYFRAME_MOVING_S = 1.0
KEYFRAME_IDLE_S = 5.0
PATH_STEP_M = 0.05
PATH_STEP_RAD = math.radians(5)
MERGE_M = 1.0
MERGE_PERSON_M = 2.5
MAX_LANDMARKS = 400
LIVE_TRACK_S = 10.0  # a keyed landmark updated this recently belongs to a live track (the viewer updates every ~4 s)
MAX_PATH = 5000


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Memory:
    def __init__(self, backend, camera=None, root: Optional[Path] = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.backend = backend
        self.camera = camera
        self.root = Path(root or os.environ.get("R1AI_SESSIONS_DIR") or ROOT)
        self.clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.reset()

    # -- lifecycle -------------------------------------------------------------
    def reset(self) -> None:
        with getattr(self, "_lock", threading.Lock()):
            self.map_id = uuid.uuid4().hex
            self.x = self.y = self.yaw = 0.0
            self._yaw0: Optional[float] = None  # IMU yaw at session start
            self._last_imu: Optional[float] = None
            self._cmd = (0.0, 0.0, 0.0)
            self._until = 0.0
            self._t = self.clock()
            self.path: List[List[float]] = [[0.0, 0.0, 0.0]]
            self.landmarks: List[Dict[str, Any]] = []
            self.occupancy = OccupancyGrid()
            self.last_scan: Optional[Dict[str, Any]] = None
            self.planned_path: List[List[float]] = []
            self.recording = False
            self.session: Optional[Path] = None
            self.frames = 0
            self._last_kf = 0.0

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="memory", daemon=True)
            self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(TICK_S):
            try:
                self.tick()
            except Exception as e:  # keep remembering; one bad frame or state read must not end it
                print("memory:", e)

    # -- inputs from the bridge -----------------------------------------------
    def on_walk(self, vx: float, vy: float, wz: float, duration: float) -> None:
        with self._lock:
            self._cmd = (vx, vy, wz)
            self._until = self.clock() + max(duration, 0.0)

    def on_stop(self) -> None:
        with self._lock:
            self._cmd = (0.0, 0.0, 0.0)
            self._until = 0.0

    def on_scan(self, scan: PolarScan) -> None:
        with self._lock:
            self.occupancy.update(self.x, self.y, self.yaw, scan)
            self.last_scan = scan.as_dict()

    def moving(self) -> bool:
        return self.clock() < self._until and any(abs(v) > 1e-6 for v in self._cmd)

    # -- the 10 Hz update --------------------------------------------------------
    def tick(self) -> None:
        now = self.clock()
        imu_yaw = None
        try:
            st = self.backend.state()
            rpy = st.get("rpy") if st.get("connected", True) else None
            if rpy:
                imu_yaw = float(rpy[2])
        except Exception:
            pass
        with self._lock:
            dt = min(max(now - self._t, 0.0), 0.5)
            self._t = now
            vx, vy, wz = self._cmd if now < self._until else (0.0, 0.0, 0.0)
            if imu_yaw is not None and imu_yaw != self._last_imu:
                if self._yaw0 is None:
                    self._yaw0 = imu_yaw
                self.yaw = _wrap(imu_yaw - self._yaw0)
                self._last_imu = imu_yaw
            else:
                self.yaw = _wrap(self.yaw + wz * dt)
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.x += (c * vx - s * vy) * dt
            self.y += (s * vx + c * vy) * dt
            px, py, pyaw = self.path[-1]
            if math.hypot(self.x - px, self.y - py) >= PATH_STEP_M or abs(_wrap(self.yaw - pyaw)) >= PATH_STEP_RAD:
                self.path.append([round(self.x, 3), round(self.y, 3), round(self.yaw, 3)])
                if len(self.path) > MAX_PATH:
                    self.path = self.path[::2]
            due = KEYFRAME_MOVING_S if (vx or vy or wz) else KEYFRAME_IDLE_S
            take = self.recording and now - self._last_kf >= due
            pose = (self.x, self.y, self.yaw, bool(vx or vy or wz))
        if take:
            self._keyframe(now, pose)

    def _keyframe(self, now: float, pose) -> None:
        if self.camera is None or self.session is None:
            return
        jpeg = self.camera.jpeg(width=1280, quality=85)
        if jpeg is None:
            return
        with self._lock:
            self.frames += 1
            i = self.frames
            self._last_kf = now
        name = "frames/%06d.jpg" % i
        (self.session / name).write_bytes(jpeg)
        x, y, yaw, moving = pose
        line = {"i": i, "t": round(time.time(), 3), "file": name, "x": round(x, 3), "y": round(y, 3), "yaw": round(yaw, 4), "moving": moving}
        with open(self.session / "poses.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")

    # -- recording ---------------------------------------------------------------
    def set_recording(self, on: bool) -> Dict[str, Any]:
        with self._lock:
            if on and not self.recording:
                if self.session is None:
                    # a folder of its own: two bridges that start recording in the same second must not share one
                    stamp, n = time.strftime("%Y%m%d-%H%M%S"), 1
                    self.root.mkdir(parents=True, exist_ok=True)
                    while True:
                        self.session = self.root / (stamp if n == 1 else "%s-%d" % (stamp, n))
                        try:
                            self.session.mkdir()
                            break
                        except FileExistsError:
                            n += 1
                    (self.session / "frames").mkdir()
                    # which camera took the frames (the 3D step picks the lens model from it)
                    (self.session / "session.json").write_text(json.dumps({"backend": getattr(self.backend, "name", None),
                                                                           "profile": getattr(self.backend, "profile_name", None)}))
                self.recording = True
                self._last_kf = 0.0
            elif not on:
                self.recording = False
        return self.snapshot()

    # -- landmarks -----------------------------------------------------------------
    def add_landmark(self, label: str, bearing_deg: float, distance_m: float, source: str = "", note: str = "",
                     key: str = "") -> Dict[str, Any]:
        """Place `label` at bearing (left positive) and distance from the current pose. `key` names one tracked thing
        (the viewer's object tracks): a sighting with the same key updates that landmark wherever it is now (a person
        walks), so one thing seen many times stays one landmark. Without a key, the same label within MERGE_M merges."""
        if not (math.isfinite(bearing_deg) and math.isfinite(distance_m)) or not (0 < distance_m <= 30):
            raise ValueError("bearing must be finite and distance 0-30 m")
        label = label.strip()[:60]
        if not label:
            raise ValueError("a landmark needs a label")
        with self._lock:
            a = self.yaw + math.radians(bearing_deg)
            lx, ly = self.x + distance_m * math.cos(a), self.y + distance_m * math.sin(a)
            key, now = key.strip()[:80], time.time()
            hit = next((lm for lm in self.landmarks if key and lm.get("key") == key and lm["label"].lower() == label.lower()), None)

            def free(lm: Dict[str, Any]) -> bool:  # a new track may take over a landmark no other track is updating now
                return not (key and lm.get("key") and lm["key"] != key and now - lm.get("t", 0) < LIVE_TRACK_S)

            # someone found again after a turn has usually walked on: people merge from further away
            merge_m = MERGE_PERSON_M if label.lower() == "person" else MERGE_M
            for lm in ([hit] if hit else self.landmarks):
                if hit or (lm["label"].lower() == label.lower() and math.hypot(lm["x"] - lx, lm["y"] - ly) <= merge_m and free(lm)):
                    if key:
                        lm["key"] = key
                    lm["t"] = now
                    n = lm["seen"]
                    w = 0.5 if hit else 1.0 / (n + 1)  # a tracked thing follows its latest sighting; a fixed one averages
                    lm["x"] = round(lm["x"] + (lx - lm["x"]) * w, 3)
                    lm["y"] = round(lm["y"] + (ly - lm["y"]) * w, 3)
                    lm["seen"] = n + 1
                    lm["last_seen"] = time.strftime("%H:%M:%S")
                    out = dict(lm)
                    break
            else:
                out = {"id": (self.landmarks[-1]["id"] + 1) if self.landmarks else 1, "label": label, "x": round(lx, 3),
                       "y": round(ly, 3), "seen": 1, "source": source, "note": note[:200], "last_seen": time.strftime("%H:%M:%S"),
                       "frame": self.frames or None}
                if key:
                    out["key"] = key
                out["t"] = now
                self.landmarks.append(out)
                if len(self.landmarks) > MAX_LANDMARKS:  # the viewer adds what it detects: keep the newest
                    self.landmarks = self.landmarks[-MAX_LANDMARKS:]
            landmarks = list(self.landmarks)
            session = self.session
        if session is not None:
            (session / "landmarks.json").write_text(json.dumps(landmarks, indent=1))
        return out

    def where_is(self, label: str) -> Optional[Dict[str, Any]]:
        """The best match for `label` with its bearing and distance from where the robot is now."""
        with self._lock:
            hits = [lm for lm in self.landmarks if label.lower() in lm["label"].lower()]
            if not hits:
                return None
            lm = max(hits, key=lambda h: h["seen"])
            dx, dy = lm["x"] - self.x, lm["y"] - self.y
            return dict(lm, distance_m=round(math.hypot(dx, dy), 2), bearing_deg=round(math.degrees(_wrap(math.atan2(dy, dx) - self.yaw)), 1))

    def snapshot(self, path_points: int = 2000) -> Dict[str, Any]:
        with self._lock:
            path = self.path[-path_points:]
            return {
                "map_id": self.map_id,
                "pose": {"x": round(self.x, 3), "y": round(self.y, 3), "yaw_deg": round(math.degrees(self.yaw), 1)},
                "moving": self.clock() < self._until,
                "path": path,
                "landmarks": list(self.landmarks),
                "obstacles": self.occupancy.occupied_cells(),
                "obstacle_scan": self.last_scan,
                "planned_path": list(self.planned_path),
                "recording": self.recording,
                "session": str(self.session) if self.session else None,
                "frames": self.frames,
            }
