"""The robot's memory of a walk: where it went (estimated), what it saw, and keyframes for 3D.

- Pose: the robot's own odometry (state()["odom"]: rt/odommodestate, leg kinematics + IMU) whenever a
  reading younger than ODOM_FRESH_S is there. Odometry is an absolute pose in the robot's own frame; the
  map takes it through a fixed 2D transform chosen when odometry (re)appears so that the map pose doesn't
  jump (at session start that makes the start the origin with yaw 0). It follows what the legs actually
  did, so a robot that is blocked doesn't move the map.
  Fallback without odometry: dead reckoning. Heading comes from the IMU yaw whenever a fresh one is
  available (about once a second over Wi-Fi) and is integrated from the commanded turn rate in between;
  position is integrated from the commanded velocity of each executed walk. Our calibration makes
  commanded distance and turned angle match reality to roughly 10-30 %, so that drifts over a long walk.
  Switching either way carries on from the current map pose. The 3D reconstruction (MapAnything on the
  keyframes) is what fixes geometry properly.
- Keyframes: while recording, the current camera frame plus pose and time is saved twice a second
  while moving (every few seconds when standing still) to ~/.r1ai/sessions/<session>/:
      frames/000001.jpg ...           camera images
      poses.jsonl                     one line per frame: {"i", "t", "file", "x", "y", "yaw", "moving", "odom"}, and
                                      when known "roll", "pitch" (IMU, rad), "z" (odometry body height, m) and
                                      "frame_age_s"; the pose is the one when the frame arrived (interpolated over
                                      the last few ticks), not when it was saved, so a lagging stream doesn't
                                      misplace it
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
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .obstacle import OccupancyGrid, PolarScan

ROOT = Path.home() / ".r1ai" / "sessions"
TICK_S = 0.1
KEYFRAME_MOVING_S = 0.5  # the live depth worker handles ~8 a second on the laptop: more views, fresher map
KEYFRAME_IDLE_S = 5.0
PATH_STEP_M = 0.05
PATH_STEP_RAD = math.radians(5)
MERGE_M = 1.0
MERGE_PERSON_M = 2.5
MAX_LANDMARKS = 400
LIVE_TRACK_S = 10.0  # a keyed landmark updated this recently belongs to a live track (the viewer updates every ~4 s)
MAX_PATH = 5000
ODOM_FRESH_S = 0.5  # an odometry reading older than this is not used: dead reckoning takes over
ODOM_MOVING_MPS = 0.05  # odometry speed above this counts as moving
ODOM_MOVING_RADPS = 0.1
ODOM_JUMP_M = 0.5  # odometry moving further than this plus ODOM_JUMP_MPS * elapsed is an estimator reset, not a walk
ODOM_JUMP_MPS = 1.5
POSE_HISTORY_S = 3.0  # poses kept to look up where the robot was when a (lagging) camera frame arrived


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _finite(*v: Any) -> bool:
    try:
        return all(math.isfinite(float(a)) for a in v)
    except (TypeError, ValueError):
        return False


def _fresh_odom(st: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """state()["odom"] if it is recent enough and every number in it is finite, else None."""
    od = st.get("odom")
    if not isinstance(od, dict) or not _finite(od.get("x"), od.get("y"), od.get("yaw"), od.get("age_s")):
        return None
    if not 0.0 <= float(od["age_s"]) <= ODOM_FRESH_S:
        return None
    return od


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
            self.roll: Optional[float] = None  # body tilt from the IMU and body height from odometry, when known
            self.pitch: Optional[float] = None
            self.z: Optional[float] = None
            self._hist: deque = deque(maxlen=int(POSE_HISTORY_S / TICK_S) + 1)  # (t, x, y, yaw, roll, pitch, z)
            self._yaw0: Optional[float] = None  # IMU yaw minus map yaw (set from the first IMU reading, and again after odometry)
            self._last_imu: Optional[float] = None
            self._odom_T: Optional[tuple] = None  # map pose = rotate(dyaw) * odom pose + (tx, ty), while odometry is used
            self._odom_src: Optional[str] = None
            self._odom_t = 0.0
            self._odom_last: Optional[tuple] = None  # map x, y of the last odometry reading
            self.pose_source = "dead_reckoning"
            self._moving = False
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
        """As of the last tick: from odometry's velocity when that is used, else from the command being executed."""
        return self._moving

    # -- the 10 Hz update --------------------------------------------------------
    def tick(self) -> None:
        now = self.clock()
        imu_yaw = None
        odom = None
        tilt = None
        try:
            st = self.backend.state()
            rpy = st.get("rpy") if st.get("connected", True) else None
            if rpy and _finite(rpy[2]):
                imu_yaw = float(rpy[2])
            if rpy and len(rpy) >= 3 and _finite(rpy[0], rpy[1]):
                tilt = (float(rpy[0]), float(rpy[1]))
            odom = _fresh_odom(st)
        except Exception:
            pass
        if odom is not None and _finite(odom.get("roll"), odom.get("pitch")):  # odometry's IMU block is fresher (~17 Hz)
            tilt = (float(odom["roll"]), float(odom["pitch"]))
        z = float(odom["z"]) if odom is not None and _finite(odom.get("z")) else None
        with self._lock:
            dt = min(max(now - self._t, 0.0), 0.5)
            self._t = now
            vx, vy, wz = self._cmd if now < self._until else (0.0, 0.0, 0.0)
            if odom is not None:
                self._from_odom(odom, now)
                self._moving = self._odom_moving(odom, bool(vx or vy or wz))
                self._last_imu = imu_yaw  # dead reckoning re-anchors on the next new IMU reading after odometry
            else:
                if self.pose_source == "odom":  # odometry just went away: dead reckoning carries on from its pose. The
                    self._yaw0 = None  # anchor is kept: the robot's estimator runs on through a Wi-Fi gap, so when its
                    # readings return, the map snaps back onto them and the gap's dead-reckoning error is dropped
                self.pose_source = "dead_reckoning"
                if imu_yaw is not None and imu_yaw != self._last_imu:
                    if self._yaw0 is None:
                        self._yaw0 = _wrap(imu_yaw - self.yaw)
                    self.yaw = _wrap(imu_yaw - self._yaw0)
                    self._last_imu = imu_yaw
                else:
                    self.yaw = _wrap(self.yaw + wz * dt)
                c, s = math.cos(self.yaw), math.sin(self.yaw)
                self.x += (c * vx - s * vy) * dt
                self.y += (s * vx + c * vy) * dt
                self._moving = bool(vx or vy or wz)
            px, py, pyaw = self.path[-1]
            if math.hypot(self.x - px, self.y - py) >= PATH_STEP_M or abs(_wrap(self.yaw - pyaw)) >= PATH_STEP_RAD:
                self.path.append([round(self.x, 3), round(self.y, 3), round(self.yaw, 3)])
                if len(self.path) > MAX_PATH:
                    self.path = self.path[::2]
            if tilt is not None:
                self.roll, self.pitch = tilt
            if z is not None:
                self.z = z
            self._hist.append((now, self.x, self.y, self.yaw, self.roll, self.pitch, self.z))
            due = KEYFRAME_MOVING_S if self._moving else KEYFRAME_IDLE_S
            take = self.recording and now - self._last_kf >= due
            pose = (self.x, self.y, self.yaw, self._moving, self.pose_source == "odom", self.roll, self.pitch, self.z)
        if take:
            self._keyframe(now, pose)

    def _from_odom(self, od: Dict[str, Any], now: float) -> None:
        """Map pose from an odometry reading (under the lock). The transform is chosen at the first reading, when its
        source changes, and when it jumps further than the robot can walk in the time since the last reading (the
        estimator restarted): then the map pose carries on from where it is. Across a mere gap in the readings it is
        kept, so the robot's own estimate (better than our dead reckoning through the gap) wins again."""
        ox, oy, oyaw = float(od["x"]), float(od["y"]), float(od["yaw"])
        src = str(od.get("source") or "")
        for _ in range(2):
            if self._odom_T is None or src != self._odom_src:
                dyaw = _wrap(self.yaw - oyaw)
                c, s = math.cos(dyaw), math.sin(dyaw)
                self._odom_T = (dyaw, self.x - (c * ox - s * oy), self.y - (s * ox + c * oy))
                self._odom_src = src
            dyaw, tx, ty = self._odom_T
            c, s = math.cos(dyaw), math.sin(dyaw)
            x, y = c * ox - s * oy + tx, s * ox + c * oy + ty
            last = self._odom_last
            if last is not None and math.hypot(x - last[0], y - last[1]) > ODOM_JUMP_M + ODOM_JUMP_MPS * max(now - self._odom_t, 0.0):
                self._odom_T = None  # re-anchor once
                self._odom_last = None
                continue
            break
        self.x, self.y, self.yaw = x, y, _wrap(oyaw + dyaw)
        self._odom_t, self._odom_last = now, (x, y)
        self.pose_source = "odom"

    @staticmethod
    def _odom_moving(od: Dict[str, Any], commanded: bool) -> bool:
        has_v, has_w = _finite(od.get("vx"), od.get("vy")), _finite(od.get("wz"))
        if not (has_v or has_w):
            return commanded  # odometry without velocities: the command is all there is
        speed = math.hypot(float(od["vx"]), float(od["vy"])) if has_v else 0.0
        return speed > ODOM_MOVING_MPS or (has_w and abs(float(od["wz"])) > ODOM_MOVING_RADPS)

    def _pose_at(self, t: float) -> Optional[tuple]:
        """(x, y, yaw, roll, pitch, z) at time t, interpolated between the two ticks around it (under the lock); None
        when the history doesn't reach back that far."""
        h = list(self._hist)
        if not h or t < h[0][0] or t >= h[-1][0]:
            return None
        for a, b in zip(h, h[1:]):
            if a[0] <= t < b[0]:
                w = (t - a[0]) / max(b[0] - a[0], 1e-9)

                def mix(i):
                    if a[i] is None or b[i] is None:
                        return b[i] if a[i] is None else a[i]
                    return a[i] + w * (b[i] - a[i])

                yaw = _wrap(a[3] + w * _wrap(b[3] - a[3]))
                return (mix(1), mix(2), yaw, mix(4), mix(5), mix(6))
        return None

    def _keyframe(self, now: float, pose) -> None:
        if self.camera is None or self.session is None:
            return
        jpeg = self.camera.jpeg(width=1280, quality=85)
        if jpeg is None:
            return
        try:
            age = self.camera.frame_age()
        except Exception:
            age = None
        age = float(age) if age is not None and _finite(age) and 0.0 <= float(age) <= POSE_HISTORY_S else None
        with self._lock:
            self.frames += 1
            i = self.frames
            self._last_kf = now
            at = self._pose_at(now - age) if age else None
        name = "frames/%06d.jpg" % i
        (self.session / name).write_bytes(jpeg)
        x, y, yaw, moving, from_odom, roll, pitch, z = pose
        if at is not None:  # where the robot was when this frame arrived
            x, y, yaw, roll, pitch, z = at
        line = {"i": i, "t": round(time.time() - (age or 0.0), 3), "file": name, "x": round(x, 3), "y": round(y, 3),
                "yaw": round(yaw, 4), "moving": moving, "odom": from_odom}
        if roll is not None and pitch is not None:
            line["roll"], line["pitch"] = round(roll, 4), round(pitch, 4)
        if z is not None:
            line["z"] = round(z, 3)
        if age is not None:
            line["frame_age_s"] = round(age, 3)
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
                "moving": self._moving,
                "pose_source": self.pose_source,
                "path": path,
                "landmarks": list(self.landmarks),
                "obstacles": self.occupancy.occupied_cells(),
                "obstacle_scan": self.last_scan,
                "planned_path": list(self.planned_path),
                "recording": self.recording,
                "session": str(self.session) if self.session else None,
                "frames": self.frames,
            }
