"""Simulator profile `r1air`: our R1 AIR as measured, in a venue lobby, through its fisheye camera.

The point: code and AI tested here should behave as on the real robot (docs/robot.md). So this backend
models the robot *behind the joystick*: walk() turns the velocity command into remote-stick values
exactly as the Wi-Fi backend does (UnitreeR1WebRTC.sticks_for), and the simulated robot then reacts to
those sticks the way ours was measured to. Everything random draws from one seeded generator.

What is modelled, and where the numbers come from (all overridable in R1AirProfile):
- forward dead zone: a forward stick under 0.5 doesn't walk (0.3 didn't, 0.5 did); 0.5 stick ~0.4 m/s;
- start-up: ~0.25 s lost per command from standing (20 deg asked gave 11-13 deg), as a 0.15 s delay
  plus acceleration; a short ramp-down (a STOP 0.4 s into a turn still turned ~5 deg);
- turns: right turns go further than left (a 30/-60/30 there-and-back ended at -15 deg), plus per-command
  scatter (+-30% overall error seen) and slow heading drift while walking;
- forward distance within about +-10%, with a little sideways drift;
- state (IMU, joints, mode, battery) arrives ~1 Hz with jitter and the odd longer gap, like rt/lf/lowstate
  over Wi-Fi; "connected" means a packet younger than STATE_FRESH_S, as in webrtc.py;
- video ~15 fps with ~150 ms latency, 1280x720 fisheye (146 deg), 1.05 m high, 20 deg down, with the real camera's
  look on top (simworld/camera_fx.py: less fine grain, blotchy colour noise, blue shadows, the violet band at the
  top-left lens rim, H.264 macroblocks); camera_clean=True (`--sim-camera-clean`) leaves those out;
- battery drains (~1 %/min standing, ~2.5 %/min walking; guesses). Below 5 % the sim refuses walks with code
  LOW_BATTERY and says so (POST /api/sim/charge refills it). What the real AIR does on a nearly empty battery is
  not known (it may sit down, refuse, or just stop answering the sticks); this is the sim's choice, so a user
  isn't left wondering why nothing moves;
- gestures take 4-9 s; wave and face_wave are acknowledged only when finished, and the bridge's 8 s
  ack timeout returns -2 (unconfirmed) for one that runs longer;
- modes: walks only in locomotion (FSM 830, Loco20Dof on the AIR). Like the real stick path, a walk in
  another mode is accepted (code 0) and the robot just doesn't move;
- no arm/head streaming (the AIR has no arm SDK): read_arm_q/write_arm_cmd raise like webrtc.py;
- odometry like rt/lf/odommodestate (the robot's state_estimator_service: leg kinematics + IMU), in
  state()["odom"] as the Wi-Fi backend reports it: ~17 Hz, in its own frame (an arbitrary origin and heading),
  following what the body really did (a blocked robot's odometry stands still) with a per-session scale error
  of a few %, a little sideways creep and a slow yaw drift, and the odd short gap. How accurate the real one is
  while walking is not measured yet (docs/robot.md): these errors are guesses on the pessimistic side.
The true pose stays available in state()["pose"], for tests and the viewer.
"""

from __future__ import annotations

import collections
import io
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..joints import ARM_SDK_JOINTS, NEUTRAL_POSE
from ..performances import PERFORMANCES
from .. import press as _press
from ..simworld import render as rd
from ..simworld import scene as sc
from ..simworld.camera_fx import CameraFx
from .base import Backend
from .webrtc import (
    CUSTOM_YAML_PRESETS,
    GESTURE_ACTIONS,
    GESTURE_TIMEOUT,
    HOLD_GESTURES,
    ODOM_STALE_S,
    STATE_FRESH_S,
    UNCONFIRMED,
    UNITREE_ARM_ACTIONS,
    UnitreeR1WebRTC,
)

# Order of the 17 joints in /unitree/etc/r1_arm_example/*.yaml (ArmJoints in r1_arm_controller.py)
_YAML_JOINT_MAP: List[Tuple[int, str]] = [
    (0, "left_shoulder_pitch"),
    (1, "left_shoulder_roll"),
    (2, "left_shoulder_yaw"),
    (3, "left_elbow"),
    (4, "left_wrist_roll"),
    (7, "right_shoulder_pitch"),
    (8, "right_shoulder_roll"),
    (9, "right_shoulder_yaw"),
    (10, "right_elbow"),
    (11, "right_wrist_roll"),
    (14, "waist_yaw"),
    (15, "head_pitch"),
    (16, "head_yaw"),
]

DEFAULT_TAUGHT_ACTIONS: List[Dict[str, Any]] = [
    {"name": "cartwheel", "time": 5.0},
    {"name": "ro_ro", "time": 9.2},
    {"name": "spin_wheel", "time": 5.2},
    {"name": "boxing_combo", "time": 3.8},
    {"name": "viking_cheer", "time": 6.2},
    {"name": "Wanker", "time": 26.4},
    {"name": "2026-10-23_16:43:30", "time": 8.4},
    {"name": "2026-10-23_16:44:33", "time": 9.1},
    {"name": "2026-10-23_16:44:59", "time": 9.8},
    {"name": "2026-10-23_17:28:38", "time": 6.5},
    {"name": "2026-10-23_17:28:51", "time": 12.3},
    {"name": "2026-10-24_10:28:52", "time": 34.9},
]

ROBOT_RADIUS = 0.25
BUTTON_SLACK_M = 0.01  # a touch counts within the button's radius plus this, sideways
BUTTON_DEPTH_M = 0.02  # ... and from the face up to this far into it

MODE_FSM: Dict[str, int] = {"damp": 1, "stance": 4, "locomotion": 830, "lie_to_stand": 701, "stand_to_lie": 702}


@dataclass(frozen=True)
class R1AirProfile:
    name: str = "r1air"
    # the robot's true response to the sticks (the bridge's calibration in webrtc.py may differ: that's the point)
    vx_full: float = 0.8  # m/s at full forward stick (0.5 stick for 1 s walked ~0.3 m after ~0.25 s start-up)
    vy_full: float = 1.0  # m/s sideways: not measured; same guess as webrtc.VY_FULL
    wz_full: float = 2.0  # rad/s (0.3 stick for 2.0 s turned 68 deg)
    fwd_dead_zone: float = 0.5  # |ly| below this doesn't walk
    start_delay_s: float = 0.15  # from standing, sticks deflected -> feet start moving
    accel_v: float = 2.0  # m/s^2  (0.4 m/s reached in 0.2 s: with the delay, ~0.25 s lost per command)
    accel_w: float = 6.0  # rad/s^2
    decel_v: float = 2.7  # m/s^2  (stops from 0.4 m/s in 0.15 s)
    decel_w: float = 8.0  # rad/s^2
    turn_gain_left: float = 0.88  # right turns go further: 30/-60/30 ended at -15 deg -> g_right - g_left = 0.25
    turn_gain_right: float = 1.12
    turn_gain_sigma: float = 0.06  # per command
    heading_kick_deg: float = 1.5  # per command, spread over the command
    heading_walk_drift_deg: float = 0.8  # random walk while the gait runs, per sqrt(second)
    fwd_gain_sigma: float = 0.05  # per command, clipped to +-fwd_gain_max
    fwd_gain_max: float = 0.10
    lateral_sigma: float = 0.04  # sideways drift as a fraction of the forward speed, per command
    # state stream (rt/lf/lowstate over Wi-Fi)
    state_period_s: float = 1.0
    state_jitter_s: float = 0.15
    state_gap_prob: float = 0.01
    state_gap_s: Tuple[float, float] = (1.5, 3.0)
    imu_noise_rad: float = 0.004
    # odometry (rt/lf/odommodestate over Wi-Fi). Accuracy while walking is unmeasured: guesses
    odom: bool = True
    odom_period_s: float = 1.0 / 17.0
    odom_jitter_s: float = 0.01
    odom_gap_prob: float = 0.002  # per reading: a short gap (memory falls back to dead reckoning for it)
    odom_gap_s: Tuple[float, float] = (0.6, 1.5)
    odom_scale_sigma: float = 0.03  # per session: distance off by a few %
    odom_lateral_sigma: float = 0.02  # per session: sideways creep as a fraction of the distance walked
    odom_yaw_drift_deg: float = 0.15  # random walk per sqrt(second) while the gait runs
    odom_pos_noise_m: float = 0.002  # per reading
    # video
    video_fps: float = 15.0
    video_latency_s: float = 0.15
    # battery (guesses: the real drain hasn't been logged yet)
    battery_start_pct: float = 85.0
    drain_idle_pct_min: float = 1.0
    drain_walk_pct_min: float = 2.5
    min_walk_pct: float = 5.0
    current_idle_ma: float = -2500.0
    current_walk_ma: float = -7000.0
    # gestures: seconds each takes (range), which are acknowledged only when finished
    gesture_s: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "wave": (6.0, 9.0), "face_wave": (5.0, 7.0), "shake_hand": (4.0, 5.0), "high_five": (4.0, 5.0),
        "clap": (4.5, 6.5), "hug": (5.0, 7.0), "hands_up": (4.0, 5.5), "right_hand_up": (4.0, 5.0),
    })
    ack_on_finish: FrozenSet[str] = frozenset({"wave", "face_wave"})
    ack_rtt_s: float = 0.25
    # walking sway of the head camera
    step_hz: float = 1.8
    bob_deg: float = 1.2
    sway_deg: float = 1.5
    start_mode: str = "locomotion"


@dataclass
class _Walker:
    p: sc.Person
    x: float
    y: float
    facing: float
    leg: int = 0
    pause_until: float = 0.0
    wave_from: float = -1.0  # waving between wave_from and wave_until
    wave_until: float = -1.0
    next_wave: float = 0.0
    base_facing: float = 0.0

    def waving(self, now: float) -> bool:
        return self.wave_from <= now < self.wave_until


WAVE_NEAR_M = 4.0  # a person waves when the robot is this close ...
WAVE_SEEN_DEG = 50.0  # ... and has them within this angle of its heading
WAVE_S = (3.0, 4.0)
WAVE_PAUSE_S = (15.0, 25.0)
WAVE_HZ = 2.0  # one swing out and back per 1/WAVE_HZ seconds


@dataclass
class _Dog:
    a: sc.Animal
    owner: _Walker
    x: float
    y: float
    facing: float
    engaged_s: float = 0.0  # how long it has been busy with the robot (it loses interest after a while)


LOW_BATTERY = 3  # walk refused: battery under min_walk_pct

DOG_RADIUS = 0.22
DOG_SPEED = 1.0  # m/s
DOG_STOP_M = 0.6  # centre to centre: how close a curious dog comes to the robot
DOG_CURIOUS_M = 3.5  # it notices the robot within this distance of its holder
DOG_INTEREST_S = 12.0


class R1AirSim(Backend):
    name = "sim"
    profile_name = "r1air"

    def __init__(
        self,
        profile: R1AirProfile = R1AirProfile(),
        scene: Optional[sc.Scene] = None,
        seed: Optional[int] = None,
        battery_pct: Optional[float] = None,
        start: Optional[Tuple[float, float, float]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        start_thread: bool = True,
        rate_hz: float = 50.0,
        camera: rd.FisheyeModel = rd.FisheyeModel(),
        camera_clean: bool = False,
    ) -> None:
        self.profile = profile
        self.scene = scene or sc.load()
        self.rng = np.random.default_rng(seed)
        self.clock, self._sleep = clock, sleep
        self.gestures: List[str] = list(GESTURE_ACTIONS)
        self.camera_model = camera
        self.camera_clean = bool(camera_clean)
        self._camera_fx: Optional[CameraFx] = None
        # the camera artifacts' own generator, so the seeded sequence everything else draws from is unchanged
        self._fx_rng = np.random.default_rng(None if seed is None else seed + 7919)
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        now = clock()
        self.x, self.y, self.heading = start or self.scene.start
        self.v = [0.0, 0.0, 0.0]  # body frame vx, vy, wz (actual)
        self._stick = {"lx": 0.0, "ly": 0.0, "rx": 0.0, "until": 0.0, "onset": 0.0}
        self._noise = {"fwd": 1.0, "lat": 0.0, "turn": 1.0, "kick": 0.0}
        self._gait_on = False
        self._phase = 0.0
        self.bumped = False
        self.mode = profile.start_mode
        self.soc = float(profile.battery_start_pct if battery_pct is None else battery_pct)
        self._imu_bias = 0.0
        self._gesture: Optional[Tuple[str, float, float]] = None  # name, t0, duration
        self._performance: Optional[Tuple[str, float]] = None  # routine name, t0 (r1ai.performances)
        self._taught: Optional[Tuple[str, float, float]] = None  # name, t0, duration
        self._custom_motions: Dict[str, Dict[str, Any]] = {a["name"]: dict(a) for a in DEFAULT_TAUGHT_ACTIONS}
        self._custom_trajs: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in CUSTOM_YAML_PRESETS.items()}
        self.rooted: bool = False
        self._arm_cmd: Dict[str, float] = dict(NEUTRAL_POSE)
        self._arm_weight: float = 0.0
        # push buttons (scene.buttons): until when each ring is lit, and the hand's last world point
        self._button_lit_until: List[float] = [-1e9] * len(self.scene.buttons)
        self._hand_prev: Optional[np.ndarray] = None
        self._walkers = [_Walker(p, p.pos[0], p.pos[1], p.facing, base_facing=p.facing,
                                 next_wave=now + float(self.rng.uniform(1.0, 4.0))) for p in self.scene.people]
        by_id = {w.p.id: w for w in self._walkers}
        self._dogs = [_Dog(a, by_id[a.holder], by_id[a.holder].x + 0.9 * math.cos(by_id[a.holder].facing),
                           by_id[a.holder].y + 0.9 * math.sin(by_id[a.holder].facing), by_id[a.holder].facing)
                      for a in self.scene.animals if a.holder in by_id]
        self._hist: Deque[Tuple[float, float, float, float, float, float, float]] = collections.deque(maxlen=250)
        self._snap: Dict[str, Any] = {}
        self._snap_t = -1e9
        self._next_packet = now + float(self.rng.uniform(0.2, 0.6))
        self._last = now
        self._renderer: Optional[rd.Renderer] = None
        self._sensor: Optional[rd.Sensor] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_t = -1e9
        self._stream = start_thread  # background video only alongside the real-time sim thread
        self._stream_thread: Optional[threading.Thread] = None
        self._want_t = 0.0
        self._render_s = 0.09
        self._stop_evt = threading.Event()
        # odometry: its own generator, so the seeded sequence everything else draws from is unchanged
        orng = np.random.default_rng(None if seed is None else seed + 104729)
        self._orng = orng
        self._odom_k = 1.0 + profile.odom_scale_sigma * float(orng.standard_normal())
        self._odom_lat = profile.odom_lateral_sigma * float(orng.standard_normal())
        self._odom_pose = [float(orng.uniform(-5, 5)), float(orng.uniform(-5, 5)), float(orng.uniform(-math.pi, math.pi))]
        self._odom_snap: Optional[Dict[str, float]] = None
        self._odom_snap_t = -1e9
        self._next_odom = now + float(orng.uniform(0.0, profile.odom_period_s))
        self._record(now)
        if start_thread:
            self._dt = 1.0 / rate_hz
            threading.Thread(target=self._run, name="sim-r1air", daemon=True).start()

    # -- time ------------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop_evt.is_set():
            now = self.clock()
            self.advance(now - self._last, now)
            self._last = now
            time.sleep(self._dt)

    def advance(self, dt: float, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        dt = min(max(dt, 0.0), 0.2)
        pr = self.profile
        with self._lock:
            tgt = self._targets(now)
            moving_cmd = any(abs(t) > 1e-9 for t in tgt)
            if moving_cmd and not self._gait_on:
                if now - self._stick["onset"] >= pr.start_delay_s:
                    self._gait_on = True
                else:
                    tgt = (0.0, 0.0, 0.0)
            v = self.v
            for i, (a_up, a_dn) in enumerate(((pr.accel_v, pr.decel_v), (pr.accel_v, pr.decel_v), (pr.accel_w, pr.decel_w))):
                diff = tgt[i] - v[i]
                rate = a_up if abs(tgt[i]) > abs(v[i]) and tgt[i] * v[i] >= 0 else a_dn
                v[i] += max(-rate * dt, min(rate * dt, diff))
            if not moving_cmd and all(abs(a) < 1e-4 for a in v):
                self.v = [0.0, 0.0, 0.0]
                self._gait_on = False
            vx, vy, wz = self.v
            if self._gait_on:
                self._phase += 2 * math.pi * pr.step_hz * dt
                drift = math.radians(pr.heading_walk_drift_deg) * math.sqrt(dt) * float(self.rng.standard_normal())
                wz_eff = wz + drift / max(dt, 1e-6) + (self._noise["kick"] if moving_cmd else 0.0)
            else:
                wz_eff = wz
            c, s = math.cos(self.heading), math.sin(self.heading)
            nx = self.x + (c * vx - s * vy) * dt
            ny = self.y + (s * vx + c * vy) * dt
            x0, y0, h0 = self.x, self.y, self.heading
            self.heading = (self.heading + wz_eff * dt + math.pi) % (2 * math.pi) - math.pi
            if (vx or vy) and sc.collides(self.scene, nx, ny, ROBOT_RADIUS, [(w.x, w.y) for w in self._walkers],
                                          animals_xy=[(g.x, g.y, DOG_RADIUS) for g in self._dogs]):
                self.bumped = True
                self.v[0] = self.v[1] = 0.0
            else:
                self.x, self.y = nx, ny
            if pr.odom:
                self._odom_step(self.x - x0, self.y - y0, h0, wz_eff * dt, dt, now)
            # battery
            rate = pr.drain_walk_pct_min if (self._gait_on or self._performance) else pr.drain_idle_pct_min
            self.soc = max(0.0, self.soc - rate * dt / 60.0)
            if self.soc <= 0.0:
                self.mode = "damp"
            self._imu_bias += math.radians(0.05) * math.sqrt(dt) * float(self.rng.standard_normal())
            if self.scene.buttons:
                self._check_buttons(now)
            if self._gesture is not None and now - self._gesture[1] > self._gesture[2]:
                self._gesture = None
            if self._taught is not None and now - self._taught[1] > self._taught[2]:
                self._taught = None
            if self._performance is not None and now - self._performance[1] > PERFORMANCES[self._performance[0]].sim_s:
                self._performance, self.mode = None, "stance"  # a finished routine ends standing still
            self._move_people(dt, now)
            self._record(now)
            if now >= self._next_packet:
                self._packet(now)

    def _hand_world(self, now: float) -> np.ndarray:
        """The right hand's contact point (press.hand_point) in the world: the robot's pose plus the arm's FK."""
        q = self._joints(now)
        hb = _press._fk([q[n] for n in _press.ARM])[0]
        c, s = math.cos(self.heading), math.sin(self.heading)
        return np.array([self.x + c * hb[0] - s * hb[1], self.y + s * hb[0] + c * hb[1], hb[2]])

    def _check_buttons(self, now: float) -> None:
        """Light a button's ring when the right hand reaches its face (under the lock, every tick).

        Only while the arm is driven: a custom/taught motion playing, or arm streaming (Rooted, weight > 0). A
        touch is the hand's point reaching the face plane, or up to BUTTON_DEPTH_M into it, within the button's
        radius plus BUTTON_SLACK_M sideways; a hand that crosses the plane between two ticks counts where it
        crossed. The sim doesn't stop the hand at the wall.
        """
        active = (self._taught is not None and self._taught[0] in self._custom_trajs) or (self.rooted and self._arm_weight > 0.0)
        if not active:
            self._hand_prev = None
            return
        cur = self._hand_world(now)
        prev = self._hand_prev if self._hand_prev is not None else cur
        self._hand_prev = cur
        for i, b in enumerate(self.scene.buttons):
            d1, s1, v1 = b.local(*cur)
            d0, s0, v0 = b.local(*prev)
            hit = None
            if -BUTTON_DEPTH_M <= d1 <= 0.0:
                hit = (s1, v1)
            elif d0 > 0.0 > d1:  # crossed the face (and the depth band) within one tick
                k = d0 / (d0 - d1)
                hit = (s0 + (s1 - s0) * k, v0 + (v1 - v0) * k)
            if hit is not None and math.hypot(*hit) <= b.radius + BUTTON_SLACK_M:
                self._button_lit_until[i] = now + b.lit_s

    def buttons_lit(self) -> Dict[str, bool]:
        """Simulator truth, for tests only: which buttons' rings are lit now. The pilot must judge from the camera."""
        now = self.clock()
        with self._lock:
            return {b.name: now < self._button_lit_until[i] for i, b in enumerate(self.scene.buttons)}

    def _odom_step(self, dx: float, dy: float, h0: float, dyaw: float, dt: float, now: float) -> None:
        """Integrate the odometry estimate from what the body really did this step (under the lock)."""
        pr, o = self.profile, self._odom_pose
        c, s = math.cos(h0), math.sin(h0)
        fwd, side = c * dx + s * dy, -s * dx + c * dy  # true body-frame displacement
        dist = math.hypot(fwd, side)
        bx, by = self._odom_k * fwd, self._odom_k * side + self._odom_lat * dist
        if self._gait_on:
            dyaw += math.radians(pr.odom_yaw_drift_deg) * math.sqrt(dt) * float(self._orng.standard_normal())
        co, so = math.cos(o[2]), math.sin(o[2])
        o[0] += co * bx - so * by
        o[1] += so * bx + co * by
        o[2] = (o[2] + dyaw + math.pi) % (2 * math.pi) - math.pi
        if now >= self._next_odom:
            n = self._orng.normal(0, pr.odom_pos_noise_m, 2)
            v = self.v
            k = self._odom_k
            self._odom_snap = {
                "x": o[0] + float(n[0]), "y": o[1] + float(n[1]), "yaw": o[2],
                # velocity in the odometry frame (the real frame isn't known; memory only uses its size)
                "vx": k * (co * v[0] - so * v[1]), "vy": k * (so * v[0] + co * v[1]), "wz": v[2],
            }
            self._odom_snap_t = now
            gap = float(self._orng.uniform(*pr.odom_gap_s)) if self._orng.random() < pr.odom_gap_prob else 0.0
            base = self._next_odom if now - self._next_odom < pr.odom_period_s else now  # keep ~17 Hz on a 50 Hz sim step
            self._next_odom = base + max(0.01, pr.odom_period_s + float(self._orng.normal(0, pr.odom_jitter_s))) + gap

    def _targets(self, now: float) -> Tuple[float, float, float]:
        """The robot's own velocity targets from the sticks it currently receives."""
        pr, st = self.profile, self._stick
        if now >= st["until"] or self.mode != "locomotion" or self.soc < pr.min_walk_pct:
            return (0.0, 0.0, 0.0)
        ly, lx, rx = st["ly"], st["lx"], st["rx"]
        vx = 0.0 if abs(ly) < pr.fwd_dead_zone - 1e-9 else ly * pr.vx_full * self._noise["fwd"]
        vy = -lx * pr.vy_full + vx * self._noise["lat"]
        wz = -rx * pr.wz_full
        wz *= (pr.turn_gain_left if wz > 0 else pr.turn_gain_right) * self._noise["turn"]
        return (vx, vy, wz)

    def _wave(self, w: _Walker, now: float) -> None:
        """A friendly person waves at the robot when it comes close and looks at them, then not again for a while."""
        if w.waving(now):
            w.facing = math.atan2(self.y - w.y, self.x - w.x)  # turned to the robot while waving
            return
        if w.wave_until > 0 and now >= w.wave_until:
            w.facing, w.wave_until = w.base_facing, -1.0
        if now < w.next_wave:
            return
        dx, dy = w.x - self.x, w.y - self.y
        if math.hypot(dx, dy) > WAVE_NEAR_M:
            return
        off = (math.atan2(dy, dx) - self.heading + math.pi) % (2 * math.pi) - math.pi
        if abs(off) > math.radians(WAVE_SEEN_DEG):
            return
        w.wave_from = now
        w.wave_until = now + float(self.rng.uniform(*WAVE_S))
        w.next_wave = w.wave_until + float(self.rng.uniform(*WAVE_PAUSE_S))
        w.facing = math.atan2(self.y - w.y, self.x - w.x)

    def _move_people(self, dt: float, now: float) -> None:
        for w in self._walkers:
            if w.p.waves:
                self._wave(w, now)
            path = w.p.path
            if len(path) < 2 or now < w.pause_until:
                continue
            tx, ty = path[(w.leg + 1) % len(path)]
            dx, dy = tx - w.x, ty - w.y
            d = math.hypot(dx, dy)
            step = w.p.speed * dt
            if d <= step:
                w.x, w.y = tx, ty
                w.leg = (w.leg + 1) % len(path)
                # a long pause at the start of the loop, a short look around at every other corner
                w.pause_until = now + (w.p.pause_s if w.leg == 0 else min(1.5, w.p.pause_s))
                continue
            nx, ny = w.x + dx / d * step, w.y + dy / d * step
            w.facing = math.atan2(dy, dx)
            if math.hypot(nx - self.x, ny - self.y) < 0.8 and math.hypot(nx - self.x, ny - self.y) < math.hypot(w.x - self.x, w.y - self.y):
                continue  # people don't walk into the robot: they wait until it moves
            w.x, w.y = nx, ny
        for g in self._dogs:
            self._move_dog(g, dt, now)

    def _move_dog(self, g: _Dog, dt: float, now: float) -> None:
        """A small dog on a leash: trots ahead of its holder; when the robot is near, it goes to sniff it
        (stopping short of it) and the holder waits, until it loses interest."""
        o = g.owner
        to_robot = math.hypot(self.x - o.x, self.y - o.y)
        if to_robot > DOG_CURIOUS_M + 1.5:
            g.engaged_s = 0.0
        curious = to_robot < DOG_CURIOUS_M and g.engaged_s < DOG_INTEREST_S
        if curious:
            rx, ry = g.x - self.x, g.y - self.y
            rn = math.hypot(rx, ry) or 1.0
            tx, ty = self.x + rx / rn * DOG_STOP_M, self.y + ry / rn * DOG_STOP_M
            g.engaged_s += dt
            o.pause_until = max(o.pause_until, now + 0.5)  # the holder stops while the dog is busy
        else:
            tx, ty = o.x + 0.9 * math.cos(o.facing), o.y + 0.9 * math.sin(o.facing)
        lx, ly = tx - o.x, ty - o.y  # the leash is only so long
        ln = math.hypot(lx, ly)
        if ln > g.a.leash:
            tx, ty = o.x + lx / ln * g.a.leash, o.y + ly / ln * g.a.leash
        dx, dy = tx - g.x, ty - g.y
        d = math.hypot(dx, dy)
        if d < 0.05:
            if curious:
                g.facing = math.atan2(self.y - g.y, self.x - g.x)
            return
        step = min(d, DOG_SPEED * dt)
        nx, ny = g.x + dx / d * step, g.y + dy / d * step
        if math.hypot(nx - self.x, ny - self.y) < DOG_STOP_M - 0.05 and math.hypot(nx - self.x, ny - self.y) < math.hypot(g.x - self.x, g.y - self.y):
            return  # never into the robot by itself; the robot can still walk into the dog
        g.x, g.y, g.facing = nx, ny, math.atan2(dy, dx)

    def _record(self, now: float) -> None:
        pr = self.profile
        g = 1.0 if self._gait_on else 0.0
        bob = math.radians(pr.bob_deg) * g * math.sin(2 * self._phase)
        sway = math.radians(pr.sway_deg) * g * math.sin(self._phase)
        self._hist.append((now, self.x, self.y, self.heading, self.v[2], bob, sway))

    def _packet(self, now: float) -> None:
        """One rt/lf/lowstate (+ sport mode, bms) arrival."""
        pr = self.profile
        n = self.rng.normal(0, pr.imu_noise_rad, 3)
        _, _, _, _, _, bob, sway = self._hist[-1]
        rpy = [float(n[0] + 0.6 * sway), float(n[1] + bob), float((self.heading + self._imu_bias + n[2] + math.pi) % (2 * math.pi) - math.pi)]
        self._snap = {
            "mode": self.mode,
            "fsm_id": PERFORMANCES[self._performance[0]].fsm_id if self._performance else MODE_FSM.get(self.mode),
            "performing": self._performance[0] if self._performance else None,
            "rpy": rpy,
            "joints": self._joints(now),
            "soc": int(round(self.soc)),
            "current_ma": pr.current_walk_ma if self._gait_on else pr.current_idle_ma,
        }
        self._snap_t = now
        gap = float(self.rng.uniform(*pr.state_gap_s)) if self.rng.random() < pr.state_gap_prob else 0.0
        self._next_packet = now + max(0.3, pr.state_period_s + float(self.rng.normal(0, pr.state_jitter_s))) + gap

    def _joints(self, now: float) -> Dict[str, float]:
        q = dict(NEUTRAL_POSE)
        # Leg joints (default standing crouch from basic.yaml, plus gait swing when walking or dancing)
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            stride = math.sin(self._phase + (0.0 if sgn > 0 else math.pi)) if self._gait_on else 0.0
            if self._performance is not None:
                tp = now - self._performance[1]
                stride = 0.8 * math.sin(2 * math.pi * 1.1 * tp + (0.0 if sgn > 0 else math.pi))
            lift = max(0.0, stride)
            q[side + "_hip_pitch"] = -0.312 - 0.35 * stride
            q[side + "_hip_roll"] = 0.03 * sgn
            q[side + "_hip_yaw"] = 0.0
            q[side + "_knee"] = 0.669 + 0.45 * lift
            q[side + "_ankle_pitch"] = -0.363 - 0.2 * lift + 0.15 * stride
            q[side + "_ankle_roll"] = -0.03 * sgn
        if self._performance is not None:  # a stand-in for the routine: both arms swing in turn
            t = now - self._performance[1]
            for side, ph in (("left", 0.0), ("right", math.pi)):
                q.update({side + "_shoulder_pitch": -0.9 + 0.8 * math.sin(2 * math.pi * 0.8 * t + ph), side + "_elbow": 0.6})
            return q
        if self._taught is not None:
            tname, t0, tdur = self._taught
            t = max(0.0, min(now - t0, tdur))
            spec = self._custom_trajs.get(tname)
            if spec and "time" in spec and "q" in spec:
                ts = np.asarray(spec["time"], dtype=float)
                qs = np.asarray(spec["q"], dtype=float)
                for idx, jname in _YAML_JOINT_MAP:
                    if idx < qs.shape[1]:
                        q[jname] = float(np.interp(t, ts, qs[:, idx]))
                if tname == "cartwheel":
                    # Spread legs into a star during the inverted phase (0.7s .. 3.4s) and land back on feet
                    inv = math.sin(math.pi * min(max((t - 0.7) / 2.7, 0.0), 1.0)) if 0.7 <= t <= 3.4 else 0.0
                    q["left_hip_roll"] = 0.03 + 0.55 * inv
                    q["right_hip_roll"] = -0.03 - 0.55 * inv
                    q["left_knee"] = 0.669 * (1.0 - 0.85 * inv)
                    q["right_knee"] = 0.669 * (1.0 - 0.85 * inv)
                    q["left_hip_pitch"] = -0.312 * (1.0 - 0.85 * inv)
                    q["right_hip_pitch"] = -0.312 * (1.0 - 0.85 * inv)
            else:
                env = math.sin(math.pi * min(t / max(tdur, 0.1), 1.0))
                q.update(
                    right_shoulder_pitch=-0.7 * env + 0.35 * math.sin(2 * math.pi * 1.6 * t),
                    right_shoulder_roll=-0.35 * env,
                    right_elbow=1.1 + 0.45 * math.cos(2 * math.pi * 1.6 * t),
                    left_shoulder_pitch=-0.4 * env,
                    left_elbow=1.1,
                )
            return q
        if self._gesture is not None:
            name, t0, dur = self._gesture
            t = now - t0
            env = math.sin(math.pi * min(max(t / dur, 0.0), 1.0))
            osc = math.sin(2 * math.pi * 1.5 * t)
            if name in ("wave", "face_wave", "right_hand_up", "wave_under_head", "wave_above_head"):
                q.update(right_shoulder_pitch=-0.6 * env, right_shoulder_roll=-1.9 * env, right_elbow=1.2 - 1.6 * env,
                         right_shoulder_yaw=0.5 * env * (osc if name != "right_hand_up" else 0.0))
            elif name in ("shake_hand", "high_five", "extend_right_arm_forward"):
                q.update(right_shoulder_pitch=-0.9 * env, right_elbow=1.2 - (0.4 if name == "shake_hand" else 1.4) * env)
            elif name in ("hands_up", "both_hands_up", "both_hands_up_deviate_right", "box_both_hand_win"):
                for side, sgn in (("left", 1), ("right", -1)):
                    q.update({side + "_shoulder_pitch": -2.6 * env, side + "_shoulder_roll": sgn * 0.3 * env, side + "_elbow": 1.2 - 1.1 * env})
            elif name in ("clap", "clamp"):
                for side, sgn in (("left", 1), ("right", -1)):
                    q.update({side + "_shoulder_pitch": -0.8 * env, side + "_shoulder_roll": sgn * (0.15 + 0.2 * env * (1 + osc) / 2),
                              side + "_shoulder_yaw": -sgn * 0.5 * env})
            elif name in ("hug", "forward_push"):
                for side, sgn in (("left", 1), ("right", -1)):
                    q.update({side + "_shoulder_pitch": -1.2 * env, side + "_shoulder_roll": sgn * (1.0 if name == "hug" else 0.15) * env,
                              side + "_elbow": 1.2 - 0.6 * env})
            else:
                q.update(right_shoulder_pitch=-0.8 * env, right_shoulder_roll=-0.5 * env, right_elbow=0.7 + 0.4 * osc * env,
                         left_shoulder_pitch=-0.5 * env, left_elbow=0.9)
        if self.rooted and self._arm_weight > 0.0:
            w = self._arm_weight
            for n in ARM_SDK_JOINTS:
                q[n] = w * self._arm_cmd.get(n, q[n]) + (1.0 - w) * q[n]
        return q

    # -- Backend ---------------------------------------------------------------------
    def walk(self, vx: float, vy: float, wz: float, duration: float) -> int:
        lx, ly, rx, hold = UnitreeR1WebRTC.sticks_for(vx, vy, wz, duration)  # exactly what the Wi-Fi backend sends
        pr = self.profile
        now = self.clock()
        with self._lock:
            if self.soc < pr.min_walk_pct and any(abs(a) > 1e-9 for a in (vx, vy, wz)):
                return LOW_BATTERY
            st = self._stick
            if now >= st["until"]:
                st["onset"] = now  # sticks leave centre now (a continuing stream keeps its onset)
            st.update(lx=lx, ly=ly, rx=rx, until=now + hold)
            self.bumped = False
            turn = float(np.clip(self.rng.normal(1.0, pr.turn_gain_sigma), 0.7, 1.3))
            fwd = float(np.clip(self.rng.normal(1.0, pr.fwd_gain_sigma), 1 - pr.fwd_gain_max, 1 + pr.fwd_gain_max))
            lat = float(self.rng.normal(0.0, pr.lateral_sigma))
            kick = math.radians(float(self.rng.normal(0.0, pr.heading_kick_deg))) / max(hold, 0.3)
            self._noise = {"fwd": fwd, "lat": lat, "turn": turn, "kick": kick}
        return 0  # the stick stream is fire-and-forget: the real backend can't tell whether the robot walks

    stop_ends_routines = True  # like the real bridge: stop() goes to Lock mid-routine

    def stop(self) -> int:
        with self._lock:
            self._stick.update(lx=0.0, ly=0.0, rx=0.0, until=0.0)
            if self._taught is not None:
                self._taught = None
                self._next_packet = min(self._next_packet, self.clock())
            if self._performance is not None:  # like the real bridge: STOP asks for Lock; the sim always accepts
                self._performance, self.mode = None, "stance"
                self._next_packet = min(self._next_packet, self.clock())
        return 0

    @property
    def performances(self) -> List[str]:  # type: ignore[override]
        return list(PERFORMANCES)

    def perform(self, name: str) -> int:
        """Like the robot: only from Lock (stance), else 1001; plays for PERFORMANCES[name].sim_s, then stance."""
        if name not in PERFORMANCES:
            raise ValueError("unknown routine %r" % name)
        self._sleep(self.profile.ack_rtt_s)
        with self._lock:
            if self.mode != "stance" or self._performance is not None:
                return 1001
            self._stick.update(lx=0.0, ly=0.0, rx=0.0, until=0.0)
            self._performance, self.mode = (name, self.clock()), "performing"
            self._next_packet = min(self._next_packet, self.clock())
        return 0

    def refusal(self, code: int) -> Optional[str]:
        if code in (1001, 1002, 1003):
            from ..performances import refusal

            return refusal(code)
        if code == LOW_BATTERY:
            return ("Battery under %.0f%% (%.0f%%): the robot won't walk. Sim: POST /api/sim/charge or restart with --sim-battery 100"
                    % (self.profile.min_walk_pct, self.soc))
        return None

    def charge(self, percent: float = 100.0) -> Dict[str, object]:
        """Simulator only: refill the battery (and stand back up into locomotion if it had run flat)."""
        with self._lock:
            self.soc = max(0.0, min(100.0, float(percent)))
            if self.mode == "damp" and self.soc > 0:
                self.mode = self.profile.start_mode
            self._next_packet = min(self._next_packet, self.clock())  # report it with the next state packet
        return {"percent": round(self.soc, 1), "mode": self.mode}

    def gesture(self, name: str) -> int:
        if name not in GESTURE_ACTIONS:
            raise ValueError("unknown gesture %r" % name)
        pr = self.profile
        lo, hi = pr.gesture_s.get(name, (4.0, 6.0))
        with self._lock:
            dur = float(self.rng.uniform(lo, hi)) + (3.0 if name in HOLD_GESTURES else 0.0)
            self._gesture = (name, self.clock(), dur)
        if name in pr.ack_on_finish:
            if dur > GESTURE_TIMEOUT:
                self._sleep(GESTURE_TIMEOUT)
                return UNCONFIRMED
            self._sleep(dur)
            return 0
        self._sleep(pr.ack_rtt_s)
        return 0

    def release_arms(self) -> int:
        """Like the arm service's Release: a gesture or taught motion ends and the arms go back to neutral."""
        self._sleep(self.profile.ack_rtt_s)
        with self._lock:
            self._gesture = None
            self._taught = None
            self._next_packet = min(self._next_packet, self.clock())
        return 0

    def restore_fsm(self, fsm_id: int) -> int:
        modes = {v: k for k, v in MODE_FSM.items() if k in ("stance", "locomotion")}
        if fsm_id not in modes:
            raise ValueError("FSM %r is not one a stop may restore" % fsm_id)
        self._sleep(self.profile.ack_rtt_s)
        with self._lock:
            self._performance, self.mode = None, modes[fsm_id]
            self._next_packet = min(self._next_packet, self.clock())
        return 0

    def set_mode(self, name: str) -> int:
        if name == "zero_torque":
            raise ValueError("zero_torque is not allowed from software: the robot would collapse")
        if name not in MODE_FSM:
            raise ValueError("mode %r is not allowed" % name)
        self.stop()
        self._sleep(self.profile.ack_rtt_s)
        with self._lock:
            self.mode = name
        return 0

    def state(self) -> Dict[str, object]:
        now = self.clock()
        with self._lock:
            snap, age = dict(self._snap), now - self._snap_t
            moving = self._gait_on or any(abs(a) > 1e-3 for a in self.v)
            pose = {"x": round(self.x, 3), "y": round(self.y, 3), "heading_deg": round(math.degrees(self.heading), 1)}
            bumped = self.bumped
            odom, odom_age = self._odom_snap, now - self._odom_snap_t
            live_joints = self._joints(now)
            taught_info = (
                {"name": self._taught[0], "elapsed_s": round(now - self._taught[1], 1), "duration_s": round(self._taught[2], 1)}
                if self._taught is not None
                else None
            )
        out: Dict[str, object] = {
            "backend": self.name,
            "profile": self.profile.name,
            "fsm_id": snap.get("fsm_id"),
            "mode": snap.get("mode"),
            "connected": bool(snap) and age < STATE_FRESH_S,
            "gestures": self.gestures,
            "performing": snap.get("performing"),
            "taught_playing": taught_info,
            "state_age_s": round(age, 3) if snap else None,
            # simulator truth: for tests and the viewer's map (the robot's own estimate is "odom")
            "pose": pose,
            "moving": moving,
            "bumped": bumped,
        }
        if snap:
            out["battery"] = {"percent": snap["soc"], "current_ma": snap["current_ma"], "voltage_v": None, "age_s": round(age, 1)}
            out["rpy"] = snap["rpy"]
            out["joints"] = live_joints
        if odom is not None and odom_age < ODOM_STALE_S:
            out["odom"] = dict({k: round(v, 4) for k, v in odom.items()}, age_s=round(odom_age, 3), source="odommodestate")
        return out

    def set_rooted(self, on: bool) -> bool:
        with self._lock:
            self.rooted = bool(on)
            if not self.rooted:
                self._arm_weight = 0.0
            self._next_packet = min(self._next_packet, self.clock())
        return self.rooted

    def taught_actions(self) -> Tuple[int, Any]:
        with self._lock:
            unitree_list = [{"id": aid, "name": n} for n, aid in UNITREE_ARM_ACTIONS.items()]
            custom_list = list(self._custom_motions.values())
        return 0, [unitree_list, custom_list]

    def play_taught(self, name: str, seconds: float = 60.0) -> int:
        with self._lock:
            if name not in self._custom_motions:
                return 3204
            dur = float(self._custom_motions[name].get("time") or seconds)
            self._taught = (name, self.clock(), dur)
            self._next_packet = min(self._next_packet, self.clock())
        self._sleep(self.profile.ack_rtt_s)
        return 0

    def unitree_arm_action(self, name: str) -> int:
        if not self.rooted:
            raise RuntimeError("extended firmware arm actions require Rooted mode")
        if name not in UNITREE_ARM_ACTIONS:
            raise ValueError("unknown unitree arm action %r" % name)
        with self._lock:
            if name == "release_arm":
                self._gesture = None
                self._taught = None
                self._arm_weight = 0.0
            else:
                self._gesture = (name, self.clock(), 4.5)
            self._next_packet = min(self._next_packet, self.clock())
        self._sleep(self.profile.ack_rtt_s)
        return 0

    def create_custom_motion(self, name: str, preset_or_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.rooted:
            raise RuntimeError("creating custom YAML motions requires Rooted mode")
        spec = preset_or_data or CUSTOM_YAML_PRESETS.get(name)
        if not spec or "time" not in spec or "q" not in spec:
            raise ValueError("unknown motion preset %r" % name)
        dur = round(float(spec["time"][-1]), 1)
        entry = {"name": name, "time": dur}
        with self._lock:
            self._custom_motions[name] = entry
            self._custom_trajs[name] = dict(spec)
        return entry

    def read_arm_q(self) -> Dict[str, float]:
        if not self.rooted:
            raise RuntimeError("arm/head streaming needs the SDK over the Ethernet cable (R1 EDU); not available over Wi-Fi")
        with self._lock:
            q = self._joints(self.clock())
            return {n: float(q.get(n, NEUTRAL_POSE[n])) for n in ARM_SDK_JOINTS}

    def write_arm_cmd(self, q: Dict[str, float], weight: float) -> None:
        if not self.rooted:
            raise RuntimeError("arm/head streaming is not available over Wi-Fi")
        with self._lock:
            self._arm_cmd.update(q)
            self._arm_weight = max(0.0, min(1.0, float(weight)))
            self._next_packet = min(self._next_packet, self.clock())

    def close(self) -> None:
        self._stop_evt.set()

    # -- camera ------------------------------------------------------------------------
    def _pose_at(self, t: float) -> Tuple[float, float, float, float, float, float]:
        h = self._hist
        for e in reversed(h):
            if e[0] <= t:
                return e[1:]
        return h[0][1:]

    def animal_views(self) -> List[rd.AnimalView]:
        with self._lock:
            out = []
            for g in self._dogs:
                o = g.owner
                hx, hy = g.x - o.x, g.y - o.y
                hn = math.hypot(hx, hy) or 1.0
                out.append(rd.AnimalView(g.a.look, g.x, g.y, g.facing, g.a.height, (o.x + 0.3 * hx / hn, o.y + 0.3 * hy / hn)))
            return out

    def people_views(self) -> List[rd.PersonView]:
        now = self.clock()
        with self._lock:
            out = []
            for w in self._walkers:
                frame = None
                if w.waving(now):  # the hand swings out and back: two frames, WAVE_HZ cycles a second
                    frame = "wave1" if int((now - w.wave_from) * WAVE_HZ * 2) % 2 == 0 else "wave2"
                out.append(rd.PersonView(w.p.look, w.x, w.y, w.facing, w.p.height, frame))
            return out

    def video_frame(self, width: int = 0, height: int = 0) -> np.ndarray:
        """The latest frame of the camera stream, showing the world ~150 ms ago. Always 1280x720 (like the robot).

        With the sim thread running (the bridge), frames are rendered in the background while anyone asks for
        them in the last few seconds, and this returns the newest at once, like the robot's video track. Without
        it (tests, scripts), a frame is rendered on demand at most video_fps times per (fake) second.
        """
        if not self._stream:
            return self._render_due()
        self._want_t = time.monotonic()
        if self._frame is None:
            self._render_due()
        if self._stream_thread is None or not self._stream_thread.is_alive():
            self._stream_thread = threading.Thread(target=self._stream_loop, name="sim-video", daemon=True)
            self._stream_thread.start()
        return self._frame  # type: ignore[return-value]

    def _stream_loop(self) -> None:
        period = 1.0 / self.profile.video_fps
        while not self._stop_evt.is_set() and time.monotonic() - self._want_t < 3.0:
            t0 = time.monotonic()
            self._render_now()
            self._stop_evt.wait(max(0.0, period - (time.monotonic() - t0)))

    def _render_due(self) -> np.ndarray:
        with self._render_lock:
            if self._frame is not None and self.clock() - self._frame_t < 1.0 / self.profile.video_fps:
                return self._frame
        return self._render_now()

    def _render_now(self) -> np.ndarray:
        pr = self.profile
        with self._render_lock:
            now = self.clock()
            if self._renderer is None:
                self._renderer = rd.Renderer(self.scene, self.camera_model)
                # with the camera artifacts, the sensor's per-pixel grain is finer than the real camera keeps (its MJPG
                # and H.264 smooth it away; CameraFx adds the coarse colour noise instead)
                grain = {} if self.camera_clean else {"noise_sigma": CameraFx.SENSOR_NOISE_SIGMA}
                self._sensor = rd.Sensor(self._renderer, np.random.default_rng(int(self.rng.integers(1 << 30))), **grain)
            # the frame is published when rendered, so aim at video_latency_s from now in total
            lag = max(pr.video_latency_s - self._render_s, 0.0) if self._stream else pr.video_latency_s
            with self._lock:
                x, y, hd, wz, bob, sway = self._pose_at(now - lag)
                lit = [now < t for t in self._button_lit_until]
            persons = self.people_views()
            animals = self.animal_views()
            r = self._renderer
            t0 = time.monotonic()
            P, _ = r.panorama(x, y, hd + sway, persons, animals, buttons_lit=lit)
            P = rd.motion_blur_columns(P, abs(wz) * (1.0 / 25.0) * r.ppr)  # ~1/25 s exposure indoors
            img = r.to_fisheye(P, d_row=-bob * r.ppr)
            frame = self._sensor.develop(img)  # type: ignore[union-attr]
            if not self.camera_clean:
                if self._camera_fx is None:
                    self._camera_fx = CameraFx(frame.shape[1], frame.shape[0], rng=self._fx_rng)
                frame = self._camera_fx.apply(frame)
            self._frame = frame
            self._frame_t = now
            self._render_s = 0.8 * self._render_s + 0.2 * (time.monotonic() - t0)
            return self._frame

    render = video_frame

    def jpeg(self, width: int = 0, height: int = 0) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.video_frame()).save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def world(self) -> Dict[str, object]:
        w = self.scene.world()
        with self._lock:
            w["people"] = [{"id": k.p.id, "pos": [round(k.x, 2), round(k.y, 2)], "facing_deg": round(math.degrees(k.facing)),
                            "walking": len(k.p.path) > 1, "waving": k.waving(self.clock())} for k in self._walkers]
            w["animals"] = [{"id": g.a.id, "kind": g.a.kind, "pos": [round(g.x, 2), round(g.y, 2)], "facing_deg": round(math.degrees(g.facing)),
                             "radius": DOG_RADIUS, "holder": g.a.holder, "leash_m": g.a.leash} for g in self._dogs]
        return w
