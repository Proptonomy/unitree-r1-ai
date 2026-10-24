"""Streams arm/waist/head targets to a backend over rt/arm_sdk, safely.

- Targets are clamped to SOFT_LIMITS.
- Each joint moves toward its target at most `max_arm_speed` rad/s.
- On first use, the command starts from the measured pose and the arm_sdk
  weight ramps from 0 to 1, so nothing jumps.
- If targets stop arriving: after `arm_hold_timeout` the arms freeze, after
  `arm_release_timeout` the weight ramps back to 0 and the robot's own
  controller takes the arms back.
- Self-collision: a step that would bring a forearm too close to the torso,
  head or the other forearm is not taken (the arms stop at the boundary).
  Steps that increase the clearance are always allowed, so an arm can move
  away from a tight pose it started in.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Callable, Dict, Optional

from .joints import ARM_SDK_JOINTS, NEUTRAL_POSE, clamp_joint
from .kinematics import clearance
from .safety import Limits

MAX_HOLD_S = 30.0  # longest one request may keep the arms before the watchdog applies

_ARM_JOINTS = [j for j in ARM_SDK_JOINTS if j.startswith(("left_", "right_"))]


class ArmController:
    def __init__(self, backend, limits: Limits, rate_hz: float = 50.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.backend = backend
        self.limits = limits
        self.dt = 1.0 / rate_hz
        self.clock = clock
        self._lock = threading.Lock()
        self._targets: Dict[str, float] = {}
        self._cmd: Dict[str, float] = {}
        self._weight = 0.0
        self._active = False  # we are holding (or ramping into) control
        self._releasing = False
        self._deadline = 0.0  # last moment targets count as fresh
        self._blocked = ""  # the collision pair currently stopping the arms, if any
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- inputs --------------------------------------------------------------
    def set_targets(self, targets: Dict[str, float], hold_s: float = 0.0) -> Dict[str, float]:
        """Set targets for any subset of ARM_SDK_JOINTS. Returns the clamped targets."""
        clean = {k: clamp_joint(k, float(v)) for k, v in targets.items() if k in ARM_SDK_JOINTS}  # raises on NaN/inf
        if not math.isfinite(hold_s):
            raise ValueError("hold_s must be a finite number")
        hold_s = min(max(hold_s, 0.0), MAX_HOLD_S)
        now = self.clock()
        with self._lock:
            if not self._active or self._releasing:
                # (Re)take control from wherever the joints are right now. Mid-release the
                # joints sit between our old command and the robot's own pose, so start there.
                measured = self.backend.read_arm_q()
                self._cmd = dict(measured)
                if not self._active:
                    self._targets = dict(measured)
                    self._weight = 0.0
                self._active, self._releasing = True, False
            self._targets.update(clean)
            self._deadline = now + max(hold_s, 0.0) + self.limits.arm_hold_timeout
        return clean

    def release(self) -> None:
        with self._lock:
            if self._active:
                self._releasing = True

    # -- loop ----------------------------------------------------------------
    def step(self) -> None:
        now = self.clock()
        with self._lock:
            if not self._active:
                return
            stale = now - self._deadline
            if stale > self.limits.arm_release_timeout - self.limits.arm_hold_timeout:
                self._releasing = True
            ramp = self.dt / max(self.limits.arm_ramp, 1e-3)
            if self._releasing:
                self._weight = max(0.0, self._weight - ramp)
            else:
                self._weight = min(1.0, self._weight + ramp)
            if stale <= 0 and not self._releasing:
                max_step = self.limits.max_arm_speed * self.dt
                nxt = dict(self._cmd)
                for k, target in self._targets.items():
                    cur = self._cmd.get(k, target)
                    nxt[k] = cur + max(-max_step, min(max_step, target - cur))
                self._cmd = self._collision_filter(self._cmd, nxt)
            cmd, weight = dict(self._cmd), self._weight
            if self._releasing and weight <= 0.0:
                self._active = self._releasing = False
        self.backend.write_arm_cmd(cmd, weight)

    def _collision_filter(self, cur: Dict[str, float], nxt: Dict[str, float]) -> Dict[str, float]:
        """Take the step unless it moves the arms into (or deeper into) a self-collision."""
        full_cur = dict(NEUTRAL_POSE, **cur)
        full_nxt = dict(NEUTRAL_POSE, **nxt)
        margin_nxt, pair = clearance(full_nxt)
        if margin_nxt >= 0.0 or margin_nxt >= clearance(full_cur)[0]:
            self._blocked = ""
            return nxt
        # keep the arms where they are, but let the head and waist carry on
        self._blocked = pair
        held = dict(nxt)
        for k in _ARM_JOINTS:
            if k in cur:
                held[k] = cur[k]
        return held

    def status(self) -> Dict[str, object]:
        with self._lock:
            return {
                "active": self._active,
                "releasing": self._releasing,
                "blocked_by": self._blocked,
                "weight": round(self._weight, 3),
                "targets": {k: round(v, 3) for k, v in self._targets.items()} if self._active else {},
            }

    def start(self) -> None:
        if self._thread is not None:
            return

        def run() -> None:
            nxt = time.monotonic()
            while not self._stop.is_set():
                try:
                    self.step()
                except Exception as e:  # keep streaming; a dead arm thread would freeze the arms
                    print("arm controller error:", e)
                nxt += self.dt
                time.sleep(max(0.0, nxt - time.monotonic()))

        self._thread = threading.Thread(target=run, name="arm-controller", daemon=True)
        self._thread.start()

    def shutdown(self, timeout: float = 3.0) -> None:
        """Ramp the arms back to the robot, then stop the thread."""
        self.release()
        end = time.monotonic() + timeout
        while self.status()["active"] and time.monotonic() < end:
            time.sleep(self.dt)
        self._stop.set()
