"""Unitree R1 over Wi-Fi, the way the Unitree app talks to it (WebRTC). Nothing is installed on the robot.

Uses unitree_webrtc_connect (MIT, github.com/legion1581/unitree_webrtc_connect), which supports
the R1 AIR, PRO and EDU. It needs the robot's per-device AES-128 key; get it once with
`unitree-fetch-aes-key --email <unitree account> --device-type R1`.

What this path gives: the head camera, walking, mode changes, the app's arm gestures and the
robot state (joints, tilt). What it does not give: direct arm-joint control (rt/arm_sdk), so the
webcam mimic and head look need the SDK over the Ethernet cable (backends/unitree.py, EDU only).

Only one WebRTC client can be connected at a time: close the Unitree app on your phone first.
The physical remote is a separate radio and keeps working, including the L2+B damping stop.

Walking uses the same SET_VELOCITY request (with a duration) as the SDK, so the robot still
stops by itself when a command runs out. Not tested on a real robot yet.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ..camera import Camera
from ..joints import IDL_INDEX
from .base import Backend

REQUEST_TIMEOUT = 2.0  # s for any request/response over the data channel

# Our gesture names -> the app's arm actions (ARM_ACTION ids in unitree_webrtc_connect.constants)
GESTURE_ACTIONS: Dict[str, str] = {
    "wave": "HighWave",
    "face_wave": "FaceWave",
    "shake_hand": "Handshake",
    "high_five": "HighFive",
    "clap": "Clap",
    "hug": "Hug",
    "hands_up": "HandsUp",
    "right_hand_up": "RightHandUp",
}
HOLD_GESTURES = {"shake_hand", "high_five", "hug"}  # poses that stay until released
HOLD_S = 3.0

MODE_FSM_NAMES: Dict[str, str] = {
    "damp": "Damping",
    "stance": "Lock",
    "locomotion": "Run",
    "lie_to_stand": "StandUp",
    "stand_to_lie": "LieDown",
}


def _explain(e: BaseException) -> str:
    kind = type(e).__name__
    if kind == "AesKeyRejectedError":
        return "the robot rejected the AES key (wrong key, or the key of another robot)"
    if kind == "RobotBusyError":
        return "another client is connected; close the Unitree app on every phone and try again"
    if isinstance(e, (TimeoutError, asyncio.TimeoutError)) or kind in ("TimeoutError", "ConnectTimeout", "ConnectionError"):
        return "no answer; is the robot on and on the same Wi-Fi/hotspot as this laptop?"
    return "%s: %s" % (kind, e)


class UnitreeR1WebRTC(Backend):
    name = "webrtc"

    def __init__(self, ip: Optional[str], aes_key: str, serial: Optional[str] = None, video: bool = True) -> None:
        try:
            from unitree_webrtc_connect.constants import ARM_ACTION, LOCO_API, R1_FSM, RTC_TOPIC
            from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod
        except ImportError as e:  # pragma: no cover
            raise SystemExit("pip install unitree_webrtc_connect (macOS: brew install portaudio first). (%s)" % e)
        if not aes_key:
            raise SystemExit("the R1 needs its AES key: set UNITREE_AES_128_KEY (unitree-fetch-aes-key --device-type R1)")
        self._topic, self._api, self._fsm, self._actions = RTC_TOPIC, LOCO_API, R1_FSM, ARM_ACTION
        self.gestures: List[str] = [g for g, a in GESTURE_ACTIONS.items() if a in ARM_ACTION]

        if ip:
            self._conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip=ip, aes_128_key=aes_key, device_type="R1")
        elif serial:
            self._conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, serialNumber=serial, aes_128_key=aes_key, device_type="R1")
        else:  # laptop joined the robot's own Wi-Fi hotspot
            self._conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP, aes_128_key=aes_key, device_type="R1")

        self._lock = threading.Lock()
        self._low: Optional[Dict[str, Any]] = None
        self._low_t = 0.0
        self._fsm_id: Optional[int] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_t = 0.0

        # The H.264 decoder warns about every packet until the first keyframe arrives; that's normal.
        logging.getLogger("aiortc.codecs.h264").setLevel(logging.ERROR)
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, name="webrtc", daemon=True).start()
        try:
            self._run(self._connect(video), timeout=30.0)
        except Exception as e:
            self._loop.call_soon_threadsafe(self._loop.stop)
            raise SystemExit("could not connect to the robot%s: %s" % (" at " + ip if ip else "", _explain(e)))

    # -- asyncio plumbing ------------------------------------------------------
    def _run(self, coro, timeout: float = REQUEST_TIMEOUT):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout + 0.5)

    async def _connect(self, video: bool) -> None:
        await self._conn.connect()
        ps = self._conn.datachannel.pub_sub
        ps.subscribe(self._topic["LOW_STATE"], self._on_low)
        ps.subscribe(self._topic["LF_SPORT_MOD_STATE"], self._on_sport)
        if video:
            self._conn.video.switchVideoChannel(True)
            self._conn.video.add_track_callback(self._on_track)

    def _on_low(self, msg: Dict[str, Any]) -> None:
        with self._lock:
            self._low = msg.get("data", msg)
            self._low_t = time.monotonic()

    def _on_sport(self, msg: Dict[str, Any]) -> None:
        fsm = (msg.get("data") or {}).get("fsm_id")
        if fsm is not None:
            self._fsm_id = int(fsm)

    async def _on_track(self, track) -> None:
        try:
            while True:
                frame = await track.recv()
                img = frame.to_ndarray(format="rgb24")
                with self._lock:
                    self._frame, self._frame_t = img, time.monotonic()
        except Exception:
            return  # the track ends when the connection closes; frames just go stale

    async def _request(self, topic: str, api_id: int, parameter: Dict[str, Any]) -> int:
        resp = await asyncio.wait_for(
            self._conn.datachannel.pub_sub.publish_request_new(topic, {"api_id": api_id, "parameter": parameter}),
            REQUEST_TIMEOUT,
        )
        return int(((resp or {}).get("data", {}).get("header", {}).get("status", {}) or {}).get("code", -1))

    def _call(self, topic_key: str, api_key: str, parameter: Dict[str, Any]) -> int:
        try:
            return self._run(self._request(self._topic[topic_key], self._api[api_key], parameter))
        except Exception:
            return -1  # timeout or closed channel: reported as a failure, never as success

    # -- Backend ---------------------------------------------------------------
    def walk(self, vx: float, vy: float, wz: float, duration: float) -> int:
        return self._call("SPORT_MOD", "SET_VELOCITY", {"velocity": [vx, vy, wz], "duration": duration})

    def stop(self) -> int:
        return self._call("SPORT_MOD", "SET_VELOCITY", {"velocity": [0.0, 0.0, 0.0], "duration": 0.5})

    def gesture(self, name: str) -> int:
        if name not in GESTURE_ACTIONS or GESTURE_ACTIONS[name] not in self._actions:
            raise ValueError("unknown gesture %r" % name)
        code = self._call("ARM_REQUEST", "SET_ARM_TASK", {"data": self._actions[GESTURE_ACTIONS[name]]})
        if code == 0 and name in HOLD_GESTURES:
            # poses like a handshake stay until released; give them back after a few seconds
            t = threading.Timer(HOLD_S, lambda: self._call("ARM_REQUEST", "SET_ARM_TASK", {"data": self._actions["Release"]}))
            t.daemon = True
            t.start()
        return code

    def set_mode(self, name: str) -> int:
        if name not in MODE_FSM_NAMES:
            raise ValueError("mode %r is not allowed" % name)
        return self._call("SPORT_MOD", "SET_FSM_ID", {"data": self._fsm[MODE_FSM_NAMES[name]]})

    def state(self) -> Dict[str, object]:
        with self._lock:
            low, age = self._low, time.monotonic() - self._low_t
        fsm = self._fsm_id
        names = {v: k for k, v in self._fsm.items()}
        mode = {"Damping": "damp", "Lock": "stance", "Run": "locomotion"}.get(names.get(fsm, ""), names.get(fsm)) if fsm is not None else None
        out: Dict[str, object] = {
            "backend": self.name,
            "fsm_id": fsm,
            "mode": mode,
            "connected": low is not None and age < 1.0 and bool(self._conn.isConnected),
            "gestures": self.gestures,
        }
        if low:
            imu = low.get("imu_state") or {}
            if imu.get("rpy"):
                out["rpy"] = [float(v) for v in imu["rpy"]]
            motors = low.get("motor_state") or []
            out["joints"] = {n: float(motors[i].get("q", 0.0)) for n, i in IDL_INDEX.items() if i < len(motors)}
        return out

    def read_arm_q(self) -> Dict[str, float]:
        raise RuntimeError("arm/head streaming needs the SDK over the Ethernet cable (R1 EDU); not available over Wi-Fi")

    def write_arm_cmd(self, q: Dict[str, float], weight: float) -> None:
        raise RuntimeError("arm/head streaming is not available over Wi-Fi")

    def latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame is None or time.monotonic() - self._frame_t > 2.0:
                return None
            return self._frame

    def close(self) -> None:
        try:
            self.stop()
            self._run(self._conn.disconnect(), timeout=3.0)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)


class WebRTCCamera(Camera):
    """The head camera as streamed to the Unitree app."""

    def __init__(self, backend: UnitreeR1WebRTC) -> None:
        self.backend = backend

    def frame(self) -> Optional[np.ndarray]:
        return self.backend.latest_frame()
