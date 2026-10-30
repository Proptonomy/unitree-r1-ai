"""Real Unitree R1 over unitree_sdk2_python (DDS on the 192.168.123.x network).

Written against the official R1 examples in unitree_sdk2_python and unitree_sdk2:
- high level: unitree_sdk2py.r1.loco.r1_loco_client.LocoClient
- arms/waist/head: unitree_hg LowCmd_ on "rt/arm_sdk", with the arm_sdk weight
  in `mode_pr` (0..100). This is R1-specific: the G1 examples put the weight in
  motor_cmd[29].q, but slot 29 is the head pitch on the R1.
- state: unitree_hg LowState_ on "rt/lowstate"
- odometry: unitree_go SportModeState_ on "rt/odommodestate" (state_estimator_service, ~90 Hz; type measured
  on our AIR, docs/robot.md), in state()["odom"] while fresh

Not tested on hardware yet. The arm path never calls MotionSwitcher's
ReleaseMode, so the robot's balance controller stays in charge of the legs.

The bridge serves requests from several threads, so every LocoClient RPC goes
through one lock, and the mode (FSM id) is polled in the background: state()
never waits on the robot.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Dict, Optional

from ..joints import ARM_SDK_JOINTS, ARM_SDK_KD, ARM_SDK_KP, IDL_INDEX
from .base import GESTURES, MODES, Backend, odom_reading

ROBOT_API_ID_LOCO_GET_FSM_ID = 7001
ODOM_STALE_S = 1.0
_FSM_NAMES = {v: k for k, v in MODES.items()}


class UnitreeR1(Backend):
    name = "unitree"

    RPC_TIMEOUT = 2.0  # s; Unitree's examples use 10, but a stop must not wait that long behind a stuck call

    def __init__(self, iface: str, domain: int = 0, poll_mode: bool = True) -> None:
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.r1.loco.r1_loco_client import LocoClient
            from unitree_sdk2py.utils.crc import CRC
        except ImportError as e:  # pragma: no cover - needs the SDK
            raise SystemExit(
                "unitree_sdk2py with R1 support is not installed. See README > 'Install on the robot'. (%s)" % e
            )

        ChannelFactoryInitialize(domain, iface)
        self._loco = LocoClient()
        self._loco.SetTimeout(self.RPC_TIMEOUT)
        self._loco.Init()
        self._rpc_lock = threading.Lock()

        self._lock = threading.Lock()
        self._low_state = None
        self._last_state_t = 0.0
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_low_state, 10)
        self._odom: Optional[Dict[str, float]] = None
        self._odom_t = 0.0
        try:  # odometry is a bonus: the backend works without it (memory then dead-reckons)
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

            self._odom_sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
            self._odom_sub.Init(self._on_odom, 10)
        except Exception as e:  # pragma: no cover - depends on the SDK build
            print("no odometry subscription (%s); the map will dead-reckon" % e)

        self._arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._arm_pub.Init()
        self._arm_cmd = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()

        self._fsm_id: Optional[int] = None
        self._stop_poll = threading.Event()
        if poll_mode:
            threading.Thread(target=self._poll_mode, name="r1-mode", daemon=True).start()

    def _on_low_state(self, msg) -> None:
        with self._lock:
            self._low_state = msg
            self._last_state_t = time.monotonic()

    def _on_odom(self, msg) -> None:
        try:
            data = {"position": list(msg.position), "velocity": list(msg.velocity), "yaw_speed": msg.yaw_speed,
                    "imu_state": {"rpy": list(msg.imu_state.rpy)}}
        except Exception:
            return
        r = odom_reading(data)
        if r is not None:
            with self._lock:
                self._odom, self._odom_t = r, time.monotonic()

    # -- high level ------------------------------------------------------------
    def _rpc(self, fn, *args):
        with self._rpc_lock:
            return fn(*args)

    def walk(self, vx: float, vy: float, wz: float, duration: float) -> int:
        return int(self._rpc(self._loco.SetVelocity, vx, vy, wz, duration) or 0)

    def stop(self) -> int:
        return int(self._rpc(self._loco.SetVelocity, 0.0, 0.0, 0.0, 0.5) or 0)

    # arm task ids behind LocoClient.WaveHand / ShakeHand (r1_loco_client.py)
    _TASK_WAVE, _TASK_WAVE_TURN, _TASK_HAND_OUT, _TASK_HAND_BACK = 0, 1, 2, 3
    SHAKE_HOLD_S = 3.0  # Unitree's example holds the hand out 3 s before the second call

    def gesture(self, name: str) -> int:
        if name not in GESTURES:
            raise ValueError("unknown gesture %r" % name)
        # SetTaskId directly: WaveHand/ShakeHand drop the result code
        if name == "wave":
            return int(self._rpc(self._loco.SetTaskId, self._TASK_WAVE) or 0)
        if name == "wave_and_turn":
            return int(self._rpc(self._loco.SetTaskId, self._TASK_WAVE_TURN) or 0)
        # A handshake is two calls: hold the hand out, then take it back.
        code = int(self._rpc(self._loco.SetTaskId, self._TASK_HAND_OUT) or 0)
        if code == 0:
            t = threading.Timer(self.SHAKE_HOLD_S, lambda: self._rpc(self._loco.SetTaskId, self._TASK_HAND_BACK))
            t.daemon = True
            t.start()
        return code

    def set_mode(self, name: str) -> int:
        if name == "zero_torque":
            raise ValueError("zero_torque is not allowed from software: the robot would collapse")
        if name not in MODES:
            raise ValueError("unknown mode %r" % name)
        code = int(self._rpc(self._loco.SetFsmId, MODES[name]) or 0)
        self._fsm_id = None  # unknown until the next poll
        return code

    def _read_fsm_id(self) -> Optional[int]:
        # LocoClient registers GET_FSM_ID but has no method for it; call it directly.
        try:
            code, data = self._rpc(self._loco._Call, ROBOT_API_ID_LOCO_GET_FSM_ID, "{}")
            return int(json.loads(data)["data"]) if code == 0 and data else None
        except Exception:
            return None

    def _poll_mode(self) -> None:
        while not self._stop_poll.wait(1.0):
            self._fsm_id = self._read_fsm_id()

    # -- state -----------------------------------------------------------------
    def state(self) -> Dict[str, object]:
        with self._lock:
            ls, age = self._low_state, time.monotonic() - self._last_state_t
            odom, odom_age = self._odom, time.monotonic() - self._odom_t
        fsm = self._fsm_id
        out: Dict[str, object] = {
            "backend": self.name,
            "fsm_id": fsm,
            "mode": _FSM_NAMES.get(fsm) if fsm is not None else None,
            "connected": ls is not None and age < 1.0,
        }
        if ls is not None:
            out["rpy"] = [float(v) for v in ls.imu_state.rpy]
            out["joints"] = {n: float(ls.motor_state[i].q) for n, i in IDL_INDEX.items()}
        if odom is not None and odom_age < ODOM_STALE_S:
            out["odom"] = dict(odom, age_s=round(odom_age, 3), source="odommodestate")
        return out

    # -- arm_sdk ---------------------------------------------------------------
    def read_arm_q(self) -> Dict[str, float]:
        with self._lock:
            ls, age = self._low_state, time.monotonic() - self._last_state_t
        if ls is None:
            raise RuntimeError("no rt/lowstate received yet; is the robot on and the interface right?")
        if age > 0.5:
            raise RuntimeError("rt/lowstate is %.1f s old; not taking arm control on stale joint positions" % age)
        return {n: float(ls.motor_state[IDL_INDEX[n]].q) for n in ARM_SDK_JOINTS}

    def write_arm_cmd(self, q: Dict[str, float], weight: float) -> None:
        cmd = self._arm_cmd
        for n in ARM_SDK_JOINTS:
            if n not in q:
                continue
            mc = cmd.motor_cmd[IDL_INDEX[n]]
            mc.q = float(q[n])
            mc.dq = 0.0
            mc.tau = 0.0
            mc.kp = ARM_SDK_KP[n]
            mc.kd = ARM_SDK_KD[n]
        cmd.mode_pr = max(0, min(100, int(weight * 100.0)))
        cmd.crc = self._crc.Crc(cmd)
        self._arm_pub.Write(cmd)

    def close(self) -> None:
        self._stop_poll.set()
        try:
            self.stop()
        except Exception:
            pass
