"""Runs ON the robot: the bridge's arm stream (UDP 8891) -> rt/arm_sdk at 100 Hz, with its own watchdog.

The bridge (backends/webrtc.py, Rooted on) sends about 50 packets a second over Wi-Fi:
    {"q": [17 radians, in the teach-mode YAML order], "weight": 0..1, "swing": 0..1 (optional)}
This relay publishes them to rt/arm_sdk, the topic that switches r1_controller into LocomotionArmsdk (the legs keep
balancing and walking; docs/robot.md). Over Wi-Fi a packet can be late or the link can drop, so the relay never trusts
the stream to end cleanly:
- every value is checked (finite, 17 of them) and clamped to the soft joint limits; anything else is dropped;
- each joint moves at most MAX_SPEED rad/s and the weight at most 1/RAMP_S per second toward what was asked;
- no packet for HOLD_S: the arms freeze where they are; for RELEASE_S: the weight ramps to 0 (the robot's own arm
  control takes over) and the relay goes quiet until a packet comes again;
- only the first sender is listened to (or --allow <ip>).

"swing" adds an arm swing timed to the steps: each shoulder pitch moves with the other side's hip, read from
rt/lowstate at 500 Hz here (over Wi-Fi the state arrives about once a second, too slow to follow a step). Off unless a
packet asks for it. The sign assumes hip pitch < 0 is the leg forward and shoulder pitch < 0 the arm forward (as on
the G1); check it on the robot hanging in the frame first (docs/whole-body-control.md, robot day).

Install (only under /root/r1exp; nothing else on the robot changes):
    scp -r src/r1ai root@<robot>:/root/r1exp/py/
    ssh root@<robot> 'cd /root/r1exp && PYTHONPATH=/root/r1exp/py python3 -m r1ai.onrobot.arm_relay --probe'
    ssh root@<robot> 'cd /root/r1exp && PYTHONPATH=/root/r1exp/py CYCLONEDDS_URI=/unitree/etc/cyclonedds_noshm.xml \\
        python3 -m r1ai.onrobot.arm_relay [--dry-run]'
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import time
from typing import Callable, Dict, List, Optional, Sequence

from ..joints import ARM_SDK_JOINTS, ARM_SDK_KD, ARM_SDK_KP, IDL_INDEX, NEUTRAL_POSE, clamp_joint

PORT = 8891
RATE_HZ = 100.0
HOLD_S = 0.3  # no packet this long: freeze
RELEASE_S = 1.0  # no packet this long: hand the arms back
RAMP_S = 1.0  # 0 -> 1 weight
MAX_SPEED = 3.0  # rad/s per joint (the bridge already limits to 1.5; this is the backstop)
SWING_GAIN = 0.8  # shoulder pitch per radian of hip-pitch difference, at swing = 1
SWING_MAX = 0.35  # rad, either way
STATE_FRESH_S = 0.1

# the bridge's 17 values (the teach-mode YAML order, docs/robot.md); None = unused slot (wrist pitch/yaw on the AIR)
Q17: List[Optional[str]] = [
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", None, None,
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", None, None,
    "waist_yaw", "head_pitch", "head_yaw",
]


def parse(data: bytes) -> Optional[Dict[str, object]]:
    """A packet -> {"q": {joint: rad}, "weight": w, "swing": s}, or None when anything is off."""
    try:
        msg = json.loads(data.decode("utf-8"))
        q, w, s = msg["q"], float(msg["weight"]), float(msg.get("swing", 0.0))
        if not isinstance(q, list) or len(q) != len(Q17):
            return None
        vals = [float(v) for v in q]
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return None
    if not all(math.isfinite(v) for v in vals + [w, s]):
        return None
    try:
        joints = {n: clamp_joint(n, v) for n, v in zip(Q17, vals) if n is not None}
    except (KeyError, ValueError):
        return None
    return {"q": joints, "weight": min(max(w, 0.0), 1.0), "swing": min(max(s, 0.0), 1.0)}


def swing_offsets(hips: Optional[Dict[str, float]], swing: float) -> Dict[str, float]:
    """Shoulder-pitch offsets that swing each arm with the other leg."""
    if not hips or swing <= 0.0:
        return {}
    d = hips["right_hip_pitch"] - hips["left_hip_pitch"]  # > 0: the left leg is forward (hip pitch < 0 = forward)
    off = max(-SWING_MAX, min(SWING_MAX, swing * SWING_GAIN * d / 2.0))
    return {"left_shoulder_pitch": off, "right_shoulder_pitch": -off}  # the right arm forward with the left leg


class Relay:
    """The relay's logic, without sockets or DDS: feed packets, call step() at RATE_HZ, it calls publish(q, weight)."""

    def __init__(self, publish: Callable[[Dict[str, float], float], None], read_q: Callable[[], Optional[Dict[str, float]]],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.publish = publish
        self.read_q = read_q  # measured joint positions (all of IDL_INDEX's names), None when stale
        self.clock = clock
        self.target: Dict[str, float] = {}
        self.cmd: Dict[str, float] = {}
        self.want_weight = 0.0
        self.weight = 0.0
        self.swing = 0.0
        self.last_packet = -1e9
        self.sender: Optional[str] = None
        self.active = False

    def packet(self, data: bytes, sender: str) -> bool:
        if self.sender is not None and sender != self.sender:
            return False
        p = parse(data)
        if p is None:
            return False
        self.sender = sender
        if not self.active:  # take over from where the arms are, never with a jump
            meas = self.read_q() or {}
            self.cmd = {n: float(meas.get(n, NEUTRAL_POSE[n])) for n in ARM_SDK_JOINTS}
            self.weight = 0.0
            self.active = True
        self.target = dict(p["q"])  # type: ignore[arg-type]
        self.want_weight = float(p["weight"])  # type: ignore[arg-type]
        self.swing = float(p["swing"])  # type: ignore[arg-type]
        self.last_packet = self.clock()
        return True

    def step(self, dt: float) -> None:
        if not self.active:
            return
        age = self.clock() - self.last_packet
        want = 0.0 if age > RELEASE_S else self.want_weight
        dw = dt / RAMP_S
        self.weight = min(self.weight + dw, want) if want > self.weight else max(self.weight - dw, want)
        if age <= HOLD_S:
            meas = self.read_q()
            goal = dict(self.target)
            for k, v in swing_offsets(meas, self.swing).items():
                goal[k] = clamp_joint(k, goal.get(k, self.cmd[k]) + v)
            mx = MAX_SPEED * dt
            for k, g in goal.items():
                c = self.cmd.get(k, g)
                self.cmd[k] = c + max(-mx, min(mx, g - c))
        self.publish(dict(self.cmd), self.weight)
        if age > RELEASE_S and self.weight <= 0.0:
            self.active = False  # handed back; quiet until the next packet
            self.sender = None


class SdkArm:  # pragma: no cover - needs the robot's DDS
    """rt/arm_sdk and rt/lowstate through unitree_sdk2py, as backends/unitree.py does (weight in LowCmd.mode_pr)."""

    def __init__(self, iface: str = "") -> None:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(0, iface) if iface else ChannelFactoryInitialize(0)
        self._pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._pub.Init()
        self._cmd = unitree_hg_msg_dds__LowCmd_()
        self._crc = CRC()
        self._ls, self._t = None, 0.0
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)

    def _on_state(self, msg) -> None:
        self._ls, self._t = msg, time.monotonic()

    def read_q(self) -> Optional[Dict[str, float]]:
        ls = self._ls
        if ls is None or time.monotonic() - self._t > STATE_FRESH_S:
            return None
        return {n: float(ls.motor_state[i].q) for n, i in IDL_INDEX.items()}

    def publish(self, q: Dict[str, float], weight: float) -> None:
        for n in ARM_SDK_JOINTS:
            if n not in q:
                continue
            mc = self._cmd.motor_cmd[IDL_INDEX[n]]
            mc.q, mc.dq, mc.tau, mc.kp, mc.kd = float(q[n]), 0.0, 0.0, ARM_SDK_KP[n], ARM_SDK_KD[n]
        self._cmd.mode_pr = max(0, min(100, int(weight * 100.0)))
        self._cmd.crc = self._crc.Crc(self._cmd)
        self._pub.Write(self._cmd)


class DdsWrapperArm:
    """rt/arm_sdk and rt/lowstate through unitree_dds_wrapper (Python 3.8 on the R1 AIR)."""

    def __init__(self, pub=None, lowstate_sub=None, clock: Callable[[], float] = time.monotonic) -> None:
        if pub is None or lowstate_sub is None:  # pragma: no cover - imports on the robot
            from unitree_dds_wrapper.robots import r1  # type: ignore[import-not-found]

            if pub is None:
                pub = r1.pub.ArmSdk()
            if lowstate_sub is None and hasattr(getattr(r1, "sub", None), "LowState"):
                lowstate_sub = r1.sub.LowState()
        self._pub = pub
        self._sub = lowstate_sub
        self._clock = clock
        self._last_tick: Optional[int] = None
        self._last_q: Optional[Dict[str, float]] = None
        self._last_t: float = -1e9

    def read_q(self) -> Optional[Dict[str, float]]:
        if self._sub is None:
            return None
        msg = getattr(self._sub, "msg", self._sub)
        ms = getattr(msg, "motor_state", None)
        if ms is None:
            return None
        now = self._clock()
        tick = getattr(msg, "tick", None)
        try:
            q = {n: float(ms[i].q) for n, i in IDL_INDEX.items()}
        except (IndexError, TypeError, ValueError, AttributeError):
            return None
        if tick is not None:
            if tick != self._last_tick:
                self._last_tick, self._last_q, self._last_t = int(tick), q, now
            return self._last_q if (now - self._last_t) <= STATE_FRESH_S else None
        if self._last_q != q:
            self._last_q, self._last_t = q, now
        return self._last_q if (now - self._last_t) <= STATE_FRESH_S else None

    def publish(self, q: Dict[str, float], weight: float) -> None:
        w = max(0.0, min(1.0, float(weight)))
        target = getattr(self._pub, "msg", self._pub)
        for n in ARM_SDK_JOINTS:
            if n not in q:
                continue
            mc = target.motor_cmd[IDL_INDEX[n]]
            mc.q, mc.dq, mc.tau, mc.kp, mc.kd = float(q[n]), 0.0, 0.0, ARM_SDK_KP[n], ARM_SDK_KD[n]
        if hasattr(self._pub, "weight"):
            self._pub.weight = w
        if hasattr(target, "weight"):
            target.weight = w
        if hasattr(target, "mode_pr"):
            target.mode_pr = max(0, min(100, int(round(w * 100.0))))
        self._pub.write()


def open_arm_backend(iface: str = ""):  # pragma: no cover - selects robot DDS runtime
    """Prefer unitree_sdk2py when installed (EDU); fall back to unitree_dds_wrapper (R1 AIR Python 3.8)."""
    try:
        import unitree_sdk2py  # noqa: F401

        return SdkArm(iface)
    except ImportError:
        return DdsWrapperArm()


def udp_port_bound(port: int = PORT, proc_udp: str = "/proc/net/udp") -> bool:
    """True when `port` is already bound in Linux /proc/net/udp (e.g. by a modified arm_server.py)."""
    hex_port = "%04X" % int(port)
    try:
        lines = open(proc_udp, errors="replace").read().splitlines()[1:]
    except OSError:
        return False
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 2 and parts[1].endswith(":" + hex_port):
            return True
    return False


def probe() -> None:  # pragma: no cover - reads the robot's files
    """What the robot's own arm server uses for rt/arm_sdk, so the publisher above can be checked against it."""
    import glob
    import re

    for f in sorted(glob.glob("/unitree/module/r1_arm_example/scripts/*.py")):
        lines = open(f, errors="replace").read().splitlines()
        hits = [(i + 1, ln.strip()) for i, ln in enumerate(lines) if re.search(r"import|ArmSdk|weight|mode_pr|motor_cmd\[|8891", ln)]
        if hits:
            print("==", f)
            for i, ln in hits[:60]:
                print("%5d  %s" % (i, ln))
    for mod in ("unitree_sdk2py", "unitree_dds_wrapper"):
        try:
            __import__(mod)
            print("%s: importable" % mod)
        except ImportError as e:
            print("%s: NOT importable (%s)" % (mod, e))
    if udp_port_bound(PORT):
        print("WARNING: UDP %d is already bound (likely modified arm_server.py without watchdog). Restore arm_server.py.bak or use --port." % PORT)
    else:
        print("UDP %d: free" % PORT)


def main(argv: Optional[Sequence[str]] = None) -> None:  # pragma: no cover - runs on the robot
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--allow", default="", help="only this sender IP (default: the first one heard)")
    ap.add_argument("--iface", default="", help="DDS network interface (default: the robot's own config)")
    ap.add_argument("--dry-run", action="store_true", help="print what would be published, publish nothing")
    ap.add_argument("--probe", action="store_true", help="show how the robot's arm server talks to rt/arm_sdk, then exit")
    a = ap.parse_args(argv)
    if a.probe:
        probe()
        return
    if a.dry_run:
        last = [0.0]

        def pub(q: Dict[str, float], w: float) -> None:
            if time.monotonic() - last[0] > 0.5:
                last[0] = time.monotonic()
                print("weight %.2f  %s" % (w, " ".join("%s=%+.2f" % (k[:12], v) for k, v in q.items())))

        relay = Relay(pub, lambda: None)
    else:
        arm = open_arm_backend(a.iface)
        relay = Relay(arm.publish, arm.read_q)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", a.port))
    sock.setblocking(False)
    if a.allow:
        relay.sender = a.allow
    print("arm relay on UDP %d, %s" % (a.port, "dry run" if a.dry_run else "publishing rt/arm_sdk"))
    dt, nxt = 1.0 / RATE_HZ, time.monotonic()
    try:
        while True:
            while True:
                try:
                    data, addr = sock.recvfrom(4096)
                except BlockingIOError:
                    break
                relay.packet(data, addr[0])
                if a.allow:
                    relay.sender = a.allow
            relay.step(dt)
            nxt += dt
            time.sleep(max(0.0, nxt - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:  # hand the arms back on the way out
        while relay.active and relay.weight > 0.0:
            relay.last_packet = -1e9
            relay.step(dt)
            time.sleep(dt)


if __name__ == "__main__":  # pragma: no cover
    main()
