"""The robot's own odometry over ssh, for the R1 AIR over Wi-Fi.

state_estimator_service publishes the pose (leg kinematics + IMU) on rt/lf/odommodestate (20 Hz) and rt/odommodestate
(~500 Hz) inside the robot, but the AIR's WebRTC side never forwards either topic (measured 2026-11-03: the bridge's
state()["odom"] stayed empty for a whole office walk, so the live map and the planner ran on dead reckoning and walked
into walls). With root ssh (docs/robot.md) a small reader on the robot prints each rt/lf/odommodestate message as one
JSON line in the SportModeState_ shape the WebRTC topic would have had; the backend feeds the lines to its existing
odometry path (WebRTCBackend._take_odom), so nothing downstream changes.

One ssh session, kept up while the robot is reachable; reconnects with a backoff. The reader on the robot uses
Unitree's own DDS wrapper and certificates (r1_arm_example), installs nothing and exits with the ssh session (the
next print after a hang-up raises BrokenPipeError).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional

TOPIC = "rt/lf/odommodestate"
RATE_HZ = 20.0
BACKOFF_S = (2.0, 5.0, 10.0, 30.0)

# runs ON the robot (Python 3.8); one JSON line per message, at most RATE_HZ per second
READER = r"""
import json, sys, time
sys.path.insert(0, "/unitree/module/r1_arm_example/lib/python3.8/site-packages")
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import DataReader
from cyclonedds.qos import Qos, Policy
from unitree_dds_wrapper.idl import unitree_go
dp = DomainParticipant(0)
r = DataReader(dp, Topic(dp, "%(topic)s", unitree_go.msg.dds_.SportModeState_), qos=Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort))
gap, last = 1.0 / %(rate)s, 0.0
while True:
    s = r.take(N=1)
    if s and time.time() - last >= gap:
        m = s[-1]; last = time.time()
        print(json.dumps({"position": list(m.position), "velocity": list(m.velocity), "yaw_speed": m.yaw_speed,
                          "imu_state": {"rpy": list(m.imu_state.rpy)}, "t": round(last, 3)}), flush=True)
    time.sleep(0.005)
""" % {"topic": TOPIC, "rate": RATE_HZ}


def ssh_command(host: str) -> List[str]:
    env = "CYCLONEDDS_URI=/unitree/etc/cyclonedds_noshm.xml LD_LIBRARY_PATH=/unitree/module/r1_arm_example/lib"
    remote = "exec env %s nice -n 5 python3 -u -c %s 2>/dev/null" % (env, shlex.quote(READER))
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "-o", "ServerAliveInterval=2",
            "-o", "ServerAliveCountMax=2", "-o", "LogLevel=ERROR", "root@" + host, remote]


def parse_line(line: str) -> Optional[Dict[str, Any]]:
    """One reader line -> the SportModeState_-shaped dict, or None for anything else (DDS log lines, garbage)."""
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        d = json.loads(line)
    except ValueError:
        return None
    return d if isinstance(d, dict) and "position" in d else None


class SshOdom:
    """Keeps the reader running on `host()` and calls on_message(data) for every odometry line.
    host() is asked again before each (re)connect; None pauses it."""

    def __init__(self, host: Callable[[], Optional[str]], on_message: Callable[[Dict[str, Any]], Any],
                 command: Callable[[str], List[str]] = ssh_command):
        self.host, self.on_message, self.command = host, on_message, command
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self.messages = 0
        self.last_t: Optional[float] = None
        self.error: Optional[str] = None
        self._tries = 0

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="ssh-odom", daemon=True)
            self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        p, self._proc = self._proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def status(self) -> Dict[str, Any]:
        age = None if self.last_t is None else round(time.monotonic() - self.last_t, 3)
        return {"messages": self.messages, "age_s": age, "error": self.error}

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                h = self.host()
            except Exception:
                h = None
            if not h:
                self._stop.wait(1.0)
                continue
            got = self._session(h)
            if self._stop.is_set():
                break
            self._tries = 0 if got else self._tries + 1
            self._stop.wait(BACKOFF_S[min(self._tries, len(BACKOFF_S) - 1)])

    def _session(self, host: str) -> int:
        """One ssh session; returns how many messages it delivered."""
        try:
            p = subprocess.Popen(self.command(host), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True, errors="replace")
        except OSError as e:
            self.error = str(e)
            return 0
        self._proc = p
        n = 0
        assert p.stdout is not None
        for line in p.stdout:
            if self._stop.is_set():
                break
            d = parse_line(line)
            if d is None:
                continue
            n += 1
            self.messages += 1
            self.last_t = time.monotonic()
            self.error = None
            try:
                self.on_message(d)
            except Exception as e:  # never let a bad message end the session
                self.error = "%s: %s" % (type(e).__name__, e)
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
        if n == 0 and self.error is None:
            self.error = "ssh odometry reader ended (exit %s)" % p.returncode
        return n
