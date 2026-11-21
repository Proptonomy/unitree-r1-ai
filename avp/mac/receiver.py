"""Receive AVPCapture's stream on the Mac: UDP, findable by Bonjour, with a clock offset to the Mac measured by ping.

    uv run python avp/mac/receiver.py                         # shows what arrives
    uv run python avp/mac/receiver.py --record out/test1      # also records one take there; Ctrl-C ends it

Also the library behind tools/demo_recorder (one take folder with the cameras) and avp/mac/g1_live.py (`latest`).
What a take saves: avp.tracks.avp (packets as they arrived, may have gaps), avp.sync.jsonl (one row per ping),
avp.json (rates, losses, source). The lossless copy stays on the headset until avp/app/fetch_takes.sh gets it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wire  # noqa: E402

SERVICE = "_avpcapture._udp"
DEFAULT_PORT = 5444
STALE_S = 0.25        # a pose older than this is not where the person is now
RESEND_S = 0.25       # a command the headset hasn't confirmed goes again this often
STOP_GIVE_UP_S = 30.0


def now_ms() -> float:
    return time.time() * 1000.0


class AvpReceiver(asyncio.DatagramProtocol):
    """One headset at a time (the last that said hello). Runs on the caller's event loop."""

    def __init__(self, port: int = DEFAULT_PORT, advertise: bool = True, on_packet=None, only_ip: str | None = None):
        self.port = port
        self.only_ip = only_ip             # listen to this address and no other: anyone on the Wi-Fi can send a hello
        self.advertise = advertise
        self.on_packet = on_packet
        self.transport = None
        self.peer = None
        self.hello: dict = {}
        self.status: dict = {}
        self.last_heard = 0.0
        self.source: str | None = None
        self.latest: dict = {}             # "left"/"right"/"head" -> (t, pose, tracked). Can be old: use head_now/hands_now to act on it
        self.arrived: dict = {}            # the same keys -> time.monotonic() it came in
        self.status_at = 0.0
        self.want: dict | None = None      # what the headset should be doing: {"recording": bool, "take": str, "since": monotonic}
        self.headset_confirmed = False     # the headset said it is recording this take
        self._resend_task = None
        self.offset_ms: float | None = None
        self.best_rtt = float("inf")
        self.counts = {"hand": 0, "head": 0, "bad": 0, "other_peer": 0}
        self._dns_sd = None
        self._ping_task = None
        self._file = None
        self._sync = None
        self.take_dir: Path | None = None
        self.take_packets = 0

    # ---- lifecycle ---------------------------------------------------------------------------------------------
    async def start(self):
        loop = asyncio.get_running_loop()
        self.transport, _ = await loop.create_datagram_endpoint(lambda: self, local_addr=("0.0.0.0", self.port))
        self.port = self.transport.get_extra_info("sockname")[1]
        if self.advertise and shutil.which("dns-sd"):
            # A wrapper that ends the advertisement when this process goes, however it goes: a stale one sends the headset
            # to a dead port. (`kill -9` included, so no atexit.)
            watch = (f'dns-sd -R "AVP Mac" {SERVICE} local {self.port} >/dev/null 2>&1 & d=$!; trap "kill $d" EXIT; '
                     f'while kill -0 {os.getpid()} 2>/dev/null; do sleep 1; done')
            self._dns_sd = subprocess.Popen(["/bin/sh", "-c", watch], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._ping_task = asyncio.create_task(self._pings())
        self._resend_task = asyncio.create_task(self._resends())
        return self

    def close(self):
        self.stop_take()
        if self.want and not self.want["recording"] and not self.headset_agrees():
            for _ in range(3):             # nothing will resend after this: three chances for the last stop
                self.command({"cmd": "stop"})
        for task in (self._ping_task, self._resend_task):
            if task:
                task.cancel()
        if self._dns_sd:
            self._dns_sd.terminate()
        if self.transport:
            self.transport.close()

    # ---- takes -------------------------------------------------------------------------------------------------
    def start_take(self, directory: Path, name: str | None = None, command_headset: bool = True):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.stop_take()
        self.take_dir = directory
        self._file = (directory / "avp.tracks.avp").open("wb")
        self._sync = (directory / "avp.sync.jsonl").open("w")
        self.take_packets = 0
        self.take_name = name or directory.name
        self.headset_confirmed = False
        if command_headset:
            self.want = {"recording": True, "take": self.take_name, "since": time.monotonic()}
            self._send_want()

    def stop_take(self, command_headset: bool = True) -> dict | None:
        if not self._file:
            return None
        if command_headset:
            self.want = {"recording": False, "take": "", "since": time.monotonic()}
            self._send_want()
        self._file.close()
        self._sync.close()
        self._file = self._sync = None
        directory = self.take_dir
        self.take_dir = None
        t = wire.load(directory / "avp.tracks.avp", directory / "avp.sync.jsonl")
        summary = {"source": t.source, "seconds": round(t.duration(), 2), "rates_hz": {k: round(v, 1) for k, v in t.rates().items()},
                   "samples": {k: len(v) for k, v in t.t.items()}, "lost_packets": t.lost, "offset_ms": t.offset_ms,
                   "headset": self.hello, "best_rtt_ms": None if self.best_rtt == float("inf") else round(self.best_rtt, 2),
                   "headset_recording_confirmed": self.headset_confirmed}
        (directory / "avp.json").write_text(json.dumps(summary, indent=1))
        return summary

    def command(self, body: dict):
        self._send(wire.encode(wire.COMMAND, now_ms(), json.dumps(body).encode()))

    # UDP loses packets, and one lost start would leave a take with no lossless copy, one lost stop a headset recording
    # until its disk fills. So the wish is sent until the headset's status matches it. A start is idempotent there.
    def headset_agrees(self) -> bool:
        w = self.want
        if not w:
            return True
        if bool(self.status.get("recording")) != w["recording"]:
            return False
        return not w["recording"] or self.status.get("take") == w["take"]

    def _send_want(self):
        w = self.want
        if w:
            self.command({"cmd": "start", "take": w["take"]} if w["recording"] else {"cmd": "stop"})

    def tick_want(self):
        """One resend decision (the task below, and tests with no clock to wait for)."""
        w = self.want
        if not w:
            return
        if self.headset_agrees():
            if w["recording"]:
                self.headset_confirmed = True
            else:
                self.want = None
            return
        if not w["recording"] and time.monotonic() - w["since"] > STOP_GIVE_UP_S:
            print(f"The headset never confirmed the stop in {STOP_GIVE_UP_S:.0f} s: check it is not still recording.", file=sys.stderr)
            self.want = None
            return
        self._send_want()

    async def _resends(self):
        while True:
            await asyncio.sleep(RESEND_S)
            self.tick_want()

    # ---- what to act on: never a pose that stopped coming -----------------------------------------------------------
    def now_pose(self, key: str, max_age: float = STALE_S):
        """(t, pose, tracked) if this stream is alive, else None. Hello, status and pong keep `last_heard` fresh after tracking
        has stopped (headset off, capture space closed), so `last_heard` says nothing about the hands."""
        got, at = self.latest.get(key), self.arrived.get(key)
        if got is None or at is None or time.monotonic() - at > max_age:
            return None
        return got

    def head_now(self, max_age: float = STALE_S):
        got = self.now_pose("head", max_age)
        return got[1] if got and got[2] else None

    def hands_now(self, max_age: float = STALE_S) -> dict:
        """side -> (joints, seen), the form Mapper and Follower take."""
        out = {}
        for s in ("left", "right"):
            got = self.now_pose(s, max_age)
            out[s] = (got[1], got[2]) if got else (None, False)
        return out

    def teleop_switch(self, max_age: float = 2.5) -> bool | None:
        """The person's own switch in the app. None: the app has gone quiet, so nobody knows. That isn't the person turning it off."""
        if time.monotonic() - self.status_at >= max_age:
            return None
        return bool(self.status.get("teleop"))

    def walk_request(self, max_age: float = 0.85) -> tuple[str, tuple[float, float, float]]:
        """(walk_mode, (vx, vy, wz)) from fresh headset status; ('off', (0, 0, 0)) when stale or invalid."""
        if time.monotonic() - self.status_at >= max_age or not self.status.get("teleop"):
            return "off", (0.0, 0.0, 0.0)
        mode = str(self.status.get("walk_mode") or "off")
        if mode not in ("off", "pad", "steps"):
            mode = "off"
        raw = self.status.get("walk_cmd")
        if isinstance(raw, list) and len(raw) == 3:
            try:
                vals = (float(raw[0]), float(raw[1]), float(raw[2]))
                if all(math.isfinite(v) for v in vals):
                    return mode, vals
            except (TypeError, ValueError):
                pass
        return mode, (0.0, 0.0, 0.0)

    def stop_seq(self) -> int | None:
        """Monotonic emergency-stop counter from the headset HUD, or None before status arrives."""
        v = self.status.get("stop_seq")
        return int(v) if isinstance(v, (int, float)) and math.isfinite(v) else None

    def send_robot(self, parents, points, active: bool = False):
        """Draw a simulated robot in the person's room, in AVPCapture's capture space. Sim only: it's a picture."""
        self._send(wire.encode_robot(now_ms(), parents, points, active))

    def _send(self, data: bytes):
        if self.transport and self.peer:
            self.transport.sendto(data, self.peer)

    # ---- network -----------------------------------------------------------------------------------------------
    def connected(self) -> bool:
        return self.peer is not None and time.monotonic() - self.last_heard < 3.0

    async def _pings(self):
        while True:
            self._send(wire.encode(wire.PING, now_ms()))
            await asyncio.sleep(0.25 if self.best_rtt == float("inf") else 1.0)

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data: bytes, addr):
        if self.only_ip and addr[0] != self.only_ip:
            self.counts["other_peer"] += 1
            return
        p = wire.decode(data)
        if p is None:
            self.counts["bad"] += 1
            return
        if p.kind == wire.HELLO:
            if addr != self.peer:          # a new headset, or the same one on a new address: its clock restarts
                self.best_rtt = float("inf")
                self.offset_ms = None
            self.peer = addr
            self.hello = wire.json_body(p)
        elif addr != self.peer:
            self.counts["other_peer"] += 1
            return
        self.last_heard = time.monotonic()
        if p.kind in (wire.HAND, wire.HEAD, wire.MARKER):
            self.source = wire.SOURCE_NAMES.get(p.source, "unknown")
            if self._file:
                self._file.write(len(data).to_bytes(2, "little") + data)
                self.take_packets += 1
        now = time.monotonic()
        if p.kind == wire.HAND:
            self.counts["hand"] += 1
            if p.side in (wire.LEFT, wire.RIGHT):
                mask, joints = wire.hand_joints(p)
                key = "left" if p.side == wire.LEFT else "right"
                self.latest[key] = (p.t, wire.without_guessed_forearm(joints, mask), bool(p.tracked))
                self.arrived[key] = now
        elif p.kind == wire.HEAD:
            self.counts["head"] += 1
            self.latest["head"] = (p.t, wire.head_pose(p), bool(p.tracked))
            self.arrived["head"] = now
        elif p.kind == wire.MARKER:
            self.latest[f"marker{p.side}"] = (p.t, wire.head_pose(p), bool(p.tracked))
            self.arrived[f"marker{p.side}"] = now
        elif p.kind == wire.STATUS:
            self.status = wire.json_body(p)
            self.status_at = now
            if self._file:
                self._file.write(len(data).to_bytes(2, "little") + data)
            self.tick_want()
        elif p.kind == wire.PONG and len(p.payload) >= 8:
            t0 = wire.struct.unpack_from("<d", p.payload)[0]
            t1 = now_ms()
            rtt = t1 - t0
            if 0 <= rtt < 5000:
                offset = (t0 + t1) / 2.0 - p.t * 1000.0     # server ms = headset seconds * 1000 + offset
                if rtt <= self.best_rtt:
                    self.best_rtt, self.offset_ms = rtt, offset
                if self._sync:
                    self._sync.write(json.dumps({"server_ms": t1, "device_s": p.t, "rtt_ms": round(rtt, 3), "offset_ms": offset}) + "\n")
                    self._sync.flush()
        if self.on_packet:
            self.on_packet(p)

    def line(self) -> str:
        s = self.status
        mesh = f" mesh={int(s['mesh_faces'])}" if s.get("mesh_faces") else ""
        tele = " ARMED" if s.get("teleop") else ""
        return (f"{'CONNECTED' if self.connected() else 'waiting  '} {self.peer[0] if self.peer else '-':15s} "
                f"source={self.source or '-':9s} hands={s.get('hand_hz', 0):>4.0f}/s head={s.get('head_hz', 0):>4.0f}/s "
                f"seen L{s.get('left_seen', 0):.0%} R{s.get('right_seen', 0):.0%} age={s.get('hand_age_ms', 0):.0f}ms "
                f"rtt={'-' if self.best_rtt == float('inf') else f'{self.best_rtt:.1f}ms'}{mesh}{tele} "
                f"packets={self.counts['hand'] + self.counts['head']} bad={self.counts['bad']}")


async def _main(args):
    rx = await AvpReceiver(args.port, advertise=not args.no_bonjour).start()
    ips = subprocess.run(["ipconfig", "getifaddr", "en0"], capture_output=True, text=True).stdout.strip()
    print(f"Listening on UDP {rx.port}, Bonjour {SERVICE}. If the app does not find it, type {ips}:{rx.port} on the headset.")
    took = 0.0
    try:
        while True:
            if args.record and rx.connected() and not took:
                rx.start_take(Path(args.record))
                took = time.monotonic()
                print(f"recording to {args.record}")
            print("\r" + rx.line() + "   ", end="", flush=True)
            await asyncio.sleep(0.5)
            if args.seconds and took and time.monotonic() - took > args.seconds:
                break
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        s = rx.stop_take()
        if s:
            print("\n" + json.dumps(s, indent=1))
            import take_report
            print(take_report.render(take_report.report(Path(args.record))))
        rx.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--record", help="a take folder: starts recording when the headset connects")
    ap.add_argument("--seconds", type=float, default=0, help="stop this long after the take starts")
    ap.add_argument("--no-bonjour", action="store_true")
    args = ap.parse_args()
    try:
        asyncio.run(_main(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
