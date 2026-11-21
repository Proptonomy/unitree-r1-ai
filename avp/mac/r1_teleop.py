"""Full Vision Pro remote control through the bridge: arms (`POST /api/arms`), bounded locomotion (`POST /api/walk`),
instant headset emergency stop (`POST /api/stop`), and a peer-locked live robot camera & telemetry relay for AVPCapture.

    # against a simulator bridge (the default target is a spare port, never the robot's 8765)
    uv run r1ai bridge --backend sim --sim-profile ideal --port 8799 &     # ideal: the r1air profile has no arm control, as the real AIR without rooted mode
    uv run python avp/mac/r1_teleop.py --tracks <take>/avp.tracks.avp
    uv run python avp/mac/r1_teleop.py --live

Safety invariants (AGENTS.md):
- Every command goes through the bridge: joint clamps, speed limit, weight ramp, self-collision filter, and capped walk durations.
- `--live` sends nothing until the wearer arms "Drive Robot" in AVPCapture (`teleop: true`). Both hands or head lost for 1.0 s,
  or the app going silent, latches teleop OFF, releases the arms, and tells the headset to turn its switch off.
- Tapping STOP in Vision Pro increments `stop_seq`: this immediately posts `/api/stop` and latches teleop OFF.
- Walk commands are always capped (`WALK_DURATION_S = 0.45`), never `continous_move=True`, and every float is checked with `math.isfinite`.
- On stock R1 AIR firmware (`webrtc`), FSM 831 (`LocomotionArmsdk`) ignores stick commands while `arm_sdk` weight = 1; `--walk-arms-policy auto`
  defaults to `pause-arms` on non-sim backends (releasing arms briefly during a walk step so FSM 830 walks) and `simultaneous` in sim.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "src")]

import httpx  # noqa: E402
import numpy as np  # noqa: E402
from r1ai import kinematics as k  # noqa: E402
from r1ai.joints import SOFT_LIMITS  # noqa: E402

import retarget as RT  # noqa: E402
import wire  # noqa: E402

SEND_HZ = 15                 # as the viewer's webcam arms
LOST_S = 1.0                 # both hands or the head gone this long: disarm
SIDES = ("left", "right")
HALF_SHOULDER_M = 0.186      # EgoDex's body model, as Geometry's other lengths
FOREARM_M = 0.265

WALK_PERIOD_S = 0.25         # send bounded walk renewals at 4 Hz while active
WALK_DURATION_S = 0.45       # capped duration per walk command (never continuous)
VX_MAX, VX_MIN = 0.30, -0.28
VY_MAX = 0.22
WZ_MAX = 0.65
STEP_START_M = 0.18          # deadzone before physical room steps command robot locomotion
STEP_TURN_RAD = math.radians(22.0)
CROUCH_LOW_M = 0.12          # head drop below standing: bending over bed/table, never walk
TRACK_JUMP_M = 0.80          # ARKit relocalisation jump: shift origin, never walk
MAX_LEAD_M = 0.50            # anti-windup cap on virtual step origin lag


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp_walk(vx: float, vy: float, wz: float) -> tuple[float, float, float]:
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(wz)):
        return 0.0, 0.0, 0.0
    return (
        max(VX_MIN, min(VX_MAX, float(vx))),
        max(-VY_MAX, min(VY_MAX, float(vy))),
        max(-WZ_MAX, min(WZ_MAX, float(wz))),
    )


def arm_dirs(side: str, head: np.ndarray, joints: np.ndarray, mapper: RT.Mapper) -> tuple[np.ndarray, np.ndarray] | None:
    """(upper arm, forearm) directions in the person's body frame (x forward, y left, z up), from the head and hand."""
    center, _ = mapper.shoulder_center(head)
    if mapper.yaw is None:
        mapper.yaw = mapper.shoulder_center(head)[1]
    Rb = RT.rotz(-mapper.yaw)
    p = np.array([Rb @ (RT.AR2R @ joints[i, :3] - center) for i in (wire.J["forearmWrist"], wire.J["forearmArm"])])
    fore = p[0] - p[1]
    if np.linalg.norm(fore) < 0.01:      # no forearm (WebXR): the elbow is unknown, and we don't guess on a real arm
        return None
    fore = RT.unit(fore)
    sign = 1.0 if side == "left" else -1.0
    shoulder = np.array([0.0, sign * HALF_SHOULDER_M, 0.0])
    elbow = p[0] - fore * FOREARM_M
    upper = elbow - shoulder
    if np.linalg.norm(upper) < 0.05:
        return None
    return RT.unit(upper), fore


class Follower:
    def __init__(self):
        self.mapper = RT.Mapper(RT.Geometry())
        self.q: dict = {s: None for s in SIDES}

    def targets(self, head: np.ndarray, hands: dict, dt: float) -> dict:
        _, yaw = self.mapper.shoulder_center(head)
        if self.mapper.yaw is None:
            self.mapper.yaw = yaw
        self.mapper.yaw += ((yaw - self.mapper.yaw + np.pi) % (2 * np.pi) - np.pi) * min(1.0, dt / self.mapper.yaw_tau)
        out = {}
        for s in SIDES:
            joints, seen = hands.get(s, (None, False))
            if joints is None or not seen:
                continue               # lost: keeps its last q, so the arm stays on its branch when the hand comes back
            dirs = arm_dirs(s, head, joints, self.mapper)
            if dirs is None:
                continue
            q = k.solve_arm(s, dirs[0], dirs[1], SOFT_LIMITS, q_init=self.q[s])
            self.q[s] = q
            out.update({f"{s}_{j}": float(v) for j, v in zip(k.ARM_IK_JOINTS, q)})
        return out


class ArmSwitch:
    """Whether targets may go out. `armed` is the person's switch in the app, `seen` is that the head and a hand are fresh. Only what
    the bridge allows moves, and a hidden hand's arm holds still, at full weight, while the other arm goes on: stop with `stop`."""

    def __init__(self, required: bool = True, lost_s: float = LOST_S):
        self.required, self.lost_s = required, lost_s
        self.active = False
        self.lost = 0.0
        self.latched_off = False     # lost tracking while on: off until the person turns the switch off and on
        self.peer = None             # who turned it on

    def update(self, armed: bool | None, seen: bool, dt: float) -> tuple[bool, bool]:
        """(may send now, the app's switch must be turned off now). armed is None when the app has gone quiet: while on, that
        latches off like lost tracking. Only the person's own off clears it, or the link coming back would start the arms."""
        if not self.required:
            self.active = True
            return seen, False
        if armed is None:
            self.latched_off = self.latched_off or self.active
            self.active, self.lost = False, 0.0
            return False, self.latched_off
        if not armed:
            self.active, self.latched_off, self.lost = False, False, 0.0
            return False, False
        if self.latched_off:
            return False, True       # the off command is UDP too: keep saying it
        self.lost = 0.0 if seen else self.lost + dt
        if self.lost >= self.lost_s:
            self.active, self.latched_off = False, True
            return False, True
        self.active = True
        return seen, False

    def force_disarm(self):
        self.active = False
        self.latched_off = True
        self.lost = 0.0


class StopTracker:
    """Fires once per increment of the headset's monotonic `stop_seq` counter."""

    def __init__(self):
        self.last_seq: int | None = None
        self.peer = None

    def check(self, peer, seq: int | None) -> bool:
        if peer != self.peer:
            self.peer = peer
            self.last_seq = seq
            return False
        if seq is None:
            return False
        if self.last_seq is None:
            self.last_seq = seq
            return seq > 0
        if seq > self.last_seq:
            self.last_seq = seq
            return True
        return False


class HeadsetWalker:
    """Converts headset D-pad pulses (`pad`) or physical room displacement (`steps`) into bounded `/api/walk` commands."""

    def __init__(self):
        self.mapper = RT.Mapper(RT.Geometry())
        self.origin_xy: np.ndarray | None = None
        self.last_xy: np.ndarray | None = None
        self.stand_z: float | None = None
        self.ref_yaw: float | None = None
        self.mode: str = "off"

    def reset(self):
        self.origin_xy = self.last_xy = None
        self.stand_z = self.ref_yaw = None
        self.mode = "off"

    def step(self, active: bool, walk_mode: str, pad_cmd: tuple[float, float, float],
             head: np.ndarray | None, dt: float) -> tuple[float, float, float] | None:
        if not active or walk_mode == "off":
            self.reset()
            return None
        if walk_mode != self.mode:
            self.reset()
            self.mode = walk_mode

        if walk_mode == "pad":
            vx, vy, wz = _clamp_walk(*pad_cmd)
            if abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(wz) < 1e-3:
                return None
            return vx, vy, wz

        if walk_mode == "steps":
            if head is None:
                return None
            center, yaw = self.mapper.shoulder_center(head)
            xy = np.asarray(center[:2], dtype=float)
            z = float(center[2])
            if not ( np.all(np.isfinite(xy)) and math.isfinite(z) and math.isfinite(yaw) ):
                return None
            if self.origin_xy is None or self.stand_z is None or self.ref_yaw is None:
                self.origin_xy, self.last_xy, self.stand_z, self.ref_yaw = xy.copy(), xy.copy(), z, yaw
                return None
            if self.last_xy is not None and float(np.linalg.norm(xy - self.last_xy)) > TRACK_JUMP_M:
                self.origin_xy, self.last_xy, self.ref_yaw = xy.copy(), xy.copy(), yaw
                return None
            self.last_xy = xy.copy()
            self.stand_z = max(self.stand_z, z)
            if self.stand_z - z > CROUCH_LOW_M:
                return None   # crouching or reaching down over furniture: stand still

            disp_world = xy - self.origin_xy
            dist = float(np.linalg.norm(disp_world))
            dyaw = _wrap_angle(yaw - self.ref_yaw)
            c, s = math.cos(-self.ref_yaw), math.sin(-self.ref_yaw)
            body_x = c * float(disp_world[0]) - s * float(disp_world[1])
            body_y = s * float(disp_world[0]) + c * float(disp_world[1])

            vx = vy = wz = 0.0
            if dist >= STEP_START_M:
                vx = body_x * 1.2
                vy = body_y * 1.0
            if abs(dyaw) >= STEP_TURN_RAD:
                wz = dyaw * 1.1
            vx, vy, wz = _clamp_walk(vx, vy, wz)
            if abs(vx) < 0.05 and abs(vy) < 0.05 and abs(wz) < 0.12:
                return None

            # Advance the virtual origin by what we commanded so one step forward walks one step and stops.
            cf, sf = math.cos(self.ref_yaw), math.sin(self.ref_yaw)
            step_world = np.array([cf * vx - sf * vy, sf * vx + cf * vy]) * dt
            self.origin_xy = self.origin_xy + step_world
            lead = xy - self.origin_xy
            lead_norm = float(np.linalg.norm(lead))
            if lead_norm > MAX_LEAD_M:
                self.origin_xy = xy - lead * (MAX_LEAD_M / lead_norm)
            self.ref_yaw = _wrap_angle(self.ref_yaw + wz * dt)
            return vx, vy, wz

        return None


class WalkArmArbiter:
    """Coordinates walking and arm streaming when the backend's firmware cannot do both at once (stock R1 AIR FSM 831)."""

    def __init__(self, policy: str, backend: str, settle_s: float = 0.35):
        resolved = ("simultaneous" if backend == "sim" else "pause-arms") if policy == "auto" else policy
        self.pause_arms = resolved == "pause-arms"
        self.settle_s = settle_s
        self.walking_until = -1e9
        self.arms_paused = False

    def decide(self, now: float, walk_cmd: tuple[float, float, float] | None, arm_targets: dict) -> tuple[dict, bool]:
        """Returns (filtered_arm_targets, should_release_arms_now)."""
        if walk_cmd is not None:
            self.walking_until = now + WALK_DURATION_S + self.settle_s
        if not self.pause_arms:
            return arm_targets, False
        if now < self.walking_until:
            just_paused = not self.arms_paused
            self.arms_paused = True
            return {}, just_paused
        self.arms_paused = False
        return arm_targets, False


class FpvRelay:
    """Read-only HTTP relay on the Mac serving `/frame.jpg` and `/telemetry.json` strictly to the connected headset IP."""

    def __init__(self, bridge_url: str, backend: str, port: int = 0, allowed_ip_fn=None):
        self.bridge_url = bridge_url
        self.backend = backend
        self.port = port
        self.allowed_ip_fn = allowed_ip_fn or (lambda: None)
        self.jpeg: bytes = b""
        self.telemetry: dict = {"backend": backend, "mode": "", "battery": None, "tilt_deg": None}
        self._server: asyncio.AbstractServer | None = None
        self._poll_task: asyncio.Task | None = None

    async def start(self):
        self._server = await asyncio.start_server(self._handle_client, host="0.0.0.0", port=self.port)
        sockets = self._server.sockets or []
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        self._poll_task = asyncio.create_task(self._poll_bridge())
        return self

    async def close(self):
        if self._poll_task:
            self._poll_task.cancel()
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    def _ip_allowed(self, peer_ip: str) -> bool:
        if peer_ip in ("127.0.0.1", "::1"):
            return True
        allowed = self.allowed_ip_fn()
        return bool(allowed and peer_ip == allowed)

    async def _poll_bridge(self):
        async with httpx.AsyncClient(base_url=self.bridge_url, trust_env=False, timeout=0.8) as hc:
            tick = 0
            while not asyncio.current_task().cancelled():
                t0 = time.monotonic()
                try:
                    fr = await hc.get("/api/frame.jpg?width=640&quality=78")
                    if fr.status_code == 200 and fr.content:
                        self.jpeg = fr.content
                    if tick % 6 == 0:
                        st = await hc.get("/api/state")
                        if st.status_code == 200:
                            robot = st.json().get("robot") or {}
                            rpy = robot.get("rpy") or [0.0, 0.0, 0.0]
                            tilt = math.degrees(math.hypot(float(rpy[0]), float(rpy[1]))) if len(rpy) >= 2 else None
                            bat_raw = robot.get("battery")
                            if isinstance(bat_raw, dict):
                                bat_raw = bat_raw.get("percent")
                            bat_pct = int(round(float(bat_raw))) if isinstance(bat_raw, (int, float)) and math.isfinite(bat_raw) else None
                            self.telemetry = {
                                "backend": str(robot.get("backend") or self.backend),
                                "mode": str(robot.get("mode") or ""),
                                "battery": bat_pct,
                                "tilt_deg": round(tilt, 1) if tilt is not None and math.isfinite(tilt) else None,
                            }
                except (httpx.HTTPError, ValueError):
                    pass
                tick += 1
                await asyncio.sleep(max(0.02, (1.0 / 15.0) - (time.monotonic() - t0)))

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            peer = writer.get_extra_info("peername")
            peer_ip = peer[0] if isinstance(peer, tuple) and peer else ""
            req_line = await asyncio.wait_for(reader.readline(), timeout=1.0)
            while True:
                hdr = await asyncio.wait_for(reader.readline(), timeout=1.0)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            if not self._ip_allowed(peer_ip):
                writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 9\r\nConnection: close\r\n\r\nForbidden")
                await writer.drain()
                return
            parts = req_line.decode("ascii", "replace").split()
            path = (parts[1] if len(parts) >= 2 else "/").split("?")[0]
            if path == "/frame.jpg":
                if not self.jpeg:
                    writer.write(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
                else:
                    tel = self.telemetry
                    headers = [
                        "HTTP/1.1 200 OK",
                        "Content-Type: image/jpeg",
                        f"Content-Length: {len(self.jpeg)}",
                        "Cache-Control: no-store",
                        f"X-Robot-Backend: {tel.get('backend') or ''}",
                        f"X-Robot-Mode: {tel.get('mode') or ''}",
                    ]
                    if tel.get("battery") is not None:
                        headers.append(f"X-Robot-Battery: {int(tel['battery'])}")
                    if tel.get("tilt_deg") is not None:
                        headers.append(f"X-Robot-Tilt: {tel['tilt_deg']}")
                    headers.append("Connection: close\r\n\r\n")
                    writer.write("\r\n".join(headers).encode("ascii", "ignore") + self.jpeg)
            elif path == "/telemetry.json":
                body = json.dumps(self.telemetry).encode("utf-8")
                writer.write(
                    f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + body
                )
            else:
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found")
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()


def live_step(rx, follower: Follower, switch: ArmSwitch, dt: float, require_arkit: bool = False) -> tuple[dict, bool]:
    """(joint targets to send, tell the app to turn its switch off). Empty when nothing may move: the bridge then lets go on its own."""
    head = rx.head_now()
    hands = rx.hands_now() if head is not None else {s: (None, False) for s in SIDES}
    seen = head is not None and any(hands[s][1] for s in SIDES)
    if require_arkit and rx.source != "arkit":       # a test stream never drives a real arm
        seen = False
    if switch.active and switch.peer is not None and rx.peer != switch.peer:     # someone else's hello took over
        switch.lost = switch.lost_s
        seen = False
    send, disarm = switch.update(rx.teleop_switch(), seen, dt)
    if not switch.active:
        switch.peer = None
        follower.q = {s: None for s in SIDES}        # after a release the arm isn't where it was: a new start
    elif switch.peer is None:
        switch.peer = rx.peer
    if not send or head is None:
        return {}, disarm
    return follower.targets(head, hands, dt), disarm


def check_target(client: httpx.Client, allow_robot: bool) -> str:
    try:
        backend = (client.get("/api/state", timeout=3).json().get("robot") or {}).get("backend")
    except (httpx.HTTPError, ValueError) as e:
        sys.exit(f"No bridge at {client.base_url}: {e}")
    if backend != "sim" and not allow_robot:
        sys.exit(f"This bridge is not the simulator (backend {backend!r}). Refusing to move arms: pass --robot only next to the robot, remote in hand.")
    return str(backend)


def run_replay(args, client):
    tr = wire.load(Path(args.tracks))
    t0 = min(v[0] for v in tr.t.values() if len(v))
    dur = min(tr.duration(), args.seconds or tr.duration())
    f = Follower()
    start, sent, blocked = time.monotonic(), 0, set()
    while (now := time.monotonic() - start) < dur:
        hands = {}
        for s in SIDES:
            i = int(np.searchsorted(tr.t[s], t0 + now, side="right")) - 1
            fresh = i >= 0 and t0 + now - tr.t[s][i] < 0.2
            hands[s] = (wire.without_guessed_forearm(tr.pose[s][i], tr.mask[s][i]), bool(tr.tracked[s][i])) if fresh else (None, False)
        i = max(0, int(np.searchsorted(tr.t["head"], t0 + now, side="right")) - 1)
        tgt = f.targets(tr.pose["head"][i], hands, 1.0 / SEND_HZ)
        if tgt:
            r = client.post("/api/arms", json={"targets": tgt, "hold_s": 0.0}, timeout=2)
            if r.status_code == 503:
                sys.exit(f"The bridge has no arm control: {r.text}")
            r.raise_for_status()
            sent += 1
            b = r.json()["status"].get("blocked_by")
            if b:
                blocked.add(b)
        time.sleep(1.0 / SEND_HZ)
    return {"source": tr.source, "seconds": round(dur, 1), "sent": sent, "blocked_by": sorted(blocked)}


async def run_live(args, client, backend: str = "sim"):
    from receiver import AvpReceiver
    rx = await AvpReceiver(args.port, only_ip=args.headset_ip).start()
    fpv: FpvRelay | None = None
    if not getattr(args, "no_fpv", False):
        fpv = await FpvRelay(
            str(client.base_url),
            backend=backend,
            port=getattr(args, "fpv_port", 0),
            allowed_ip_fn=lambda: args.headset_ip or (rx.peer[0] if rx.peer else None),
        ).start()
    print(f"Waiting for the headset on UDP {rx.port}" + (f" (robot FPV relay on TCP {fpv.port}) …" if fpv else " …"))
    if args.robot and not args.headset_ip:
        print("Anyone on this Wi-Fi can say hello: --headset-ip locks it to yours.")
    f, switch = Follower(), ArmSwitch(required=not args.no_arm_switch)
    walker = HeadsetWalker()
    stops = StopTracker()
    arbiter = WalkArmArbiter(getattr(args, "walk_arms_policy", "auto"), backend=backend)
    allow_walk = not getattr(args, "no_walk", False)

    start = time.monotonic()
    was_active, blocked = False, None
    sent, walks_sent, stops_sent = 0, 0, 0
    last_walk_at = -1e9
    was_walking = False
    last_view_announce = -1e9
    dt = 1.0 / SEND_HZ
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            await asyncio.sleep(dt)
            now = time.monotonic()

            if stops.check(rx.peer, rx.stop_seq()):
                print("STOP from headset: stopping robot and disarming")
                switch.force_disarm()
                walker.reset()
                rx.command({"cmd": "teleop", "armed": False})
                try:
                    await asyncio.to_thread(client.post, "/api/stop", timeout=1.5)
                    stops_sent += 1
                except httpx.HTTPError as e:
                    print("bridge stop error:", e)
                was_active = False
                was_walking = False
                continue

            tgt, disarm = live_step(rx, f, switch, dt, require_arkit=args.robot)
            if disarm:
                rx.command({"cmd": "teleop", "armed": False})

            walk_mode, pad_cmd = rx.walk_request() if allow_walk else ("off", (0.0, 0.0, 0.0))
            head = rx.head_now()
            if args.robot and rx.source != "arkit":
                walk_cmd = None
            else:
                walk_cmd = walker.step(switch.active, walk_mode, pad_cmd, head, dt)

            tgt, pause_arms_now = arbiter.decide(now, walk_cmd, tgt)
            if pause_arms_now or (was_active and not switch.active):
                if was_active and not switch.active:
                    print("off: releasing the arms")
                try:
                    await asyncio.to_thread(client.post, "/api/arms/release", timeout=1.5)
                except httpx.HTTPError:
                    pass
            was_active = switch.active

            if walk_cmd is not None and now - last_walk_at >= WALK_PERIOD_S:
                last_walk_at = now
                was_walking = True
                vx, vy, wz = walk_cmd
                try:
                    wr = await asyncio.to_thread(
                        client.post, "/api/walk",
                        json={"vx": vx, "vy": vy, "wz": wz, "duration": WALK_DURATION_S},
                        timeout=0.6,
                    )
                    if wr.status_code < 400:
                        walks_sent += 1
                except httpx.HTTPError as e:
                    print("bridge walk:", e)
            elif walk_cmd is None and was_walking:
                was_walking = False
                try:
                    await asyncio.to_thread(
                        client.post, "/api/walk",
                        json={"vx": 0.0, "vy": 0.0, "wz": 0.0, "duration": 0.1},
                        timeout=0.5,
                    )
                except httpx.HTTPError:
                    pass

            if fpv and rx.connected() and now - last_view_announce >= 1.0:
                last_view_announce = now
                rx.command({
                    "cmd": "robot_view",
                    "port": fpv.port,
                    **fpv.telemetry,
                    "arms_active": bool(tgt),
                    "walk_active": walk_cmd is not None,
                })

            if not tgt:
                continue     # silence: the bridge lets go on its own timeout
            try:         # in a thread: a slow bridge must not stop the packets being read
                r = await asyncio.to_thread(client.post, "/api/arms", json={"targets": tgt, "hold_s": 0.0}, timeout=0.5)
            except httpx.HTTPError as e:     # a missed target is fine: the bridge freezes, then lets go
                print("bridge:", e)
                continue
            if r.status_code == 503:
                sys.exit(f"The bridge has no arm control: {r.text}")
            if r.status_code >= 400:
                print("bridge refused:", r.status_code, r.text[:200])
                continue
            sent += 1
            b = (r.json().get("status") or {}).get("blocked_by") or None
            if b != blocked:
                blocked = b
                print("blocked by:", b)
    finally:
        print({
            "source": rx.source,
            "seconds": round(time.monotonic() - start, 1),
            "targets_sent": sent,
            "walks_sent": walks_sent,
            "stops_sent": stops_sent,
        })
        if fpv:
            await fpv.close()
        rx.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", default="http://127.0.0.1:8799")
    ap.add_argument("--tracks", help="a tracks.avp file")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--port", type=int, default=5444)
    ap.add_argument("--fpv-port", type=int, default=0, help="TCP port for the headset robot-camera relay (0 = automatic)")
    ap.add_argument("--no-fpv", action="store_true", help="disable the live robot camera & telemetry relay")
    ap.add_argument("--no-walk", action="store_true", help="arms only: ignore headset walk commands")
    ap.add_argument("--walk-arms-policy", choices=("auto", "simultaneous", "pause-arms"), default="auto",
                    help="auto = simultaneous in sim, pause-arms on real R1 AIR where stock FSM 831 zeroes walk sticks")
    ap.add_argument("--robot", action="store_true", help="allow a bridge that is not the simulator. Only next to the robot, remote in hand.")
    ap.add_argument("--no-arm-switch", action="store_true", help="--live without the switch in the app. Simulator only.")
    ap.add_argument("--headset-ip", help="--live: take packets from this address only")
    args = ap.parse_args()
    if args.no_arm_switch and args.robot:
        ap.error("--no-arm-switch is for the simulator: a real robot waits for the person's switch")
    with httpx.Client(base_url=args.bridge, trust_env=False) as client:     # a system proxy must not carry arm commands
        backend = check_target(client, args.robot)
        print("bridge:", backend)
        try:
            if args.tracks:
                print(run_replay(args, client))
            elif args.live:
                asyncio.run(run_live(args, client, backend=backend))
            else:
                ap.error("--tracks or --live")
        except KeyboardInterrupt:
            pass
        finally:
            try:
                client.post("/api/arms/release", timeout=2)
            except httpx.HTTPError:
                pass


if __name__ == "__main__":
    main()
