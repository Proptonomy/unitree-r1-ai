"""The R1's arms from a person's tracked arms, through the bridge: a take or the live headset to POST /api/arms.

    # against a simulator bridge (the default target is a spare port, never the robot's 8765)
    uv run r1ai bridge --backend sim --sim-profile ideal --port 8799 &     # ideal: the r1air profile has no arm control, as the real AIR without rooted mode
    uv run python avp/mac/r1_teleop.py --tracks <take>/avp.tracks.avp
    uv run python avp/mac/r1_teleop.py --live

Everything that keeps the arms safe stays in the bridge: joint clamps, speed limit, weight ramp, the self-collision filter,
and the release when targets stop coming, so a lost hand or a dead Wi-Fi stops the motion. This only sends joint targets, and
none for a hand it can't see, or whose packets stopped coming: the headset's hello and status go on after tracking stops, so the
stream itself has to be fresh, not just the link.

--live does nothing until the person turns on "Drive the robot" in AVPCapture: that switch was taken out of the app on 2026-11-09, so for now --live never arms. Both hands lost for a second, or the app gone
silent, turns it off again and releases the arms: it stays off until the person turns it on again, so an arm never jumps to a
hand that came back somewhere else. --no-arm-switch skips this, for the simulator only. It refuses a bridge that isn't the simulator unless told --robot, which a person next to the
robot with the remote in hand should pass, and nobody else: docs/vision-pro.md lists what comes first.

The R1 AIR has 5-DOF arms. Only the directions of upper arm and forearm are copied (kinematics.solve_arm), so a size difference
doesn't matter, and the hand's orientation is lost except for what those imply. No wrist roll yet.
"""

from __future__ import annotations

import argparse
import asyncio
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


async def run_live(args, client):
    from receiver import AvpReceiver
    rx = await AvpReceiver(args.port, only_ip=args.headset_ip).start()
    print(f"Waiting for the headset on UDP {rx.port} …")
    if args.robot and not args.headset_ip:
        print("Anyone on this Wi-Fi can say hello: --headset-ip locks it to yours.")
    if not args.no_arm_switch:
        print('Nothing moves: this needs the "Drive the robot" switch, which AVPCapture no longer has (removed 2026-11-09).')
    f, switch = Follower(), ArmSwitch(required=not args.no_arm_switch)
    start, was_active, blocked, sent = time.monotonic(), False, None, 0
    dt = 1.0 / SEND_HZ
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            await asyncio.sleep(dt)
            tgt, disarm = live_step(rx, f, switch, dt, require_arkit=args.robot)
            if disarm:
                rx.command({"cmd": "teleop", "armed": False})
            if was_active and not switch.active:
                print("off: releasing the arms")
                await asyncio.to_thread(client.post, "/api/arms/release", timeout=2)
            was_active = switch.active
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
        print({"source": rx.source, "seconds": round(time.monotonic() - start, 1), "targets_sent": sent})
        rx.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", default="http://127.0.0.1:8799")
    ap.add_argument("--tracks", help="a tracks.avp file")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--port", type=int, default=5444)
    ap.add_argument("--robot", action="store_true", help="allow a bridge that is not the simulator. Only next to the robot, remote in hand.")
    ap.add_argument("--no-arm-switch", action="store_true", help="--live without the switch in the app. Simulator only.")
    ap.add_argument("--headset-ip", help="--live: take packets from this address only")
    args = ap.parse_args()
    if args.no_arm_switch and args.robot:
        ap.error("--no-arm-switch is for the simulator: a real robot waits for the person's switch")
    with httpx.Client(base_url=args.bridge, trust_env=False) as client:     # a system proxy must not carry arm commands
        print("bridge:", check_target(client, args.robot))
        try:
            if args.tracks:
                print(run_replay(args, client))
            elif args.live:
                asyncio.run(run_live(args, client))
            else:
                ap.error("--tracks or --live")
        except KeyboardInterrupt:
            pass
        finally:
            client.post("/api/arms/release", timeout=2)


if __name__ == "__main__":
    main()
