"""The R1's arms from a person's tracked arms, through the bridge: a take or the live headset to POST /api/arms.

    # against a simulator bridge (the default target is a spare port, never the robot's 8765)
    uv run r1ai bridge --backend sim --sim-profile ideal --port 8799 &     # ideal: the r1air profile has no arm control, as the real AIR without rooted mode
    uv run python avp/mac/r1_teleop.py --tracks <take>/avp.tracks.avp
    uv run python avp/mac/r1_teleop.py --live

Everything that keeps the arms safe stays in the bridge: joint clamps, speed limit, weight ramp, the self-collision filter,
and the release when targets stop coming, so a lost hand or a dead Wi-Fi stops the motion. This only sends joint targets, and
none for a hand it can't see. It refuses a bridge that isn't the simulator unless told --robot, which a person next to the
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
                self.q[s] = None       # lost: the next solve may choose any arm configuration, the bridge limits its speed
                continue
            dirs = arm_dirs(s, head, joints, self.mapper)
            if dirs is None:
                continue
            q = k.solve_arm(s, dirs[0], dirs[1], SOFT_LIMITS, q_init=self.q[s])
            self.q[s] = q
            out.update({f"{s}_{j}": float(v) for j, v in zip(k.ARM_IK_JOINTS, q)})
        return out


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
            hands[s] = (tr.pose[s][i], bool(tr.tracked[s][i])) if fresh else (None, False)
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
    rx = await AvpReceiver(args.port).start()
    print(f"Waiting for the headset on UDP {rx.port} …")
    f = Follower()
    start = time.monotonic()
    try:
        while not args.seconds or time.monotonic() - start < args.seconds:
            await asyncio.sleep(1.0 / SEND_HZ)
            head = rx.latest.get("head")
            if not head or time.monotonic() - rx.last_heard > 0.3:
                continue     # silence: the bridge lets go on its own timeout
            hands = {s: (rx.latest[s][1], rx.latest[s][2]) if s in rx.latest else (None, False) for s in SIDES}
            tgt = f.targets(head[1], hands, 1.0 / SEND_HZ)
            if tgt:
                try:
                    client.post("/api/arms", json={"targets": tgt, "hold_s": 0.0}, timeout=0.5)
                except httpx.HTTPError as e:     # a missed target is fine: the bridge freezes, then lets go
                    print("bridge:", e)
    finally:
        rx.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", default="http://127.0.0.1:8799")
    ap.add_argument("--tracks", help="a tracks.avp file")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--port", type=int, default=5444)
    ap.add_argument("--robot", action="store_true", help="allow a bridge that is not the simulator. Only next to the robot, remote in hand.")
    args = ap.parse_args()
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
