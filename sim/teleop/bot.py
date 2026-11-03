"""A scripted player for the teleop game: connects like a browser page, claims both hands, and plays a task with the
same honest grips a person has (the server decides what each grip catches), so its runs show live in the game's page
and can be saved as demonstrations (tagged "bot").

    sim/household/.venv/bin/python sim/teleop/bot.py --url ws://127.0.0.1:8799/ws --task cover_off [--episodes 3] [--save]

Run it against its own game server (the demo server on the 4070 PC, :8799 over an ssh tunnel), never the one a
person is playing on: it claims both hands. Watch it through a page pointed at that server (Vite on :5198).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "household"))
import bags  # noqa: E402
import dex5  # noqa: E402
import linen as L  # noqa: E402

HANDS = ("left", "right")
HZ = 30
BED_TOP = 0.55


def palm_down_quat(side: str, yaw: float = np.pi / 2, roll: float = 0.0) -> list:
    """As scene.palm_down_quat: palm down, fingers toward `yaw`; (w, x, y, z)."""
    r = np.pi / 2 + roll if side == "left" else -np.pi / 2 - roll
    qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    qr = np.array([np.cos(r / 2), np.sin(r / 2), 0, 0])
    w1, x1, y1, z1 = qy
    w2, x2, y2, z2 = qr
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def rotate(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v)


# the cover's grid (bags.bag_points: the same order as its flex vertices): top/bottom layers, opening and closed end
_, _, TOP, BOT = bags.bag_points((1.0, 1.0), L.S.cover_count, 0.01)
OPEN_TOP = [int(TOP[i, 0]) for i in range(L.S.cover_count[0])]
CLOSED = bags.closed_end(L.S.cover_count)


class Bot:
    def __init__(self, url: str, name: str = "bot"):
        self.url, self.name = url, name
        self.frame = None
        self.status = None
        self.client = None
        self.seq = 0
        self.tgt = {s: {"grasp": None, "yaw": np.pi / 2, "roll": 0.0, "grip": 0, "mode": "auto"} for s in HANDS}

    # ---- connection ----------------------------------------------------------------------------------------------
    async def __aenter__(self):
        self.ws = await connect(self.url, max_size=8_000_000)
        self.reader = asyncio.create_task(self._read())
        while self.frame is None or self.client is None:
            await asyncio.sleep(0.05)
        await self.send({"type": "hello", "name": self.name})
        await self.send({"type": "claim", "hands": list(HANDS)})
        return self

    async def __aexit__(self, *a):
        await self.send({"type": "claim", "hands": []})
        self.reader.cancel()
        await self.ws.close()

    async def _read(self):
        async for raw in self.ws:
            m = json.loads(raw)
            if m["type"] == "welcome":
                self.client = m["client"]
            elif m["type"] == "frame":
                self.frame = m
            elif m["type"] == "status":
                self.status = m

    async def send(self, m: dict):
        await self.ws.send(json.dumps(m))

    # ---- state ---------------------------------------------------------------------------------------------------
    def cloth(self, name: str) -> np.ndarray:
        return np.asarray(self.frame["f"][name]).reshape(-1, 3)

    def grasp_of_wrist(self, side: str) -> np.ndarray:
        w = self.frame["wrists"][side]
        return np.asarray(w["pos"]) + rotate(w["quat"], dex5.GRASP[side])

    def hand(self, side: str) -> dict:
        return (self.frame.get("hands") or {}).get(side, {})

    def score(self) -> dict:
        return self.frame["score"]

    # ---- acting --------------------------------------------------------------------------------------------------
    def sync(self):
        """Targets from where the hands are (at the start, and after a reset)."""
        for s in HANDS:
            self.tgt[s]["grasp"] = self.grasp_of_wrist(s)

    async def tick(self):
        hands = {}
        for s in HANDS:
            t = self.tgt[s]
            q = palm_down_quat(s, t["yaw"], t["roll"])
            wrist = np.asarray(t["grasp"]) - rotate(q, dex5.GRASP[s])
            hands[s] = {"pos": [float(v) for v in wrist], "quat": [float(v) for v in q], "grip": t["grip"], "mode": t["mode"]}
        self.seq += 1
        await self.send({"type": "action", "seq": self.seq, "src": "script", "hands": hands})
        await asyncio.sleep(1 / HZ)

    async def wait(self, sec: float):
        for _ in range(max(1, int(sec * HZ))):
            await self.tick()

    async def move(self, goals: dict, speed: float = 0.35, lift: float | None = None):
        """Grasp points to `goals` (side -> point) along min-jerk straight lines at about `speed` m/s; with `lift`,
        up to that height first, across, then down (over the cloth instead of through it)."""
        if lift is not None:
            ups = {s: np.array([*self.tgt[s]["grasp"][:2], max(lift, self.tgt[s]["grasp"][2])]) for s in goals}
            await self.move(ups, speed)
            overs = {s: np.array([g[0], g[1], ups[s][2]]) for s, g in goals.items()}
            await self.move(overs, speed)
        start = {s: np.asarray(self.tgt[s]["grasp"], float) for s in goals}
        dist = max(float(np.linalg.norm(np.asarray(g) - start[s])) for s, g in goals.items())
        n = max(2, int(dist / speed * HZ))
        for k in range(1, n + 1):
            u = k / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                self.tgt[s]["grasp"] = start[s] + u * (np.asarray(g) - start[s])
            await self.tick()

    async def grip(self, side: str, on: bool = True, mode: str = "auto") -> dict:
        self.tgt[side]["grip"], self.tgt[side]["mode"] = (1 if on else 0), mode
        await self.wait(0.3)
        return self.hand(side)

    async def reset(self, task: str):
        await self.send({"type": "reset", "task": task})
        t0 = time.time()
        while time.time() - t0 < 30:
            await asyncio.sleep(0.2)
            if self.status and self.status.get("task") == task and not self.status.get("running"):
                break
        await asyncio.sleep(0.5)
        self.sync()
        for s in HANDS:
            self.tgt[s].update(grip=0, mode="auto", yaw=np.pi / 2, roll=0.0)

    def say(self, *a):
        sc = self.score() if self.frame else {}
        print(f"[{self.frame['t'] if self.frame else 0:6.1f}s inside {sc.get('inside', 0):.2f} on_bed {sc.get('on_bed', 0):.2f}]", *a,
              flush=True)


# ---- strategies -------------------------------------------------------------------------------------------------
P = {"mouth": 0.22, "hold_in": 0.08, "take_in": 0.15, "pull": 0.45}     # bot.py --set key=value overrides


async def cover_off(b: Bot) -> bool:
    """As a person does: lift the top layer at the opening so the duvet's end shows, hold that bare end with the
    left hand, then take the cover near its closed end with the right and draw it off toward the head, re-gripping."""
    C = b.cloth("cover1")
    op, cl = C[OPEN_TOP].mean(axis=0), C[CLOSED].mean(axis=0)
    axis = (cl - op)[:2] / np.linalg.norm((cl - op)[:2])          # opening -> closed end, in the bed plane
    b.say(f"opening at {np.round(op, 2)}, closed end at {np.round(cl, 2)}")
    # 1. the right hand takes the opening's top layer and lifts it into a mouth
    await b.move({"right": op + np.array([0, 0, 0.03])}, lift=op[2] + 0.15)
    h = await b.grip("right")
    b.say("right on the opening:", h.get("holding"), h.get("cover_points"), h.get("duvet_points"))
    await b.move({"right": b.tgt["right"]["grasp"] + np.array([0, 0, P["mouth"]]) - 0.05 * np.r_[axis, 0]})
    # 2. the left hand to the duvet's end, just inside the mouth, and grips the duvet ("duvet first")
    D = b.cloth("duvet1")
    end = D[np.argmin((D[:, :2] - op[:2]) @ axis)]                # the duvet point nearest the opening
    await b.move({"left": end + np.array([0, 0, 0.12]) + P["hold_in"] * np.r_[axis, 0]}, lift=end[2] + 0.2)
    await b.move({"left": end + P["hold_in"] * np.r_[axis, 0] + np.array([0, 0, 0.01])})
    h = await b.grip("left", mode="duvet")
    b.say("left on the duvet:", h.get("holding"), h.get("cover_points"), h.get("duvet_points"))
    if h.get("holding") != "duvet":
        b.say("could not get the duvet alone; holding", h.get("holding"))
    # 3. the right lets go of the opening and draws the cover off toward the head, a stroke at a time
    await b.grip("right", False)
    for stroke in range(8):
        C = b.cloth("cover1")
        cl = C[CLOSED].mean(axis=0)
        take = cl - P["take_in"] * np.r_[axis, 0]
        await b.move({"right": take + np.array([0, 0, 0.02])}, lift=max(take[2], C[:, 2].max()) + 0.12)
        h = await b.grip("right")
        await b.move({"right": b.tgt["right"]["grasp"] + P["pull"] * np.r_[axis, 0] + np.array([0, 0, 0.1])}, speed=0.3)
        b.say(f"stroke {stroke + 1}: right held {h.get('holding')} {h.get('cover_points')}+{h.get('duvet_points')},",
              f"grip force {b.hand('right').get('grip_force')}")
        await b.grip("right", False)
        if b.score().get("success"):
            break
    await b.grip("left", False)
    await b.wait(1.0)
    b.say("done:", "SUCCESS" if b.score().get("success") else "not yet")
    return bool(b.score().get("success"))


STRATEGIES = {"cover_off": cover_off}


async def main_async(a):
    async with Bot(a.url) as b:
        for ep in range(a.episodes):
            await b.reset(a.task)
            b.say(f"episode {ep + 1}: {a.task}")
            ok = await STRATEGIES[a.task](b)
            if a.save and ok:
                await b.send({"type": "save", "tags": ["bot"]})
                b.say("saved")
            await asyncio.sleep(1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://127.0.0.1:8799/ws")
    ap.add_argument("--task", default="cover_off", choices=sorted(STRATEGIES))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--save", action="store_true", help="save successful episodes, tagged bot")
    ap.add_argument("--set", nargs="*", default=[], help="strategy settings, e.g. mouth=0.35 hold_in=0.0")
    a = ap.parse_args()
    for kv in a.set:
        k, v = kv.split("=")
        P[k] = float(v)
    if ":8797" in a.url:
        sys.exit("not on :8797: that's the game people play on; use the demo server")
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
