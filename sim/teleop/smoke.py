"""Pipeline test for the teleop game: a scripted "player" that talks to a running server.py over its WebSocket exactly
as the page does (action messages at 60 Hz, then save), so an episode goes through the real path: physics, grip,
recording, saving. Its strokes are crude: the episodes it saves are pipeline tests, not demonstrations.

    sim/household/.venv/bin/python sim/teleop/smoke.py cover_on [--port 8797] [--strokes 4] [--no-save]

cover_on: both hands take the cover's opening (both layers, near and far half) and pull it toward the foot, a stroke
at a time. cover_off: one hand holds the duvet through the cover near the foot (duvet mode), the other takes the
cover near its closed end and lifts it toward the head.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import numpy as np
from websockets.asyncio.client import connect

import scene as S


def wrist_for(side: str, quat, grasp_point) -> list:
    return (np.asarray(grasp_point) - S._quat_mat(quat) @ S.dex5.GRASP[side]).tolist()


class Player:
    def __init__(self, ws):
        self.ws, self.frame, self.status, self.seq = ws, None, None, 0
        self.q = {s: S.palm_down_quat(s).tolist() for s in S.HANDS}
        self.act = None

    async def pump(self):
        async for raw in self.ws:
            m = json.loads(raw)
            if m["type"] == "frame":
                self.frame = m
            elif m["type"] == "status":
                self.status = m
                print("status:", m["text"], flush=True)

    async def send(self):
        self.seq += 1
        await self.ws.send(json.dumps({"type": "action", "seq": self.seq, "src": "script", "hands": self.act}))

    async def move(self, goals: dict, sec: float, grips: dict | None = None):
        """Grasp points to world points (side -> point) along min-jerk lines, sending targets at 60 Hz."""
        start = {s: np.asarray(self.grasp(s)) for s in goals}
        if grips:
            for s, g in grips.items():
                self.act[s]["grip"], self.act[s]["mode"] = g[0], g[1]
        n = max(1, int(sec * 60))
        for k in range(1, n + 1):
            u = k / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                self.act[s]["pos"] = wrist_for(s, self.q[s], start[s] + u * (np.asarray(g) - start[s]))
            await self.send()
            await asyncio.sleep(1 / 60)
        await self.wait(0.25)

    async def grip(self, side: str, on: bool, mode: str = "auto"):
        self.act[side]["grip"], self.act[side]["mode"] = int(on), mode
        await self.send()
        await self.wait(0.2)

    async def wait(self, sec: float):
        t = time.time()
        while time.time() - t < sec:
            await self.send()
            await asyncio.sleep(1 / 30)

    def grasp(self, side: str) -> list:
        return (np.asarray(self.act[side]["pos"]) + S._quat_mat(self.q[side]) @ S.dex5.GRASP[side]).tolist()

    def cloth(self, name: str) -> np.ndarray:
        return np.asarray(self.frame["f"][name]).reshape(-1, 3)


async def play(task: str, port: int, strokes: int, save: bool):
    async with connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
        p = Player(ws)
        pump = asyncio.create_task(p.pump())
        await ws.send(json.dumps({"type": "reset", "task": task, "seed": 0}))
        while not (p.status and p.status["task"] == task and "new episode" in p.status["text"]):
            await asyncio.sleep(0.05)
        home = p.status["home"]
        p.act = {s: {"pos": home[s]["pos"], "quat": p.q[s], "grip": 0, "mode": "auto"} for s in S.HANDS}
        await asyncio.sleep(0.3)
        hem = S.bags.opening(S.L.S.cover_count)
        closed = S.bags.closed_end(S.L.S.cover_count)
        log = []
        for k in range(strokes):
            C, D = p.cloth("cover1"), p.cloth("duvet1")
            x0 = float(D[:, 0].mean())
            if task == "cover_on":
                E = C[hem]
                ey = float(np.median(E[:, 1]))
                g = {s: E[np.argmin(np.abs(E[:, 0] - (x0 + dx)) + 5 * np.abs(E[:, 1] - ey))] for s, dx in
                     (("left", -0.22), ("right", 0.22))}
                await p.move({s: g[s] + [0, 0, 0.12] for s in g}, 0.8)
                await p.move({s: g[s] + [0, 0, 0.01] for s in g}, 0.5)
                await p.grip("left", True), await p.grip("right", True)
                held = dict(p.frame["held"])
                await p.move({s: g[s] + [0, -0.38, 0.08] for s in g}, 1.3)
                await p.grip("left", False), await p.grip("right", False)
                await p.move({s: np.asarray(p.grasp(s)) + [0, 0, 0.1] for s in g}, 0.4)
            else:
                foot = D[np.argsort(D[:, 1])[:8]].mean(axis=0)
                head = C[closed].mean(axis=0)
                hold, pull = foot + [0, 0.15, 0.02], np.array([x0 + 0.1, head[1] - 0.25 - 0.0 * k, head[2] + 0.02])
                await p.move({"left": hold + [0, 0, 0.1], "right": pull + [0, 0, 0.1]}, 0.8)
                await p.move({"left": hold, "right": pull}, 0.5)
                await p.grip("left", True, "duvet"), await p.grip("right", True)
                held = dict(p.frame["held"])
                await p.move({"right": pull + [0, 0.35, 0.3]}, 1.3)
                await p.grip("right", False), await p.grip("left", False)
                await p.move({s: np.asarray(p.grasp(s)) + [0, 0, 0.1] for s in S.HANDS}, 0.4)
            log.append({"stroke": k, "held": held, "grip_kind": p.frame["grip_kind"], "score": p.frame["score"],
                        "rtf": p.frame["rtf"]})
            print(json.dumps(log[-1]), flush=True)
        if save:
            await ws.send(json.dumps({"type": "save", "tags": ["pipeline_test"]}))
            t = time.time()
            while "saved" not in (p.status or {}) and time.time() - t < 20:
                await asyncio.sleep(0.1)
            print("saved to:", (p.status or {}).get("saved"))
        pump.cancel()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=list(S.TASKS))
    ap.add_argument("--port", type=int, default=8797)
    ap.add_argument("--strokes", type=int, default=4)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    asyncio.run(play(a.task, a.port, a.strokes, not a.no_save))


if __name__ == "__main__":
    main()
