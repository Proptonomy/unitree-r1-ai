"""The Safari route on a poor connection: a real server, a speed-limited proxy, and a client that behaves as a page in a headset does: 45 poses a second, dropped rather than queued when the
line is busy, an acknowledgement twice a second. With the simulator's Python:

    sim/household/.venv/bin/python avp/tests/test_uplink.py

Same machine, same clock: a frame's age on arrival is measured directly. Speeds in KB/s, each way. A real page's drawing can't be judged here: only what reaches it.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "avp/tests")]

import numpy as np  # noqa: E402
import test_xr_server as T  # noqa: E402
import websockets  # noqa: E402

PORT, PROXY = 5474, 5476
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def status() -> dict:
    return json.loads(OPENER.open(f"http://127.0.0.1:{PORT + 1}/status", timeout=5).read())


def packed(j: np.ndarray) -> str:
    a = np.array(j[:25], float)
    a[:, :3] = np.clip(np.round(a[:, :3] * 1000), -32768, 32767)
    a[:, 3:] = np.round(a[:, 3:] * 32767)
    return base64.b64encode(a.astype("<i2").tobytes()).decode()


def pose_text(t: float, client: int | None) -> str:
    """As web/main.js's poseMessage sends one."""
    h = lambda s, x: packed(T.relaxed_hand(s, np.array([x, 1.2 + 0.1 * np.sin(t * 2), -0.3]))[0])  # noqa: E731
    return json.dumps({"type": "pose", "id": client, "c": round(time.monotonic(), 3), "head": [0, 1.65, 0, 0, 0, 0, 1], "left": h("left", -0.3), "right": h("right", 0.3)})


async def play(seconds: float, settle: float = 6.0) -> dict:
    ages, stamps, sent, skipped = [], [], [0], [0]
    t0 = time.monotonic()
    async with websockets.connect(f"ws://127.0.0.1:{PROXY}/ws", max_size=None, compression=None, ping_interval=None, write_limit=1 << 14) as ws:
        hello = json.loads(await ws.recv())
        cid = hello.get("you")
        queued = [None]
        rates, level, changed, calm = (45, 30, 20, 12, 8, 4), [0], [0.0], [0.0]     # web/main.js's poseQueue
        base = [None]

        async def reader():
            async for raw in ws:
                m = json.loads(raw)
                if m.get("type") == "frame":
                    now = time.monotonic()
                    gap = now - m["s"]
                    base[0] = gap if base[0] is None else min(base[0] + 0.00001, gap)
                    queued[0] = gap - base[0]
                    u = m.get("u", 0)
                    if u > 0.25 and now - changed[0] > 0.7 and level[0] < len(rates) - 1:
                        level[0] += 1
                        changed[0] = calm[0] = now
                    elif u > 0.08:
                        calm[0] = now
                    elif level[0] and now - calm[0] > 4 and now - changed[0] > 1.5:
                        level[0] -= 1
                        changed[0] = calm[0] = now
                    if now - t0 > settle:
                        ages.append(gap)
                        stamps.append(now)

        async def poser():
            busy = None
            while time.monotonic() - t0 < settle + seconds:
                await asyncio.sleep(1 / rates[level[0]])
                if busy is not None and not busy.done():     # a page: the socket's still full, this pose is dropped
                    skipped[0] += 1
                    continue
                busy = asyncio.create_task(ws.send(pose_text(time.monotonic(), cid)))
                sent[0] += 1

        async def acker():
            while True:
                await asyncio.sleep(0.5)
                if queued[0] is not None:
                    await ws.send(json.dumps({"type": "ack", "id": cid, "q": round(queued[0], 3)}))
        tasks = [asyncio.create_task(reader()), asyncio.create_task(acker())]
        await poser()
        st = status()
        for x in tasks:
            x.cancel()
    span = max(stamps[-1] - stamps[0], 1e-3) if len(stamps) > 1 else 1e-3
    a = np.array(ages) if ages else np.array([np.nan])
    link = (st.get("links") or [{}])[0]
    return {"pictures_per_s": round(len(stamps) / span, 1), "age_ms_median": round(float(np.median(a)) * 1000), "age_ms_p95": round(float(np.percentile(a, 95)) * 1000), "hz_setting": link.get("hz"), "lag_ms": link.get("lag_ms"),
            "poses_received_hz": st["pose_hz"], "poses_sent": sent[0], "poses_dropped": skipped[0], "tick_ms": st["tick_ms"], "seen": st["seen"]}


def main(speeds=(1000, 300, 100, 50, 25, 10), seconds=15.0, world="apartment"):
    server = subprocess.Popen([sys.executable, str(ROOT / "avp/mac/xr_server.py"), "--world", world, "--port", str(PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = []
    try:
        for _ in range(200):
            try:
                status()
                break
            except OSError:
                time.sleep(0.2)
        for kb in speeds:
            proxy = subprocess.Popen([sys.executable, str(ROOT / "avp/tests/web/slow_proxy.py"), str(PROXY), str(PORT + 1), str(kb), str(kb), "60"])
            time.sleep(0.5)
            try:
                row = {"kb_s": kb, **asyncio.run(play(seconds))}
            finally:
                proxy.kill()
                proxy.wait()
            print(json.dumps(row), flush=True)
            rows.append(row)
            time.sleep(1.5)
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(timeout=8)
        except subprocess.TimeoutExpired:
            server.kill()
    return rows


if __name__ == "__main__":
    out = main()
    worst = out[-1]
    fast, slow = out[0], out[-1]
    assert fast["pictures_per_s"] > 14, fast
    assert next(r for r in out if r["kb_s"] == 25)["age_ms_median"] < 1500, f"pictures this old aren't useful: {out}"
    assert next(r for r in out if r["kb_s"] == 50)["pictures_per_s"] > 8, out
    for r in out:     # generous: other work on this Mac shows here too, and the fast line has been the slowest of them
        assert r["tick_ms"]["p50"] < 40, f"a slow line slowed the simulation: {r}"
    print("ok")
