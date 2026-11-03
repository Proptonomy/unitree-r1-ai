"""The teleop game: steer two floating hands over the bed to put a duvet cover on (or take it off), and record every
attempt as a demonstration episode.

    sim/household/.venv/bin/python sim/teleop/server.py [--port 8797] [--open]     then http://127.0.0.1:8797/

The physics runs here, natively (scene.py: the household simulation's own duvet and cover, MuJoCo on the CPU); the
browser page (web/index.html) is the screen and the controller: keyboard + mouse/trackpad, a gamepad, or the webcam
(MediaPipe hand tracking in the browser; no video leaves the page). Both talk over one WebSocket on the same port.

Messages, browser -> server (JSON):
    {"type": "action", "seq": n, "src": "keyboard"|"gamepad"|"webcam", "hands": {side: {pos, quat, grip, mode}},
     "input": {...}}                                     the latest wins; input = raw landmarks etc., recorded as is
    {"type": "reset", "task": "cover_on"|"cover_off", "seed": n|null}  {"type": "discard"}
    {"type": "save", "tags": [...]}                      tags: e.g. "pipeline_test" (export_lerobot.py skips those)
server -> browser: {"type": "scene", ...} (stream.py's format, hands appended), {"type": "frame", t, b, f, score,
    held, grip_kind, wrists, rtf, ack (the last action's seq), rec}, {"type": "status", ...} after reset/save/discard.

An episode starts frozen at its start state and begins on the first input (a hand moved or a grip), then runs at real
time, or in slow motion when the Mac can't keep up (the page shows the speed). Each tick (1/30 s of simulated time)
is one recorded row; Enter saves it under sim/household/data/teleop/<task>/<episode_id>/ (episode.jsonl +
meta.json). replay.py re-runs a saved episode and checks it reproduces; export_lerobot.py writes the LeRobot dataset.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import threading
import time
import webbrowser
from http import HTTPStatus
from pathlib import Path

import mujoco
import numpy as np
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response

import scene as S

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
DATA = S.HOUSEHOLD / "data" / "teleop"


def episode_row(sc: S.Scene, action: dict, applied: dict, src: str, inp, score: dict) -> dict:
    """One recorded tick: the action as commanded, the wrist pose the physics applied (after the speed and height
    limits), and the observation after the tick (pinches, both cloths' vertex positions, the score)."""
    return {"k": sc.k, "t": round(sc.t, 4), "src": src,
            "action": {s: {"pos": a["pos"], "quat": a["quat"], "grip": a["grip"], "mode": a["mode"]}
                       for s, a in action.items()},
            "wrist": applied, "held": sc.held(), "grip_kind": dict(sc.grip_kind), "score": score,
            "duvet": sc.cloth("duvet1").round(4).ravel().tolist(), "cover": sc.cloth("cover1").round(4).ravel().tolist(),
            **({"input": inp} if inp else {})}


def clean_action(hands: dict, prev: dict) -> dict:
    """Every number finite (JSON allows NaN), quaternions non-zero, grips 0/1, rounded to 0.01 mm / 1e-6; a missing
    hand keeps its last action."""
    out = {}
    for side in S.HANDS:
        a, p = (hands or {}).get(side) or {}, prev[side]
        try:
            pos = [float(v) for v in a.get("pos", p["pos"])][:3]
            quat = [float(v) for v in a.get("quat", p["quat"])][:4]
            ok = len(pos) == 3 and len(quat) == 4 and all(np.isfinite(pos + quat)) and np.linalg.norm(quat) > 1e-6
        except (TypeError, ValueError):
            ok = False
        if not ok:
            a, pos, quat = p, list(p["pos"]), list(p["quat"])
        # rounded here, before the physics sees it: the row stores exactly what was applied (with the rounding only
        # in the record, replays diverged after 0.5 s from 1e-6 m differences, measured)
        out[side] = {"pos": [round(float(v), 5) for v in pos], "quat": [round(float(v), 6) for v in quat],
                     "grip": 1 if a.get("grip") else 0, "mode": "duvet" if a.get("mode") == "duvet" else "auto"}
    return out


class Game:
    """The physics thread: owns the Scene, steps it, records, and hands frames to the event loop."""

    def __init__(self, broadcast, task: str = "cover_on", edges: bool = True, threads: int = 0):
        self.broadcast = broadcast
        self.cmds: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.latest = None          # (action, src, input, seq)
        self.sc = S.Scene(edges=edges, threads=threads)
        self.hv = S.HandViz()
        self.seeds = {t: 0 for t in S.TASKS}
        self.scene_msg = None
        self.reset(task, 0)

    # ---- episode lifecycle (physics thread only) -----------------------------------------------------------------
    def reset(self, task: str, seed: int | None):
        if seed is None:
            seed = self.seeds[task]
        self.sc.reset(task, seed)
        self.seeds[task] = seed + 1
        self.home = self.sc.home()
        self.action = {s: dict(self.home[s]) for s in S.HANDS}
        self.hv.close = {s: 0.0 for s in S.HANDS}
        self.hv.update(self.sc.wrists(), {s: 0 for s in S.HANDS}, dt=1.0)
        if self.scene_msg is None:
            self.scene_msg, self.moving = S.scene_message(self.sc, self.hv)
        self.rows, self.running, self.wall0, self.first_success = [], False, None, None
        self.sources = set()
        self.id = time.strftime("%Y%m%d-%H%M%S") + f"-{task}-s{seed}"
        with self.lock:
            self.latest = None
        self.status(f"new episode: {S.TASKS[task]} (seed {seed}); move a hand to start")
        self.send_frame(0.0, 0)

    def save(self, tags: list | None = None):
        if not self.rows:
            return self.status("nothing to save: the episode has not started")
        sc = self.sc
        d = DATA / sc.task / self.id
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "episode.jsonl", "w") as f:
            for r in self.rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        end = self.rows[-1]["score"]
        meta = {"episode_id": self.id, "task": sc.task, "task_text": S.TASKS[sc.task], "seed": sc.seed,
                "start_state": ("linen.prepare('cover'): the cover started over the duvet's head end, its opening at "
                                "the foot side" if sc.task == "cover_on" else "the cover fully on the duvet, settled 10 s")
                + (f"; the stack moved by seed {sc.seed}" if sc.seed else ""),
                "grip_rule": S.GRIP_RULE, "edges": sc.edges, "threads": sc.threads, "hz": S.HZ, "timestep": S.DT, "frames": len(self.rows),
                "duration_s": round(self.rows[-1]["t"], 3),
                "sources": sorted(self.sources), "start_score": sc.start_score, "end_score": end,
                "success": bool(end["success"]), "first_success_t": self.first_success,
                "success_rule": {"inside": (">= " if sc.task == "cover_on" else "<= ") + str(S.SUCCESS[sc.task]),
                                 "on_bed": f">= {S.ON_BED}"},
                "wall_s": round(time.time() - self.wall0, 2) if self.wall0 else None,
                "versions": {"teleop": S.VERSION, "linen": S.L.VERSION, "mujoco": mujoco.__version__},
                "limits": {"max_speed": S.MAX_SPEED, "max_turn": S.MAX_TURN, "clear": S.CLEAR, "grip_r": S.GRIP_R,
                           "grip_pts": S.GRIP_PTS, "palm_half": S.PALM_HALF, "palm_pos": S.PALM_POS},
                "cloth": sc.cloth_settings(),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tags": tags or []}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        msg = f"saved {self.id} ({len(self.rows)} rows, {'success' if meta['success'] else 'no success'})"
        task = sc.task
        self.reset(task, None)
        self.status(msg + f"; new episode (seed {self.sc.seed})", saved=str(d))

    def status(self, text: str, **kw):
        self.broadcast({"type": "status", "text": text, "task": self.sc.task, "seed": self.sc.seed, "id": self.id,
                        "edges": self.sc.edges,
                        "home": self.home, "running": self.running, **kw})

    # ---- the loop -------------------------------------------------------------------------------------------------
    def send_frame(self, rtf: float, ack: int):
        sc = self.sc
        score = self.rows[-1]["score"] if self.rows else sc.score()
        self.last_frame = {"type": "frame", "t": round(sc.t, 3), "b": S.frame_bodies(sc, self.hv, self.moving),
                        "f": {c: sc.cloth(c).round(4).ravel().tolist() for c in ("duvet1", "cover1")},
                        "score": score, "held": sc.held(), "grip_kind": dict(sc.grip_kind), "wrists": sc.wrists(),
                        "rtf": round(rtf, 2), "ack": ack, "rec": {"rows": len(self.rows), "running": self.running,
                                                                  "first_success": self.first_success}}
        self.broadcast(self.last_frame)

    def started(self, action: dict) -> bool:
        for s in S.HANDS:
            if action[s]["grip"] or np.linalg.norm(np.subtract(action[s]["pos"], self.home[s]["pos"])) > 0.003 or \
                    abs(abs(float(np.dot(action[s]["quat"], self.home[s]["quat"]))) - 1) > 1e-4:
                return True
        return False

    def run(self):
        ack, rtf_win = 0, []
        while True:
            try:
                while True:
                    c = self.cmds.get_nowait()
                    if c["type"] == "reset":
                        self.reset(c.get("task") if c.get("task") in S.TASKS else self.sc.task, c.get("seed"))
                    elif c["type"] == "save":
                        self.save(c.get("tags"))
                    elif c["type"] == "discard":
                        n = len(self.rows)
                        self.reset(self.sc.task, self.sc.seed)
                        self.status(f"discarded {n} rows; same start again (seed {self.sc.seed})")
            except queue.Empty:
                pass
            with self.lock:
                latest = self.latest
            src, inp = "none", None
            if latest:
                self.action = clean_action(latest[0], self.action)
                src, inp, ack = latest[1], latest[2], latest[3]
            if not self.running:
                if latest and self.started(self.action):
                    self.running, self.wall0 = True, time.time()
                    self.status("recording")
                else:
                    time.sleep(1 / 60)
                    continue
            # real time: wait until the wall clock catches up with the next tick; behind, run flat out (slow motion)
            due = self.wall0 + self.sc.k / S.HZ
            lag = due - time.time()
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.25:
                self.wall0 -= lag + 0.25        # don't race to catch up after a stall: run in slow motion instead
            t0 = time.time()
            applied = self.sc.tick(self.action)
            score = self.sc.score()
            if score["success"] and self.first_success is None:
                self.first_success = round(self.sc.t, 3)
                self.status(f"SUCCESS at {self.sc.t:.1f} s: press Enter to save")
            self.sources.add(src)
            self.rows.append(episode_row(self.sc, self.action, applied, src, inp, score))
            self.hv.update(applied, {s: self.action[s]["grip"] for s in S.HANDS})
            rtf_win = (rtf_win + [(1 / S.HZ) / max(time.time() - t0, 1e-6)])[-30:]
            self.send_frame(float(np.median(rtf_win)), ack)


async def main_async(port: int, open_page: bool, edges: bool, threads: int):
    clients: set = set()
    loop = asyncio.get_running_loop()

    def broadcast(msg: dict):
        data = json.dumps(msg, separators=(",", ":"))

        def go():
            for ws in list(clients):
                # drop frames for a client that is behind rather than queue them (latest frame wins)
                if ws.transport and ws.transport.get_write_buffer_size() > 2_000_000 and msg["type"] == "frame":
                    continue
                asyncio.ensure_future(_send(ws, data))
        loop.call_soon_threadsafe(go)

    async def _send(ws, data):
        try:
            await ws.send(data)
        except Exception:  # noqa: BLE001 - a closed page
            clients.discard(ws)

    game = Game(broadcast, edges=edges, threads=threads)
    threading.Thread(target=game.run, daemon=True).start()

    async def handler(ws):
        clients.add(ws)
        try:
            await ws.send(json.dumps(game.scene_msg, separators=(",", ":")))
            await ws.send(json.dumps({"type": "status", "text": "connected", "task": game.sc.task, "seed": game.sc.seed,
                                      "id": game.id, "home": game.home, "running": game.running,
                                      "tasks": S.TASKS, "edges": game.sc.edges}))
            await ws.send(json.dumps(game.last_frame, separators=(",", ":")))
            async for raw in ws:
                try:
                    m = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(m, dict):
                    continue
                if m.get("type") == "action":
                    with game.lock:
                        game.latest = (m.get("hands") or {}, str(m.get("src", "keyboard"))[:16], m.get("input"),
                                       int(m.get("seq", 0)) if isinstance(m.get("seq"), int) else 0)
                elif m.get("type") in ("reset", "save", "discard"):
                    seed = m.get("seed")
                    tags = [str(t)[:32] for t in m.get("tags") or [] if isinstance(t, str)][:8] \
                        if isinstance(m.get("tags"), list) else []
                    game.cmds.put({"type": m["type"], "task": m.get("task"), "tags": tags,
                                   "seed": int(seed) if isinstance(seed, int) and seed >= 0 else None})
        finally:
            clients.discard(ws)

    def http(connection, request):
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        path = request.path.split("?")[0]
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (WEB / name).resolve()
        if WEB not in f.parents or not f.is_file():
            return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}.get(
            f.suffix, "application/octet-stream")
        body = f.read_bytes()
        return Response(200, "OK", Headers([("Content-Type", ctype), ("Content-Length", str(len(body))),
                                            ("Cache-Control", "no-store")]), body)

    async with serve(handler, "127.0.0.1", port, process_request=http, max_size=4_000_000, compression=None):
        url = f"http://127.0.0.1:{port}/"
        print("teleop game:", url, flush=True)
        if open_page:
            webbrowser.open(url)
        await asyncio.Future()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8797)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--edges", choices=["on", "off"], default="on",
                    help="the cloth's edge constraints (linen VERSION 21: on; see scene.Scene)")
    # MuJoCo's thread pool: 2 threads made the 9-point cover 13 % faster, 4 threads 16 % (measured; R1AI_MJ_THREADS as
    # in sim/household/sim.py)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("R1AI_MJ_THREADS", "2")))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        os.nice(5)          # other simulations share this Mac
    except OSError:
        pass
    try:
        asyncio.run(main_async(a.port, a.open, a.edges == "on", a.threads))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
