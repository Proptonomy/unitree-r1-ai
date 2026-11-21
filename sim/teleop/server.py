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
# the page: a built copy of the Vite app if there is one (npm run build), else the plain page
WEB = next((p for p in (HERE / "app" / "dist", HERE / "web") if (p / "index.html").is_file()), HERE / "web")
DATA = S.HOUSEHOLD / "data" / "teleop"


MIN_ROWS = 30         # an episode with at least 1 s of play is kept when it ends any way (saved, discarded, abandoned)


def session_stats(day: str | None = None, data: Path = DATA) -> dict:
    """Episodes saved today (local date of meta.json's created), per task: saved, successes, minutes of play. Only
    explicit saves count (end_reason "saved"); pipeline tests are counted apart."""
    day = day or time.strftime("%Y-%m-%d")
    tasks = {t: {"saved": 0, "success": 0, "minutes": 0.0} for t in S.TASKS}
    tests = 0
    for mp in data.glob("*/*/meta.json"):
        try:
            m = json.loads(mp.read_text())
        except (OSError, ValueError):
            continue
        if not str(m.get("created", "")).startswith(day) or m.get("task") not in tasks or \
                m.get("end_reason", "saved") != "saved":
            continue
        if "pipeline_test" in m.get("tags", []):
            tests += 1
            continue
        t = tasks[m["task"]]
        t["saved"] += 1
        t["success"] += bool(m.get("success"))
        t["minutes"] += float(m.get("duration_s") or 0) / 60
    for t in tasks.values():
        t["minutes"] = round(t["minutes"], 1)
        t["success_rate"] = round(t["success"] / t["saved"], 3) if t["saved"] else None
    total = {k: sum(t[k] for t in tasks.values()) for k in ("saved", "success")}
    total["minutes"] = round(sum(t["minutes"] for t in tasks.values()), 1)
    total["success_rate"] = round(total["success"] / total["saved"], 3) if total["saved"] else None
    return {"date": day, "tasks": tasks, "total": total, "pipeline_tests": tests}


def episode_row(sc: S.Scene, action: dict, applied: dict, src: str, inp, score: dict, ops: dict | None = None,
                step: int | None = None, hands: dict | None = None) -> dict:
    """One recorded tick: the action as commanded, the wrist pose the physics applied (after the speed and height
    limits), and the observation after the tick (pinches, both cloths' vertex positions, the score). ops: per hand,
    which operator and input drove it; step: the checklist's current step."""
    return {"k": sc.k, "t": round(sc.t, 4), "src": src, **({"ops": ops} if ops else {}),
            **({"step": step} if step is not None else {}),
            **({"forces": {s: {"grip": h["grip_force"], "press": h["press_force"]} for s, h in hands.items()}}
               if hands else {}),
            **({"reach": {s: h["reach"] for s, h in hands.items()}} if hands and all("reach" in h for h in hands.values())
               else {}),
            "action": {s: {"pos": a["pos"], "quat": a["quat"], "grip": a["grip"], "mode": a["mode"]}
                       for s, a in action.items()},
            "wrist": applied, "held": sc.held(), "grip_kind": dict(sc.grip_kind), "score": score, **sc.obs(),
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
                     "grip": 1 if a.get("grip") else 0, "mode": a.get("mode") if a.get("mode") in ("duvet", "top") else "auto"}
    return out


class Game:
    """The physics thread: owns the Scene, steps it, records, and hands frames to the event loop."""

    def __init__(self, broadcast, task: str = "cover_on", edges: bool = True, threads: int = 0,
                 data: Path = DATA, tags: list | None = None, iterations: int | None = None):
        self.broadcast = broadcast
        self.data = Path(data)
        self.tags = list(tags or [])         # added to every episode this server records (e.g. "bot")
        # lockstep (R1AI_TELEOP_LOCKSTEP=1, the bots' demo server): one tick per new action, no real-time pacing, so
        # a scripted episode runs as it does in localbot.py (paced by the wall clock, a bot slower than real time got
        # each action held for several ticks: the same swap took 37 s to its side-step on the PC and 18 s locally,
        # and failed there while it succeeded locally)
        self.lockstep = os.environ.get("R1AI_TELEOP_LOCKSTEP") == "1"
        self.applied_seq = 0
        self.cmds: queue.Queue = queue.Queue()
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        # the latest action per hand: side -> {"hand": {...}, "src", "input", "seq", "client", "name"}. A hand
        # claimed by a client takes actions only from it; an unclaimed hand from anyone (latest wins)
        self.latest = {}
        self.claims = {s: None for s in S.HANDS}        # side -> (client id, name) or None
        self.acks = {}                                   # client id -> last applied seq
        self.session = session_stats(data=self.data)
        self.edges, self.threads, self.iterations = edges, threads, iterations
        self.sc = S.make_scene(task, threads=threads, edges=edges, iterations=iterations)
        self.hv = S.HandViz()
        self.robot = None             # the robot's side-step target (bots and pages may send it)
        self.scene_msg = None
        self.reset(task, 0)

    # ---- episode lifecycle (physics thread only) -----------------------------------------------------------------
    def reset(self, task: str, seed: int | None):
        if task not in self.sc.TASKS:
            # another model (the duvet <-> the pillow, one case <-> two in a swap): a new scene for the pages
            self.sc = S.make_scene(task, threads=self.threads, edges=self.edges, iterations=self.iterations)
            self.scene_msg = None
        if seed is None:
            seed = S.fresh_seed()        # every new episode a new room (S.WORLD); 0 is the prepared start
        self.sc.reset(task, seed)
        self.home = self.sc.home()
        self.action = {s: dict(self.home[s]) for s in S.HANDS}
        self.hv.close = {s: 0.0 for s in S.HANDS}
        self.hv.update(self.sc.wrists(), {s: 0 for s in S.HANDS}, dt=1.0)
        if self.scene_msg is None:
            self.scene_msg, self.moving = S.scene_message(self.sc, self.hv)
            self.scene_msg["kind"] = self.sc.kind
            self.broadcast(self.scene_msg)
        self.rows, self.running, self.wall0, self.first_success = [], False, None, None
        self.sources = set()
        self.operators = {s: set() for s in S.HANDS}
        self.checklist = self.sc.update_steps(self.sc.score())
        self.id = time.strftime("%Y%m%d-%H%M%S") + f"-{task}-s{seed}"
        with self.lock:
            self.latest = {}
        self.status(f"new episode: {S.TASKS[task]} (seed {seed}); move a hand to start")
        self.send_frame(0.0, 0)

    def write_episode(self, reason: str, tags: list | None = None, note: dict | None = None,
                      detail: str = "") -> Path | None:
        """Write the current episode (rows + meta.json) if it has started: end_reason saved (Enter), discarded
        (Backspace) or abandoned (a reset, a task switch or everyone leaving without saving). Discarded and abandoned
        episodes need MIN_ROWS rows; they are kept for analysis and left out of the export by default."""
        if not self.rows or (reason != "saved" and len(self.rows) < MIN_ROWS):
            return None
        sc = self.sc
        d = self.data / sc.task / self.id
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "episode.jsonl", "w") as f:
            for r in self.rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        end = self.rows[-1]["score"]
        meta = {"episode_id": self.id, "task": sc.task, "task_text": S.TASKS[sc.task], "seed": sc.seed,
                "start_state": sc.start_text() + (f"; moved by seed {sc.seed}" if sc.seed else ""),
                **({"world": sc.world} if hasattr(sc, "world") else {}),
                "end_reason": reason, **({"end_detail": detail} if detail else {}),
                "grip_rule": S.GRIP_RULE, "edges": sc.edges, "threads": sc.threads, "hz": S.HZ, "timestep": S.DT,
                "frames": len(self.rows), "duration_s": round(self.rows[-1]["t"], 3),
                "sources": sorted(self.sources), "operators": {k: sorted(v) for k, v in self.operators.items()},
                "steps_done": [st["id"] for st in self.checklist["steps"] if st["done"]],
                "start_score": sc.start_score, "end_score": end,
                "success": bool(end["success"]), "first_success_t": self.first_success,
                "success_rule": sc.success_rule(),
                "wall_s": round(time.time() - self.wall0, 2) if self.wall0 else None,
                "versions": {"teleop": S.VERSION, "linen": S.L.VERSION, "mujoco": mujoco.__version__},
                "limits": {"max_speed": S.MAX_SPEED, "max_turn": S.MAX_TURN, "clear": S.CLEAR, "grip_r": S.GRIP_R,
                           **({"robot": S.ROBOT, "stance": sc.stance().round(3).tolist()} if hasattr(sc, "stance") else {}),
                           "grip_pts": S.GRIP_PTS, "palm_half": S.PALM_HALF, "palm_pos": S.PALM_POS},
                "cloth": sc.cloth_settings(),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "tags": sorted(set((tags or []) + self.tags + [reason])),
                **({"note": note} if note else {})}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        if reason == "saved":
            self.session = session_stats(data=self.data)
        return d

    def save(self, tags: list | None = None, note: dict | None = None):
        if not self.rows:
            return self.status("nothing to save: the episode has not started")
        d = self.write_episode("saved", tags, note)
        end = self.rows[-1]["score"]
        msg = f"saved {self.id} ({len(self.rows)} rows, {'success' if end['success'] else 'no success'})"
        self.reset(self.sc.task, None)
        self.status(msg + f"; new episode (seed {self.sc.seed})", saved=str(d))

    def status_msg(self, text: str, **kw) -> dict:
        return {"type": "status", "text": text, "task": self.sc.task, "seed": self.sc.seed, "id": self.id,
                "edges": self.sc.edges, "home": self.home, "running": self.running, "session": self.session,
                "claims": {s: ({"client": c[0], "name": c[1]} if c else None) for s, c in self.claims.items()},
                "grip_rule": S.GRIP_RULE, **kw}

    def status(self, text: str, **kw):
        self.broadcast(self.status_msg(text, **kw))

    # ---- the loop -------------------------------------------------------------------------------------------------
    def send_frame(self, rtf: float, ack: int):
        sc = self.sc
        score = self.rows[-1]["score"] if self.rows else sc.score()
        self.last_frame = {"type": "frame", "t": round(sc.t, 3), "b": S.frame_bodies(sc, self.hv, self.moving),
                        "f": {c: sc.cloth(c).round(4).ravel().tolist() for c in sc.cloths},
                        "score": score, "held": sc.held(), "grip_kind": dict(sc.grip_kind), "wrists": sc.wrists(),
                        "rtf": round(rtf, 2), "ack": ack, "acks": dict(self.acks),
                        "hands": sc.hand_state(), **self.checklist,
                        **({"stance": sc.stance().round(4).tolist(), "stance_dy": round(float(sc.stance_dy), 4),
                              "stance_dx": round(float(sc.stance_dx), 4)}
                           if hasattr(sc, "stance_dy") else {}),
                        "rec": {"rows": len(self.rows), "running": self.running, "first_success": self.first_success}}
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
                        kept = self.write_episode("abandoned")
                        self.reset(c.get("task") if c.get("task") in S.TASKS else self.sc.task, c.get("seed"))
                        if kept:
                            self.status(f"the last episode was kept as abandoned ({kept.name})", kept=str(kept))
                    elif c["type"] == "save":
                        self.save(c.get("tags"), c.get("note"))
                    elif c["type"] == "shutdown":
                        # the server is stopping (a restart): keep the running episode, tell the pages, stop
                        kept = self.write_episode("abandoned", tags=["server_restart"], detail="server restart")
                        self.kept_on_stop = kept
                        self.status("the server is restarting" + (f"; the episode was kept ({kept.name})" if kept
                                                                   else ""), **({"kept": str(kept)} if kept else {}))
                        self.stopped.set()
                        return
                    elif c["type"] in ("discard", "abandon"):
                        n = len(self.rows)
                        kept = self.write_episode("discarded" if c["type"] == "discard" else "abandoned")
                        self.reset(self.sc.task, self.sc.seed)
                        self.status(f"{c['type']}ed {n} rows" + (" (kept for analysis)" if kept else "")
                                    + f"; same start again (seed {self.sc.seed})", **({"kept": str(kept)} if kept else {}))
            except queue.Empty:
                pass
            with self.lock:
                latest = dict(self.latest)
            src, inp, ops = "none", None, None
            if latest:
                self.action = clean_action({s: v["hand"] for s, v in latest.items()}, self.action)
                newest = max(latest.values(), key=lambda v: v["at"])
                src, ack = newest["src"], newest["seq"]
                for v in latest.values():
                    self.acks[v["client"]] = max(self.acks.get(v["client"], 0), v["seq"])
                clients = {v["client"] for v in latest.values()}
                inp = newest["input"] if len(clients) == 1 else \
                    ({"by_hand": {s: v["input"] for s, v in latest.items() if v["input"]}} or None)
                ops = {s: {"op": v["name"], "src": v["src"]} for s, v in latest.items()}
            if not self.running:
                if latest and self.started(self.action):
                    self.running, self.wall0 = True, time.time()
                    self.status("recording")
                else:
                    time.sleep(1 / 60)
                    continue
            if self.lockstep:
                seq = max((v["seq"] for v in latest.values()), default=0) if latest else 0
                if seq <= self.applied_seq:
                    time.sleep(0.001)
                    continue
                self.applied_seq = seq
                lag = 0.0
            else:
                # real time: wait until the wall clock catches up with the next tick; behind, run flat out (slow motion)
                due = self.wall0 + self.sc.k / S.HZ
                lag = due - time.time()
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.25:
                self.wall0 -= lag + 0.25        # don't race to catch up after a stall: run in slow motion instead
            t0 = time.time()
            applied = self.sc.tick({**self.action, **({"robot": self.robot} if self.robot else {})})
            score = self.sc.score()
            if score["success"] and self.first_success is None:
                self.first_success = round(self.sc.t, 3)
                self.status(f"SUCCESS at {self.sc.t:.1f} s: press Enter to save")
            self.sources.add(src)
            for s_, o in (ops or {}).items():
                self.operators[s_].add(o["op"])
            self.checklist = self.sc.update_steps(score)
            hands = self.sc.hand_state()
            self.rows.append(episode_row(self.sc, self.action, applied, src, inp, score, ops, self.checklist["step"],
                                         hands))
            self.hv.update(applied, {s: self.action[s]["grip"] for s in S.HANDS})
            rtf_win = (rtf_win + [(1 / S.HZ) / max(time.time() - t0, 1e-6)])[-30:]
            self.send_frame(float(np.median(rtf_win)), ack)


def lan_addresses() -> list[str]:
    """This machine's IPv4 addresses other than loopback (LAN, Tailscale 100.x), from ifconfig."""
    import subprocess
    try:
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [w[1] for w in (ln.split() for ln in out.splitlines()) if len(w) > 1 and w[0] == "inet"
            and not w[1].startswith("127.")]


def _local(addr) -> bool:
    return bool(addr) and str(addr[0]) in ("127.0.0.1", "::1", "localhost")


async def main_async(port: int, open_page: bool, edges: bool, threads: int, lan: bool = False,
                     data: Path = DATA, tags: list | None = None, iterations: int | None = None,
                     watch_hz: float = 30.0):
    import secrets
    from http.cookies import SimpleCookie
    from urllib.parse import parse_qs, urlparse
    clients: dict = {}              # ws -> {"client": id, "name": str}
    loop = asyncio.get_running_loop()
    # TELEOP_TEST_REMOTE=1: treat localhost as a remote player (needs the token), to test the join flow without
    # listening beyond localhost
    test_remote = os.environ.get("TELEOP_TEST_REMOTE") == "1"
    token = secrets.token_urlsafe(12) if (lan or test_remote) else None
    seq_ids = iter(range(1, 10 ** 9))

    def broadcast(msg: dict):
        data = json.dumps(msg, separators=(",", ":"))

        def go():
            now = time.monotonic()
            players = {c[0] for c in game.claims.values() if c}
            for ws in list(clients.keys()):
                me = clients.get(ws) or {}
                if msg["type"] == "frame":
                    # drop frames for a client that is behind rather than queue them (latest frame wins)
                    if ws.transport and ws.transport.get_write_buffer_size() > 2_000_000:
                        continue
                    # while someone is playing, a page that holds no hand only watches: frames at watch_hz
                    if players and me.get("client") not in players and watch_hz < S.HZ:
                        if now - me.get("last_frame", 0.0) < 1.0 / watch_hz - 0.005:
                            continue
                        me["last_frame"] = now
                asyncio.ensure_future(_send(ws, data))
        loop.call_soon_threadsafe(go)

    async def _send(ws, data):
        try:
            await ws.send(data)
        except Exception:  # noqa: BLE001 - a closed page
            clients.pop(ws, None)

    game = Game(broadcast, edges=edges, threads=threads, data=data, tags=tags, iterations=iterations)
    threading.Thread(target=game.run, daemon=True).start()

    def release(cid: int):
        with game.lock:
            for side, c in game.claims.items():
                if c and c[0] == cid:
                    game.claims[side] = None
        game.acks.pop(cid, None)

    def claims_msg(text: str) -> None:
        broadcast(game.status_msg(text))

    async def handler(ws):
        cid = next(seq_ids)
        me = {"client": cid, "name": f"player {cid}"}
        clients[ws] = me
        try:
            await ws.send(json.dumps({"type": "welcome", "client": cid, "name": me["name"], "lan": lan}))
            await ws.send(json.dumps(game.scene_msg, separators=(",", ":")))
            await ws.send(json.dumps(game.status_msg("connected", tasks=S.TASKS), separators=(",", ":")))
            await ws.send(json.dumps(game.last_frame, separators=(",", ":")))
            async for raw in ws:
                try:
                    m = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(m, dict):
                    continue
                if m.get("type") == "action":
                    hands = m.get("hands") if isinstance(m.get("hands"), dict) else {}
                    if isinstance(m.get("robot"), dict):           # a step along / toward the bed (CaseScene)
                        with game.lock:
                            game.robot = {k: m["robot"][k] for k in ("dy", "dx") if k in m["robot"]} or {"dy": 0.0}
                    seq = int(m.get("seq", 0)) if isinstance(m.get("seq"), int) else 0
                    src = str(m.get("src", "keyboard"))[:16]
                    with game.lock:
                        for side in S.HANDS:
                            c = game.claims[side]
                            if side in hands and (c is None or c[0] == cid):
                                game.latest[side] = {"hand": hands[side], "src": src, "input": m.get("input"),
                                                     "seq": seq, "client": cid, "name": me["name"],
                                                     "at": time.monotonic()}
                elif m.get("type") == "hello":
                    me["name"] = (str(m.get("name") or "").strip()[:32]) or me["name"]
                    with game.lock:
                        for side, c in game.claims.items():
                            if c and c[0] == cid:
                                game.claims[side] = (cid, me["name"])
                    claims_msg(f"{me['name']} joined")
                elif m.get("type") == "claim":
                    want = [h for h in (m.get("hands") or []) if h in S.HANDS] if isinstance(m.get("hands"), list) else []
                    taken = []
                    with game.lock:
                        for side, c in game.claims.items():
                            if c and c[0] == cid and side not in want:
                                game.claims[side] = None
                        for side in want:
                            c = game.claims[side]
                            if c and c[0] != cid:
                                taken.append(f"{side} ({c[1]})")
                            else:
                                game.claims[side] = (cid, me["name"])
                    mine = [sd for sd, c in game.claims.items() if c and c[0] == cid]
                    claims_msg(f"{me['name']} has {' + '.join(mine) or 'no hand'}"
                               + (f"; taken: {', '.join(taken)}" if taken else ""))
                elif m.get("type") in ("reset", "save", "discard"):
                    # while someone holds a hand, a page that holds none only watches: its commands would cut the
                    # player's episode short (a viewer's reset abandoned a bot's run at 66 s)
                    held = [c for c in game.claims.values() if c]
                    if held and not any(c[0] == cid for c in held):
                        await ws.send(json.dumps(game.status_msg(
                            f"ignored: {', '.join(sorted({c[1] for c in held}))} is playing")))
                        continue
                    seed = m.get("seed")
                    tags = [str(t)[:32] for t in m.get("tags") or [] if isinstance(t, str)][:8] \
                        if isinstance(m.get("tags"), list) else []
                    note = m.get("note") if isinstance(m.get("note"), dict) else None
                    if note is not None and len(json.dumps(note)) > 4096:
                        note = {"error": "note over 4 KB, dropped"}
                    game.cmds.put({"type": m["type"], "task": m.get("task"), "tags": tags, "note": note,
                                   "seed": int(seed) if isinstance(seed, int) and seed >= 0 else None})
        finally:
            clients.pop(ws, None)
            if not clients and game.running:
                game.cmds.put({"type": "abandon"})          # everyone left mid-episode: keep it, start again
            had = any(c and c[0] == cid for c in game.claims.values())
            release(cid)
            if had:
                claims_msg(f"{me['name']} left; their hand is free")

    def allowed(connection, request) -> tuple[bool, bool]:
        """(allowed, set the cookie): localhost always; from elsewhere (only with --lan) the join token, in the URL
        (?token=) or the cookie the first page load set."""
        if _local(connection.remote_address) and not test_remote:
            return True, False
        if not token:
            return False, False
        q = parse_qs(urlparse(request.path).query).get("token", [""])[0]
        if q and secrets.compare_digest(q, token):
            return True, True
        ck = SimpleCookie(request.headers.get("Cookie", ""))
        c = ck.get("teleop_token")
        return bool(c and secrets.compare_digest(c.value, token)), False

    def http(connection, request):
        ok, set_cookie = allowed(connection, request)
        if not ok:
            return connection.respond(HTTPStatus.FORBIDDEN, "join token required (the link the server printed)\n")
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        path = request.path.split("?")[0]
        if path == "/api/state":        # for the Vite dev server's proxy and scripts: status + session, no frame
            body = json.dumps(game.status_msg("state", tasks=S.TASKS)).encode()
            return Response(200, "OK", Headers([("Content-Type", "application/json"),
                                                ("Content-Length", str(len(body))), ("Cache-Control", "no-store")]), body)
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (WEB / name).resolve()
        if WEB not in f.parents or not f.is_file():
            return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
                 ".svg": "image/svg+xml", ".woff2": "font/woff2", ".json": "application/json",
                 ".png": "image/png", ".wasm": "application/wasm"}.get(f.suffix, "application/octet-stream")
        body = f.read_bytes()
        hdr = [("Content-Type", ctype), ("Content-Length", str(len(body))), ("Cache-Control", "no-store")]
        if set_cookie:
            hdr.append(("Set-Cookie", f"teleop_token={token}; Path=/; SameSite=Strict; HttpOnly"))
        return Response(200, "OK", Headers(hdr), body)

    host = "0.0.0.0" if lan else "127.0.0.1"
    # permessage-deflate: the frames are JSON floats, about 3-4x smaller compressed (a relayed Tailscale link lagged)
    async with serve(handler, host, port, process_request=http, max_size=4_000_000, compression="deflate"):
        url = f"http://127.0.0.1:{port}/"
        print("teleop game:", url, f"(page: {WEB.relative_to(HERE)}, episodes: {data})", flush=True)
        if test_remote:
            print(f"  (test) join: http://127.0.0.1:{port}/?token={token}", flush=True)
        if lan:
            for ip in lan_addresses():
                print(f"  join from another machine: http://{ip}:{port}/?token={token}", flush=True)
        if open_page:
            webbrowser.open(url)
        # SIGINT / SIGTERM (a restart): the physics thread writes the running episode (abandoned, "server restart",
        # if it has MIN_ROWS rows) before the process exits; a restart lost a person's episode once
        import signal
        stop = loop.create_future()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda: stop.done() or stop.set_result(None))
            except (NotImplementedError, RuntimeError):     # (Windows: KeyboardInterrupt below instead)
                pass
        try:
            await stop
        finally:
            game.cmds.put({"type": "shutdown"})
            await loop.run_in_executor(None, game.stopped.wait, 15.0)
            await asyncio.sleep(0.2)                        # let the last status reach the pages
            kept = getattr(game, "kept_on_stop", None)
            print("teleop game: stopped" + ((f" (the running episode was kept: {kept})" if kept else "")
                                            if game.stopped.is_set() else " (timed out writing the episode)"), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8797)
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--edges", choices=["on", "off"], default="on",
                    help="the cloth's edge constraints (linen VERSION 21: on; see scene.Scene)")
    # MuJoCo's thread pool: 2 threads made the 9-point cover 13 % faster, 4 threads 16 % (measured; R1AI_MJ_THREADS as
    # in sim/household/sim.py)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("R1AI_MJ_THREADS", "2")))
    ap.add_argument("--data", default=str(DATA),
                    help="where episodes go (default sim/household/data/teleop); a second instance (e.g. a bot on "
                         "--port 8799) can keep its own folder")
    ap.add_argument("--iterations", type=int, default=None,
                    help="the solver's iteration cap (default: the scene's own, 20 for the duvet, 30 for the pillow)")
    ap.add_argument("--watch-hz", type=float, default=30.0,
                    help="frames per second for pages that hold no hand while someone plays (default 30: all)")
    ap.add_argument("--tag", action="append", default=[], help="a tag on every episode this server records (repeatable)")
    ap.add_argument("--lan", action="store_true",
                    help="also listen on this machine's LAN / Tailscale addresses, for a second player; they need "
                         "the join link the server prints (a random token); localhost needs none")
    ap.add_argument("--robot-pace", action="store_true",
                    help="realistic robot arm speed (0.50 m/s, 2.4 rad/s) and bulky robot hand collision hulls")
    a = ap.parse_args()
    if a.robot_pace:
        os.environ["R1AI_ROBOT_PACE"] = "1"
        S.ROBOT_PACE = True
        S.PALM_HALF = (0.055, 0.022, 0.048)
        S.FINGERS_HALF = (0.050, 0.014, 0.045)
        S.HAND_R = 0.024
        S.MAX_SPEED = 0.50
        S.MAX_TURN = 2.4
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        os.nice(5)          # other simulations share this Mac
    except (OSError, AttributeError):       # (no os.nice on Windows)
        pass
    try:
        asyncio.run(main_async(a.port, a.open, a.edges == "on", a.threads, a.lan, Path(a.data), a.tag, a.iterations,
                               a.watch_hz))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
