"""The household simulation's backend: starts simulation workers and serves their stream to the web app.

    .venv/bin/python server.py [--port 8790] [--open]       then http://127.0.0.1:8790/

The web app (web/index.html) picks the task, robot and settings and draws the 3D scene live with three.js. Each run
is a worker process (worker.py) that writes JSON lines (stream.py: scene, frames, events, summary). The backend
stores every line in out/runs/<id>.jsonl and relays it to browsers over Server-Sent Events, so a run can be watched
live, replayed later, or watched from several browsers. The backend never simulates: a worker on another machine can
post its lines to /api/runs/<id>/ingest instead of being started here, so moving the simulation to cloud compute
changes where workers start, not the web app.

API: GET /api/config  ·  GET /api/runs  ·  POST /api/runs {settings}  ·  POST /api/runs/<id>/stop
     GET /api/runs/<id>/stream (SSE)  ·  POST /api/runs/<id>/ingest (JSON lines, remote workers)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).parent
RUNS = HERE / "out" / "runs"
SCENES = HERE / "out" / "scenes"          # scene messages by hash (worker.py sends a reference when known)
WEB = HERE / "web"
sys.path.insert(0, str(HERE))
from worker import ROBOTS, SETTINGS, TASKS  # noqa: E402


class Run:
    def __init__(self, rid: str, settings: dict):
        self.id = rid
        self.settings = settings
        self.path = RUNS / f"{rid}.jsonl"
        self.proc: subprocess.Popen | None = None
        self.cond = threading.Condition()
        self.lines = 0
        self.done = False
        self.summary: dict | None = None
        self.started = time.time()
        self.t = 0.0
        self.error = ""
        self.rating: dict | None = None
        self.host = settings.get("host", "local")

    def info(self) -> dict:
        s = self.summary or {}
        rt = self.rating or {}
        return {"id": self.id, "settings": self.settings, "running": not self.done, "t": self.t,
                "pass": rt.get("pass"), "failed": rt.get("failed"), "score": rt.get("score"), "host": self.host,
                "started": self.started, "fell": s.get("fell"), "error": self.error or s.get("error", ""),
                "sim_seconds": s.get("sim_seconds"), "wall_seconds": s.get("wall_seconds"),
                "video": (f"/out/runs/{self.id}.mp4" if (RUNS / f"{self.id}.mp4").exists() and self.done else None)}

    def add(self, line: str):
        line = line.strip()
        if not line.startswith("{"):
            return
        if line.startswith('{"type":"frame"'):
            try:
                self.t = float(line.split('"t":', 1)[1].split(",", 1)[0])
            except (IndexError, ValueError):
                pass
        elif line.startswith('{"type": "scene_ref"') or line.startswith('{"type":"scene_ref"'):
            try:
                p = SCENES / (json.loads(line)["hash"] + ".json")
                line = p.read_text().strip()
            except (OSError, ValueError, KeyError):
                self.error = "scene reference unknown"
                return
        elif line.startswith('{"type":"scene"'):
            h = line[-30:].split('"hash":"')[-1].split('"')[0]
            if h and all(c in "0123456789abcdef" for c in h):
                SCENES.mkdir(parents=True, exist_ok=True)
                if not (SCENES / f"{h}.json").exists():
                    (SCENES / f"{h}.json").write_text(line)
        elif line.startswith('{"type":"views"'):
            # still frames from a remote worker: written next to the run, kept out of the stream
            try:
                import base64
                v = json.loads(line)
                for name, b in zip(v["names"], v["png"]):
                    if "/" not in name and ".." not in name:
                        (RUNS / name).write_bytes(base64.b64decode(b))
            except (ValueError, KeyError):
                pass
            return
        elif line.startswith('{"type":"rating"'):
            try:
                self.rating = json.loads(line)
            except ValueError:
                pass
        elif line.startswith('{"type":"summary"'):
            try:
                self.summary = json.loads(line)
            except ValueError:
                pass
            if self.proc is None:       # a remote worker: its summary ends the run
                threading.Timer(0.1, self.finish).start()
        with self.cond:
            with open(self.path, "a") as f:
                f.write(line + "\n")
            self.lines += 1
            self.cond.notify_all()

    def finish(self):
        with self.cond:
            self.done = True
            self.cond.notify_all()
        (RUNS / f"{self.id}.meta.json").write_text(json.dumps(self.info()))


RUNS_BY_ID: dict[str, Run] = {}
_SEQ = 0


def load_old_runs():
    for meta in sorted(RUNS.glob("*.meta.json")):
        try:
            info = json.loads(meta.read_text())
        except ValueError:
            continue
        r = Run(info["id"], info.get("settings", {}))
        r.done, r.t, r.started = True, info.get("t", 0.0), info.get("started", 0.0)
        r.summary = {k: info.get(k) for k in ("fell", "sim_seconds", "wall_seconds", "error")}
        r.rating = ({"pass": info.get("pass"), "failed": info.get("failed"), "score": info.get("score")}
                    if info.get("pass") is not None else None)
        r.host = info.get("host", "local")
        if r.rating is None and r.path.exists() and info.get("sim_seconds"):    # rated, but the meta missed it
            try:
                with open(r.path, "rb") as f:
                    f.seek(max(0, f.seek(0, 2) - 20000))
                    for line in f.read().decode(errors="replace").splitlines():
                        if line.startswith('{"type":') and '"rating"' in line[:20]:
                            r.rating = json.loads(line)
            except (OSError, ValueError):
                pass
        r.lines = sum(1 for _ in open(r.path)) if r.path.exists() else 0
        RUNS_BY_ID[r.id] = r


def _worker_cfg():
    """The task list and settings, read fresh: a task added to worker.py is runnable without a backend restart."""
    import ast
    out = {}
    for node in ast.parse((HERE / "worker.py").read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", "") in (
                "TASKS", "ROBOTS", "SETTINGS"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out.get("TASKS", TASKS), out.get("ROBOTS", ROBOTS), out.get("SETTINGS", SETTINGS)


def start_run(settings: dict) -> Run:
    TASKS, ROBOTS, SETTINGS = _worker_cfg()
    s = {k: v[0] for k, v in SETTINGS.items()}
    for k, v in settings.items():
        if k in SETTINGS:
            s[k] = v
    if s["task"] not in TASKS or s["robot"] not in ROBOTS:
        raise ValueError("unknown task or robot")
    global _SEQ
    _SEQ += 1                      # the loop starts several runs in the same second
    rid = time.strftime("%Y%m%d-%H%M%S") + f"-{_SEQ % 1000:03d}-{s['task']}-{s['robot']}"
    s["run_id"] = rid
    run = Run(rid, s)
    RUNS_BY_ID[rid] = run
    RUNS.mkdir(parents=True, exist_ok=True)
    if settings.get("remote"):     # a worker elsewhere posts its lines to /api/runs/<id>/ingest
        return run
    err = open(RUNS / f"{rid}.stderr.log", "w")   # warnings and tracebacks; the stream stays clean JSON
    ws = dict(s, rate=False)       # the backend rates the run itself (judge.py), wherever the worker ran
    host = s.get("host", "local")
    if host == "local":
        cmd = [sys.executable, "-u", "worker.py", json.dumps(ws)]
    else:
        known = [p.stem for p in SCENES.glob("*.json")] if SCENES.exists() else []
        cmd = remote_command(host, dict(ws, inline_views=True, known_scenes=known))
    run.proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1,
                                encoding="utf-8", errors="replace", env=dict(os.environ, OMP_NUM_THREADS="1"))

    def pump():
        for line in run.proc.stdout:
            run.add(line)
        run.proc.wait()
        if not run.summary:
            tail = (RUNS / f"{rid}.stderr.log").read_text(errors="replace").strip().splitlines()[-1:]
            run.error = run.error or (tail[0][-300:] if tail else f"worker exited with {run.proc.returncode}")
        elif s.get("rate", True) and run.rating is None:
            try:
                import importlib
                import judge
                importlib.reload(judge)      # judge changes apply to the next rating without a backend restart
                views = [RUNS / Path(v).name for v in run.summary.get("final_views", [])]
                imgs = [v.read_bytes() for v in views if v.exists()]
                run.add(json.dumps({"type": "rating", **judge.rate(s["task"], run.summary, imgs,
                                                                   mode=s.get("judge", "pass"))},
                                   separators=(",", ":")))
            except Exception as e:  # noqa: BLE001 - a rating failure must not lose the run
                run.error = f"rating failed: {e}"[:300]
        run.finish()

    threading.Thread(target=pump, daemon=True).start()
    return run


HOSTS_FILE = HERE / "out" / "hosts.json"


def hosts() -> dict:
    """Remote worker hosts (out/hosts.json, not committed): name -> {ssh, dir, python, env, shell}."""
    try:
        return json.loads(HOSTS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def remote_command(name: str, settings: dict) -> list[str]:
    """The worker started on another machine over ssh; its stdout comes back through the ssh pipe."""
    import base64
    h = hosts().get(name)
    if not h:
        raise ValueError(f"unknown host {name!r} (out/hosts.json)")
    b64 = base64.b64encode(json.dumps(settings).encode()).decode()
    if h.get("shell") == "powershell":
        env = "; ".join(f"$env:{k}='{v}'" for k, v in h.get("env", {}).items())
        rc = f"{env}; cd '{h['dir']}'; & '{h['python']}' -u worker.py b64:{b64}"
    else:
        env = " ".join(f"{k}='{v}'" for k, v in h.get("env", {}).items())
        rc = f"cd '{h['dir']}' && {env} '{h['python']}' -u worker.py b64:{b64}"
    # a connection of its own per run: one shared (ControlMaster) connection stops at sshd's MaxSessions (10)
    return ["ssh", "-C", "-o", "ControlMaster=no", "-o", "ControlPath=none", "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30", h["ssh"], rc]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _file(self, p: Path):
        if not p.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mp4": "video/mp4",
                 ".css": "text/css", ".png": "image/png"}.get(p.suffix, "application/octet-stream")
        data = p.read_bytes()
        rng = self.headers.get("Range")
        if rng and p.suffix == ".mp4":     # Safari needs byte ranges for video
            a, _, b = rng.replace("bytes=", "").partition("-")
            a = int(a or 0)
            b = int(b) if b else len(data) - 1
            chunk = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Range", f"bytes {a}-{a + len(chunk) - 1}/{len(data)}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self._send(200, data, ctype)

    def do_GET(self):
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/")
        if u.path in ("/", "/index.html"):
            return self._file(WEB / "index.html")
        if u.path == "/api/config":
            TASKS, ROBOTS, SETTINGS = _worker_cfg()
            return self._json({"tasks": TASKS, "robots": ROBOTS,
                               "settings": {k: {"default": v[0], "about": v[1]} for k, v in SETTINGS.items()}})
        if u.path == "/api/runs":
            return self._json(sorted((r.info() for r in RUNS_BY_ID.values()), key=lambda i: -i["started"]))
        if u.path == "/api/loop":       # the feedback loop's state (autoloop.py)
            p = HERE / "out" / "loop" / "state.json"
            return self._send(200, p.read_bytes() if p.exists() else b"{}", "application/json")
        if len(parts) == 3 and parts[:2] == ["api", "runs"] and parts[2] in RUNS_BY_ID:
            return self._json(RUNS_BY_ID[parts[2]].info())
        if len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "stream":
            return self._stream(parts[2])
        if parts[:2] == ["out", "runs"] and len(parts) == 3 and ".." not in parts[2]:
            return self._file(RUNS / parts[2])
        if parts[0] == "ref" and len(parts) == 2 and ".." not in parts[1]:      # goal reference images (refs.py)
            return self._file(WEB / "ref" / parts[1])
        self._send(404, b"not found", "text/plain")

    def _stream(self, rid: str):
        run = RUNS_BY_ID.get(rid)
        if not run:
            return self._send(404, b"no such run", "text/plain")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        sent = 0
        try:
            while not run.path.exists():          # the worker has not written its scene yet
                if run.done:
                    self.wfile.write(b"event: end\ndata: {}\n\n")
                    return
                with run.cond:
                    run.cond.wait(timeout=1.0)
            with open(run.path) as f:
                while True:
                    line = f.readline()
                    if line:
                        self.wfile.write(b"data: " + line.rstrip("\n").encode() + b"\n\n")
                        sent += 1
                        if sent % 50 == 0:
                            self.wfile.flush()
                        continue
                    self.wfile.flush()
                    if run.done and sent >= run.lines:
                        self.wfile.write(b"event: end\ndata: {}\n\n")
                        self.wfile.flush()
                        return
                    with run.cond:
                        run.cond.wait(timeout=1.0)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self):
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/")
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        if u.path == "/api/runs":
            try:
                settings = json.loads(body or b"{}")
                if not isinstance(settings, dict):
                    raise ValueError("settings must be an object")
                return self._json(start_run(settings).info())
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
        if len(parts) == 4 and parts[:2] == ["api", "runs"]:
            run = RUNS_BY_ID.get(parts[2])
            if not run:
                return self._json({"error": "no such run"}, 404)
            if parts[3] == "stop":
                if run.proc and run.proc.poll() is None:
                    run.proc.terminate()
                    run.error = "stopped"
                return self._json(run.info())
            if parts[3] == "ingest":     # a remote worker posting its JSON lines
                for line in body.decode(errors="replace").splitlines():
                    run.add(line)
                return self._json({"lines": run.lines})
        self._json({"error": "not found"}, 404)


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    load_old_runs()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{a.port}/"
    print("household sim:", url, flush=True)
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for r in RUNS_BY_ID.values():
            if r.proc and r.proc.poll() is None:
                r.proc.terminate()


if __name__ == "__main__":
    main()
