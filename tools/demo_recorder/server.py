"""Record human demonstrations (pillowcase and duvet cover on/off) from several cameras at once: this Mac's camera
and up to a few phones, each recording full-quality video on the device and running hand + body pose (MediaPipe) on
it, started and stopped together from the Mac.

    uv run python tools/demo_recorder/server.py [--port 5443] [--data sim/household/data/human_demos]

Open http://localhost:5442/ on the Mac (the controller, which can also be a camera); phones scan the QR code it shows
(https://<this Mac's LAN address>:5443/cam, same Wi-Fi). The page is HTTPS with a self-signed certificate because
phones only give a camera to secure pages: accept the warning once per phone.

Each take is a folder <data>/<date>/<take>/ with meta.json (task, start state, outcome, note, cameras) and per
camera <cam>.mp4|.webm (uploaded in 1 s pieces while recording, so a page that dies keeps what it sent),
<cam>.pose.jsonl (one row per processed frame: server time in ms, both hands' 21 landmarks, the body's 33) and
<cam>.json (device, resolution, codec, recording start/stop in server time, clock offset). All devices share the
server's clock (ping-measured offsets), so the cameras line up to a few ms; a clap at the start of a take checks it.

A Vision Pro running AVPCapture (avp/README.md) joins too: it finds this server by Bonjour, and Record starts and stops
it with the cameras. Its hands and head go in the take folder as avp.tracks.avp, avp.sync.jsonl (the clock) and avp.json.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import re
import socket
import subprocess
import time
from pathlib import Path

import sys

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "avp" / "mac"))
import take_report  # noqa: E402
from receiver import DEFAULT_PORT as AVP_PORT, AvpReceiver  # noqa: E402
CERTS = Path.home() / ".cache" / "r1ai" / "demo_recorder"
TASKS = {
    "case_on": "put the pillowcase on (case flat on the bed beside the pillow)",
    "case_on_started": "finish putting the pillowcase on (pillow end already in)",
    "case_off": "take the pillowcase off",
    "cover_on": "put the duvet cover on",
    "cover_off": "take the duvet cover off",
    "other": "something else (say what in the note)",
}
SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def now_ms() -> float:
    return time.time() * 1000.0


def lan_ips() -> list[str]:
    ips = set()
    for iface in ("en0", "en1", "en2", "bridge100"):
        r = subprocess.run(["ipconfig", "getifaddr", iface], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            ips.add(r.stdout.strip())
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ipaddress.ip_address(ip).is_loopback)


def certificate(ips: list[str]) -> tuple[Path, Path]:
    """A self-signed certificate for localhost, this Mac's .local name and its LAN addresses (made again when the
    addresses change: a phone checks the address it connects to)."""
    CERTS.mkdir(parents=True, exist_ok=True)
    cert, key, names = CERTS / "cert.pem", CERTS / "key.pem", CERTS / "names.json"
    host = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    want = sorted({"localhost", "127.0.0.1", *ips, *([f"{host}.local"] if host else [])})
    if cert.exists() and key.exists() and names.exists() and set(want) <= set(json.loads(names.read_text())):
        return cert, key
    san = ",".join(("IP:" if re.fullmatch(r"[\d.]+", n) else "DNS:") + n for n in want)
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825", "-keyout", str(key),
                    "-out", str(cert), "-subj", "/CN=R1 demo recorder", "-addext", f"subjectAltName={san}"],
                   check=True, capture_output=True)
    names.write_text(json.dumps(want))
    return cert, key


class Hub:
    def __init__(self, data: Path, port: int):
        self.data, self.port = data, port
        self.clients: dict[str, dict] = {}       # id -> {ws, kind, name, role}
        self.take: dict | None = None            # the running take
        self.parts: dict[tuple[str, str], int] = {}   # (take, cam) -> next expected piece
        self.n = 0
        self.avp: AvpReceiver | None = None      # the Vision Pro, if one is around

    def avp_state(self) -> dict:
        a = self.avp
        if a is None or not a.connected():
            return {"type": "avp", "connected": False}
        st = a.status
        return {"type": "avp", "connected": True, "source": a.source or a.hello.get("source"), "hand_hz": st.get("hand_hz", 0),
                "head_hz": st.get("head_hz", 0), "space_open": st.get("space_open", False),
                "recording": st.get("recording", False), "packets": a.take_packets,
                "rtt_ms": None if a.best_rtt == float("inf") else round(a.best_rtt, 1),
                "left_seen": st.get("left_seen"), "right_seen": st.get("right_seen"),
                "out_of_step": not a.headset_agrees()}     # asked to record or stop, and hasn't said it did

    def take_dir(self, take: str) -> Path:
        take = SAFE.sub("_", take)
        for d in self.data.glob(f"*/{take}"):
            return d
        raise HTTPException(404, f"no take {take}")

    def roster(self) -> dict:
        return {"type": "roster", "clients": [{"id": i, **{k: c.get(k) for k in ("kind", "name", "role")}}
                                             for i, c in self.clients.items()], "take": self.take}

    async def send(self, msg: dict, kind: str | None = None, skip: str | None = None):
        txt = json.dumps(msg)
        for i, c in list(self.clients.items()):
            if i != skip and (kind is None or c["kind"] == kind):
                try:
                    await c["ws"].send_text(txt)
                except Exception:
                    pass

    def start(self, task: str, note: str) -> dict:
        task = task if task in TASKS else "other"
        day = time.strftime("%Y%m%d")
        take = time.strftime("%H%M%S") + "-" + task
        d = self.data / day / take
        d.mkdir(parents=True, exist_ok=True)
        cams = [{"id": i, "name": c.get("name"), "role": c.get("role")} for i, c in self.clients.items()
                if c["kind"] == "cam"]
        at = now_ms() + 1500                     # every device starts at this server time
        meta = {"take": take, "task": task, "task_text": TASKS[task], "start_state": note, "start_at_ms": at,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cameras": cams, "outcome": None, "note": ""}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        self.take = {"take": take, "at": at, "task": task}
        if self.avp and self.avp.connected():              # a take without a headset gets no empty headset files
            self.avp.start_take(d, name=f"{day}-{take}")   # it needn't wait for `at`: the cameras' start is inside its take
        return {"type": "start", "take": take, "at": at, "task": task}

    def stop(self) -> dict:
        if not self.take:       # nothing running here: still stop any camera that is recording (one that missed a stop)
            return {"type": "stop", "take": None, "at": now_ms() + 300}
        at = now_ms() + 300
        d = self.take_dir(self.take["take"])
        meta = json.loads((d / "meta.json").read_text())
        meta["stop_at_ms"] = at
        meta["duration_s"] = round((at - meta["start_at_ms"]) / 1000, 2)
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        msg = {"type": "stop", "take": self.take["take"], "at": at}
        self.take = None
        # not `connected()`: a headset lost mid-take still has a file to close and keep
        if self.avp and (avp := self.avp.stop_take()):
            meta["avp"] = {k: avp[k] for k in ("source", "seconds", "rates_hz", "lost_packets")}
            meta["avp"]["headset_recording_confirmed"] = avp.get("headset_recording_confirmed")
            if (d / "avp.tracks.avp").exists():
                rep = take_report.report(d / "avp.tracks.avp")
                meta["avp"]["report"] = {k: rep[k] for k in ("verdict", "fails", "warnings")}
            (d / "meta.json").write_text(json.dumps(meta, indent=1))
        return msg

    def takes(self, limit: int = 30) -> list[dict]:
        out = []
        for m in sorted(self.data.glob("*/*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            meta = json.loads(m.read_text())
            files = {p.name: p.stat().st_size for p in sorted(m.parent.iterdir()) if p.name != "meta.json"}
            out.append({**meta, "dir": str(m.parent.relative_to(REPO) if m.parent.is_relative_to(REPO) else m.parent),
                        "files": files})
        return out


def make_app(hub: Hub) -> FastAPI:
    app = FastAPI(title="R1 demo recorder")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    @app.get("/")
    def controller():
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/cam")
    def cam():
        return FileResponse(HERE / "static" / "cam.html")

    @app.get("/api/info")
    def info():
        ips = lan_ips()
        return {"cam_urls": [f"https://{ip}:{hub.port}/cam" for ip in ips], "tasks": TASKS, "data": str(hub.data),
                "take": hub.take}

    @app.get("/api/takes")
    def takes():
        return hub.takes()

    @app.post("/api/take/{take}/piece")
    async def piece(take: str, cam: str, seq: int, ext: str, request: Request):
        """One piece of a camera's video, in order (MediaRecorder's 1 s slices concatenate into a valid file)."""
        d, cam, ext = hub.take_dir(take), SAFE.sub("_", cam), SAFE.sub("", ext)[:5]
        if ext not in ("mp4", "webm"):
            raise HTTPException(400, "ext: mp4 or webm")
        want = hub.parts.get((take, cam))
        if want is None:        # a server restart mid-take: carry on from the piece the camera is at
            want = seq if (d / f"{cam}.{ext}").exists() else 0
        body = await request.body()
        if seq < want:
            return {"ok": True, "dup": True, "next": want}
        if seq > want:
            return JSONResponse({"ok": False, "next": want}, status_code=409)
        with open(d / f"{cam}.{ext}", "ab" if seq else "wb") as f:
            f.write(body)
        hub.parts[(take, cam)] = want + 1
        return {"ok": True, "next": want + 1}

    @app.post("/api/take/{take}/file")
    async def file(take: str, cam: str, name: str, request: Request, append: int = 0):
        """A camera's pose rows (appended in batches while it records) or its details (at the end)."""
        d, cam, name = hub.take_dir(take), SAFE.sub("_", cam), SAFE.sub("_", name)
        if name not in ("pose.jsonl", "json"):
            raise HTTPException(400, "name: pose.jsonl or json")
        with open(d / f"{cam}.{name}", "ab" if append and name == "pose.jsonl" else "wb") as f:
            f.write(await request.body())
        return {"ok": True}

    @app.post("/api/take/{take}/meta")
    async def meta(take: str, request: Request):
        d = hub.take_dir(take)
        m = json.loads((d / "meta.json").read_text())
        upd = await request.json()
        for k in ("outcome", "note", "start_state"):
            if k in upd:
                m[k] = str(upd[k])[:2000] if upd[k] is not None else None
        (d / "meta.json").write_text(json.dumps(m, indent=1))
        return m

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        hub.n += 1
        cid = f"c{hub.n}"
        hub.clients[cid] = {"ws": sock, "kind": "ctl", "name": cid, "role": None}
        await sock.send_text(json.dumps({"type": "welcome", "id": cid, "take": hub.take}))
        try:
            while True:
                m = json.loads(await sock.receive_text())
                t = m.get("type")
                if t == "ping":
                    await sock.send_text(json.dumps({"type": "pong", "t0": m.get("t0"), "ts": now_ms()}))
                elif t == "hello":
                    c = hub.clients[cid]
                    c["kind"] = "cam" if m.get("kind") == "cam" else "ctl"
                    c["name"] = SAFE.sub("_", str(m.get("name") or cid))[:24]
                    c["role"] = str(m.get("role") or "")[:24]
                    await hub.send(hub.roster())
                elif t in ("preview", "status"):
                    await hub.send({**m, "id": cid, "name": hub.clients[cid]["name"],
                                    "role": hub.clients[cid]["role"]}, kind="ctl", skip=cid)
                elif t == "start" and not hub.take:
                    await hub.send(hub.start(str(m.get("task")), str(m.get("note") or "")[:500]))
                    await hub.send(hub.roster())
                elif t == "stop":
                    await hub.send(hub.stop())
                    await hub.send(hub.roster())
        except (WebSocketDisconnect, RuntimeError, json.JSONDecodeError):
            pass
        finally:
            hub.clients.pop(cid, None)
            await hub.send(hub.roster())

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5443)
    ap.add_argument("--data", default=str(REPO / "sim" / "household" / "data" / "human_demos"))
    ap.add_argument("--avp-port", type=int, default=AVP_PORT, help="UDP port for the Vision Pro, 0 for none")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    data.mkdir(parents=True, exist_ok=True)
    ips = lan_ips()
    cert, key = certificate(ips)
    print(f"controller: http://localhost:{a.port - 1}/   phones: " + "  ".join(f"https://{ip}:{a.port}/cam" for ip in ips),
          flush=True)
    # phones need HTTPS for their camera; the Mac's own page also gets plain HTTP on localhost (a secure context too),
    # so it opens without a certificate warning. Both serve the same hub.
    hub = Hub(data, a.port)
    app = make_app(hub)
    common = {"log_level": "warning", "ws_max_size": 8 * 1024 * 1024}
    tls = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=a.port, ssl_certfile=str(cert), ssl_keyfile=str(key),
                                        **common))
    local = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port - 1, **common))

    async def avp_status():
        hub.avp = await AvpReceiver(a.avp_port).start()
        print(f"Vision Pro: UDP {hub.avp.port}, found by Bonjour (AVPCapture on the same Wi-Fi)", flush=True)
        while True:
            await asyncio.sleep(1.0)
            await hub.send(hub.avp_state(), kind="ctl")

    async def serve():
        extra = [avp_status()] if a.avp_port else []
        await asyncio.gather(tls.serve(), local.serve(), *extra)
    asyncio.run(serve())


if __name__ == "__main__":
    main()
