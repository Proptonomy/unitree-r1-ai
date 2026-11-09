"""The dynamic G1 simulator in the Vision Pro through Safari: nothing to install, no App Store, no signing. Simulation only.

    sim/household/.venv/bin/python avp/mac/xr_server.py [--port 5450] [--record out/take]

Open the printed https:// address on the headset (same Wi-Fi), accept the certificate warning once, press Enter VR and
allow hand tracking. The robot stands a metre in front of you facing the way you face, and copies your arms. The Mac can
watch at http://localhost:<port+1>/. WebXR on this headset is VR only, so the room is hidden: this is for driving the sim,
not for recording real tasks (that is AVPCapture).

WebXR's 25 hand joints have the same order as ARKit's first 25; there is no forearm, so the elbow is left to the IK.

With --app the hands come from AVPCapture instead (room visible, the elbow known), the robot is drawn in the person's room in
the app's capture space, and the page on the Mac shows the robot copying the person live.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import numpy as np  # noqa: E402
import stream  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import g1_live  # noqa: E402
import retarget as RT  # noqa: E402
import wire  # noqa: E402

THREE = ROOT / "sim/teleop/app/node_modules/three"
FRAME_HZ = 30
STALE_S = 0.5           # hands older than this are not seen now


def demo_recorder_certs():
    """The demo recorder's self-signed certificate helpers, one certificate for both."""
    spec = importlib.util.spec_from_file_location("demo_recorder_server", ROOT / "tools/demo_recorder/server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.lan_ips, mod.certificate


def to_arkit(joints25: list | None) -> tuple[np.ndarray | None, bool]:
    """WebXR's 25 joints (or null where it lost one) to the 27 Mapper reads. forearmArm stays on the wrist: no forearm."""
    if joints25 is None or len(joints25) != 25 * 7:
        return None, False
    a = np.array(joints25, float).reshape(25, 7)
    if not np.isfinite(a).all():
        return None, False
    out = np.zeros((27, 7))
    out[:25] = a
    out[25:] = a[0]
    return out, True


class Session:
    def __init__(self, record: str | None, rx=None, from_app: bool = False):
        self.rx = rx             # receiver.AvpReceiver: AVPCapture's stream instead of the page's
        self.picture = None
        self.mirror = g1_live.G1Mirror(RT.Geometry(), anchor="head")
        self.mirror.settle()
        self.head: np.ndarray | None = None
        self.hands: dict = {"left": (None, False), "right": (None, False)}
        self.last_input = 0.0
        self.clients: set[WebSocket] = set()
        self.scene = stream.scene(self.mirror.m, self.mirror.d, title="G1")
        self.moving = self.scene.pop("_moving")
        self.resets = 0
        self.seq = 0
        self.file = None
        self.app_take = record if from_app else None     # AVPCapture's stream goes in a take of its own, with the lossless copy
        if record and not from_app:
            Path(record).mkdir(parents=True, exist_ok=True)
            self.file = (Path(record) / "avp.tracks.avp").open("wb")

    def status(self) -> dict:
        r = self.mirror.report() if self.mirror.err else {}
        return {"type": "status", "fell": bool(self.mirror.fell()), "resets": self.resets, "tilt": r.get("max_tilt_deg"),
                "wrist": r.get("wrist_error_m"), "seen": bool(self.head is not None and time.monotonic() - self.last_input < STALE_S),
                "scale": round(self.mirror.map.g.scale, 3)}

    def receive(self, m: dict):
        head = m.get("head")
        if not (isinstance(head, list) and len(head) == 7 and np.isfinite(np.array(head, float)).all()):
            return
        self.head = np.array(head, float)
        self.last_input = time.monotonic()
        self.hands = {s: to_arkit(m.get(s)) for s in ("left", "right")}
        self._record()

    def _record(self):
        if not self.file:
            return
        t = time.monotonic()
        self.seq += 1
        p = wire.encode(wire.HEAD, t, self.head.astype("<f4").tobytes(), source=wire.WEBXR, tracked=1, seq=self.seq)
        self.file.write(len(p).to_bytes(2, "little") + p)
        for i, s in enumerate(("left", "right")):
            j, ok = self.hands[s]
            if j is None:
                j = np.zeros((27, 7))
            self.seq += 1
            payload = (0x7FFFFFF if ok else 0).to_bytes(4, "little") + j.astype("<f4").tobytes()
            p = wire.encode(wire.HAND, t, payload, source=wire.WEBXR, side=i, tracked=int(ok), seq=self.seq)
            self.file.write(len(p).to_bytes(2, "little") + p)

    def tick(self):
        """One 20 ms step, from another thread: the physics takes most of that."""
        m = self.mirror
        if self.rx is not None:
            if self.app_take and self.rx.connected():
                self.rx.start_take(Path(self.app_take))
                self.app_take = None
            # The head's own arrival time, not last_heard: hello and status go on after tracking stops.
            live = self.rx.head_now()
            if live is not None:
                self.head = live
                self.last_input = time.monotonic()
                self.hands = self.rx.hands_now()
                if self.picture is None:
                    self.picture = g1_live.RobotPicture(m)
                    self.picture.place(live)
        if m.fell():
            self.resets += 1
            m.reset()
            return
        fresh = self.head is not None and time.monotonic() - self.last_input < STALE_S
        if self.head is None:
            m.idle_step()
            return
        m.step(self.head, self.hands if fresh else {"left": (None, False), "right": (None, False)})

    async def run(self):
        next_tick = time.perf_counter()
        next_frame = next_status = next_picture = 0.0
        while True:
            await asyncio.to_thread(self.tick)
            next_tick += 0.02
            now = time.perf_counter()
            if now > next_tick + 0.2:      # behind by more than a blink: don't sprint to catch up
                next_tick = now
            if now >= next_picture and self.rx is not None and self.picture is not None:
                next_picture = now + 1.0 / FRAME_HZ
                self.rx.send_robot(self.picture.parents, self.picture.points(), active=any(h[1] for h in self.hands.values()))
            if now >= next_frame and self.clients:
                next_frame = now + 1.0 / FRAME_HZ
                await self.broadcast(stream.frame(self.mirror.m, self.mirror.d, self.moving, self.mirror.t))
            if now >= next_status and self.clients:
                next_status = now + 1.0
                await self.broadcast(self.status())
            await asyncio.sleep(max(0.0, next_tick - time.perf_counter()))

    async def broadcast(self, msg: dict):
        txt = json.dumps(msg)
        for c in list(self.clients):
            try:
                await c.send_text(txt)
            except Exception:  # noqa: BLE001 - a closed page is not our problem
                self.clients.discard(c)


def make_app(session: Session) -> FastAPI:
    app = FastAPI()
    page = (HERE / "web/xr.html").read_text()
    # three.js from the teleop app's install when it is there (works offline), else a pinned CDN copy
    three = "/three/build/three.module.js" if THREE.exists() else "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js"
    addons = "/three/examples/jsm/" if THREE.exists() else "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
    page = page.replace("__THREE__", three).replace("__ADDONS__", addons)

    @app.get("/")
    def index():
        return HTMLResponse(page)

    if THREE.exists():
        app.mount("/three", StaticFiles(directory=THREE), name="three")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        await sock.send_text(json.dumps(session.scene))
        session.clients.add(sock)
        try:
            while True:
                try:
                    m = json.loads(await sock.receive_text())
                except json.JSONDecodeError:
                    continue
                if isinstance(m, dict) and m.get("type") == "pose" and session.rx is None:
                    session.receive(m)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            session.clients.discard(sock)

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5450)
    ap.add_argument("--record", help="save the hands and head from the page in this folder")
    ap.add_argument("--app", action="store_true", help="take the hands from AVPCapture, not the page")
    ap.add_argument("--app-port", type=int, default=5444)
    args = ap.parse_args()
    lan_ips, certificate = demo_recorder_certs()
    ips = lan_ips()
    cert, key = certificate(ips)
    print("Vision Pro: " + "  ".join(f"https://{ip}:{args.port}/" for ip in ips if not ip.startswith("169.254")), flush=True)
    print(f"This Mac:   http://localhost:{args.port + 1}/", flush=True)
    session = Session(args.record, from_app=args.app)
    app = make_app(session)
    common = {"log_level": "warning", "ws_max_size": 2 * 1024 * 1024}
    tls = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=args.port, ssl_certfile=str(cert), ssl_keyfile=str(key), **common))
    local = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port + 1, **common))

    async def serve():
        if args.app:
            from receiver import AvpReceiver
            session.rx = await AvpReceiver(args.app_port).start()
            print(f"AVPCapture: UDP {session.rx.port}", flush=True)
        try:
            await asyncio.gather(tls.serve(), local.serve(), session.run())
        finally:
            if session.rx is not None:
                session.rx.close()       # closes a take in progress, and tells the headset
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
