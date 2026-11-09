"""The dynamic G1 simulator in the Vision Pro through Safari: nothing to install, no App Store, no signing. Simulation only.

    sim/household/.venv/bin/python avp/mac/xr_server.py [--port 5450] [--record out/take]

Open the printed https:// address on the headset (same Wi-Fi), accept the certificate warning once, press Enter VR and
allow hand tracking. The robot stands a metre in front of you facing the way you face, and copies your arms. The Mac can
watch at http://localhost:<port+1>/. WebXR on this headset is VR only, so the room is hidden: this is for driving the sim,
not for recording real tasks (that is AVPCapture).

The page talks over a WebSocket. Safari on Apple's devices has refused wss:// to a self-signed certificate even after the
warning was accepted, so if the socket doesn't open the page goes on over plain requests to the same address: /scene,
/events, /pose. No poses for NEW_PERSON_S and then some again means the headset changed hands: the robot starts over.

WebXR's 25 hand joints have the same order as ARKit's first 25; there is no forearm, so the elbow is left to the IK.

With --app the hands come from AVPCapture instead (room visible, the elbow known), the robot is drawn in the person's room in
the app's capture space, and the page on the Mac shows the robot copying the person live.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import gzip
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import numpy as np  # noqa: E402
import stream  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import g1_live  # noqa: E402
import retarget as RT  # noqa: E402
import wire  # noqa: E402

THREE = ROOT / "sim/teleop/app/node_modules/three"
FRAME_HZ = 30
HOUSE_FRAME_HZ = 20     # a house's frame is 8 KB, with cloth and props: 1.3 Mb/s for each page, on a hotel's 5
STALE_S = 0.5           # hands older than this are not seen now
NEW_PERSON_S = 3.0      # no poses for this long: the headset came off
EVENT_BACKLOG = 3       # frames a page may fall behind before it loses the oldest: old pictures of a robot are worth nothing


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


def headset_addresses(ips: list[str]) -> list[str]:
    """Addresses a headset could reach: no link-local ones, none of Apple's container network (192.168.64.x), no Tailscale."""
    def usable(ip: str) -> bool:
        a, b, *_ = (int(x) for x in ip.split("."))
        return not ((a, b) == (169, 254) or ip.startswith("192.168.64.") or (a == 100 and 64 <= b <= 127))
    return [ip for ip in ips if usable(ip)]


class EventClient:
    """A page on /events instead of a socket. A slow reader loses old frames, not time."""

    def __init__(self):
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=EVENT_BACKLOG)

    async def send_text(self, txt: str):
        if self.queue.full():
            self.queue.get_nowait()
        self.queue.put_nowait(txt)


class SocketClient(EventClient):
    """A page on the socket. It sends from its own task: waiting for a slow connection stopped the whole simulation (a hotel's uplink, 6 s)."""

    def __init__(self, sock: WebSocket):
        super().__init__()
        self.task = asyncio.create_task(self._pump(sock))

    async def _pump(self, sock: WebSocket):
        try:
            while True:
                await sock.send_text(await self.queue.get())
        except Exception:  # noqa: BLE001 - a closed page: the handler sees it too
            pass


class Session:
    def __init__(self, record: str | None, rx=None, from_app: bool = False, in_house: bool = False, walk: bool | None = None):
        self.rx = rx             # receiver.AvpReceiver: AVPCapture's stream instead of the page's
        self.picture = None
        geometry = RT.Geometry()
        if in_house:     # one to one: at the robot's own scale a person's hand at their waist leaves its hand 25 cm above a bed
            geometry = RT.Geometry(human_arm_m=geometry.robot_arm_m)
        self.mirror = g1_live.G1Mirror(geometry, anchor="head", in_house=in_house, five_fingers=True,
                                       walk=(in_house and not from_app) if walk is None else walk)
        self.mirror.settle(3.0 if in_house else 1.0)     # the sheet takes its time to drape
        self.stations = {}
        self.station = self.wanted = None
        if in_house:
            import house
            self.stations, self.station = house.STATIONS, house.FIRST
        self.head: np.ndarray | None = None
        self.hands: dict = {"left": (None, False), "right": (None, False)}
        self.last_input = 0.0
        self.clients: set[EventClient] = set()
        pelvis = self.mirror.r.pelvis
        robot = {b for b in range(self.mirror.m.nbody) if self.mirror.m.body_rootid[b] == pelvis}
        self.scene = stream.scene(self.mirror.m, self.mirror.d, title="G1", fine=robot)
        self.scene_gz: bytes | None = None
        self.moving = self.scene.pop("_moving")
        self.scene["origin"] = self.origin()
        self.resets = 0
        self.poses = deque(maxlen=200)      # when they arrived: the rate reaching us
        self.headset: dict = {}             # what the page in the headset says it's getting
        self.people = 0
        self.away = False
        self.seq = 0
        self.file = None
        self.app_take = record if from_app else None     # AVPCapture's stream goes in a take of its own, with the lossless copy
        if record and not from_app:
            Path(record).mkdir(parents=True, exist_ok=True)
            self.file = (Path(record) / "avp.tracks.avp").open("wb")

    def pose_hz(self) -> float:
        now = time.monotonic()
        recent = [t for t in self.poses if now - t < 2.0]
        return round(len(recent) / 2.0, 1)

    def page_frame(self) -> dict:
        """One frame for every page, with where the person's head and hands are: everyone watching sees what they see."""
        f = stream.frame(self.mirror.m, self.mirror.d, self.moving, self.mirror.t)
        if self.head is not None and time.monotonic() - self.last_input < STALE_S:
            f["h"] = np.round(self.head, 3).tolist()
            f["d"] = [np.round(j[:25, :3], 3).ravel().tolist() for j, ok in self.hands.values() if ok and j is not None]
        return f

    def origin(self) -> dict:
        """Where the page should put the viewer: the robot's feet 1.1 m ahead of them, facing the way they face."""
        x, y, yaw = self.mirror.home
        s = self.stations.get(self.station)
        return {"x": x, "y": y, "yaw": yaw, "camera": s.camera if s else 1, "station": self.station, "what": s.what if s else "",
                "stations": list(self.stations)}

    def status(self) -> dict:
        r = self.mirror.report() if self.mirror.err else {}
        return {"type": "status", "fell": bool(self.mirror.fell()), "resets": self.resets, "tilt": r.get("max_tilt_deg"),
                "wrist": r.get("wrist_error_m"), "seen": bool(self.head is not None and time.monotonic() - self.last_input < STALE_S),
                "people": self.people, "pages": len(self.clients), "origin": self.origin(), "pose_hz": self.pose_hz(), "headset": self.headset,
                "holding": self.mirror.hands.holding if self.mirror.hands else None, "crouch_m": round(g1_live.STAND_HEIGHT - self.mirror.height, 3),
                "scale": round(self.mirror.map.g.scale, 3), "walking": bool(self.mirror.walker and self.mirror.walker.walking)}

    def receive(self, m: dict):
        """A pose from the page. Anything malformed is dropped: this listens on the network."""
        try:
            head = np.array(m.get("head"), float)
            hands = {s: to_arkit(m.get(s)) for s in ("left", "right")}
        except (TypeError, ValueError):
            return
        if head.shape != (7,) or not np.isfinite(head).all():
            return
        self.head = head
        self.last_input = time.monotonic()
        self.poses.append(self.last_input)
        self.hands = hands
        if isinstance(m.get("stats"), dict):
            self.headset = m["stats"]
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
        if self.wanted:
            s, self.wanted = self.stations[self.wanted], None
            m.go_to((s.x, s.y, s.yaw))
            return
        fresh = self.head is not None and time.monotonic() - self.last_input < STALE_S
        if self.head is not None and time.monotonic() - self.last_input > NEW_PERSON_S:
            self.away = True
        elif fresh and self.away:
            self.away = False
            self.people += 1
            self.picture = None      # placed again where this person stands
            m.new_person()
            print(f"Headset back on: the robot starts over (person {self.people + 1})", flush=True)
            return
        if m.fell():
            self.resets += 1
            print(f"The robot fell and was stood up again ({self.resets})", flush=True)
            m.reset()
            return
        if self.head is None:
            m.idle_step()
            return
        m.step(self.head, self.hands if fresh else {"left": (None, False), "right": (None, False)})

    async def run(self):
        next_tick = time.perf_counter()
        next_frame = next_status = next_picture = 0.0
        while True:
            try:
                await asyncio.to_thread(self.tick)
            except Exception:  # noqa: BLE001 - one bad tick must not end a demo: stand the robot up and carry on
                traceback.print_exc()
                self.mirror.reset()
            next_tick += 0.02
            now = time.perf_counter()
            if now > next_tick + 0.2:      # behind by more than a blink: don't sprint to catch up
                next_tick = now
            if now >= next_picture and self.rx is not None and self.picture is not None:
                next_picture = now + 1.0 / FRAME_HZ
                self.rx.send_robot(self.picture.parents, self.picture.points(), active=any(h[1] for h in self.hands.values()))
            if now >= next_frame and self.clients:
                next_frame = now + 1.0 / (HOUSE_FRAME_HZ if self.stations else FRAME_HZ)
                await self.broadcast(self.page_frame())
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

    @app.post("/station/{name}")
    def station(name: str):
        if name not in session.stations:
            return Response(status_code=404)
        session.station = session.wanted = name
        return Response(status_code=204)

    @app.get("/status")
    def status():
        return JSONResponse(session.status())

    # The same three things as the socket, for a browser that won't open it.
    @app.get("/scene")
    def scene(request: Request):
        text = json.dumps(session.scene)
        if "gzip" not in request.headers.get("accept-encoding", ""):
            return Response(text, media_type="application/json")
        if session.scene_gz is None:     # half the size, for a slow connection; it never changes
            session.scene_gz = gzip.compress(text.encode(), 6)
        return Response(session.scene_gz, media_type="application/json", headers={"Content-Encoding": "gzip"})

    @app.get("/events")
    async def events():
        client = EventClient()
        session.clients.add(client)

        async def lines():
            try:
                while True:
                    yield f"data: {await client.queue.get()}\n\n"
            finally:
                session.clients.discard(client)
        return StreamingResponse(lines(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    @app.post("/pose")
    async def pose(request: Request):
        try:
            m = json.loads(await request.body())
        except ValueError:
            return Response(status_code=400)
        if isinstance(m, dict) and session.rx is None:
            session.receive(m)
        return Response(status_code=204)

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        await sock.send_text(json.dumps(session.scene))
        client = SocketClient(sock)
        session.clients.add(client)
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
            session.clients.discard(client)
            client.task.cancel()

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5450)
    ap.add_argument("--record", help="save the hands and head from the page in this folder")
    ap.add_argument("--app", action="store_true", help="take the hands from AVPCapture, not the page")
    ap.add_argument("--app-port", type=int, default=5444)
    ap.add_argument("--house", action="store_true", help="in the apartment, with things to clean: the bed, the kitchen, the stairs (avp/mac/house.py)")
    ap.add_argument("--walk", action=argparse.BooleanOptionalAction, default=None,
                    help="the robot walks where you walk (avp/mac/walk.py). On in the house, off on the empty floor and with --app; --no-walk keeps it at its station")
    args = ap.parse_args()
    if args.app and args.walk:
        ap.error("--walk is for the page: AVPCapture's robot is placed by the person's heading, and walk.py's target isn't")
    lan_ips, certificate = demo_recorder_certs()
    ips = lan_ips()
    # The same certificate on every network, so a headset accepts it once and a bookmark on the .local name keeps working.
    cert, key = certificate([])
    host = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    addresses = [f"https://{host}.local:{args.port}/"] if host else []
    addresses += [f"https://{ip}:{args.port}/" for ip in headset_addresses(ips)]
    print("Vision Pro: " + ("   or   ".join(addresses) if len(addresses) > 1 else "no network: join the same Wi-Fi as the headset"), flush=True)
    print(f"This Mac:   http://localhost:{args.port + 1}/", flush=True)
    session = Session(args.record, from_app=args.app, in_house=args.house, walk=args.walk)
    app = make_app(session)
    common = {"log_level": "warning", "ws_max_size": 2 * 1024 * 1024, "timeout_graceful_shutdown": 1}     # /events never ends by itself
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
