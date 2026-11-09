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

--world <id> plays a package from ~/.cache/r1ai/avp_worlds/<id>/ (avp/worlds/FORMAT.md), and the page's menu switches world, robot, room and task without a restart. A laptop's
browser plays it with keyboard and mouse, no headset, through the same /pose. Worlds from real plans are private: xr_worlds.Gate keeps them off any tunnel.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass
import importlib.util
import base64
import gzip
import json
import os
import socket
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
import xr_tasks as XT  # noqa: E402
import xr_worlds as XW  # noqa: E402

THREE = ROOT / "sim/teleop/app/node_modules/three"
FRAME_HZ = 30
HOUSE_FRAME_HZ = 20     # a house's frame was 8 KB of JSON; in 16 bits it's 2 or 3
FRAME_LEVELS = (20, 15, 10, 6, 4, 2)    # pictures a second a page can be turned down to, as its connection allows
START_LEVEL = 3                         # a new page starts here and climbs if it can: 20 a second for the seconds it takes to notice is 200 KB queued on a slow line
LAG_HIGH, LAG_LOW = 0.25, 0.08          # s a page's frames have been queueing on the way: turn down above one, up below the other
SEND_BUFFER = 64 * 1024                 # bytes the kernel may hold for a slow page: at 10 KB/s, more is seconds of old pictures that nothing can take back
TUNNEL_CHECK_S = 5.0
STALE_S = 0.5           # hands older than this are not seen now
NEW_PERSON_S = 3.0      # no poses for this long: the headset came off
YIELDING_ARMS = True    # g1_live.G1Mirror.step: hands held out at a table 13 cm away levered the robot over at 55 degrees in 3 s
ATTEMPT_GONE_S = 15.0   # no poses for this long in the middle of a task: they've gone. It goes on timing meanwhile
DESKTOP_GONE_S = 60.0   # a laptop's page: nobody takes a headset off
LOAD_GRACE_S = 45.0     # a page taking in a new world can't send poses meanwhile, and that isn't someone leaving. Until a pose says it has the new scene, or this long
EVENT_BACKLOG = 2       # frames a page may fall behind before it loses the oldest: old pictures of a robot are worth nothing


def demo_recorder_certs():
    """The demo recorder's self-signed certificate helpers, one certificate for both."""
    spec = importlib.util.spec_from_file_location("demo_recorder_server", ROOT / "tools/demo_recorder/server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.lan_ips, mod.certificate


def to_arkit(joints25: list | str | None) -> tuple[np.ndarray | None, bool]:
    """WebXR's 25 joints (or null where it lost one) to the 27 Mapper reads. forearmArm stays on the wrist: no forearm. Either a list of numbers,
    or base64 of 16-bit numbers: millimetres and quaternions over 32767, what a page sends, at 40 % of the size."""
    if joints25 is None:
        return None, False
    if isinstance(joints25, str):
        try:
            raw = np.frombuffer(base64.b64decode(joints25, validate=True), "<i2")
        except ValueError:
            return None, False
        if len(raw) != 25 * 7:
            return None, False
        a = raw.reshape(25, 7).astype(float)
        a[:, :3] /= 1000.0
        a[:, 3:] /= 32767.0
    else:
        if len(joints25) != 25 * 7:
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
    """A page on /events instead of a socket. A slow reader loses old frames, not time, and gets fewer of them: a frame carries when it left, the page sends that back, and the
    time that took says what this connection can carry. Everything else it's sent (scene, status, task) gets there, in order."""
    count = 0

    def __init__(self, tunnel: bool = False):
        EventClient.count += 1
        self.id = EventClient.count
        self.tunnel = tunnel
        self.frames: deque[str] = deque(maxlen=EVENT_BACKLOG)
        self.control: deque[str] = deque()
        self.wake = asyncio.Event()
        self.level = START_LEVEL
        self.too_much = -1      # the level found to be more than this line carries
        self.retry_at = 0.0
        self.wait = 10.0
        self.next_frame = 0.0
        self.lag = None
        self.acked = 0.0
        self.calm_since = 0.0
        self.sent = self.dropped = self.sent_bytes = 0
        self.next_adjust = 0.0

    async def send_text(self, txt: str):
        self.control.append(txt)
        self.wake.set()

    def send_frame(self, txt: str, now: float, base_hz: float):
        if len(self.frames) == self.frames.maxlen:
            self.dropped += 1
            self.turn_down(now)
        self.frames.append(txt)
        self.sent += 1
        self.sent_bytes += len(txt)
        self.next_frame = now + 1.0 / min(base_hz, FRAME_LEVELS[self.level])
        self.wake.set()

    async def get(self) -> str:
        while True:
            if self.control:
                return self.control.popleft()
            if self.frames:
                return self.frames.popleft()
            self.wake.clear()
            await self.wake.wait()

    def turn_down(self, now: float):
        if now >= self.next_adjust and self.level < len(FRAME_LEVELS) - 1:
            # The rate that was too much isn't tried again for a while, and for longer each time: every try leaves a second of old pictures on a slow line.
            if self.level >= self.too_much or now >= self.retry_at:
                self.too_much = self.level
                self.retry_at = now + self.wait
                self.wait = min(60.0, self.wait * 1.5)
            self.level += 1
            self.next_adjust = now + 0.7
            self.calm_since = now

    def ack(self, queued: float, now: float):
        """queued: how long this page's frames have been waiting on the way, by its own clock: arrival less sent, above the least that has ever been. An acknowledgement's own journey doesn't
        count: on a slow line it queues behind the poses going up, and read as a slow way down it turned the pictures down for nothing."""
        self.lag = max(0.0, queued)
        self.acked = now
        if self.lag > LAG_HIGH:
            self.turn_down(now)
            self.calm_since = now
        elif self.lag < LAG_LOW and self.level and now - self.calm_since > 1.0 and now >= self.next_adjust and (self.level - 1 > self.too_much or now >= self.retry_at):
            self.level -= 1
            self.next_adjust = now + 1.0
            self.calm_since = now

    def watch(self, now: float):
        """No acknowledgement at all for a while, from a page that has been sending them: nothing is getting through."""
        if self.acked and now - self.acked > 1.5:
            self.turn_down(now)

    def report(self) -> dict:
        return {"id": self.id, "hz": FRAME_LEVELS[self.level], "lag_ms": None if self.lag is None else round(self.lag * 1000), "sent": self.sent, "dropped": self.dropped, "kb": round(self.sent_bytes / 1000)}


class SocketClient(EventClient):
    """A page on the socket. It sends from its own task: waiting for a slow connection stopped the whole simulation (a hotel's uplink, 6 s)."""

    def __init__(self, sock: WebSocket, tunnel: bool = False):
        super().__init__(tunnel)
        self.sock = sock
        self.task = asyncio.create_task(self._pump(sock))

    async def _pump(self, sock: WebSocket):
        try:
            while True:
                await sock.send_text(await self.get())
        except Exception:  # noqa: BLE001 - a closed page: the handler sees it too
            pass


@dataclass(frozen=True)
class Spot:
    """A place to stand in a package, as house.Station is in the apartment."""
    x: float
    y: float
    yaw: float
    camera: int
    what: str


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


class ZippedFiles(StaticFiles):
    """The page's scripts, gzipped once: three.js alone is 1.3 MB of a slow connection's first minute."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.zipped: dict[str, bytes] = {}

    async def get_response(self, path: str, scope):
        accept = dict(scope.get("headers") or ()).get(b"accept-encoding", b"")
        if b"gzip" in accept and path.endswith((".js", ".mjs")):
            file = Path(self.directory) / path
            if file.is_file():
                if path not in self.zipped:
                    self.zipped[path] = gzip.compress(file.read_bytes(), 6)
                return Response(self.zipped[path], media_type="text/javascript", headers={"Content-Encoding": "gzip", "Cache-Control": "no-cache"})
        return await super().get_response(path, scope)


class Session:
    """The simulation behind the pages: one world, one robot, perhaps one task, and what they see of it. Everything changes through `want`, picked up at the next tick."""

    def __init__(self, record: str | None, rx=None, from_app: bool = False, in_house: bool = False, walk: bool | None = None, world: str | None = None, robot: str = "g1",
                 worlds: dict | None = None, recordings: Path | None = None, gate: XW.Gate | None = None):
        self.rx = rx             # receiver.AvpReceiver: AVPCapture's stream instead of the page's
        self.picture = None
        self.from_app = from_app
        self.walk_setting = walk
        self.worlds = worlds if worlds is not None else XW.catalog()
        self.recordings = Path(recordings) if recordings else XT.RECORDINGS
        self.gate = gate or XW.Gate(())
        self.world = self.worlds[world or (XW.APARTMENT if in_house else XW.FLOOR)]
        self.robot = robot
        self.gate.private = self.world.private
        self.head: np.ndarray | None = None
        self.hands: dict = {"left": (None, False), "right": (None, False)}
        self.who = "person"
        self.source_client = None
        self.last_input = 0.0
        self.clients: set[EventClient] = set()
        self.layers: dict[str, XW.Layer] = {}       # by key: every layer a page might still ask for
        self.epoch = 0
        self.resets = 0
        self.poses = deque(maxlen=200)      # when they arrived: the rate reaching us
        self.tick_times: deque[float] = deque(maxlen=500)
        self.grace_until = 0.0
        self.pose_from = None
        self.pose_base = 0.0
        self.pose_queue = 0.0
        self.headset: dict = {}             # what the page in the headset says it's getting
        self.people = 0
        self.away = False
        self.seq = 0
        self.file = None
        self.stations: dict = {}
        self.station = self.wanted = None
        self.want: dict = {}
        self.run_task: XT.TaskRun | None = None
        self.task: dict | None = None
        self.tasks: dict = {}
        self.stage_dirty = False
        self.loading = ""
        self.last_error = ""
        self.last_result: dict | None = None
        self.app_take = record if from_app else None     # AVPCapture's stream goes in a take of its own, with the lossless copy
        if record and not from_app:
            Path(record).mkdir(parents=True, exist_ok=True)
            self.file = (Path(record) / "avp.tracks.avp").open("wb")
        self._enter(self.world, robot, None)
        self.stage_dirty = False
        self.grace_until = 0.0

    # ---- entering a world ----------------------------------------------------------------------------------------------------------------

    def _walks(self, world: XW.World) -> bool:
        return (world.id != XW.FLOOR and not self.from_app) if self.walk_setting is None else bool(self.walk_setting)

    def _mirror_for(self, world: XW.World, robot: str, task: dict | None, seed: int, spawn: str | None = None):
        walk = self._walks(world)
        if world.id == XW.FLOOR:
            mirror = g1_live.G1Mirror(RT.Geometry(), anchor="head", in_house=False, five_fingers=True, walk=walk)
            mirror.settle(1.0)
            return mirror
        if world.id == XW.APARTMENT and robot == "g1" and (task is None or task.get("library")) and not spawn:
            if task is not None:
                return XT.training_scene().TaskMirror({k: v for k, v in task.items() if k != "library"}, seed, walk=walk)
            g = RT.Geometry()
            mirror = g1_live.G1Mirror(RT.Geometry(human_arm_m=g.robot_arm_m), anchor="head", in_house=True, five_fingers=True, walk=walk)     # one to one: at the robot's own scale a person's hand at their waist leaves its hand 25 cm above a bed
            mirror.settle(3.0)      # the sheet takes its time to drape
            return mirror
        return XT.package_mirror(world, robot, task, seed, spawn=spawn, walk=walk)

    def _enter(self, world: XW.World, robot: str, task: dict | None, spawn: str | None = None):
        """Build the mirror for this, and the scene for the pages. Slow (seconds), and in the tick's thread: the pages stay connected and are told what's happening."""
        t0 = time.perf_counter()
        if self.run_task:
            self._end_run("left")
        seed = XT.fresh_seed() if task else 0
        self.mirror = self._mirror_for(world, robot, task, seed, spawn)
        if task:     # with this seed's own target, where it has one: that's what gets scored and shown
            task = {**self.mirror.task, "library": task.get("library")} if isinstance(getattr(self.mirror, "task", None), dict) and self.mirror.task.get("id") == task["id"] else task
        self.world, self.robot, self.task = world, robot, task
        self.mirror.robot_id = robot
        self.mirror.arms_yield = YIELDING_ARMS
        self.gate.private = world.private
        self.tasks = XT.tasks_of(world)
        self._places(world, task, spawn)
        self.picture = None
        self.away = False
        self.run_task = XT.TaskRun(task, self.mirror, world.id, self.recordings, self.who, None, None) if task else None
        self._make_stage()
        self.loading = ""
        self.stage_dirty = True
        self.grace_until = time.monotonic() + LOAD_GRACE_S
        print(f"{world.id} / {robot}" + (f" / {task['id']}" if task else "") + f" ready in {time.perf_counter() - t0:.1f} s", flush=True)

    def _places(self, world: XW.World, task: dict | None, spawn: str | None):
        self.stations, self.station = {}, None
        if task:
            return
        if isinstance(self.mirror, g1_live.G1Mirror) and self.mirror.hands is not None and world.id == XW.APARTMENT and not spawn and type(self.mirror) is g1_live.G1Mirror:
            import house
            self.stations, self.station = dict(house.STATIONS), house.FIRST
            return
        for s in world.doc.get("spawns") or []:
            self.stations[s["id"]] = Spot(float(s["x"]), float(s["y"]), float(s.get("yaw", 0.0)), 1, str(s.get("label", s["id"])))
        self.station = spawn or next(iter(self.stations), None)

    def _layer(self, make, key_name: str) -> XW.Layer:
        layer = make()
        self.layers.setdefault(layer.key, layer)
        return self.layers[layer.key]

    def _robot_layer(self) -> XW.Layer:
        cached = getattr(self, "_robots", {}).get(self.robot)
        if cached is not None:
            return cached
        # From a model that still has its visual meshes: a package's physics has had them taken out. Body names are the same.
        import mujoco
        if self.robot == "r1":
            # avp/native's: its colours for the shell and the fists, and the rods that Unitree's model has in bright red and blue
            sys.path.insert(0, str(ROOT / "avp/native/tools"))
            import robots as native_robots
            m = native_robots.spec("r1").compile()
        else:
            m = g1_live.build_scene(True)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        bodies = {b for b in range(m.nbody) if m.body_rootid[b] == pelvis}
        layer = XW.scene_layer(f"robot-{self.robot}", stream.scene(m, d, title=self.robot, fine=bodies, only=bodies), keep_static=False, srgb=True)
        self.layers[layer.key] = layer
        self._robots = {**getattr(self, "_robots", {}), self.robot: layer}
        return layer

    def _world_layer(self) -> XW.Layer:
        cached = getattr(self, "_world_layers", {}).get(self.world.id)
        if cached is not None:
            return cached
        import mujoco
        layer = None
        if self.world.visual:
            try:
                layer = XW.visual_layer(self.world)
            except Exception as e:  # noqa: BLE001 - a bad or half-written file: draw what the physics has rather than stop the demo
                print(XW.LOUD.format(f"{self.world.id}: its visual.g1h won't load ({e}). Drawing what the physics has instead."), flush=True)
        if layer is None:
            m = self.mirror.m
            d = self.mirror.d
            furnished = self.world.id == XW.APARTMENT and self.task is not None    # a task's physics has no furniture to draw
            if furnished:
                m = g1_live.build_house(True)
                d = mujoco.MjData(m)
                mujoco.mj_forward(m, d)
            statics = {b for b in range(m.nbody) if m.body_weldid[b] == 0}
            sc = stream.scene(m, d, title=self.world.name, only=statics)
            layer = XW.scene_layer(f"world-{self.world.id}", sc, private=self.world.private)
        self.layers[layer.key] = layer
        self._world_layers = {**getattr(self, "_world_layers", {}), self.world.id: layer}
        return layer

    def _make_stage(self):
        """The layers of this scene and the order a frame gives its bodies in."""
        import mujoco
        m, d, r = self.mirror.m, self.mirror.d, self.mirror.r
        name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)  # noqa: E731
        robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == r.pelvis}
        flex_bodies = set()
        for f in range(m.nflex):
            a, n = m.flex_vertadr[f], m.flex_vertnum[f]
            flex_bodies.update(m.flex_vertbodyid[a:a + n].tolist())
        extra = {p["name"] for p in (self.task or {}).get("props", [])} | {"pillow", "sponge", "laundry"}
        loose = {b for b in range(1, m.nbody) if b not in robot_bodies and b not in flex_bodies and (m.body_weldid[b] != 0 or name(b) in extra)}
        props = stream.scene(m, d, title="props", only=loose)
        props_layer = XW.scene_layer(f"props-{self.world.id}", props, private=self.world.private, srgb=True)
        self.layers[props_layer.key] = props_layer
        robot_layer, world_layer = self._robot_layer(), self._world_layer()
        names = [g["body"] for g in robot_layer.doc["geoms"]]
        bodies = list(dict.fromkeys(names)) + [b for b in props["bodies"]]
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
        keep = [(b, i) for b, i in zip(bodies, ids) if i >= 0]
        self.body_names = [b for b, _ in keep]
        self.moving = [i for _, i in keep]
        full = stream.scene(m, d, title="flex", only=set())     # only the cloth: its triangles
        self.stage_layers = [("world", world_layer), ("robot", robot_layer), ("props", props_layer)]
        self.flex = full["flex"]
        self.epoch += 1

    @property
    def scene(self) -> dict:
        """The whole scene as one stream.scene()'s form: what a test wants to look at."""
        geoms, meshes = [], {}
        for kind, layer in self.stage_layers:
            for g in layer.doc["geoms"]:
                geoms.append({**g, "mesh": f"{kind}/{g['mesh']}"} if g.get("mesh") is not None else g)
            meshes.update({f"{kind}/{k}": v for k, v in layer.doc["meshes"].items()})
        return {"type": "scene", "geoms": geoms, "meshes": meshes, "flex": self.flex, "bodies": self.body_names, "origin": self.origin()}

    def manifest(self, you: int | None = None) -> dict:
        """What a page needs to draw this scene: which layers (it fetches those it hasn't got), which bodies, the cloth, where to stand."""
        task = None
        if self.task:
            task = {"id": self.task["id"], "title": self.task["title"], "goals": XT.goals_of(self.task["success"])}
        out = {"type": "scene", "title": self.world.name, "epoch": self.epoch, "world": self.world.id, "robot": self.robot, "private": self.world.private, "stand_in": True,
               "layers": [{"kind": kind, **layer.summary()} for kind, layer in self.stage_layers], "bodies": self.body_names, "flex": self.flex, "origin": self.origin(), "task": task}
        if you is not None:
            out["you"] = you
        return out

    def menu(self, tunnel: bool = False) -> dict:
        """What can be chosen. Through a tunnel a private world isn't even named."""
        worlds = [w.menu() for w in self.worlds.values() if not (tunnel and w.private)]
        return {"type": "menu", "worlds": worlds, "world": self.world.id, "robots": self.robots(), "robot": self.robot, "tasks": [{"id": t["id"], "title": t["title"], "seconds": t["seconds"], "room": t.get("room", "")} for t in self.tasks.values()],
                "task": self.task["id"] if self.task else None, "stations": [{"id": k, "label": getattr(v, "what", k)[:40]} for k, v in self.stations.items()], "station": self.station}

    def robots(self, world: XW.World | None = None) -> list[dict]:
        """Those that can stand in this world: the R1 needs the world's physics built with it, and has no fingers and only five joints in each arm."""
        world = world or self.world
        out = [{"id": "g1", "name": "Unitree G1"}]
        if world.physics("r1"):
            out.append({"id": "r1", "name": "Unitree R1 (no fingers, simpler arms)"})
        return out

    # ---- what the pages are told ------------------------------------------------------------------------------------------------------------

    def pose_hz(self) -> float:
        now = time.monotonic()
        recent = [t for t in self.poses if now - t < 2.0]
        return round(len(recent) / 2.0, 1)

    def page_frame(self, now: float | None = None) -> dict:
        """A frame, as 16-bit numbers: millimetres, and quaternions over 32767. A frame was 8 KB of JSON at 20 a second, 160 KB/s for each page."""
        d = self.mirror.d
        pos = np.clip(np.round(d.xpos[self.moving] * 1000), -32768, 32767)
        quat = np.round(d.xquat[self.moving] * 32767)
        f = {"type": "frame", "e": self.epoch, "t": round(self.mirror.t, 3), "s": round(time.monotonic() if now is None else now, 3), "p": b64(pos.astype("<i2")), "q": b64(quat.astype("<i2")), "u": round(self.pose_queue, 2)}
        m = self.mirror.m
        if m.nflex:
            cloth = {}
            for i in range(m.nflex):
                if m.flex_dim[i] == 2:
                    a, n = m.flex_vertadr[i], m.flex_vertnum[i]
                    import mujoco
                    cloth[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, i)] = b64(np.clip(np.round(d.flexvert_xpos[a:a + n] * 1000), -32768, 32767).astype("<i2"))
            f["f"] = cloth
        return f

    def person_part(self) -> dict:
        """Where the person's head and hands are, for those watching: everyone sees what they see."""
        if self.head is None or time.monotonic() - self.last_input >= STALE_S:
            return {}
        return {"h": np.round(self.head, 3).tolist(), "d": [np.round(j[:25, :3], 3).ravel().tolist() for j, ok in self.hands.values() if ok and j is not None]}

    def origin(self) -> dict:
        """Where the page should put the viewer: the robot's feet 1.1 m ahead of them, facing the way they face."""
        x, y, yaw = self.mirror.home
        s = self.stations.get(self.station)
        return {"x": x, "y": y, "yaw": yaw, "camera": s.camera if s else 1, "station": self.station, "what": (s.what if s else (self.task or {}).get("title", "")), "stations": list(self.stations), "epoch": self.epoch}

    def status(self) -> dict:
        r = self.mirror.report() if self.mirror.err else {}
        m = self.mirror
        return {"type": "status", "fell": bool(m.fell()), "resets": self.resets, "tilt": r.get("max_tilt_deg"),
                "wrist": r.get("wrist_error_m"), "seen": bool(self.head is not None and time.monotonic() - self.last_input < STALE_S),
                "people": self.people, "pages": len(self.clients), "origin": self.origin(), "pose_hz": self.pose_hz(), "headset": self.headset,
                "holding": m.hands.holding if m.hands else None, "crouch_m": round(g1_live.STAND_HEIGHT - m.height, 3),
                "scale": round(m.map.g.scale, 3), "walking": bool(m.walker and m.walker.walking), "world": self.world.id, "robot": self.robot, "who": self.who,
                "loading": self.loading, "error": self.last_error, "task": self.task_snapshot(), "private": self.world.private, "links": [c.report() for c in self.clients],
                "tick_ms": {"p50": round(float(np.percentile(self.tick_times, 50)) * 1000, 1), "p95": round(float(np.percentile(self.tick_times, 95)) * 1000, 1), "max": round(max(self.tick_times) * 1000, 1)} if self.tick_times else None}

    def task_snapshot(self) -> dict | None:
        return self.run_task.snapshot() if self.run_task else None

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
        self.who = "desktop_stand_in" if m.get("who") == "desktop" else "person"
        c = m.get("c")
        if isinstance(c, (int, float)) and c == c:      # the page's clock when it sent this: how long poses are waiting on the way up, told back to it in each frame
            gap = self.last_input - float(c)
            if m.get("id") != self.pose_from:           # every page has a clock of its own
                self.pose_from, self.pose_base = m.get("id"), gap
            self.pose_base = min(self.pose_base + 0.00001, gap)
            self.pose_queue = gap - self.pose_base
        if isinstance(m.get("id"), int):
            self.source_client = m["id"]
        if m.get("e", self.epoch) == self.epoch:     # this page has the scene now: from here on, no poses means it has gone
            self.grace_until = 0.0
        if isinstance(m.get("stats"), dict):
            self.headset = m["stats"]
        if self.mirror.walker is not None:      # a head turned to the panel isn't a person turning: a robot 13 cm from a table swung round into it
            self.mirror.walker.reading = m.get("menu") is True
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

    # ---- choosing -----------------------------------------------------------------------------------------------------------------------------

    def select(self, sel: dict, tunnel: bool = False) -> str | None:
        """A choice from a page: world, robot, task (None to stop), station, again. Why not, or None. Taken up at the next tick."""
        if not isinstance(sel, dict):
            return "not a choice"
        world_id = sel.get("world", self.world.id)
        world = self.worlds.get(world_id) if isinstance(world_id, str) else None
        if world is None:
            return f"no world {world_id!r}"
        if world.private:
            if tunnel:
                return "that world is private: it can't be chosen through a tunnel"
            if world is not self.world:
                why = self.gate.may_load_private()
                if why:
                    print(XW.LOUD.format(why), flush=True)
                    return why
        robot = sel.get("robot")
        if robot is not None and robot not in {r["id"] for r in self.robots(world)}:
            return f"no robot {robot!r} in {world.id}"
        robot = robot or self.robot
        tasks = XT.tasks_of(world) if world is not self.world else self.tasks
        if "task" in sel and sel["task"] is not None and sel["task"] not in tasks:
            return f"no task {sel['task']!r} in {world.id}"
        if "station" in sel and sel["station"] not in self.stations:
            return f"no room {sel['station']!r}"
        self.want = {**self.want, **{k: sel[k] for k in ("world", "robot", "task", "station", "again") if k in sel}}
        if world is not self.world or robot != self.robot or "task" in sel or sel.get("again"):
            self.loading = f"Loading {world.name}…"
        return None

    def _take_wanted(self) -> bool:
        """Do what's been asked. True if it took this tick."""
        if self.wanted:     # POST /station/<name>
            self.want["station"], self.wanted = self.wanted, None
        if not self.want:
            return False
        want, self.want = self.want, {}
        world = self.worlds[want.get("world", self.world.id)]
        robot = want.get("robot", self.robot)
        if robot not in {r["id"] for r in self.robots(world)}:     # the world doesn't have this one built
            robot = "g1"
        new_place = world is not self.world or robot != self.robot
        task_id = want["task"] if "task" in want else (self.task["id"] if self.task and not new_place else None)
        if want.get("again") and self.task:
            task_id = self.task["id"]
        task = XT.tasks_of(world).get(task_id) if task_id else None
        try:
            if new_place or "task" in want or want.get("again"):
                if world.private:
                    self.gate.private = True    # before anything of it can be asked for
                    for c in list(self.clients):
                        if c.tunnel:
                            self.clients.discard(c)
                self._enter(world, robot, task)
            elif "station" in want and want["station"] in self.stations:
                s = self.stations[want["station"]]
                self.station = want["station"]
                self.mirror.go_to((s.x, s.y, s.yaw))
            self.last_error = ""
        except Exception as e:  # noqa: BLE001 - a world that won't load mustn't end the demo: stay where we are, and say why
            traceback.print_exc()
            self.last_error = f"Couldn't load that: {e}"
            self.gate.private = self.world.private
            self.loading = ""
        return True

    def _end_run(self, reason: str):
        if self.run_task and self.run_task.phase != "done":
            self.run_task.finish(reason)
        if self.run_task and self.run_task.result:
            self.last_result = self.run_task.result

    # ---- the tick ---------------------------------------------------------------------------------------------------------------------------------

    def tick(self):
        """One 20 ms step, from another thread: the physics takes most of that."""
        if self._take_wanted():
            return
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
        now = time.monotonic()
        fresh = self.head is not None and now - self.last_input < STALE_S
        # Poses stop when a headset comes off. They also stop while a page takes in a new world, and a laptop never has a new person: a tab left alone isn't one.
        # And an attempt under way isn't thrown away for a stall on a poor line.
        running = bool(self.run_task and self.run_task.phase == "running")
        gone_after = DESKTOP_GONE_S if self.who == "desktop_stand_in" else (ATTEMPT_GONE_S if running else NEW_PERSON_S)
        if self.head is not None and now - self.last_input > gone_after and now >= self.grace_until:
            self.away = True
        elif fresh and self.away:
            self.away = False
            self.people += 1
            self.picture = None      # placed again where this person stands
            if self.run_task:
                self._end_run("left")
                self.run_task = None
                self.task = None
                self._enter(self.world, self.robot, None)
            else:
                m.new_person()
            print(f"Headset back on: the robot starts over (person {self.people + 1})", flush=True)
            return
        run = self.run_task
        if m.fell():
            if run:
                run.finish("fell")
            self.resets += 1
            print(f"The robot fell and was stood up again ({self.resets})", flush=True)
            m.reset()
            return
        if self.head is None:
            m.idle_step()
            return
        if run:
            run.before_step(fresh, self.who)
        hands = self.hands if fresh else {"left": (None, False), "right": (None, False)}
        m.step(self.head, hands)
        if run:
            run.after_step(self.head, hands)

    async def _frames(self, now: float):
        base = HOUSE_FRAME_HZ if self.world.id != XW.FLOOR else FRAME_HZ
        due = [c for c in self.clients if now >= c.next_frame]
        if not due:
            return
        frame = self.page_frame(now)
        plain = person = None
        for c in due:
            c.watch(now)
            if c.id == self.source_client:      # the page sending the poses knows where it is
                plain = plain or json.dumps(frame, separators=(",", ":"))
                c.send_frame(plain, now, base)
            else:
                person = person or json.dumps({**frame, **self.person_part()}, separators=(",", ":"))
                c.send_frame(person, now, base)

    def ack(self, client_id, queued):
        if not isinstance(client_id, int) or not isinstance(queued, (int, float)) or queued != queued:
            return
        for c in self.clients:
            if c.id == client_id:
                c.ack(float(queued), time.monotonic())

    async def run(self):
        next_tick = time.perf_counter()
        next_status = next_picture = next_task = next_gate = 0.0
        last_task = None
        while True:
            began = time.perf_counter()
            try:
                await asyncio.to_thread(self.tick)
            except Exception:  # noqa: BLE001 - one bad tick must not end a demo: stand the robot up and carry on
                traceback.print_exc()
                self.mirror.reset()
            next_tick += 0.02
            now = time.perf_counter()
            self.tick_times.append(now - began)
            if now > next_tick + 0.2:      # behind by more than a blink: don't sprint to catch up
                next_tick = now
            if now >= next_picture and self.rx is not None and self.picture is not None:
                next_picture = now + 1.0 / FRAME_HZ
                self.rx.send_robot(self.picture.parents, self.picture.points(), active=any(h[1] for h in self.hands.values()))
            if self.stage_dirty:
                self.stage_dirty = False
                await self.broadcast(self.manifest())
                await self.broadcast(self.menu_for_all())
            if self.clients:
                await self._frames(time.monotonic())
            if now >= next_task and self.clients:
                next_task = now + 0.2
                snap = self.task_snapshot()
                if snap != last_task:
                    last_task = snap
                    await self.broadcast({"type": "task", "task": snap})
            if now >= next_status and self.clients:
                next_status = now + 1.0
                await self.broadcast(self.status())
            if now >= next_gate and self.gate.private:
                next_gate = now + TUNNEL_CHECK_S
                if await asyncio.to_thread(self.gate.watch):
                    for c in list(self.clients):
                        if c.tunnel:
                            self.clients.discard(c)
            await asyncio.sleep(max(0.0, next_tick - time.perf_counter()))

    def menu_for_all(self) -> dict:
        return {"type": "menu_changed"}     # each page asks for its own: a tunnel's page isn't told of private worlds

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
    tunnel_of = lambda scope: bool(scope.get("through_tunnel"))  # noqa: E731

    @app.get("/")
    def index():
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    if THREE.exists():
        app.mount("/three", ZippedFiles(directory=THREE), name="three")
    app.mount("/web", ZippedFiles(directory=HERE / "web"), name="web")

    @app.post("/station/{name}")
    def station(name: str):
        if name not in session.stations:
            return Response(status_code=404)
        session.station = session.wanted = name
        return Response(status_code=204)

    @app.get("/status")
    def status():
        return JSONResponse(session.status())

    @app.get("/menu")
    def menu(request: Request):
        return JSONResponse(session.menu(tunnel_of(request.scope)))

    @app.post("/select")
    async def select(request: Request):
        try:
            sel = json.loads(await request.body())
        except ValueError:
            return JSONResponse({"ok": False, "why": "not JSON"}, status_code=400)
        why = session.select(sel, tunnel_of(request.scope))
        return JSONResponse({"ok": why is None, "why": why}, status_code=200 if why is None else 409)

    # The same three things as the socket, for a browser that won't open it.
    @app.get("/scene")
    def scene():
        return JSONResponse(session.manifest())

    @app.get("/layer/{key}")
    def layer(key: str, request: Request):
        got = session.layers.get(key)
        if got is None:
            return Response(status_code=404)
        # Its key is a hash of what's in it. Kept by the browser, except a real place, which stays off a headset other people use.
        headers = {"Cache-Control": "no-store" if got.private else "public, max-age=86400, immutable"}
        if "gzip" not in request.headers.get("accept-encoding", ""):
            return Response(got.plain, media_type="application/json", headers=headers)
        return Response(got.gz, media_type="application/json", headers={**headers, "Content-Encoding": "gzip"})

    @app.get("/layer/{key}/texture/{i}")
    def texture(key: str, i: int, half: int = 1):
        got = session.layers.get(key)
        png = got.texture(i, 2 ** max(0, min(2, half - 1))) if got else None
        if png is None:
            return Response(status_code=404)
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store" if got.private else "public, max-age=86400, immutable"})

    @app.get("/events")
    async def events(request: Request):
        client = EventClient(tunnel_of(request.scope))
        session.clients.add(client)
        await client.send_text(json.dumps({"type": "hello", "id": client.id}))

        async def lines():
            try:
                while True:
                    yield f"data: {await client.get()}\n\n"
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

    @app.post("/ack")
    async def ack(request: Request):
        try:
            m = json.loads(await request.body())
        except ValueError:
            return Response(status_code=400)
        if isinstance(m, dict):
            session.ack(m.get("id"), m.get("q"))
        return Response(status_code=204)

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        client = SocketClient(sock, tunnel_of(sock.scope))
        await sock.send_text(json.dumps(session.manifest(you=client.id)))
        session.clients.add(client)
        try:
            while True:
                try:
                    m = json.loads(await sock.receive_text())
                except json.JSONDecodeError:
                    continue
                if not isinstance(m, dict):
                    continue
                if m.get("type") == "pose" and session.rx is None:
                    session.receive(m)
                elif m.get("type") == "ack":
                    session.ack(m.get("id"), m.get("q"))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            session.clients.discard(client)
            client.task.cancel()

    return app


def listening(ips: list[str], port: int) -> list[socket.socket]:
    """A listening socket on each of these addresses. For a private world those are the LAN's own, so nothing arrives by any other way in: a tunnel pointed at localhost finds nobody there."""
    out = []
    for ip in ips:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SEND_BUFFER)      # what's accepted from here inherits it
        lowat = getattr(socket, "TCP_NOTSENT_LOWAT", 0x201 if sys.platform == "darwin" else None)
        if lowat is not None:
            try:      # and the kernel holds little that hasn't been sent, so old pictures wait where they can still be dropped
                s.setsockopt(socket.IPPROTO_TCP, lowat, 16 * 1024)
            except OSError:
                pass
        s.bind((ip, port))
        s.set_inheritable(True)
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=5450)
    ap.add_argument("--record", help="save the hands and head from the page in this folder")
    ap.add_argument("--app", action="store_true", help="take the hands from AVPCapture, not the page")
    ap.add_argument("--app-port", type=int, default=5444)
    ap.add_argument("--house", action="store_true", help="in the apartment, with things to clean: the bed, the kitchen, the stairs (avp/mac/house.py)")
    ap.add_argument("--world", help="a world package from ~/.cache/r1ai/avp_worlds/<id>/, or apartment, or floor. The page's menu switches from there")
    ap.add_argument("--recordings", help=f"where each task attempt is saved (default {XT.RECORDINGS})")
    ap.add_argument("--walk", action=argparse.BooleanOptionalAction, default=None,
                    help="the robot walks where you walk (avp/mac/walk.py). On in the worlds, off on the empty floor and with --app; --no-walk keeps it at its station")
    args = ap.parse_args()
    if args.app and args.walk:
        ap.error("--walk is for the page: AVPCapture's robot is placed by the person's heading, and walk.py's target isn't")
    worlds = XW.catalog()
    world_id = args.world or (XW.APARTMENT if args.house else None)
    if world_id and world_id not in worlds:
        ap.error(f"no world {world_id!r}. There are: {', '.join(worlds)}")
    gate = XW.Gate((args.port, args.port + 1))
    private = bool(world_id and worlds[world_id].private)
    if private:
        why = gate.may_load_private()
        if why:
            print(XW.LOUD.format(f"REFUSING TO START. {why}"), flush=True)
            raise SystemExit(2)
    lan_ips, certificate = demo_recorder_certs()
    ips = lan_ips()
    # The same certificate on every network, so a headset accepts it once and a bookmark on the .local name keeps working.
    cert, key = certificate([])
    host = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True).stdout.strip()
    addresses = [f"https://{host}.local:{args.port}/"] if host else []
    usable = headset_addresses(ips)
    addresses += [f"https://{ip}:{args.port}/" for ip in usable]
    print("Vision Pro: " + ("   or   ".join(addresses) if len(addresses) > 1 else "no network: join the same Wi-Fi as the headset"), flush=True)
    print(f"This Mac:   http://localhost:{args.port + 1}/   (keyboard and mouse: no headset needed)", flush=True)
    if private:
        print(XW.LOUD.format(f"PRIVATE WORLD: {world_id}. Local network only. Never run a tunnel to this server; it will refuse one if it can tell."), flush=True)
    session = Session(args.record, from_app=args.app, walk=args.walk, world=world_id, worlds=worlds, recordings=args.recordings, gate=gate)
    app = XW.GateMiddleware(make_app(session), gate)
    common = {"log_level": "warning", "ws_max_size": 2 * 1024 * 1024, "timeout_graceful_shutdown": 1}     # /events never ends by itself
    # Bound to the LAN's addresses for a private world, so that a tunnel to localhost finds nothing here. The Mac's own page is on loopback, and Gate turns away anything forwarded.
    tls = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=args.port, ssl_certfile=str(cert), ssl_keyfile=str(key), **common))
    local = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port + 1, **common))
    tls_ips = usable if private else ["0.0.0.0"]

    async def serve():
        if args.app:
            from receiver import AvpReceiver
            session.rx = await AvpReceiver(args.app_port).start()
            print(f"AVPCapture: UDP {session.rx.port}", flush=True)
        try:
            # A private world with no network: only this Mac, on loopback.
            servers = [tls.serve(sockets=listening(tls_ips, args.port))] if tls_ips else []
            await asyncio.gather(*servers, local.serve(sockets=listening(["127.0.0.1"], args.port + 1)), session.run())
        finally:
            if session.rx is not None:
                session.rx.close()       # closes a take in progress, and tells the headset
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
