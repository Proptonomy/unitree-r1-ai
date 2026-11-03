"""HTTP bridge that runs next to the robot (on the Jetson, or a laptop wired to it).

Everything else (the browser viewer, the MCP server for Claude Code / Codex,
the webcam mimic) talks to the robot only through this API, so all safety
limits are enforced in one place.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from .. import kinematics
from ..arm_control import ArmController
from ..backends.base import GESTURES, SAFE_MODE_NAMES, Backend
from ..camera import Camera, crop_box, encode_jpeg
from ..joints import ARM_SDK_JOINTS, NEUTRAL_POSE
from ..safety import Limits, clamp_walk, plan_move
from ..jev import JevLooker
from ..memory import Memory
from ..obstacle import ObstacleScanner, locate_box_3d
from ..recon.routes import mount_recon
from ..performances import CLEAR_RADIUS_M, PERFORMANCES
from ..performances import MIN_BATTERY_PCT as PERF_MIN_BATTERY_PCT
from ..pilot import FAR_STEP_M, REAL_MAX_STEP_M, PilotRunner
from ..sequence import SequenceError, SequenceRunner
from ..stop_restore import StopRestore
from ..sequence import validate as validate_sequence
from ..sysload import SysLoad

STATIC = Path(__file__).parent / "static"
SEQUENCES = Path(__file__).resolve().parents[3] / "sequences"  # repo-root sequences/*.json
STALE_WALK_S = 0.5
# Checked turns (opt in with "check": true; off by default because speed matters more than the angle):
# a pure turn is measured with the IMU yaw (one reading before, one taken after the turn has
# settled) and, when it missed by more than TURN_TOLERANCE_DEG, corrected once. Over Wi-Fi a reading arrives
# about once a second, so a checked turn takes the turn time plus ~1-2.5 s. Turns are open loop otherwise
# (±30 % measured), which the pilot, Look at and the MCP tools all suffer from.
TURN_CHECK_MIN_DEG = 10.0
TURN_TOLERANCE_DEG = 6.0
TURN_MAX_CORRECTION_DEG = 45.0  # a bigger miss means something else is wrong (mode, blocked): report, don't chase it
TURN_SETTLE_S = 0.4
TURN_READING_WAIT_S = 3.5
ROUTINE_EXIT_S = 3.0  # after a STOP mid-routine, how long the restore waits to see the robot leave it
LOW_BATTERY_PILOT = 10  # percent: below this the AI pilot doesn't start or keep walking  # a walk request that waited longer than this (behind a slow call) is dropped
# Browser libraries and models for the viewer's object detection, cached by scripts/fetch_web_models.sh so the
# viewer works at events with bad internet. The page tries /vendor/ first and falls back to the CDN.
WEB_CACHE = Path(os.environ.get("R1AI_WEB_CACHE") or Path.home() / ".cache" / "r1ai" / "web")
MEDIA_TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".json": "application/json",
               ".html": "text/html", ".woff2": "font/woff2", ".woff": "font/woff", ".svg": "image/svg+xml", ".png": "image/png"}
# The viewer: a Vite + React app in web/. `npm run dev` there serves it (hot reload, proxying this bridge); a build
# (`npm run build` -> web/dist, not committed) is served here at / when it exists.
VIEWER_DEV = "http://127.0.0.1:5190/"


def viewer_dir() -> Path:
    return Path(os.environ.get("R1AI_VIEWER_DIR") or Path(__file__).resolve().parents[3] / "web" / "dist")


def _file_under(root: Path, rel: str) -> Optional[Path]:
    """root/rel if that is an existing file inside root (no .. or symlink escapes), else None."""
    try:
        base = root.resolve()
        f = (base / rel).resolve()
        f.relative_to(base)  # ValueError when outside; not is_relative_to (Python 3.9+)
    except (ValueError, OSError):
        return None
    return f if f.is_file() else None


def _finite(**values: float) -> None:
    """JSON allows NaN and Infinity; no robot command should."""
    bad = [k for k, v in values.items() if not math.isfinite(v)]
    if bad:
        raise HTTPException(400, "not finite numbers: %s" % ", ".join(bad))


class WalkReq(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    duration: float = 1.0


class MoveReq(BaseModel):
    forward_m: float = 0.0
    left_m: float = 0.0
    turn_deg: float = 0.0
    check: bool = False  # opt in: pure turns of TURN_CHECK_MIN_DEG or more are measured with the IMU and corrected once (slower)


class NameReq(BaseModel):
    name: str


class ArmsReq(BaseModel):
    targets: Dict[str, float]
    hold_s: float = 0.0


class ArmsPoseReq(BaseModel):
    """A person's pose from the viewer's webcam: MediaPipe world landmarks (33 x [x, y, z] metres) and visibility."""

    world: List[List[float]]
    vis: List[float]
    mirror: bool = False
    waist: bool = True
    swing: float = 0.0  # 0..1: on the robot, the arms also swing with the steps (onrobot/arm_relay.py)


class RecordReq(BaseModel):
    on: bool


class RootedReq(BaseModel):
    rooted: bool


class BackendSwitchReq(BaseModel):
    backend: str  # "sim" or "webrtc"
    robot_ip: str = ""


class SceneReq(BaseModel):
    name: str  # a scene file in simworld/scenes, without .json


class WifiConnectReq(BaseModel):
    ssid: str
    password: str = ""


class CreateMotionReq(BaseModel):
    name: str
    hold: bool = False
    time: Optional[List[float]] = None
    q: Optional[List[List[float]]] = None


class LandmarkReq(BaseModel):
    label: str
    bearing_deg: float  # left of the robot's heading is positive
    distance_m: float
    source: str = ""
    note: str = ""
    key: str = ""  # one tracked thing (the viewer's object tracks): its sightings update one landmark
    snap: bool = False  # measure the distance along the bearing in the live depth map, when it has points there


class PilotReq(BaseModel):
    goal: str
    max_steps: int = 15
    max_forward_m: float = 3.0
    engine: str = ""  # "jev" (fast, default when OPENROUTER_API_KEY is set) or "gemini"
    scan: str = "left"  # which way to look first when the goal isn't in view
    mode: str = "walk"  # "walk" toward the goal, or "find": turn only until the goal is straight ahead
    stop_when: str = ""  # optional yes/no question Jev answers on every look; the run ends when it is true
    target_box: Optional[Dict[str, Any]] = None  # optional {x, y, w, h, label, bearing_deg, distance_m} of clicked object
    map_target: Optional[Dict[str, Any]] = None  # server-resolved map object identity, never a movement command
    avoid_obstacles: Optional[bool] = None  # camera polar obstacle scan + tangent-gap avoidance
    then_find: str = ""  # optional second target to turn and face after reaching `goal`
    take_photo: bool = False  # capture a photo once the final goal is reached/faced
    replace: bool = False  # a running run is stopped first and this one takes its place (a new command in the chat)


class LocateTargetReq(BaseModel):
    label: str = "person"
    x: Optional[float] = None
    y: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    ref_crop_b64: Optional[str] = None
    expected_bearing_deg: Optional[float] = None
    expected_distance_m: Optional[float] = None


class SequenceReq(BaseModel):
    steps: List[Dict[str, Any]]


class ChatReq(BaseModel):
    text: str


class TaskReq(BaseModel):
    text: str = ""  # a sentence to plan (rules, else the vision model), or
    steps: Optional[List[Dict[str, Any]]] = None  # an explicit plan (tasks.SKILLS); validated either way


class DescribeReq(BaseModel):
    """A box in 0..1 image coordinates (x, y = top left) and the detector's label, if any."""

    x: float
    y: float
    w: float
    h: float
    label: str = ""


class HeadReq(BaseModel):
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    hold_s: float = 3.0


def create_app(
    backend: Backend,
    camera: Optional[Camera],
    limits: Optional[Limits] = None,
    token: Optional[str] = None,
    allow_modes: bool = False,
    start_threads: bool = True,
    analyzer=None,
    jev_looker=None,
    web_cache: Optional[Path] = None,
    pilot_max_step_m: Optional[float] = None,
    pilot_settle_s: float = 0.5,
    allow_performances: bool = False,
    build_3d: bool = False,
    restore_on_stop: bool = True,
) -> FastAPI:
    limits = limits or Limits()
    web_cache = web_cache or WEB_CACHE
    if analyzer is False:
        analyzer = None
    elif analyzer is None and camera is not None:
        from ..vision import SceneAnalyzer

        analyzer = SceneAnalyzer(camera)
    arms = ArmController(backend, limits)
    memory = Memory(backend, camera)
    if start_threads:
        arms.start()
        memory.start()

    # CPU and RAM for the top bar: the robot's over one ssh session on the Wi-Fi backend, this machine's in the
    # simulator. Asks for the current backend every second, so a backend switch is followed.
    def sysload_target() -> Optional[str]:
        if backend.name == "sim":
            return ""
        return (getattr(backend, "_robot_ip", None) or None) if backend.name == "webrtc" else None

    sysload = SysLoad(sysload_target)
    if start_threads:
        sysload.start()

    shutting_down = threading.Event()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if build_3d:
            start_build_3d()
        yield
        shutting_down.set()
        sysload.shutdown()
        memory.shutdown()
        app.state.recon.shutdown()
        try:
            backend.stop()
        finally:
            arms.shutdown()
            if camera is not None:
                camera.close()
            backend.close()

    app = FastAPI(title="r1ai bridge", lifespan=lifespan)
    app.state.backend, app.state.camera, app.state.arms, app.state.limits = backend, camera, arms, limits
    app.state.sim_scene = getattr(backend, "scene", None)
    app.state.sim_camera_clean = bool(getattr(backend, "camera_clean", False))  # kept when the sim is rebuilt
    app.state.memory = memory
    app.state.sysload = sysload
    last_walk: Dict[str, object] = {}

    def auth(request: Request, token_q: Optional[str] = Query(None, alias="token")) -> None:
        if not token:
            return
        given = request.headers.get("x-r1-token") or token_q or ""
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise HTTPException(401, "missing or wrong token")

    def fallen(st: Dict[str, object]) -> bool:
        rpy = st.get("rpy") or [0.0, 0.0, 0.0]
        return abs(rpy[0]) > limits.max_tilt or abs(rpy[1]) > limits.max_tilt  # type: ignore[index]

    # After a STOP the bridge handled: arms back to neutral, the FSM back from a routine it started (r1ai.stop_restore)
    restore = StopRestore(restore_on_stop, limits.max_tilt)

    def robot_state() -> Dict[str, object]:
        st = dict(backend.state())
        st["fallen"] = fallen(st)
        return st

    def check_can_move(st: Dict[str, object], what: str) -> None:
        if not st.get("connected", False):
            raise HTTPException(409, "no fresh robot state (rt/lowstate); refusing to %s" % what)
        if fallen(st):
            raise HTTPException(409, "robot looks tipped over (rpy=%s); refusing to %s" % (st.get("rpy"), what))
        if st.get("performing"):
            raise HTTPException(409, "a routine (%s) is playing; STOP ends it. Refusing to %s" % (st["performing"], what))

    # STOP must win over walk commands that were already queued when it arrived.
    # Every walk notes the stop counter on arrival and is dropped if a stop came
    # in since; motion commands run one at a time under cmd_lock.
    cmd_lock = threading.Lock()
    stops = [0]
    walks = [0, 0.0]  # walks sent so far, monotonic time the last one ends

    def do_walk(vx: float, vy: float, wz: float, duration: float, since: Optional[int] = None) -> Dict[str, object]:
        """since: the stop count the caller started from (a sequence passes its own), else the one now."""
        arrived, stop_seen = time.monotonic(), (stops[0] if since is None else since)
        _finite(vx=vx, vy=vy, wz=wz, duration=duration)
        (vx, vy, wz, duration), clipped = clamp_walk(limits, vx, vy, wz, duration)
        with cmd_lock:
            if stops[0] != stop_seen:
                raise HTTPException(409, "dropped: a stop arrived while this walk was waiting")
            if time.monotonic() - arrived > STALE_WALK_S:
                raise HTTPException(409, "dropped: waited too long behind another command")
            st = backend.state()
            check_can_move(st, "walk")
            code = backend.walk(vx, vy, wz, duration)
            if code == 0:
                memory.on_walk(vx, vy, wz, duration)
            walks[0] += 1
            walks[1] = time.monotonic() + duration
        cmd = {"vx": vx, "vy": vy, "wz": wz, "duration": duration, "clipped": clipped, "code": code, "t": time.time()}
        last_walk.clear()
        last_walk.update(cmd)
        if code != 0:
            raise HTTPException(409, backend.refusal(code) or "robot refused the walk command (code %s, mode %s)" % (code, st.get("mode")))
        return cmd

    # The viewer's build (web/dist), when there is one. No token on the page and its bundle, like /static: the
    # files are the viewer's own code; every API call from it carries the token.
    @app.get("/", include_in_schema=False)
    def index(request: Request) -> Response:
        f = _file_under(viewer_dir(), "index.html")
        if f is None:
            return HTMLResponse(
                "<!doctype html><title>R1 bridge</title><body style='font:15px system-ui;margin:40px'>"
                "<p>This is the bridge. The viewer is the Vite app in <code>web/</code>: <code>scripts/robot.sh viewer</code>, "
                "or <code>cd web &amp;&amp; R1AI_BRIDGE_URL=http://127.0.0.1:%d npm run dev</code>, then open "
                "<a href='%s'>%s</a>. (<code>npm run build</code> makes a copy this bridge serves here.)</p>"
                % (request.url.port or 8765, VIEWER_DEV, VIEWER_DEV), status_code=404)
        return FileResponse(f, media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        f = _file_under(viewer_dir(), "favicon.svg")
        if f is None:
            raise HTTPException(404, "not found")
        return FileResponse(f, media_type="image/svg+xml")

    @app.get("/assets/{path:path}", include_in_schema=False)
    def app_asset(path: str) -> FileResponse:
        f = _file_under(viewer_dir() / "assets", path)
        if f is None or f.suffix not in MEDIA_TYPES:
            raise HTTPException(404, "not found")
        # the file names carry a content hash, so they never change
        return FileResponse(f, media_type=MEDIA_TYPES[f.suffix], headers={"Cache-Control": "public, max-age=31536000, immutable"})

    # No token on these two: the page loads them as module scripts and MediaPipe builds its wasm URLs itself,
    # so neither can carry a header. They hold only the viewer's own code and public libraries/models.
    @app.get("/static/{name}", include_in_schema=False)
    def static_file(name: str) -> FileResponse:
        f = _file_under(STATIC, name)
        if f is None or f.suffix not in (".js", ".css"):
            raise HTTPException(404, "not found")
        return FileResponse(f, media_type=MEDIA_TYPES[f.suffix], headers={"Cache-Control": "no-cache"})

    @app.api_route("/vendor/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)  # HEAD: the page probes for a local copy
    def vendor(path: str) -> FileResponse:
        f = _file_under(web_cache, path)
        if f is None:
            raise HTTPException(404, "not cached here; run scripts/fetch_web_models.sh (the viewer falls back to the CDN)")
        return FileResponse(f, media_type=MEDIA_TYPES.get(f.suffix, "application/octet-stream"))

    @app.get("/api/state", dependencies=[Depends(auth)])
    def state() -> Dict[str, object]:
        st = backend.state()
        joints = dict(NEUTRAL_POSE)
        joints.update({k: v for k, v in (st.get("joints") or {}).items() if isinstance(v, (int, float))})  # type: ignore[union-attr]
        return {
            "robot": st,
            "fallen": fallen(st),
            "rooted": bool(getattr(backend, "rooted", False)),
            "arms": arms.status(),
            "last_walk": dict(last_walk),
            "stops": stops[0],  # changes on every STOP (last_walk survives one), for followers like sim/mujoco-web
            "stop_restore": restore.last,  # what the last STOP brought back (arms, FSM), or why it didn't
            "limits": limits.as_dict(),
            "allow_modes": allow_modes,
            "camera": camera is not None,
            "gestures": list(getattr(backend, "gestures", GESTURES)),
            "keypoints": kinematics.keypoints(joints),
            # external AI calls in flight right now (vision model, Jev), for a "waiting on the AI" indicator
            "activity": [a for a in (analyzer.activity() if analyzer is not None and hasattr(analyzer, "activity") else None,
                                     pilot.activity()) if a],
            "sysload": sysload.status(),  # null when there is nothing to measure (the cable backend)
            "now": round(time.time(), 2),
        }

    @app.get("/api/frame.jpg", dependencies=[Depends(auth)])
    def frame(width: Optional[int] = None, quality: int = 80) -> Response:
        if camera is None:
            raise HTTPException(404, "bridge started without a camera")
        data = camera.jpeg(width, quality)
        if data is None:
            raise HTTPException(503, "no fresh camera frame")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/stream.mjpg", dependencies=[Depends(auth)])
    async def stream(request: Request, fps: float = 10.0, width: Optional[int] = None) -> StreamingResponse:
        if camera is None:
            raise HTTPException(404, "bridge started without a camera")
        period = 1.0 / max(1.0, min(fps, 30.0))

        async def gen():
            while not shutting_down.is_set() and not await request.is_disconnected():
                data = await run_in_threadpool(camera.jpeg, width, 70)
                if data is not None:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data) + data + b"\r\n"
                await asyncio.sleep(period)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/walk", dependencies=[Depends(auth)])
    def walk(req: WalkReq) -> Dict[str, object]:
        return do_walk(req.vx, req.vy, req.wz, req.duration)

    @app.post("/api/move", dependencies=[Depends(auth)])
    def move(req: MoveReq) -> Dict[str, object]:
        _finite(forward_m=req.forward_m, left_m=req.left_m, turn_deg=req.turn_deg)
        if req.check and req.forward_m == 0.0 and req.left_m == 0.0 and abs(req.turn_deg) >= TURN_CHECK_MIN_DEG:
            return checked_turn(req.turn_deg)
        vx, vy, wz, duration, shortened = plan_move(limits, req.forward_m, req.left_m, math.radians(req.turn_deg))
        if duration == 0.0:
            return {"duration": 0.0, "shortened": False}
        cmd = do_walk(vx, vy, wz, duration)
        cmd["shortened"] = shortened
        cmd["planned"] = {
            "forward_m": round(vx * duration, 3),
            "left_m": round(vy * duration, 3),
            "turn_deg": round(math.degrees(wz * duration), 1),
        }
        return cmd

    def yaw_after(t_after: float, timeout: float) -> Optional[float]:
        """IMU yaw (rad) from a state reading taken after monotonic time t_after, or None if none came in time."""
        end = time.monotonic() + timeout
        while True:
            st = backend.state()
            rpy, age = st.get("rpy"), st.get("state_age_s")
            taken = time.monotonic() - (age if isinstance(age, (int, float)) else 0.0)  # no age: the reading is live
            if rpy and st.get("connected", True) and taken >= t_after:
                return float(rpy[2])  # type: ignore[index]
            if time.monotonic() >= end:
                return None
            time.sleep(0.05)

    def checked_turn(turn_deg: float) -> Dict[str, object]:
        """Turn, measure the turn with the IMU, correct it once. Blocks until the robot has settled."""
        vx, vy, wz, duration, shortened = plan_move(limits, 0.0, 0.0, math.radians(turn_deg))
        planned = math.degrees(wz * duration)
        stop_seen = stops[0]
        yaw0 = yaw_after(walks[1] + TURN_SETTLE_S, TURN_READING_WAIT_S)  # a reading taken after any previous walk settled
        cmd = do_walk(vx, vy, wz, duration)
        mine = walks[0]
        out: Dict[str, object] = dict(cmd, shortened=shortened, planned={"forward_m": 0.0, "left_m": 0.0, "turn_deg": round(planned, 1)}, done=True)

        def measure(since_yaw: float) -> Optional[float]:
            y = yaw_after(walks[1] + TURN_SETTLE_S, cmd["duration"] + TURN_SETTLE_S + TURN_READING_WAIT_S)  # type: ignore[operator]
            return None if y is None else math.degrees(math.atan2(math.sin(y - since_yaw), math.cos(y - since_yaw)))

        if yaw0 is None:
            out["check"] = "not checked: no IMU reading before the turn"
            return out
        achieved = measure(yaw0)
        if achieved is None or stops[0] != stop_seen or walks[0] != mine:
            out["check"] = "not checked: " + ("no IMU reading after the turn" if achieved is None else "a stop or another command came in")
            return out
        out["achieved_deg"] = round(achieved, 1)
        if abs(planned - achieved) > TURN_MAX_CORRECTION_DEG:
            out["check"] = "missed by %.0f deg: not corrected (blocked, or not in walking mode?)" % (planned - achieved)
            return out
        miss = turn_deg - achieved  # toward what was asked: also finishes a turn the duration cap shortened
        if abs(miss) <= TURN_TOLERANCE_DEG:
            out["check"] = "ok"
            return out
        vx, vy, wz, duration, _ = plan_move(limits, 0.0, 0.0, math.radians(miss))
        cmd = do_walk(vx, vy, wz, duration)
        mine = walks[0]
        total = measure(yaw0)
        out["corrected_deg"] = round(miss, 1)
        if total is not None and stops[0] == stop_seen and walks[0] == mine:
            out["achieved_deg"] = round(total, 1)
            out["check"] = "corrected" if abs(turn_deg - total) <= TURN_TOLERANCE_DEG else "corrected once, still off by %.0f deg" % (turn_deg - total)
        else:
            out["check"] = "corrected once, not re-measured"
        return out

    @app.post("/api/stop", dependencies=[Depends(auth)])
    def stop() -> Dict[str, object]:
        stops[0] += 1  # first, so queued walks see it
        sequences.cancel()
        app.state.tasks.cancel()
        pilot.cancel()
        arms.release()
        memory.on_stop()
        with cmd_lock:
            code = backend.stop()
        if code != 0:
            raise HTTPException(502, "robot did not confirm the stop (code %s); use the remote / e-stop" % code)
        # the stop is done; bringing the robot back (arms neutral, the FSM from before our routine) runs after it,
        # in the background, so this answer never waits for it
        plan = restore.plan(robot_state())
        restore.last = dict(plan, stop=stops[0], state="planned" if (plan["arms"] or plan["fsm"] is not None) else "nothing to do")
        if plan["arms"] or plan["fsm"] is not None:
            threading.Thread(target=restore_after_stop, args=(plan, stops[0], walks[0]), name="stop-restore", daemon=True).start()
        return {"code": code, "restore": restore.last}

    def restore_after_stop(plan: Dict[str, object], stop_no: int, walks_no: int) -> None:
        out = dict(plan, stop=stop_no)
        newer = lambda: stops[0] != stop_no or walks[0] != walks_no  # noqa: E731 - a stop or a walk since this stop
        codes = []
        try:
            if plan["fsm"] is not None:
                if getattr(backend, "stop_ends_routines", False):
                    # its stop() already asked for Lock, the FSM routines start from: one SET_FSM_ID per stop, so
                    # here only check that the robot left the routine
                    t_end = time.monotonic() + ROUTINE_EXIT_S
                    while time.monotonic() < t_end and not newer() and backend.state().get("mode") == "performing":
                        time.sleep(0.1)
                    left = backend.state().get("mode") != "performing"
                    out["fsm_code"], out["fsm_sent_by"] = (0 if left else None), "stop"
                    if not left and not newer():
                        out["reason"] = "still in the routine %.0f s after the stop's Lock; use the remote (L2 + B)" % ROUTINE_EXIT_S
                        codes.append(None)
                else:
                    with cmd_lock:  # a motion command: only if nothing newer came since this stop
                        if newer():
                            out["reason"] = "a newer command came before the FSM was restored"
                        elif backend.state().get("mode") == "performing":
                            out["fsm_code"] = backend.restore_fsm(int(plan["fsm"]))  # type: ignore[arg-type]
                            codes.append(out["fsm_code"])
            if plan["arms"]:  # like a gesture: outside cmd_lock, a STOP never waits behind it
                out["arms_code"] = backend.release_arms()
                codes.append(out["arms_code"])
            out["state"] = ("done" if all(c == 0 for c in codes) else "unconfirmed" if all(c in (0, -2) for c in codes)
                            else "refused")
        except Exception as e:  # report, never raise: the stop itself already happened
            out["state"], out["reason"] = "failed", str(e)
        restore.last = out

    @app.post("/api/gesture", dependencies=[Depends(auth)])
    def gesture(req: NameReq) -> Dict[str, object]:
        return do_gesture(req.name)

    def do_gesture(name: str, since: Optional[int] = None) -> Dict[str, object]:
        """since: the stop count the caller started from (a sequence passes its own), else the one now."""
        req = NameReq(name=name)
        allowed = list(getattr(backend, "gestures", GESTURES))
        if req.name not in allowed:
            raise HTTPException(400, "gesture must be one of %s" % allowed)
        arm_st = arms.status()
        if arm_st["active"] and not arm_st.get("releasing"):
            raise HTTPException(409, "arms are being streamed (mimic/head); release them first")
        stop_seen = stops[0] if since is None else since
        with cmd_lock:
            if stops[0] != stop_seen:
                raise HTTPException(409, "dropped: a stop arrived while this gesture was waiting")
            st = robot_state()
            check_can_move(st, "gesture")
            restore.note("arms", st)
        # Not under cmd_lock: some gestures are only acknowledged after they finish, and a STOP
        # must never wait behind that.
        code = backend.gesture(req.name)
        if code == -2:
            return {"code": code, "confirmed": False, "note": "sent; the robot hasn't confirmed yet (some gestures confirm only when finished)"}
        if code != 0:
            raise HTTPException(409, "robot refused the gesture (code %s)" % code)
        return {"code": code, "confirmed": True}

    # -- arm motions taught in the Unitree app (teach mode), saved on the robot by name ------
    def taught_names(data: Any) -> List[str]:
        """The action names in the robot's list, whatever its exact shape (strings, or objects with a name)."""
        out: List[str] = []

        def walk(x: Any) -> None:
            if isinstance(x, str):
                out.append(x)
            elif isinstance(x, dict):
                for k in ("action_name", "name"):
                    if isinstance(x.get(k), str):
                        out.append(x[k])
                        return
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)

        walk(data)
        return out

    @app.get("/api/taught", dependencies=[Depends(auth)])
    def taught() -> Dict[str, object]:
        """What the robot has saved. Read-only."""
        if not hasattr(backend, "taught_actions"):
            return {"supported": False, "names": [], "custom": [], "unitree": [], "raw": None}
        code, data = backend.taught_actions()
        unitree_list = data[0] if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list) else []
        custom_list = data[1] if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list) else []
        return {
            "supported": True,
            "code": code,
            "names": taught_names(custom_list or data),
            "custom": custom_list,
            "unitree": unitree_list,
            "raw": data,
        }

    @app.get("/api/rooted", dependencies=[Depends(auth)])
    def get_rooted() -> Dict[str, object]:
        from ..backends.webrtc import CUSTOM_YAML_PRESETS, UNITREE_ARM_ACTIONS

        return {
            "rooted": bool(getattr(backend, "rooted", False)),
            "unitree_actions": [{"name": k, "id": v} for k, v in UNITREE_ARM_ACTIONS.items()],
            "yaml_presets": [
                {"name": k, "label": v.get("label", k), "duration": round(float(v["time"][-1]), 1)}
                for k, v in CUSTOM_YAML_PRESETS.items()
            ],
        }

    def _find_robot_ssh_ip() -> Optional[str]:
        import subprocess

        ip = getattr(backend, "_robot_ip", None) or os.environ.get("UNITREE_ROBOT_IP") or "172.20.10.3"
        for cand in dict.fromkeys([ip, "10.68.10.69", "172.20.10.3", "172.20.10.4"]):
            if not cand:
                continue
            r = subprocess.run(["nc", "-z", "-G", "1", cand, "22"], capture_output=True)
            if r.returncode == 0:
                return cand
        return None

    @app.get("/api/wifi", dependencies=[Depends(auth)])
    def wifi_status() -> Dict[str, object]:
        """Current robot Wi-Fi status, saved networks on the robot, and nearby scanned SSIDs."""
        import re as _re
        import subprocess

        rip = _find_robot_ssh_ip()
        out: Dict[str, object] = {
            "robot_reachable": rip is not None,
            "robot_ip": rip,
            "ssid": None,
            "signal_dbm": None,
            "autoconnect_service": False,
            "saved_networks": [],
            "nearby_networks": [],
        }
        if rip:
            script = r"""
ip_addr=$(ip -4 -o addr show dev wlan0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
ssid=$(iwgetid -r wlan0 2>/dev/null || iw dev wlan0 link 2>/dev/null | awk -F': ' '/SSID/{print $2}')
sig=$(iw dev wlan0 link 2>/dev/null | awk '/signal:/{print $2}')
svc=$(systemctl is-active unitree-wifi-autoconnect.service 2>/dev/null || echo inactive)
echo "IP=$ip_addr"
echo "SSID=$ssid"
echo "SIG=$sig"
echo "SVC=$svc"
for f in /unitree/etc/wifi/wpa/wpa_*.conf; do
  [ -f "$f" ] || continue
  s=$(grep -E '^[[:space:]]*ssid=' "$f" | head -1 | sed -E 's/.*ssid="(.*)".*/\1/')
  [ -n "$s" ] && echo "SAVED=$s"
done
"""
            try:
                res = subprocess.check_output(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=2", f"root@{rip}", script],
                    text=True,
                    timeout=5,
                )
                saved = []
                for line in res.splitlines():
                    if line.startswith("IP=") and line[3:].strip():
                        out["robot_ip"] = line[3:].strip()
                    elif line.startswith("SSID=") and line[5:].strip():
                        out["ssid"] = line[5:].strip()
                    elif line.startswith("SIG=") and line[4:].strip():
                        try:
                            out["signal_dbm"] = int(float(line[4:].strip()))
                        except ValueError:
                            pass
                    elif line.startswith("SVC="):
                        out["autoconnect_service"] = line[4:].strip() == "active"
                    elif line.startswith("SAVED="):
                        s_name = line[6:].strip()
                        if s_name and s_name not in saved:
                            saved.append(s_name)
                out["saved_networks"] = saved
            except Exception:
                pass
        # Scan nearby Wi-Fi networks from macOS CoreWLAN so the user can pick an SSID
        try:
            swift_code = (
                "import CoreWLAN\n"
                "if let iface = CWWiFiClient.shared().interface(), let nets = try? iface.scanForNetworks(withName: nil) {\n"
                "  for n in nets { if let s = n.ssid, !s.isEmpty { print(\"\\(s)\\t\\(n.rssiValue)\") } }\n"
                "}"
            )
            scan_out = subprocess.check_output(["swift", "-e", swift_code], text=True, timeout=5, stderr=subprocess.DEVNULL)
            seen_ssids: Dict[str, int] = {}
            for line in scan_out.splitlines():
                if "\t" in line:
                    s_name, rssi_s = line.split("\t", 1)
                    try:
                        rssi = int(rssi_s.strip())
                    except ValueError:
                        rssi = -70
                    if s_name not in seen_ssids or rssi > seen_ssids[s_name]:
                        seen_ssids[s_name] = rssi
            out["nearby_networks"] = [{"ssid": k, "rssi": v} for k, v in sorted(seen_ssids.items(), key=lambda x: -x[1])[:12]]
        except Exception:
            pass
        return out

    @app.post("/api/wifi/connect", dependencies=[Depends(auth)])
    def wifi_connect(req: WifiConnectReq) -> Dict[str, object]:
        """Connect the robot to a saved or new Wi-Fi network (runs wpa_connect.sh in the background so SSH doesn't hang)."""
        import shlex
        import subprocess

        ssid = req.ssid.strip()
        if not ssid:
            raise HTTPException(400, "SSID is required")
        rip = _find_robot_ssh_ip()
        if not rip:
            raise HTTPException(503, "Robot SSH is not reachable right now; make sure the robot is powered on")
        q_ssid = shlex.quote(ssid)
        q_pass = shlex.quote(req.password)
        if req.password:
            remote_cmd = (
                f"nohup bash -c 'rm -f /unitree/module/network_manager/upper_bluetooth/wpa_connect/.wpa_connect.lock; "
                f"/unitree/module/network_manager/upper_bluetooth/wpa_connect/wpa_connect.sh -i wlan0 -s {q_ssid} -p {q_pass} >/tmp/wifi_switch.log 2>&1; "
                f"/unitree/sbin/mscli restart robot_state; /unitree/sbin/mscli restart webrtc_multicast_responder' >/dev/null 2>&1 &"
            )
        else:
            # Switch to an already-saved wpa_*.conf matching this SSID
            remote_cmd = (
                f"nohup bash -c 'CONF=$(grep -lF {q_ssid} /unitree/etc/wifi/wpa/wpa_*.conf 2>/dev/null | head -1); "
                f"if [ -n \"$CONF\" ]; then touch \"$CONF\"; rm -f /unitree/module/network_manager/upper_bluetooth/wpa_connect/.wpa_connect.lock; "
                f"/unitree/module/network_manager/upper_bluetooth/wpa_connect/wpa_connect.sh -i wlan0 -r >/tmp/wifi_switch.log 2>&1; "
                f"/unitree/sbin/mscli restart robot_state; /unitree/sbin/mscli restart webrtc_multicast_responder; fi' >/dev/null 2>&1 &"
            )
        try:
            subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", f"root@{rip}", remote_cmd], check=True, timeout=6)
        except Exception as e:
            raise HTTPException(502, f"Failed to trigger Wi-Fi switch on robot: {e}")
        return {"ok": True, "ssid": ssid, "note": f"Connecting robot to '{ssid}' (takes ~8–12 s)..."}

    @app.post("/api/rooted", dependencies=[Depends(auth)])
    def set_rooted(req: RootedReq) -> Dict[str, object]:
        if hasattr(backend, "set_rooted"):
            on = backend.set_rooted(req.rooted)
        else:
            setattr(backend, "rooted", bool(req.rooted))
            on = bool(req.rooted)
        if not on:
            arms.release()
        return {"rooted": on}

    def swap_backend(new_be: Backend, new_cam: Optional[Camera]) -> None:
        """Put a new backend and camera in place under the command lock, then close the old ones."""
        nonlocal backend, camera
        old_be, old_cam = backend, camera
        with cmd_lock:
            backend, camera = new_be, new_cam
            app.state.backend, app.state.camera = new_be, new_cam
            arms.backend = new_be
            memory.backend = new_be
            memory.camera = new_cam
            if analyzer is not None and hasattr(analyzer, "camera"):
                analyzer.camera = new_cam
            if jev is not None and hasattr(jev, "camera"):
                jev.camera = new_cam
        try:
            old_be.stop()
            if old_cam is not None:
                old_cam.close()
            old_be.close()
        except Exception:
            pass

    @app.post("/api/backend", dependencies=[Depends(auth)])
    def switch_backend(req: BackendSwitchReq) -> Dict[str, object]:
        """Hot-swap the bridge between the simulator ('sim') and the real robot over Wi-Fi ('webrtc')."""
        nonlocal backend, camera
        target = req.backend.strip().lower()
        if target not in ("sim", "webrtc"):
            raise HTTPException(400, "backend must be 'sim' or 'webrtc'")
        if backend.name == target and backend.state().get("connected", False):
            return {"backend": backend.name, "switched": False}
        stops[0] += 1
        sequences.cancel()
        pilot.cancel()
        arms.release()

        if target == "sim":
            from ..backends.sim import make_sim
            from ..camera import SimCamera

            new_be = make_sim("r1air", battery_pct=100.0, scene=getattr(app.state, "sim_scene", None),
                              camera_clean=app.state.sim_camera_clean)
            new_cam: Optional[Camera] = SimCamera(new_be)  # type: ignore[arg-type]
        else:
            import subprocess
            import urllib.request
            from ..backends.webrtc import UnitreeR1WebRTC, WebRTCCamera

            aes_key = os.environ.get("UNITREE_AES_128_KEY", "").strip()
            if not aes_key:
                try:
                    aes_key = subprocess.check_output(
                        ["security", "find-generic-password", "-a", "E39N1000Q5UB1F0D", "-s", "unitree-r1-aes-key", "-w"],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    ).strip()
                except Exception:
                    aes_key = ""
            if not aes_key:
                raise HTTPException(400, "No Unitree AES key in environment or Keychain (scripts/robot.sh save-key <key>)")

            candidates = [req.robot_ip.strip()] if req.robot_ip.strip() else [
                os.environ.get("UNITREE_ROBOT_IP", "").strip(),
                "10.68.10.69",
                "172.20.10.3",
                "172.20.10.4",
            ]
            candidates = [ip for ip in candidates if ip]
            chosen_ip = None
            for ip in candidates:
                try:
                    with urllib.request.urlopen(f"http://{ip}:9991/con_notify", timeout=2.0) as resp:
                        if resp.status == 200:
                            chosen_ip = ip
                            break
                except Exception:
                    continue
            if not chosen_ip:
                raise HTTPException(503, f"Robot not reachable on WebRTC port 9991 (tried {', '.join(candidates)}); check hotspot & power")
            try:
                new_be = UnitreeR1WebRTC(chosen_ip, aes_key, video=True)
                new_cam = WebRTCCamera(new_be)
            except BaseException as e:
                raise HTTPException(503, f"Could not connect to robot at {chosen_ip}: {e}")

        swap_backend(new_be, new_cam)
        return {"backend": backend.name, "switched": True}

    @app.get("/api/sim/scenes", dependencies=[Depends(auth)])
    def sim_scenes() -> Dict[str, object]:
        """The simulator's maps (simworld/scenes/*.json) and which one is loaded."""
        from ..simworld.scene import SCENES

        loaded = getattr(getattr(backend, "scene", None), "name", None)
        out, current = [], None
        for p in sorted(SCENES.glob("*.json")):
            try:
                d = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            title = d.get("name") or p.stem
            out.append({"name": p.stem, "title": title})
            if title == loaded:
                current = p.stem
        return {"scenes": out, "current": current, "sim": backend.name == "sim"}

    @app.post("/api/sim/scene", dependencies=[Depends(auth)])
    def sim_scene(req: SceneReq) -> Dict[str, object]:
        """Load another map into the simulator: a fresh sim on that scene (battery full), the robot at its start pose.
        The robot's memory is reset too: a map of the old scene is meaningless in the new one."""
        from ..backends.sim import make_sim
        from ..camera import SimCamera
        from ..simworld.scene import SCENES

        name = req.name.strip()
        if not name.replace("_", "").replace("-", "").isalnum() or not (SCENES / (name + ".json")).exists():
            raise HTTPException(404, "no such scene: %r" % req.name)
        if backend.name != "sim":
            raise HTTPException(409, "the bridge is driving the real robot; switch to the simulator first")
        stops[0] += 1
        sequences.cancel()
        pilot.cancel()
        arms.release()
        new_be = make_sim("r1air", battery_pct=100.0, scene=name, camera_clean=app.state.sim_camera_clean)
        swap_backend(new_be, SimCamera(new_be))  # type: ignore[arg-type]
        app.state.sim_scene = getattr(new_be, "scene", None)
        memory.reset()
        if build_3d:  # the reset ended the recording; build the new scene's map from scratch
            recon.shutdown()
            start_build_3d()
        return {"scene": name, "title": getattr(app.state.sim_scene, "name", name), "switched": True}

    @app.post("/api/arm-action", dependencies=[Depends(auth)])
    def run_arm_action(req: NameReq) -> Dict[str, object]:
        """Rooted only: run any of the 22 firmware upper-body actions in actions_list.yaml."""
        if not getattr(backend, "rooted", False):
            raise HTTPException(403, "Rooted mode is off; toggle Rooted on first")
        if not hasattr(backend, "unitree_arm_action"):
            raise HTTPException(404, "backend does not support firmware arm actions")
        stop_seen = stops[0]
        with cmd_lock:
            if stops[0] != stop_seen:
                raise HTTPException(409, "dropped: a stop arrived while this was waiting")
            st = robot_state()
            check_can_move(st, "run an arm action")
            restore.note("arms", st)
        try:
            code = backend.unitree_arm_action(req.name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(403, str(e))
        if code not in (0, -2):
            raise HTTPException(409, "robot refused the arm action (code %s)" % code)
        return {"code": code, "confirmed": code == 0, "name": req.name}

    @app.post("/api/taught/create", dependencies=[Depends(auth)])
    def create_taught(req: CreateMotionReq) -> Dict[str, object]:
        """Rooted only: synthesize and install a custom 17-DOF YAML motion into /unitree/etc/r1_arm_example/."""
        if not getattr(backend, "rooted", False):
            raise HTTPException(403, "Rooted mode is off; toggle Rooted on first")
        if not hasattr(backend, "create_custom_motion"):
            raise HTTPException(404, "backend does not support custom YAML motions")
        custom_spec = {"hold": req.hold, "time": req.time, "q": req.q} if req.time and req.q else None
        try:
            created = backend.create_custom_motion(req.name, custom_spec)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(403, str(e))
        return {"created": created, "taught": taught()}

    @app.post("/api/taught/play", dependencies=[Depends(auth)])
    def play_taught(req: NameReq) -> Dict[str, object]:
        """Play a taught arm motion by its exact saved name (never guessed). STOP stops it."""
        if not hasattr(backend, "play_taught"):
            raise HTTPException(404, "this robot connection has no taught motions")
        code, data = backend.taught_actions()
        names = taught_names(data)
        if req.name not in names:
            raise HTTPException(400, "no taught motion called %r on the robot; it has %s" % (req.name, names))
        if pilot.status()["running"] or sequences.status()["running"]:
            raise HTTPException(409, "the AI pilot or a sequence is running; stop it first")
        stop_seen = stops[0]
        with cmd_lock:
            if stops[0] != stop_seen:
                raise HTTPException(409, "dropped: a stop arrived while this was waiting")
            st = robot_state()
            check_can_move(st, "play a taught motion")
        # outside cmd_lock, like gestures: it may answer only when finished, and a STOP must not wait behind it
        lengths = {a.get("name"): a.get("time") for g in (data if isinstance(data, list) else []) if isinstance(g, list)
                   for a in g if isinstance(a, dict)}
        seconds = lengths.get(req.name)
        restore.note("arms", st, busy_s=(float(seconds) if isinstance(seconds, (int, float)) else 60.0) + 1.0)
        code = backend.play_taught(req.name, float(seconds) if isinstance(seconds, (int, float)) else 60.0)
        if code not in (0, -2):
            raise HTTPException(409, "robot refused the taught motion (code %s)" % code)
        return {"code": code, "confirmed": code == 0}

    # -- the robot's own routines: dances, kung fu (r1ai.performances) ---------------
    @app.get("/api/performances", dependencies=[Depends(auth)])
    def performances() -> Dict[str, object]:
        names = list(getattr(backend, "performances", []))
        return {
            "allowed": allow_performances,
            "routines": [{"name": n, "label": PERFORMANCES[n].label} for n in names],
            "performing": backend.state().get("performing"),
            "needs": "mode stance (standing still), battery %d%% or more, %.0f m clear all around, the remote in hand"
                     % (PERF_MIN_BATTERY_PCT, CLEAR_RADIUS_M),
        }

    @app.post("/api/perform", dependencies=[Depends(auth)])
    def perform(req: NameReq) -> Dict[str, object]:
        """Start a built-in routine. Not in the MCP tools: a person next to the robot starts these, never an AI."""
        if not allow_performances:
            raise HTTPException(403, "routines are off; start the bridge with --allow-performances")
        names = list(getattr(backend, "performances", []))
        if req.name not in names:
            raise HTTPException(400, "routine must be one of %s" % names)
        if pilot.status()["running"] or sequences.status()["running"]:
            raise HTTPException(409, "the AI pilot or a sequence is running; stop it first")
        stop_seen = stops[0]
        with cmd_lock:
            if stops[0] != stop_seen:
                raise HTTPException(409, "dropped: a stop arrived while this was waiting")
            if time.monotonic() < walks[1]:
                raise HTTPException(409, "the robot is still walking; wait until it stands still")
            st = backend.state()
            check_can_move(st, "start a routine")
            if st.get("mode") != "stance":
                raise HTTPException(409, "routines start only from standing still (mode stance); the robot is in %s" % st.get("mode"))
            pct = (st.get("battery") or {}).get("percent")
            if isinstance(pct, (int, float)) and pct < PERF_MIN_BATTERY_PCT:
                raise HTTPException(409, "battery %s%%: routines need %d%% or more" % (pct, PERF_MIN_BATTERY_PCT))
            restore.note("routine", dict(st, fallen=fallen(st)))
            code = backend.perform(req.name)
        if code != 0:
            raise HTTPException(409, "robot refused the routine (code %s): %s" % (code, backend.refusal(code) or "unknown code"))
        return {"code": code, "started": req.name}

    # -- JSON command sequences -------------------------------------------------
    # A sequence's steps carry the stop count from when it started: a stop at any time after that drops the step's
    # command, even one whose thread the runner has already left behind (sequence.py SequenceRunner._call). The pilot
    # and tasks call seq_move without it (the stop count at the call, as before).
    def seq_move(vals: Dict[str, float], since: Optional[int] = None) -> float:
        vx, vy, wz, duration, _ = plan_move(limits, vals.get("forward_m", 0.0), vals.get("left_m", 0.0), math.radians(vals.get("turn_deg", 0.0)))
        if duration > 0:
            do_walk(vx, vy, wz, duration, since=since)
        return duration

    def seq_gesture(name: str, since: Optional[int] = None) -> None:
        do_gesture(name, since=since)

    def seq_stop() -> None:
        memory.on_stop()  # the map must stop with the robot, or a stopped walk still counts its whole distance
        with cmd_lock:
            backend.stop()

    sequences = SequenceRunner(seq_move, seq_gesture, seq_stop)

    @app.post("/api/sequence", dependencies=[Depends(auth)])
    def run_sequence(body: SequenceReq) -> Dict[str, object]:
        if pilot.status()["running"]:
            raise HTTPException(409, "the AI pilot is driving; stop it first")
        try:
            steps = validate_sequence(body.steps, list(getattr(backend, "gestures", GESTURES)))
            sequences.start(steps, since=stops[0])
        except SequenceError as e:
            raise HTTPException(400, str(e))
        return sequences.status()

    @app.get("/api/sequence", dependencies=[Depends(auth)])
    def sequence_status() -> Dict[str, object]:
        return sequences.status()

    @app.get("/api/sequences", dependencies=[Depends(auth)])
    def saved_sequences() -> Dict[str, object]:
        """The example sequences shipped in sequences/*.json."""
        out = {}
        for f in sorted(SEQUENCES.glob("*.json")):
            try:
                out[f.stem] = json.loads(f.read_text())
            except ValueError:
                continue
        return out

    # -- AI pilot: walk toward a goal described in words ---------------------------
    def pilot_ready() -> bool:
        for _ in range(8):  # state arrives ~1 Hz over Wi-Fi; allow a short gap
            st = backend.state()
            pct = (st.get("battery") or {}).get("percent")
            if isinstance(pct, (int, float)) and pct < LOW_BATTERY_PILOT:
                return False  # don't start or keep walking a long route on an almost empty battery
            if st.get("connected") and st.get("mode") == "locomotion" and not fallen(st):
                return True
            time.sleep(0.3)
        return False

    def pilot_look(goal: str, history: List[str]) -> Dict[str, Any]:
        if analyzer is None:
            raise RuntimeError("no camera, so no pilot")
        return analyzer.pilot_step(goal, history)

    def pilot_sense() -> Optional[Dict[str, Any]]:
        """The robot's own readings at look time (Wi-Fi robot: its motion estimate and obstacle ranges), so a
        pilot log shows them next to what the AI said. Only logged for now: nothing decides on them yet."""
        sport = backend.state().get("sport") or {}
        out = {k: sport[k] for k in ("position", "velocity", "yaw_speed", "range_obstacle") if k in sport}
        return out or None

    last_pilot_photo: List[Optional[bytes]] = [None]

    def pilot_snap(target_label: str) -> Optional[Dict[str, Any]]:
        if camera is None:
            return None
        jpg = camera.jpeg(width=1280, quality=90)
        if jpg is None:
            return None
        last_pilot_photo[0] = jpg
        stamp = time.strftime("%Y%m%d-%H%M%S")
        saved_path = None
        if memory.session is not None:
            shots_dir = memory.session / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            p = shots_dir / f"photo_{stamp}.jpg"
            p.write_bytes(jpg)
            saved_path = str(p)
        return {"target": target_label, "at": time.strftime("%H:%M:%S"), "url": "/api/pilot/photo.jpg", "file": saved_path, "bytes": len(jpg)}

    if pilot_max_step_m is None:  # the long steps are measured on the sim's camera only
        pilot_max_step_m = FAR_STEP_M if backend.name == "sim" else REAL_MAX_STEP_M
    if not (0.1 <= pilot_max_step_m <= FAR_STEP_M) or not (0.0 <= pilot_settle_s <= 5.0):
        raise ValueError("pilot max step 0.1-%.1f m, settle 0-5 s" % FAR_STEP_M)
    pilot = PilotRunner(pilot_look, seq_move, seq_stop, pilot_ready, settle_s=pilot_settle_s, max_step_m=pilot_max_step_m,
                        sense=pilot_sense, snap=pilot_snap)
    app.state.pilot = pilot
    jev = jev_looker if jev_looker is not None else (JevLooker(camera) if camera is not None else None)
    obs_fast = ObstacleScanner(mode="fast")
    obs_auto = ObstacleScanner(mode="auto")

    def run_camera_scan(mode_name: str = "fast") -> Optional[Dict[str, Any]]:
        if camera is None:
            return None
        rgb = camera.frame()
        if rgb is None:
            return None
        cam_kind = "pinhole" if getattr(backend, "name", "") == "sim" and getattr(backend, "profile_name", "ideal") != "r1air" else "equidistant"
        scanner = obs_fast if mode_name == "fast" else obs_auto
        sc = scanner.scan(rgb, camera_kind=cam_kind)
        memory.on_scan(sc)
        return sc.as_dict()

    @app.get("/api/camera/floor_rings", dependencies=[Depends(auth)])
    def floor_rings(radii: str = "1,2") -> Dict[str, object]:
        """Distance rings for the camera feed: floor circles around the robot, as runs of [u/w, v/h] in the image."""
        from ..recon.geometry import floor_ring, r1_fisheye, sim_pinhole

        try:
            rs = [float(x) for x in radii.split(",") if x.strip()]
        except ValueError:
            raise HTTPException(400, "radii must be numbers in metres, e.g. 1,2")
        if not rs or len(rs) > 6 or not all(math.isfinite(r) and 0.2 <= r <= 20 for r in rs):
            raise HTTPException(400, "give 1-6 radii between 0.2 and 20 m")
        if camera is None:
            raise HTTPException(404, "bridge started without a camera")
        rgb = camera.frame()
        h, w = (rgb.shape[:2] if rgb is not None else (720, 1280))
        is_sim = getattr(backend, "name", "") == "sim"
        pinhole = is_sim and getattr(backend, "profile_name", "ideal") != "r1air"
        model = sim_pinhole(w, h) if pinhole else r1_fisheye(w, h, sim=is_sim)
        # the body's lean moves the camera with it: R1_CAM_PITCH_DEG is the camera at body pitch 0, and the AIR stands
        # leaning 0-8 deg forward (IMU), which put the 3 m ring at the true 3.4 m (2026-11-03). Pinhole sim: no tilt.
        body_pitch = 0.0
        if not pinhole:
            try:
                rpy = backend.state().get("rpy") or [0.0, 0.0, 0.0]
                bp = float(rpy[1])
                if math.isfinite(bp) and abs(bp) < 0.5:
                    body_pitch = bp
            except Exception:
                pass
            model.pitch_deg += math.degrees(body_pitch)
        return {"kind": model.kind, "height_m": model.height_m, "pitch_deg": round(model.pitch_deg, 2),
                "body_pitch_deg": round(math.degrees(body_pitch), 2),
                "rings": [{"radius_m": r, "runs": floor_ring(model, r)} for r in rs]}

    @app.get("/api/obstacle", dependencies=[Depends(auth)])
    def obstacle_status(mode: str = "fast") -> Dict[str, object]:
        """Scan the current camera frame for obstacles (-50..+50 deg polar clearance) and update the 2D occupancy grid."""
        if mode not in ("fast", "auto", "depth"):
            raise HTTPException(400, "mode must be 'fast', 'auto' or 'depth'")
        if camera is None:
            raise HTTPException(404, "bridge started without a camera")
        sc = run_camera_scan(mode)
        if sc is None:
            raise HTTPException(503, "no fresh camera frame")
        return {"scan": sc, "obstacles": memory.occupancy.occupied_cells()}

    @app.post("/api/pilot", dependencies=[Depends(auth)])
    def start_pilot(body: PilotReq) -> Dict[str, object]:
        """Start walking toward a goal (mode "find": only turn to face it). Every move goes through the same caps and checks as manual driving."""
        if analyzer is None:
            raise HTTPException(404, "no camera, so no pilot")
        if sequences.status()["running"]:
            raise HTTPException(409, "a sequence is running; stop it first")
        if pilot.status()["running"] and body.replace:
            stop()  # the same stop as the STOP button: queued walks drop, the robot halts, then the new run starts
            deadline = time.time() + 3.0
            while pilot.status()["running"] and time.time() < deadline:
                time.sleep(0.05)
        if pilot.status()["running"]:
            raise HTTPException(409, "the pilot is already running; stop it first")
        _finite(max_forward_m=body.max_forward_m)
        engine = body.engine or ("jev" if jev is not None and jev.available() else "gemini")
        if engine == "jev":
            if jev is None or not jev.available():
                raise HTTPException(400, "Jev needs OPENROUTER_API_KEY in the bridge's environment; use engine 'gemini' or set the key")
            look = jev.pilot_step
        elif engine == "gemini":
            look = None
        else:
            raise HTTPException(400, "engine must be 'jev' or 'gemini'")
        try:
            from ..planner import (
                PolarScan as _PScan,
                check_unexpected_obstacle,
                fused_obstacles_from_session,
                plan_to_target,
                plan_walk_around,
            )
            from ..vision import SceneAnalyzer

            is_real_analyzer = isinstance(analyzer, SceneAnalyzer)
            roam_asked = body.mode == "roam" or body.goal.strip().lower() in ("walk around", "roam", "explore", "wander")
            # explore checks its stop condition with the scene analyzer itself (roam_look), so it needs no Jev
            if body.stop_when.strip() and engine != "jev" and not (roam_asked and is_real_analyzer):
                raise ValueError("stop_when needs the Jev engine (fast yes/no answers)")
            scan = body.scan
            max_steps = body.max_steps
            max_forward_m = body.max_forward_m
            mode_val = body.mode

            def _pose_and_world():
                if backend.name == "sim" and hasattr(backend, "world"):
                    st_pose = backend.state().get("pose") or {}
                    return (
                        float(st_pose.get("x", 0.0)),
                        float(st_pose.get("y", 0.0)),
                        float(st_pose.get("heading_deg", 0.0)),
                        backend.world(),
                    )
                snap = memory.snapshot()
                p = snap["pose"]
                return float(p["x"]), float(p["y"]), float(p["yaw_deg"]), None

            def _fresh_polar_scan(has_world: bool = False) -> Optional[_PScan]:
                if camera is None or has_world:
                    return None
                rgb_f = camera.frame()
                if rgb_f is None:
                    return None
                cam_k = "pinhole" if getattr(backend, "name", "") == "sim" and getattr(backend, "profile_name", "ideal") != "r1air" else "equidistant"
                sc_obj = obs_fast.scan(rgb_f, camera_kind=cam_k)
                memory.on_scan(sc_obj)
                return sc_obj

            def _depth_occ(has_world: bool = False) -> List[Dict[str, float]]:
                fused = fused_obstacles_from_session(memory.session)
                if has_world:
                    return fused
                return fused + memory.occupancy.occupied_cells()

            active_goal_xy: List[Optional[Tuple[float, float]]] = [None]

            def _mid_step_reflex() -> Optional[str]:
                rx, ry, yaw_deg, w_map = _pose_and_world()
                occ = _depth_occ(w_map is not None)
                return check_unexpected_obstacle(rx, ry, yaw_deg, world=w_map, occ_cells=occ, goal_xy=active_goal_xy[0])

            # Resolve typed object name on the map if map_target was not explicitly attached (e.g. typing "obstacle 121")
            resolved_xy: Optional[Tuple[float, float, str]] = None
            if is_real_analyzer and body.map_target is None and mode_val == "walk":
                g_low = body.goal.strip().lower()
                if backend.name == "sim" and hasattr(backend, "world"):
                    w_map = backend.world()
                    for grp in ("boxes", "pillars"):
                        for item in w_map.get(grp) or []:
                            if str(item.get("name") or "").strip().lower() == g_low:
                                resolved_xy = (float(item["pos"][0]), float(item["pos"][1]), str(item.get("name")))
                                break
                        if resolved_xy:
                            break
                if resolved_xy is None:
                    for lm in memory.snapshot().get("landmarks") or []:
                        if str(lm.get("label") or "").strip().lower() == g_low:
                            resolved_xy = (float(lm["x"]), float(lm["y"]), str(lm["label"]))
                            break

            using_astar_planner = False
            if is_real_analyzer and (mode_val == "roam" or body.goal.strip().lower() in ("walk around", "roam", "explore", "wander")):
                using_astar_planner = True
                mode_val = "walk"
                max_steps = max(max_steps, 80)
                max_forward_m = max(max_forward_m, 30.0)
                roam_state: List[Optional[Tuple[float, float]]] = [None]
                roam_looks = [0]

                def roam_look(goal, history, stop_when=""):
                    t0 = time.time()
                    rx, ry, yaw_deg, w_map = _pose_and_world()
                    sc_obj = _fresh_polar_scan(w_map is not None)
                    occ = _depth_occ(w_map is not None)
                    analysis, new_fr = plan_walk_around(rx, ry, yaw_deg, memory.path, roam_state[0], world=w_map, occ_cells=occ, scan=sc_obj)
                    roam_state[0] = new_fr
                    active_goal_xy[0] = new_fr
                    memory.planned_path = analysis.get("planned_path") or []
                    # "explore until <x>": the depth map picks where to go; on the first and every 2nd look after it the
                    # scene analyzer is asked whether <x> is in view, and a yes ends the run (pilot: P_STOP_WHEN)
                    roam_looks[0] += 1
                    if stop_when and (roam_looks[0] - 1) % 2 == 0:
                        try:
                            seen = analyzer.pilot_step(stop_when, [])["analysis"]
                            analysis["stop_check"] = {"target": stop_when, "visible": bool(seen.get("goal_visible")),
                                                      "bearing": seen.get("goal_bearing"), "distance_m": seen.get("goal_distance_m"),
                                                      "summary": seen.get("summary")}
                            if seen.get("goal_visible"):
                                analysis["probabilities"] = {"stop_when": 0.9}
                                analysis["goal_bearing"] = seen.get("goal_bearing")
                        except Exception as e:  # a failed check never ends the walk; the next one may answer
                            analysis["stop_check"] = {"target": stop_when, "error": "%s: %s" % (type(e).__name__, e)}
                    return {"analysis": analysis, "model": "depth-roam-5-10s", "at": time.strftime("%H:%M:%S"), "seconds": round(time.time() - t0, 3)}

                look = roam_look
            elif body.map_target is not None:
                from ..map_targets import target_hint

                if body.target_box is not None:
                    raise ValueError("select either a map object or a camera box")
                initial = target_hint(body.map_target, backend, memory)
                scan = "left" if initial["bearing_deg"] >= 0 else "right"
                base_look = look or pilot_look

                if is_real_analyzer:
                    using_astar_planner = True
                    max_steps = max(max_steps, 60)
                    max_forward_m = max(max_forward_m, 25.0)
                    active_goal_xy[0] = (initial["x"], initial["y"])

                    def astar_map_look(goal, history, stop_when=""):
                        t0 = time.time()
                        current = target_hint(body.map_target, backend, memory)
                        active_goal_xy[0] = (current["x"], current["y"])
                        rx, ry, yaw_deg, w_map = _pose_and_world()
                        sc_obj = _fresh_polar_scan(w_map is not None)
                        occ = _depth_occ(w_map is not None)
                        analysis = plan_to_target(rx, ry, yaw_deg, current["x"], current["y"], label=current["label"],
                                                  world=w_map, occ_cells=occ, scan=sc_obj)
                        memory.planned_path = analysis.get("planned_path") or []
                        return {"analysis": analysis, "model": "depth-astar", "at": time.strftime("%H:%M:%S"), "seconds": round(time.time() - t0, 3)}

                    look = astar_map_look
                else:
                    def map_look(goal, history, stop_when=""):
                        current = target_hint(body.map_target, backend, memory)
                        augmented = goal + "\n" + current["hint"]
                        return base_look(augmented, history, stop_when=stop_when) if stop_when else base_look(augmented, history)

                    look = map_look
            elif resolved_xy is not None:
                using_astar_planner = True
                gx, gy, glabel = resolved_xy
                active_goal_xy[0] = (gx, gy)
                max_steps = max(max_steps, 60)
                max_forward_m = max(max_forward_m, 25.0)

                def resolved_astar_look(goal, history, stop_when=""):
                    t0 = time.time()
                    rx, ry, yaw_deg, w_map = _pose_and_world()
                    sc_obj = _fresh_polar_scan(w_map is not None)
                    occ = _depth_occ(w_map is not None)
                    analysis = plan_to_target(rx, ry, yaw_deg, gx, gy, label=glabel, world=w_map, occ_cells=occ, scan=sc_obj)
                    memory.planned_path = analysis.get("planned_path") or []
                    return {"analysis": analysis, "model": "depth-astar", "at": time.strftime("%H:%M:%S"), "seconds": round(time.time() - t0, 3)}

                look = resolved_astar_look
            # If the user clicked a specific bounding box, crop it as a visual reference for the AI model
            # and record its initial estimated waypoint on the memory map.
            tb = body.target_box
            if jev is not None:
                jev.set_target_reference(None, "")
            if isinstance(tb, dict) and camera is not None:
                bx, by, bw, bh = float(tb.get("x", 0)), float(tb.get("y", 0)), float(tb.get("w", 0)), float(tb.get("h", 0))
                if 0 <= bx < 1 and 0 <= by < 1 and 0 < bw <= 1 and 0 < bh <= 1:
                    rgb = camera.frame()
                    if rgb is not None and jev is not None:
                        crop_jpg = encode_jpeg(crop_box(rgb, bx, by, bw, bh), width=256, quality=82)
                        cam_kind = "pinhole" if getattr(backend, "name", "") == "sim" and getattr(backend, "profile_name", "ideal") != "r1air" else "equidistant"
                        loc3d = locate_box_3d({"x": bx, "y": by, "w": bw, "h": bh}, rgb, camera_kind=cam_kind)
                        b_deg = float(tb.get("bearing_deg", loc3d["bearing_deg"]))
                        d_m = float(tb.get("distance_m", loc3d["distance_m"]))
                        jev.set_target_reference(crop_jpg, f"initial target bearing {b_deg:+.0f} deg, ~{d_m:.1f} m")
                        try:
                            memory.add_landmark(str(tb.get("label") or body.goal)[:32], b_deg, d_m, "pilot-target", "walk-to target")
                        except Exception:
                            pass
            pilot._reflex = _mid_step_reflex if (is_real_analyzer or body.avoid_obstacles is True) else None
            if using_astar_planner:
                pilot._scanner = None
            elif body.avoid_obstacles is True:
                pilot._scanner = lambda: run_camera_scan("fast")
            elif body.avoid_obstacles is False:
                pilot._scanner = None
            else:
                is_real_looker = (engine == "jev" and isinstance(jev, JevLooker)) or (engine == "gemini" and is_real_analyzer)
                pilot._scanner = (lambda: run_camera_scan("fast")) if is_real_looker else None
            extra_kw: Dict[str, Any] = {}
            if body.then_find.strip():
                extra_kw["then_find"] = body.then_find.strip()
            if body.take_photo:
                extra_kw["take_photo"] = True
            pilot.start(body.goal, max_steps, max_forward_m, look=look, engine=engine, scan=scan,
                        mode=mode_val, stop_when=body.stop_when, **extra_kw)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return pilot.status()

    @app.post("/api/locate-target", dependencies=[Depends(auth)])
    def locate_target(req: LocateTargetReq) -> Dict[str, object]:
        """Crop a clicked target box (or use an existing reference crop) and ask Jev where that exact target is now."""
        if camera is None:
            raise HTTPException(404, "no camera")
        ref_b64 = req.ref_crop_b64
        if not ref_b64 and req.x is not None and req.y is not None and req.w is not None and req.h is not None:
            rgb = camera.frame()
            if rgb is not None and 0 <= req.x < 1 and 0 <= req.y < 1 and 0 < req.w <= 1 and 0 < req.h <= 1:
                crop_jpg = encode_jpeg(crop_box(rgb, req.x, req.y, req.w, req.h), width=256, quality=82)
                import base64 as _b64

                ref_b64 = _b64.b64encode(crop_jpg).decode()
                if jev is not None:
                    jev.set_target_reference(crop_jpg, "")
                if req.expected_bearing_deg is None:
                    return {"ref_crop_b64": ref_b64, "visible": True, "box": {"x": req.x, "y": req.y, "w": req.w, "h": req.h}}
        if jev is None or not jev.available():
            return {"ref_crop_b64": ref_b64, "visible": False, "box": None, "note": "no Jev key"}
        try:
            out = jev.locate_target(req.label, ref_crop_b64=ref_b64, expected_bearing_deg=req.expected_bearing_deg,
                                    expected_distance_m=req.expected_distance_m)
            out["ref_crop_b64"] = ref_b64
            return out
        except Exception as e:
            raise HTTPException(502, str(e)[:200])

    @app.get("/api/pilot", dependencies=[Depends(auth)])
    def pilot_status() -> Dict[str, object]:
        # default_engine: what a run without an explicit engine uses ("jev" needs the OpenRouter key)
        return dict(pilot.status(), default_engine="jev" if jev is not None and jev.available() else "gemini")

    @app.get("/api/pilot/photo.jpg", dependencies=[Depends(auth)])
    def pilot_photo() -> Response:
        if last_pilot_photo[0] is None:
            raise HTTPException(404, "no photo captured by the pilot yet")
        return Response(last_pilot_photo[0], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # -- tasks: a sentence as a chain of skills (r1ai.tasks) ----------------------
    # Every skill moves through the same paths as the rest of the bridge: the pilot (find, walk_to), seq_move (reach's
    # small steps: speed caps, fresh state, STOP), the taught-motion routes (press: rooted, stop and can-move checks).
    task_ctx: Dict[str, Any] = {}

    def _task_locator():
        if task_ctx.get("locator") is None:
            from ..locate import Locator
            from ..recon.geometry import r1_fisheye, sim_pinhole
            from ..recon.live import Depth

            try:
                depth, kind = Depth("moge"), "moge"  # steady scale from look to look (locate.py)
            except Exception:
                depth, kind = Depth("yolo"), "yolo"
            is_sim = getattr(backend, "name", "") == "sim"
            ideal = is_sim and getattr(backend, "profile_name", "ideal") != "r1air"
            model = sim_pinhole(1280, 800) if ideal else r1_fisheye(1280, 720, sim=is_sim)
            # the real head camera is 6.2 cm ahead of the pelvis; the sim's sits right above it (press.py)
            task_ctx["locator"] = Locator(model, depth, kind, cam_forward_m=0.0 if is_sim else 0.062)
        return task_ctx["locator"]

    def _wait_moves(cancel: threading.Event, seconds: float) -> bool:
        """True when the time passed, False on cancel (a STOP)."""
        return not cancel.wait(seconds + max(0.4, pilot_settle_s))

    def _task_move(vals: Dict[str, float]) -> float:
        """seq_move, waiting out a gap in the robot's state (it arrives about once a second over Wi-Fi, with the odd longer
        gap) like the pilot does: up to three tries a second apart, only for that refusal."""
        for i in range(4):
            try:
                return seq_move(vals)
            except HTTPException as e:
                if "fresh" not in str(e.detail) or i == 3:
                    raise
                time.sleep(1.0)
        return 0.0

    def skill_pilot(step: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        mode = "find" if step["skill"] == "find" else "walk"
        start_pilot(PilotReq(goal=step["target"], mode=mode, replace=True, max_steps=25 if mode == "walk" else 15))
        time.sleep(0.2)
        while pilot.status()["running"]:
            if cancel.wait(0.2):
                pilot.cancel()
                return {"ok": False, "detail": "stopped"}
        res = str(pilot.status().get("result") or "")
        return {"ok": "reached" in res or res.startswith("found"), "detail": res}

    def _task_pose():
        """(x, y, heading deg, world or None): the sim's true pose and walls; on a robot the memory's pose, no walls."""
        if getattr(backend, "name", "") == "sim" and hasattr(backend, "world"):
            pz = backend.state().get("pose") or {}
            return float(pz.get("x", 0.0)), float(pz.get("y", 0.0)), float(pz.get("heading_deg", 0.0)), backend.world()
        pz = memory.snapshot()["pose"]
        return float(pz["x"]), float(pz["y"]), float(pz["yaw_deg"]), None

    def _go_to(cancel: threading.Event, gx: float, gy: float, gh_deg: float, plan: bool) -> bool:
        """Walk to map point (gx, gy) and turn to heading gh_deg; along an A* path around walls and known obstacles when
        plan, else straight (the last centimetres: the planner keeps more margin from walls than the arm reaches).
        False on STOP."""
        from ..planner import astar_plan, build_costmap

        rx, ry, ydeg, world = _task_pose()
        pts = [(gx, gy)]
        if plan and math.hypot(gx - rx, gy - ry) > 0.5:
            occ = [] if world else memory.occupancy.occupied_cells()
            cm = build_costmap(rx, ry, math.radians(ydeg), world=world, occ_cells=occ, goal_xy=(gx, gy))
            pts = astar_plan(cm, rx, ry, gx, gy)[1:][:8] or pts
            if math.hypot(pts[-1][0] - gx, pts[-1][1] - gy) > 0.02:
                pts.append((gx, gy))  # the planner stops at its margin; the rest goes straight
        for wx, wy in pts:
            rx, ry, ydeg, _ = _task_pose()
            dist = math.hypot(wx - rx, wy - ry)
            if dist < 0.03:
                continue
            turn = (math.degrees(math.atan2(wy - ry, wx - rx)) - ydeg + 180.0) % 360.0 - 180.0
            if abs(turn) > 3.0 and not _wait_moves(cancel, _task_move({"turn_deg": turn})):
                return False
            if not _wait_moves(cancel, _task_move({"forward_m": min(dist, 1.0)})):
                return False
        return _turn_to(cancel, gh_deg)

    def _turn_to(cancel: threading.Event, heading_deg: float, tol: float = 3.0) -> bool:
        """Turn to a map heading, checking the pose after each turn (turns are open loop, about +-30 %); False on STOP."""
        for _ in range(4):
            _, _, ydeg, _ = _task_pose()
            turn = (heading_deg - ydeg + 180.0) % 360.0 - 180.0
            if abs(turn) <= tol:
                return True
            if not _wait_moves(cancel, _task_move({"turn_deg": turn})):
                return False
        return True

    def skill_reach(step: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """Get the target (a button, a switch) inside the right arm's reach (press.reach_box), in three phases:
        1. far fix: from about 1-1.8 m, the wall from where the floor ends in the image (locate.wall_from_scan, no depth
           model; monocular depth only as a fallback) and the target where the camera ray meets it; two looks averaged,
           then again from straight in front, 1 m out (head-on, an error in the wall's distance only changes the depth,
           which the press's push absorbs). In the sim within 1-7 cm of the true button;
        2. go: plan a path (A*, around walls and known obstacles) to where to stand (locate.standoff: facing the wall,
           the target at press.reach_centre) and face the wall;
        3. close check: one look, used only if it agrees with the far fix (carried by the robot's own pose) within 8 cm,
           since up close the model sometimes boxes something else; one small correction if the target isn't inside
           the reach box yet."""
        from ..locate import pixel_ray, ray_on_plane, standoff, wall_from_scan
        from ..press import reach_box, reach_centre

        if camera is None or jev is None or not jev.available():
            return {"ok": False, "detail": "needs the camera and the Jev model (OpenRouter key)"}
        rb = reach_box()
        aim = reach_centre()[:2]
        loc = _task_locator()
        trace: List[str] = []  # what each look measured and where the robot went, for the task log

        def fail(detail: str) -> Dict[str, Any]:
            return {"ok": False, "detail": detail, "trace": trace}

        def to_body(pt_map, n_map=None):
            rx, ry, ydeg, _ = _task_pose()
            c, s_ = math.cos(math.radians(ydeg)), math.sin(math.radians(ydeg))
            rel = np.asarray(pt_map[:2]) - (rx, ry)
            pb = np.array([c * rel[0] + s_ * rel[1], -s_ * rel[0] + c * rel[1], pt_map[2]])
            if n_map is None:
                return pb
            return pb, np.array([c * n_map[0] + s_ * n_map[1], -s_ * n_map[0] + c * n_map[1], 0.0])

        def to_map(pb):
            rx, ry, ydeg, _ = _task_pose()
            c, s_ = math.cos(math.radians(ydeg)), math.sin(math.radians(ydeg))
            return [rx + c * pb[0] - s_ * pb[1], ry + s_ * pb[0] + c * pb[1], float(pb[2])]

        prev = task_ctx.get("reach")  # the fix from the try before a missed press
        if not (prev and prev.get("label") == step["target"] and time.time() - prev["at"] < 120.0):
            prev = None

        def look():
            """(box, rgb, bearing deg) or None."""
            seen = jev.locate_target(step["target"])
            rgb = camera.frame()
            if not seen.get("visible") or rgb is None:
                return None
            bx = seen["box"]
            d = pixel_ray(loc.model.scaled(rgb.shape[1], rgb.shape[0]), (bx["x"] + bx["w"] / 2) * rgb.shape[1], (bx["y"] + bx["h"] / 2) * rgb.shape[0])
            return bx, rgb, -math.degrees(math.atan2(d[0], d[2]))

        def turn(deg: float) -> bool:
            return _wait_moves(cancel, _task_move({"turn_deg": max(-60.0, min(60.0, deg))}))

        def far_fix(tries: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
            """Two looks at the target and its wall from about 0.8-1.9 m, averaged: (point, normal) in the map frame."""
            fixes: List[Tuple[np.ndarray, np.ndarray]] = []
            backed = False
            for _ in range(tries):
                if cancel.is_set():
                    return None
                lk = look()
                if lk is None:
                    trace.append("can't see %s" % step["target"])
                    return None
                bx, rgb, bearing = lk
                if abs(bearing) > 30.0:  # near the lens' edge the view is too distorted to measure: face it first
                    trace.append("target %+.0f deg off to the side: turning to it" % bearing)
                    if not turn(bearing):
                        return None
                    continue
                # the wall from the floor edge (no depth model), the target where the camera ray meets it; depth as a
                # fallback
                ideal_ = getattr(backend, "profile_name", "r1air") != "r1air" and getattr(backend, "name", "") == "sim"
                wl = wall_from_scan(obs_fast.scan(rgb, camera_kind="pinhole" if ideal_ else "equidistant"), bearing)
                q = ray_on_plane(loc.model, rgb.shape[:2], bx, wl[0], wl[1], loc.cam_forward_m) if wl is not None else None
                if q is not None and 0.8 <= math.hypot(q[0], q[1]) <= 1.9:
                    p, info = q, {"normal_body": [float(wl[1][0]), float(wl[1][1])], "scale_from": "floor", "from": "floor edge"}
                else:
                    p, info = loc.point(rgb, bx)
                if p is None:
                    if "farther" in info.get("why", "") and not backed:  # too close to scale the depth: one step back
                        backed = True
                        trace.append("too close to measure: a step back")
                        if not _wait_moves(cancel, _task_move({"forward_m": -0.3})):
                            return None
                        continue
                    trace.append(info.get("why", "couldn't measure it"))
                    return None
                dist = math.hypot(p[0], p[1])
                trace.append("look: (%.2f, %+.2f, %.2f) %s%s" % (p[0], p[1], p[2], info.get("from") or info.get("scale_from", ""), ", wall" if info.get("normal_body") else ""))
                if dist > 1.9:  # too far for a good fix: walk to about 1.3 m from it, around obstacles
                    k = (dist - 1.3) / dist
                    g = to_map(np.array([p[0] * k, p[1] * k, 0.0]))
                    _, _, ydeg, _ = _task_pose()
                    if not _go_to(cancel, g[0], g[1], ydeg + math.degrees(math.atan2(p[1], p[0])), plan=True):
                        return None
                    continue
                if not info.get("normal_body") or (info.get("scale_from") != "floor" and dist < 0.9):
                    continue  # a carried depth scale is fine from about 1 m; closer, a wall filling the view isn't
                rx, ry, ydeg, _ = _task_pose()
                c, s_ = math.cos(math.radians(ydeg)), math.sin(math.radians(ydeg))
                n = info["normal_body"]
                fixes.append((np.array(to_map(p)), np.array([c * n[0] - s_ * n[1], s_ * n[0] + c * n[1]])))
                if len(fixes) == 2:
                    break
            if not fixes:
                return None
            if len(fixes) == 2 and np.linalg.norm(fixes[0][0] - fixes[1][0]) < 0.1:
                pt, nn = (fixes[0][0] + fixes[1][0]) / 2, fixes[0][1] + fixes[1][1]
            else:
                pt, nn = fixes[-1]
            return pt, nn / np.linalg.norm(nn)

        # 1. far fix, then a second one from straight in front of it, about 1 m out: seen obliquely, a small error in the
        # wall's distance slides the point sideways along the ray; head-on it only changes the depth, which the press's
        # push absorbs. Skipped on the retry after a missed press: the fix still holds
        if prev:
            point_m, n_m = prev["point"], prev["normal"]
        else:
            fx = far_fix(6)
            if fx is None:
                return fail("couldn't measure %s and its wall from a distance" % step["target"])
            point_m, n_m = fx
            trace.append("fix: (%.2f, %.2f, %.2f) on a wall facing %+.0f deg (map)" % (point_m[0], point_m[1], point_m[2], math.degrees(math.atan2(n_m[1], n_m[0]))))
            pb, nb = to_body(point_m, n_m)
            sx, sy, sh = standoff(pb, [nb[0], nb[1]], (1.0, aim[1]))
            g = to_map(np.array([sx, sy, 0.0]))
            _, _, ydeg, _ = _task_pose()
            if not _go_to(cancel, g[0], g[1], ydeg + math.degrees(sh), plan=True):
                return fail("stopped")
            fx = far_fix(4)
            if fx is not None and np.linalg.norm(fx[0] - point_m) < 0.25:
                point_m, n_m = fx
                trace.append("head-on fix: (%.2f, %.2f, %.2f) on a wall facing %+.0f deg (map)" % (point_m[0], point_m[1], point_m[2], math.degrees(math.atan2(n_m[1], n_m[0]))))

        # 2. go
        for rnd in range(2):
            pb, nb = to_body(point_m, n_m)
            sx, sy, sh = standoff(pb, [nb[0], nb[1]], aim)
            g = to_map(np.array([sx, sy, 0.0]))
            _, _, ydeg, _ = _task_pose()
            if not _go_to(cancel, g[0], g[1], ydeg + math.degrees(sh), plan=rnd == 0):
                return fail("stopped")
            ax_, ay_, ah_, _ = _task_pose()
            trace.append("stand at (%.2f, %.2f) %+.0f deg: now at (%.2f, %.2f) %+.0f deg" % (g[0], g[1], (ydeg + math.degrees(sh) + 180) % 360 - 180, ax_, ay_, ah_))

            # 3. close check. Up close the distance to the wall comes from where the floor ends in the image (the camera's
            # height and tilt are known: the obstacle scan, no depth model); the target is where the close look's ray
            # meets the wall there (works from about 0.8 m; at the press distance the wall's foot is out of view). Else a
            # close look onto the far-measured wall if it agrees within 8 cm, else the far fix
            pb, nb = to_body(point_m, n_m)
            lk = look()
            src = "far fix"
            q_wall = None
            if lk is not None:
                ideal_ = getattr(backend, "profile_name", "r1air") != "r1air" and getattr(backend, "name", "") == "sim"
                sc_ = obs_fast.scan(lk[1], camera_kind="pinhole" if ideal_ else "equidistant")
                b_ = math.radians(lk[2])
                r_ = sc_.raw_at(lk[2])
                if r_ < 1.5:
                    fp = np.array([r_ * math.cos(b_) + loc.cam_forward_m, r_ * math.sin(b_), 0.0])  # where the wall meets the floor
                    q_wall = ray_on_plane(loc.model, lk[1].shape[:2], lk[0], fp, nb, loc.cam_forward_m)
            if q_wall is not None and np.linalg.norm(q_wall - pb) < 0.25:
                pb, src = q_wall, "close look onto the wall at %.2f m (floor edge)" % r_
                point_m = np.array(to_map(pb))
            elif lk is not None:
                q = ray_on_plane(loc.model, lk[1].shape[:2], lk[0], np.array([pb[0], pb[1], point_m[2]]), nb, loc.cam_forward_m)
                if q is not None and np.linalg.norm(q - pb) < 0.08:
                    pb, src = (pb + q) / 2, "far fix + close look"
                elif q is not None:
                    trace.append("close look disagrees by %.0f cm: kept the far fix" % (100 * np.linalg.norm(q - pb)))
            trace.append("target at (%.2f, %+.2f, %.2f) from the %s" % (pb[0], pb[1], pb[2], src))
            task_ctx["reach"] = {"label": step["target"], "at": time.time(), "point": np.asarray(point_m), "normal": n_m}
            if rb["x_min"] - 0.01 <= pb[0] <= rb["x_max"] + 0.01 and rb["y_min"] - 0.01 <= pb[1] <= rb["y_max"] + 0.01:
                z = float(pb[2])
                if z < rb["z_min"] - 0.05 or z > rb["z_max"] + 0.05:
                    return dict(fail("%s is %.2f m up: the arm reaches %.2f-%.2f m" % (step["target"], z, rb["z_min"], rb["z_max"])),
                                point_body=[round(float(v), 3) for v in pb])
                # within a button's size of the band (measurements are a few cm off): aim at its edge
                pt = np.array([min(max(pb[0], rb["x_min"]), rb["x_max"]), min(max(pb[1], rb["y_min"]), rb["y_max"]),
                               min(max(z, rb["z_min"]), rb["z_max"])])
                task_ctx["target"] = {"point": [float(v) for v in pt], "at": time.time(), "label": step["target"]}
                return {"ok": True, "detail": "within reach: %.2f m ahead, %+.2f m left, %.2f m up" % tuple(pt),
                        "point_body": [round(float(v), 3) for v in pt], "height_m": round(float(pt[2]), 3), "trace": trace}
            point_m = np.array(to_map(pb))  # the close look's correction, for the second round
        return fail("couldn't get %s within reach" % step["target"])

    def skill_press(step: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        """The right arm aimed at the point reach just measured (a generated custom motion; rooted)."""
        from ..press import press_motion_to

        t = task_ctx.get("target")
        if not t or time.time() - t["at"] > 30.0:
            return {"ok": False, "detail": "no fresh 3D fix of the target (reach runs right before press)"}
        if not getattr(backend, "rooted", False):
            if getattr(backend, "name", "") != "sim":
                return {"ok": False, "detail": "pressing needs Rooted on (custom arm motions); turn it on in the viewer"}
            set_rooted(RootedReq(rooted=True))  # the simulator: harmless, and where to try it
        try:
            m = press_motion_to(tuple(t["point"]))
        except ValueError as e:
            return {"ok": False, "detail": str(e)}
        create_taught(CreateMotionReq(name=m["name"], time=m["spec"]["time"], q=m["spec"]["q"]))
        play_taught(NameReq(name=m["name"]))
        seconds = float(m["spec"]["time"][-1])
        if cancel.wait(seconds + 0.5):
            return {"ok": False, "detail": "stopped"}
        return {"ok": True, "detail": "pressed at %.2f m ahead, %+.2f m left, %.2f m up" % tuple(m["contact_body"])}

    def skill_check(step: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        if jev is None or not jev.available():
            return {"ok": False, "detail": "needs the Jev model (OpenRouter key)"}
        q = step["question"]
        if cancel.wait(0.6):  # a light needs a moment after the press
            return {"ok": False, "detail": "stopped"}
        res = jev.ask({"yes": {"type": "noul", "instructions": "In the robot head camera image: %s?" % q,
                               "criteria": {"true": q, "false": "not " + q}}})
        p = float((res["answers"].get("yes") or {}).get("noul", 0.0))
        return {"ok": p >= 0.6, "p": round(p, 2), "detail": "%s: %s (p=%.2f)" % (q, "yes" if p >= 0.6 else "no", p)}

    def skill_gesture(step: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        gesture(NameReq(name=step["name"]))
        return {"ok": not cancel.wait(3.0), "detail": step["name"]}

    def skill_photo(step: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        ph = pilot_snap(step.get("target") or "photo")
        return {"ok": ph is not None, "detail": "photo saved" if ph is not None else "no camera frame"}

    def skill_wait(step: Dict[str, Any], cancel: threading.Event) -> Dict[str, Any]:
        return {"ok": not cancel.wait(step["seconds"]), "detail": "waited %g s" % step["seconds"]}

    from ..tasks import TaskError, TaskRunner, describe as describe_plan, plan_rules, validate as validate_plan

    tasks = TaskRunner({"find": skill_pilot, "walk_to": skill_pilot, "reach": skill_reach, "press": skill_press,
                        "check": skill_check, "gesture": skill_gesture, "photo": skill_photo, "wait": skill_wait},
                       stop=seq_stop)
    app.state.tasks = tasks

    def plan_text(text: str) -> Dict[str, Any]:
        """A sentence as a validated plan: the rules first (instant), else the vision model."""
        gestures_ = list(getattr(backend, "gestures", GESTURES))
        steps, planner, note = plan_rules(text, gestures_), "rules", ""
        if steps is None:
            from ..vision import SceneAnalyzer

            if not isinstance(analyzer, SceneAnalyzer):
                raise TaskError("planning this needs the vision model")
            out = analyzer.plan_task(text, chat_context(), gestures_)
            steps, planner, note = out["steps"], "model", out.get("note", "")
        steps = validate_plan(steps, gestures_)
        return {"steps": steps, "planner": planner, "note": note, "summary": describe_plan(steps)}

    @app.post("/api/task", dependencies=[Depends(auth)])
    def start_task(req: TaskReq) -> Dict[str, object]:
        """Plan (or take) a chain of skills and run it in the background. GET /api/task follows it; STOP ends it."""
        if pilot.status()["running"] or sequences.status()["running"]:
            raise HTTPException(409, "the AI pilot or a sequence is running; stop it first")
        try:
            if req.steps is not None:
                plan = {"steps": validate_plan(req.steps, list(getattr(backend, "gestures", GESTURES))), "planner": "given", "note": ""}
                plan["summary"] = describe_plan(plan["steps"])
            else:
                if not req.text.strip():
                    raise TaskError("say what to do, or give steps")
                plan = plan_text(req.text.strip()[:300])
            return dict(tasks.start(plan["steps"], text=req.text.strip()[:300], planner=plan["planner"]), note=plan["note"])
        except TaskError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/task", dependencies=[Depends(auth)])
    def task_status() -> Dict[str, object]:
        return tasks.status()

    @app.post("/api/task/stop", dependencies=[Depends(auth)])
    def task_stop() -> Dict[str, object]:
        tasks.cancel()
        pilot.cancel()
        return tasks.status()

    # -- memory: estimated path, landmarks, keyframes for 3D -----------------------
    @app.get("/api/memory", dependencies=[Depends(auth)])
    def memory_state(path_points: int = 2000) -> Dict[str, object]:
        return memory.snapshot(max(10, min(path_points, 5000)))

    @app.post("/api/memory/record", dependencies=[Depends(auth)])
    def memory_record(body: RecordReq) -> Dict[str, object]:
        if body.on and camera is None:
            raise HTTPException(404, "no camera, so nothing to record")
        return memory.set_recording(body.on)

    fused_cache: Dict[str, Any] = {"key": None, "pts": None}

    def depth_along(bearing_deg: float, half_deg: float = 3.0) -> Optional[float]:
        """Distance to the nearest mapped surface (0.1-1.6 m up) along a bearing from the robot, from the live depth
        worker's fused map; None when the map has too few points there. Better than a box's floor contact for a
        monitor on a desk, which the floor estimate puts 10 m away."""
        from ..recon.geometry import unpack_points

        if memory.session is None:
            return None
        f = Path(memory.session) / "live" / "fused.bin"
        try:
            k = (str(f), f.stat().st_mtime_ns)
            if fused_cache["key"] != k:
                pts, _ = unpack_points(f.read_bytes())
                fused_cache.update(key=k, pts=pts[(pts[:, 2] >= 0.1) & (pts[:, 2] <= 1.6), :2] if len(pts) else pts[:, :2])
        except (OSError, ValueError):
            return None
        pts = fused_cache["pts"]
        snap = memory.snapshot(path_points=1)
        p = snap["pose"]
        d = pts - np.array([p["x"], p["y"]])
        r = np.hypot(d[:, 0], d[:, 1])
        b = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - p["yaw_deg"] - bearing_deg + 180.0) % 360.0 - 180.0
        hit = r[(np.abs(b) <= half_deg) & (r >= 0.3) & (r <= 8.0)]
        return float(np.percentile(hit, 15)) if len(hit) >= 5 else None

    @app.post("/api/memory/landmark", dependencies=[Depends(auth)])
    def memory_landmark(body: LandmarkReq) -> Dict[str, object]:
        dist = body.distance_m
        if body.snap and math.isfinite(body.bearing_deg):
            dist = round(depth_along(body.bearing_deg) or dist, 2)
        try:
            return memory.add_landmark(body.label, body.bearing_deg, dist, body.source, body.note, body.key)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/api/memory/where", dependencies=[Depends(auth)])
    def memory_where(label: str) -> Dict[str, object]:
        hit = memory.where_is(label)
        if hit is None:
            raise HTTPException(404, "nothing called %r in memory" % label)
        return hit

    @app.post("/api/memory/reset", dependencies=[Depends(auth)])
    def memory_reset() -> Dict[str, object]:
        memory.reset()
        if build_3d:  # a reset clears the map, not the wish to build one
            recon.shutdown()
            start_build_3d()
        return memory.snapshot()

    # -- 3D from the keyframes: the /map3d page, live depth worker, MapAnything runs (separate processes) ---------
    recon = mount_recon(app, memory, auth)

    def start_build_3d() -> Optional[str]:
        """Build 3D by default (bridge --build-3d, the CLI's default): record keyframes and run the live depth worker with
        the best model installed, so the 3D view and the memory map fill in as the robot walks. Returns why not, if not."""
        from ..recon.routes import best_live_model
        from ..recon.session import Session

        if camera is None:
            return "no camera"
        why = recon.live_check()
        if why:  # no depth extra: don't record frames nobody turns into 3D
            print("r1ai bridge: not building 3D: %s" % why)
            return why
        snap = memory.set_recording(True)
        if not snap.get("session"):
            return "no session"
        recon.start_live(Session(Path(snap["session"])), best_live_model(), idle_exit_s=0)
        return None

    app.state.start_build_3d = start_build_3d
    app.state.recon = recon

    @app.post("/api/mode", dependencies=[Depends(auth)])
    def mode(req: NameReq) -> Dict[str, object]:
        if not allow_modes:
            raise HTTPException(403, "mode changes are disabled; start the bridge with --allow-modes")
        if req.name not in SAFE_MODE_NAMES:
            raise HTTPException(400, "mode must be one of %s" % SAFE_MODE_NAMES)
        with cmd_lock:
            code = backend.set_mode(req.name)
        if code != 0:
            raise HTTPException(409, "robot refused the mode change (code %s)" % code)
        return {"code": code}

    @app.post("/api/arms", dependencies=[Depends(auth)])
    def set_arms(req: ArmsReq) -> Dict[str, object]:
        unknown = sorted(set(req.targets) - set(ARM_SDK_JOINTS))
        if unknown:
            raise HTTPException(400, "unknown joints %s; allowed: %s" % (unknown, ARM_SDK_JOINTS))
        try:
            applied = arms.set_targets(req.targets, req.hold_s)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        return {"applied": applied, "status": arms.status()}

    @app.post("/api/arms/release", dependencies=[Depends(auth)])
    def release_arms() -> Dict[str, object]:
        arms.release()
        if hasattr(backend, "unitree_arm_action") and getattr(backend, "rooted", False):
            try:
                backend.unitree_arm_action("release_arm")  # type: ignore[attr-defined]
            except Exception:
                pass
        return arms.status()

    # The viewer's webcam -> the arms, live (the browser version of `r1ai mimic`): retargeting, smoothing, clamping and
    # the self-collision filter stay here, so the browser only sends landmarks. Not gated on driving: arms while
    # walking is the point. A gap of over half a second restarts the smoothing (the next pose is not a jump).
    pose_arms: Dict[str, Any] = {"filter": None, "t": 0.0}

    @app.post("/api/arms/pose", dependencies=[Depends(auth)])
    def arms_from_pose(req: ArmsPoseReq) -> Dict[str, object]:
        from ..filters import OneEuroDict
        from ..mimic.retarget import RetargetOptions, retarget

        if len(req.world) != 33 or len(req.vis) != 33 or any(len(p) != 3 for p in req.world):
            raise HTTPException(400, "world must be 33 landmarks of [x, y, z] and vis 33 numbers")
        if not all(math.isfinite(v) for p in req.world for v in p) or not all(math.isfinite(v) for v in req.vis):
            raise HTTPException(400, "landmarks must be finite numbers")
        if not math.isfinite(req.swing):
            raise HTTPException(400, "swing must be a finite number")
        if hasattr(backend, "arm_swing"):
            backend.arm_swing = min(max(req.swing, 0.0), 1.0)
        now = time.monotonic()
        st = arms.status()
        prev = dict(st["targets"]) if st["active"] and not st["releasing"] else None
        raw = retarget(req.world, req.vis, RetargetOptions(mirror=req.mirror, waist=req.waist), prev)
        if not raw:
            return {"applied": {}, "status": st, "note": "shoulders not visible"}
        if pose_arms["filter"] is None or now - pose_arms["t"] > 0.5:
            pose_arms["filter"] = OneEuroDict(min_cutoff=1.2, beta=0.4)  # as `r1ai mimic`
        pose_arms["t"] = now
        targets = pose_arms["filter"](raw, now)
        try:
            applied = arms.set_targets(targets, 0.0)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        return {"applied": {k: round(v, 3) for k, v in applied.items()}, "status": arms.status()}

    @app.post("/api/head", dependencies=[Depends(auth)])
    def head(req: HeadReq) -> Dict[str, object]:
        try:
            applied = arms.set_targets({"head_yaw": math.radians(req.yaw_deg), "head_pitch": math.radians(req.pitch_deg)}, req.hold_s)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        return {"applied": {k: round(math.degrees(v), 1) for k, v in applied.items()}}

    @app.get("/api/analysis", dependencies=[Depends(auth)])
    def analysis() -> Dict[str, object]:
        if analyzer is None:
            raise HTTPException(404, "no camera, so no scene analysis")
        return analyzer.latest()

    @app.post("/api/analyze", dependencies=[Depends(auth)])
    def analyze(mode: str = "manual") -> Dict[str, object]:
        """Ask the vision model about the current camera frame. Advice only: nothing here moves the robot."""
        if analyzer is None:
            raise HTTPException(404, "no camera, so no scene analysis")
        if mode not in ("manual", "auto"):
            raise HTTPException(400, "mode must be manual or auto")
        return analyzer.analyze(mode)

    def chat_context() -> str:
        """What the robot knows, in words, for the chat: where it is, what it has put on its map, its run, its last looks."""
        snap = memory.snapshot(path_points=100000)
        p, path = snap["pose"], snap["path"]
        walked = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])) if path else 0.0
        lines = ["Time now: %s." % time.strftime("%H:%M:%S"),
                 "Position: x %.1f m, y %.1f m, facing %.0f deg; walked about %.0f m since the memory was reset." % (p["x"], p["y"], p["yaw_deg"], walked)]
        lms = snap.get("landmarks") or []
        if lms:
            counts: Dict[str, int] = {}
            for lm in lms:
                counts[lm["label"]] = counts.get(lm["label"], 0) + 1
            lines.append("Distinct things on the memory map (the object detector adds what it tracks; one tracked person can "
                         "come back as a second entry after it was lost from view): "
                         + ", ".join("%s %d" % kv for kv in sorted(counts.items(), key=lambda kv: -kv[1])) + ".")
            lines.append("Newest entries (label, sightings, position, last seen):")
            lines += ["- %s: seen %s times, at x %.1f, y %.1f, last %s" % (lm["label"], lm.get("seen", 1), lm["x"], lm["y"], lm.get("last_seen", "?"))
                      for lm in lms[-40:]]
        else:
            lines.append("Nothing is on the memory map yet.")
        st = pilot.status()
        if st.get("goal"):
            lines.append("AI pilot: %s %r, step %s%s." % ("running" if st.get("running") else "finished", st["goal"], st.get("step"),
                                                         "" if st.get("running") else ", result: %s" % st.get("result")))
            for e in (st.get("log") or [])[-6:]:
                if e.get("summary"):
                    lines.append("- step %s at %s: %s" % (e.get("step"), e.get("at"), e["summary"]))
        last = (analyzer.latest() if analyzer is not None else {}).get("result") or {}
        a = last.get("analysis") or {}
        if a.get("summary"):
            lines.append("Last AI view at %s: %s (people visible: %s)." % (last.get("at"), a["summary"], a.get("people_count")))
        return "\n".join(lines)

    @app.post("/api/chat", dependencies=[Depends(auth)])
    def chat(req: ChatReq) -> Dict[str, object]:
        """One chat message: is it a command (the viewer starts or replaces the pilot's run) or a question (answered
        here from the robot's memory and the current frame; the run carries on)? Never moves the robot itself."""
        from ..vision import SceneAnalyzer, guess_chat_kind, parse_command

        text = req.text.strip()[:300]
        if not text:
            raise HTTPException(400, "empty message")
        gestures = list(getattr(backend, "gestures", GESTURES))
        steps = plan_rules(text, gestures)  # "find the elevator and press the call button (...)": a task, no model needed
        if steps is not None:
            try:
                steps = validate_plan(steps, gestures)
                return {"kind": "command", "answer": "", "action": "task", "goal": "", "until": "", "gesture": "",
                        "steps": steps, "summary": describe_plan(steps)}
            except TaskError:
                pass
        plain = parse_command(text, gestures)  # "wave", "walk to the door", "explore until ...": no model needed
        if plain is not None:
            return dict(plain, kind="command", answer="")

        def guess(answer: str) -> Dict[str, object]:
            kind = guess_chat_kind(text)
            if kind == "question":
                return {"kind": kind, "answer": answer}
            return {"kind": kind, "answer": "", "action": "walk", "goal": text, "until": "", "gesture": ""}

        if not isinstance(analyzer, SceneAnalyzer):
            return guess("I can't answer questions without the vision model.")
        try:
            out = analyzer.chat(text, chat_context(), gestures)
            if out.get("action") == "task":  # several steps or the arm: the planner says which
                try:
                    plan = plan_text(text)
                    out.update(steps=plan["steps"], summary=plan["summary"], note=plan["note"])
                except TaskError as e:
                    out.update(action="walk", goal=text, note=str(e))
            return out
        except Exception as e:  # no model, no frame: still tell commands from questions
            return dict(guess("I couldn't answer that (%s)." % str(e)[:160]), error=str(e)[:240])

    @app.post("/api/describe", dependencies=[Depends(auth)])
    def describe(req: DescribeReq) -> Dict[str, object]:
        """Name and describe the object in a box of the current frame (the viewer's click). Never moves the robot."""
        if analyzer is None or camera is None:
            raise HTTPException(404, "no camera, so nothing to describe")
        _finite(x=req.x, y=req.y, w=req.w, h=req.h)
        if not (0 <= req.x < 1 and 0 <= req.y < 1 and 0 < req.w <= 1 and 0 < req.h <= 1):
            raise HTTPException(400, "the box must be inside the image: x, y in 0..1, w, h in (0, 1]")
        rgb = camera.frame()
        if rgb is None:
            raise HTTPException(503, "no fresh camera frame")
        jpeg = encode_jpeg(crop_box(rgb, req.x, req.y, req.w, req.h), width=512, quality=85)
        try:
            return analyzer.describe(jpeg, req.label.strip()[:60])
        except Exception as e:  # shown in the popup; the bridge keeps running
            raise HTTPException(409 if str(e).startswith("busy") else 502, "%s: %s" % (type(e).__name__, str(e)[:240]))

    @app.post("/api/sim/charge", dependencies=[Depends(auth)])
    def sim_charge() -> Dict[str, object]:
        """Simulator only: battery back to 100 %. 404 on a real robot."""
        if not hasattr(backend, "charge"):
            raise HTTPException(404, "not a simulator")
        return backend.charge(100.0)  # type: ignore[attr-defined]

    @app.get("/api/sim/world", dependencies=[Depends(auth)])
    def world() -> Dict[str, object]:
        if not hasattr(backend, "world"):
            raise HTTPException(404, "not a simulator")
        return backend.world()  # type: ignore[attr-defined]

    return app
