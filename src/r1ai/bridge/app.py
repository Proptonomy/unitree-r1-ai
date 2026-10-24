"""HTTP bridge that runs next to the robot (on the Jetson, or a laptop wired to it).

Everything else (the browser viewer, the MCP server for Claude Code / Codex,
the webcam mimic) talks to the robot only through this API, so all safety
limits are enforced in one place.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import math
import time
from pathlib import Path
from typing import Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from .. import kinematics
from ..arm_control import ArmController
from ..backends.base import GESTURES, SAFE_MODE_NAMES, Backend
from ..camera import Camera
from ..joints import ARM_SDK_JOINTS, NEUTRAL_POSE
from ..safety import Limits, clamp_walk, plan_move

STATIC = Path(__file__).parent / "static"
MAX_HOLD_S = 30.0  # longest a single arm/head request may keep the arms before the watchdog applies


class WalkReq(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    duration: float = 1.0


class MoveReq(BaseModel):
    forward_m: float = 0.0
    left_m: float = 0.0
    turn_deg: float = 0.0


class NameReq(BaseModel):
    name: str


class ArmsReq(BaseModel):
    targets: Dict[str, float]
    hold_s: float = 0.0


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
) -> FastAPI:
    limits = limits or Limits()
    arms = ArmController(backend, limits)
    if start_threads:
        arms.start()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        try:
            backend.stop()
        finally:
            arms.shutdown()
            if camera is not None:
                camera.close()
            backend.close()

    app = FastAPI(title="r1ai bridge", lifespan=lifespan)
    app.state.backend, app.state.camera, app.state.arms, app.state.limits = backend, camera, arms, limits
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

    def do_walk(vx: float, vy: float, wz: float, duration: float) -> Dict[str, object]:
        st = backend.state()
        if fallen(st):
            raise HTTPException(409, "robot looks tipped over (rpy=%s); refusing to walk" % st.get("rpy"))
        (vx, vy, wz, duration), clipped = clamp_walk(limits, vx, vy, wz, duration)
        code = backend.walk(vx, vy, wz, duration)
        cmd = {"vx": vx, "vy": vy, "wz": wz, "duration": duration, "clipped": clipped, "code": code, "t": time.time()}
        last_walk.clear()
        last_walk.update(cmd)
        if code != 0:
            raise HTTPException(409, "robot refused the walk command (code %s, mode %s)" % (code, st.get("mode")))
        return cmd

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state", dependencies=[Depends(auth)])
    def state() -> Dict[str, object]:
        st = backend.state()
        joints = dict(NEUTRAL_POSE)
        joints.update({k: v for k, v in (st.get("joints") or {}).items() if k in ARM_SDK_JOINTS})  # type: ignore[union-attr]
        return {
            "robot": st,
            "fallen": fallen(st),
            "arms": arms.status(),
            "last_walk": dict(last_walk),
            "limits": limits.as_dict(),
            "allow_modes": allow_modes,
            "camera": camera is not None,
            "keypoints": kinematics.keypoints(joints),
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
    async def stream(fps: float = 10.0, width: Optional[int] = None) -> StreamingResponse:
        if camera is None:
            raise HTTPException(404, "bridge started without a camera")
        period = 1.0 / max(1.0, min(fps, 30.0))

        async def gen():
            while True:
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

    @app.post("/api/stop", dependencies=[Depends(auth)])
    def stop() -> Dict[str, object]:
        return {"code": backend.stop()}

    @app.post("/api/gesture", dependencies=[Depends(auth)])
    def gesture(req: NameReq) -> Dict[str, object]:
        if req.name not in GESTURES:
            raise HTTPException(400, "gesture must be one of %s" % GESTURES)
        if arms.status()["active"]:
            raise HTTPException(409, "arms are being streamed (mimic/head); release them first")
        return {"code": backend.gesture(req.name)}

    @app.post("/api/mode", dependencies=[Depends(auth)])
    def mode(req: NameReq) -> Dict[str, object]:
        if not allow_modes:
            raise HTTPException(403, "mode changes are disabled; start the bridge with --allow-modes")
        if req.name not in SAFE_MODE_NAMES:
            raise HTTPException(400, "mode must be one of %s" % SAFE_MODE_NAMES)
        return {"code": backend.set_mode(req.name)}

    @app.post("/api/arms", dependencies=[Depends(auth)])
    def set_arms(req: ArmsReq) -> Dict[str, object]:
        unknown = sorted(set(req.targets) - set(ARM_SDK_JOINTS))
        if unknown:
            raise HTTPException(400, "unknown joints %s; allowed: %s" % (unknown, ARM_SDK_JOINTS))
        try:
            applied = arms.set_targets(req.targets, max(0.0, min(req.hold_s, MAX_HOLD_S)))
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        return {"applied": applied, "status": arms.status()}

    @app.post("/api/arms/release", dependencies=[Depends(auth)])
    def release_arms() -> Dict[str, object]:
        arms.release()
        return arms.status()

    @app.post("/api/head", dependencies=[Depends(auth)])
    def head(req: HeadReq) -> Dict[str, object]:
        try:
            applied = arms.set_targets(
                {"head_yaw": math.radians(req.yaw_deg), "head_pitch": math.radians(req.pitch_deg)}, max(0.0, min(req.hold_s, MAX_HOLD_S))
            )
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        return {"applied": {k: round(math.degrees(v), 1) for k, v in applied.items()}}

    @app.get("/api/sim/world", dependencies=[Depends(auth)])
    def world() -> Dict[str, object]:
        if not hasattr(backend, "world"):
            raise HTTPException(404, "not a simulator")
        return backend.world()  # type: ignore[attr-defined]

    return app
