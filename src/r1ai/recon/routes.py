"""Bridge endpoints for 3D: the /map3d page, session data, the live depth worker and the MapAnything run.

    GET  /map3d                               the 3D page (static/map3d.html)
    GET  /api/recon/sessions                  recorded sessions, newest first
    GET  /api/recon/session?name=             keyframe poses + camera, landmarks, recon/live status of one session
    GET  /api/recon/frame?name=&file=         one keyframe image
    GET  /api/recon/points.ply?name=          the MapAnything cloud (map frame)
    GET  /api/recon/live/points?name=&since=  live cloud chunks after keyframe `since` (geometry.pack_points, concatenated)
    GET  /api/recon/live/depth?name=&i=       keyframe i's depth map from the live worker (live/depth/<i>.png)
    GET  /api/recon/live/fused?name=&have=    the live fused map (log-odds voxels, live/fused.bin); 204 if `have` is current
    GET  /api/recon/live/topdown[.png]?name=  the fused map seen from above for the 2D memory map (placement JSON / image)
    POST /api/recon/live {name?, on}          start/stop the live depth worker (default: the session being recorded)
    POST /api/recon/run {name}                start scripts/recon_session.py (spends money: needs R1AI_ALLOW_RUNPOD=1)
    GET  /api/recon/run?name=                 its status (recon/status.json)

The live worker and the pod run are separate processes (nice'd), never threads in the bridge, so neither the GIL
nor torch competes with the control loop.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .geometry import keyframe_c2w, keyframe_tilt
from .session import Session, list_sessions, open_session

STATIC = Path(__file__).resolve().parents[1] / "bridge" / "static"
REPO = Path(__file__).resolve().parents[3]
MAX_LIVE_BYTES = 32 << 20


class LiveReq(BaseModel):
    on: bool
    name: Optional[str] = None
    model: str = "auto"  # auto: best_live_model() (YOLO26n-depth, else MoGe-2, else DA2 metric); "hybrid" on request


class RunReq(BaseModel):
    name: str


def _popen(cmd: List[str], log: Path) -> Any:
    log.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log, "ab")
    if os.name == "posix":
        cmd = ["nice", "-n", "10"] + cmd  # the child runs nice'd (no preexec_fn: the bridge is multithreaded)
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(REPO),
                            start_new_session=True)


def live_available() -> Optional[str]:
    """None when the live depth worker can run here, else why not (torch and transformers are an optional extra)."""
    import importlib.util

    if importlib.util.find_spec("r1ai.recon.live") is None:
        return "this version has no live depth worker"
    missing = [m for m in ("torch", "transformers") if importlib.util.find_spec(m) is None]
    return ("live 3D needs %s: uv sync --extra depth" % " and ".join(missing)) if missing else None


MOGE_INSTALL = ("MoGe-2 is not installed (its own dependencies don't lock with ours, so it is not in the depth extra): "
                "uv pip install scipy && uv pip install --no-deps git+https://github.com/microsoft/MoGe.git "
                "git+https://github.com/EasternJournalist/utils3d.git")


def moge_missing() -> Optional[str]:
    """None when the live worker can load MoGe-2, else how to install it."""
    import importlib.util

    return MOGE_INSTALL if importlib.util.find_spec("moge") is None else None


def yolo_missing() -> Optional[str]:
    """None when the live worker can load YOLO26n-depth (Ultralytics, in the depth extra), else how to install it."""
    import importlib.util

    return "YOLO26n-depth needs Ultralytics: uv sync --extra depth" if importlib.util.find_spec("ultralytics") is None else None


def best_live_model() -> str:
    """The live worker's default: YOLO26n-depth (fastest, close on obstacle distance), else MoGe-2, else DA2 metric.
    The hybrid (YOLO26n every keyframe, MoGe-2 every third for the floor plan) is asked for by name: with MoGe-2's unused
    heads dropped it costs more per frame than MoGe-2 alone (docs/depth-models.md, floor plans 2026-10-31)."""
    return "yolo" if yolo_missing() is None else ("moge" if moge_missing() is None else "metric")


def run_available() -> Optional[str]:
    return None if (REPO / "scripts" / "recon_session.py").exists() else "this version has no MapAnything runner"


class ReconProcesses:
    """At most one live worker and one pod run per session, started on request."""

    def __init__(self, launcher: Callable[[List[str], Path], Any] = _popen,
                 live_check: Callable[[], Optional[str]] = live_available,
                 run_check: Callable[[], Optional[str]] = run_available) -> None:
        self.launch = launcher
        self.live_check, self.run_check = live_check, run_check
        self.live: Dict[str, Any] = {}
        self.runs: Dict[str, Any] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _alive(p: Any) -> bool:
        return p is not None and p.poll() is None

    def start_live(self, session: Session, model: str, idle_exit_s: float = 900) -> bool:
        """idle_exit_s=0: run until stopped (the bridge's build-3D-by-default worker waits out long standstills)."""
        with self._lock:
            if self._alive(self.live.get(session.name)):
                return False
            cmd = [sys.executable, "-m", "r1ai.recon.live", str(session.path), "--follow", "--model", model,
                   "--idle-exit", "%g" % idle_exit_s]
            self.live[session.name] = self.launch(cmd, session.path / "live" / "worker.log")
            return True

    def stop_live(self, name: str) -> bool:
        with self._lock:
            p = self.live.pop(name, None)
        if self._alive(p):
            p.terminate()
            return True
        return False

    def live_running(self, name: str) -> bool:
        return self._alive(self.live.get(name))

    def start_run(self, session: Session) -> bool:
        with self._lock:
            if self._alive(self.runs.get(session.name)):
                return False
            cmd = [sys.executable, str(REPO / "scripts" / "recon_session.py"), str(session.path)]
            self.runs[session.name] = self.launch(cmd, session.path / "recon" / "run.log")
            return True

    def run_running(self, name: str) -> bool:
        return self._alive(self.runs.get(name))

    def exit_code(self, kind: str, name: str) -> Optional[int]:
        """The return code of a finished worker/run (None while running or never started), so the page can say it died."""
        p = (self.live if kind == "live" else self.runs).get(name)
        return None if p is None else p.poll()

    def shutdown(self) -> None:
        for name in list(self.live):
            self.stop_live(name)
        # a pod run is left to finish: it removes its own pod, and killing it midway could leave one running


def _read_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        return None


def mount_recon(app: FastAPI, memory, auth, procs: Optional[ReconProcesses] = None) -> ReconProcesses:
    procs = procs or ReconProcesses()

    def root() -> Path:
        return Path(memory.root)

    def session_or_404(name: Optional[str]) -> Session:
        if not name:
            snap = memory.snapshot(10)
            if not snap.get("session"):
                raise HTTPException(404, "no session is being recorded; give a session name")
            name = Path(snap["session"]).name
        try:
            return open_session(root(), name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except FileNotFoundError:
            raise HTTPException(404, "no session %r" % name)

    @app.get("/map3d", include_in_schema=False)
    def map3d() -> FileResponse:
        return FileResponse(STATIC / "map3d.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/recon/sessions", dependencies=[Depends(auth)])
    def sessions() -> Dict[str, Any]:
        snap = memory.snapshot(10)
        current = Path(snap["session"]).name if snap.get("session") else None
        return {"sessions": list_sessions(root()), "current": current, "recording": snap.get("recording", False)}

    @app.get("/api/recon/session", dependencies=[Depends(auth)])
    def session_info(name: Optional[str] = None) -> Dict[str, Any]:
        s = session_or_404(name)
        kfs = s.keyframes()
        cam = s.camera(s.path / kfs[0]["file"]) if kfs else None
        depth_dir = s.path / "live" / "depth"
        ref = keyframe_tilt(kfs)
        for k in kfs:  # the head-camera pose (rectified view: pitched down, centred, tilted with the body), for the frustums
            k["c2w"] = [[round(v, 5) for v in row] for row in keyframe_c2w(k, ref).tolist()]
            k["depth"] = (depth_dir / ("%06d.png" % k["i"])).exists()
        recon = _read_json(s.path / "recon" / "meta.json")
        cams = _read_json(s.path / "recon" / "cameras.json") if recon else None
        return {
            "name": s.name,
            "keyframes": kfs,
            "camera": cam.as_dict() if cam else None,
            "landmarks": s.landmarks(),
            "recon": recon,
            "recon_cameras": cams,
            "run": _read_json(s.path / "recon" / "status.json"),
            "run_active": procs.run_running(s.name),
            "live": _read_json(s.path / "live" / "status.json"),
            "live_active": procs.live_running(s.name),
            "live_exit": procs.exit_code("live", s.name),
        }

    @app.get("/api/recon/frame", dependencies=[Depends(auth)])
    def frame(name: str, file: str) -> FileResponse:
        s = session_or_404(name)
        try:
            p = s.frame_path(file)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not p.exists():
            raise HTTPException(404, "no such keyframe")
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/recon/points.ply", dependencies=[Depends(auth)])
    def points(name: str) -> FileResponse:
        p = session_or_404(name).path / "recon" / "points.ply"
        if not p.exists():
            raise HTTPException(404, "no reconstruction for this session yet")
        return FileResponse(p, media_type="application/octet-stream")

    @app.get("/api/recon/live/points", dependencies=[Depends(auth)])
    def live_points(name: str, since: int = 0) -> Response:
        s = session_or_404(name)
        chunks = sorted((s.path / "live" / "chunks").glob("*.bin"))
        body, last = bytearray(), since
        for f in chunks:
            try:
                i = int(f.stem)
            except ValueError:
                continue
            if i <= since:
                continue
            data = f.read_bytes()
            if body and len(body) + len(data) > MAX_LIVE_BYTES:
                break  # the page asks again from `last`
            body += data
            last = i
        return Response(bytes(body), media_type="application/octet-stream", headers={"X-Last-Chunk": str(last), "Cache-Control": "no-store"})

    @app.get("/api/recon/live/fused", dependencies=[Depends(auth)])
    def live_fused(name: str, have: str = "") -> Response:
        """The live worker's fused map (log-odds voxels, live/fused.bin). `have` is the version the page already has:
        204 when nothing changed, so polling costs nothing while the robot stands still."""
        p = session_or_404(name).path / "live" / "fused.bin"
        if not p.exists():
            raise HTTPException(404, "no fused map for this session yet")
        version = str(p.stat().st_mtime_ns)
        if have == version:
            return Response(status_code=204, headers={"X-Fused-Version": version})
        return Response(p.read_bytes(), media_type="application/octet-stream", headers={"X-Fused-Version": version, "Cache-Control": "no-store"})

    @app.get("/api/recon/live/topdown", dependencies=[Depends(auth)])
    def live_topdown(name: str) -> Dict[str, Any]:
        """Where the live map's top-down image sits (live/topdown.json); `version` changes when the image does."""
        s = session_or_404(name)
        meta = _read_json(s.path / "live" / "topdown.json")
        png = s.path / "live" / "topdown.png"
        if not meta or not png.exists():
            raise HTTPException(404, "no top-down map for this session yet")
        return dict(meta, version=str(png.stat().st_mtime_ns))

    @app.get("/api/recon/live/topdown.png", dependencies=[Depends(auth)])
    def live_topdown_png(name: str) -> FileResponse:
        p = session_or_404(name).path / "live" / "topdown.png"
        if not p.exists():
            raise HTTPException(404, "no top-down map for this session yet")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/recon/live/depth", dependencies=[Depends(auth)])
    def live_depth(name: str, i: int) -> FileResponse:
        p = session_or_404(name).path / "live" / "depth" / ("%06d.png" % i)  # i is an int: no path tricks
        if i < 0 or not p.exists():
            raise HTTPException(404, "no depth map for this keyframe yet (start Live rough 3D)")
        return FileResponse(p, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/recon/live", dependencies=[Depends(auth)])
    def live_toggle(body: LiveReq) -> Dict[str, Any]:
        if body.model not in ("auto", "hybrid", "yolo", "metric", "relative", "moge"):
            raise HTTPException(400, "model must be auto, hybrid, yolo, metric, relative or moge")
        if body.model == "auto":
            body.model = best_live_model()
        s = session_or_404(body.name)
        if body.on:
            why = procs.live_check() or {"moge": moge_missing, "yolo": yolo_missing,
                                         "hybrid": lambda: yolo_missing() or moge_missing()}.get(body.model, lambda: None)()
            if why:
                raise HTTPException(501, why)
            started = procs.start_live(s, body.model)
            return {"name": s.name, "live_active": True, "started": started}
        return {"name": s.name, "live_active": False, "stopped": procs.stop_live(s.name)}

    @app.post("/api/recon/run", dependencies=[Depends(auth)])
    def run_start(body: RunReq) -> Dict[str, Any]:
        if os.environ.get("R1AI_ALLOW_RUNPOD") != "1":
            raise HTTPException(403, "a MapAnything run rents a GPU pod; start the bridge with R1AI_ALLOW_RUNPOD=1 to allow it, "
                                     "or run scripts/recon_session.py yourself")
        why = procs.run_check()
        if why:
            raise HTTPException(501, why)
        s = session_or_404(body.name)
        if len(s.keyframes()) < 2:
            raise HTTPException(409, "need at least 2 keyframes")
        started = procs.start_run(s)
        return {"name": s.name, "started": started, "run_active": True}

    @app.get("/api/recon/run", dependencies=[Depends(auth)])
    def run_status(name: str) -> Dict[str, Any]:
        s = session_or_404(name)
        return {"name": s.name, "run_active": procs.run_running(s.name), "status": _read_json(s.path / "recon" / "status.json")}

    return procs
