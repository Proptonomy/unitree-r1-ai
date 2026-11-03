"""Reading a recorded session folder (written by memory.py):

    <session>/frames/000001.jpg ...   keyframes
    <session>/poses.jsonl             {"i", "t", "file", "x", "y", "yaw", "moving", "odom"} per keyframe
    <session>/landmarks.json          [{"id", "label", "x", "y", "seen", ...}]
    <session>/session.json            optional: {"backend": "sim" | "webrtc" | ...}, picks the camera model
    <session>/recon/                  MapAnything result (points.ply, cameras.json, meta.json)
    <session>/live/                   rough live depth cloud (chunks/*.bin, status.json)
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .geometry import CameraModel, r1_fisheye, sim_pinhole

FRAME_RE = re.compile(r"^frames/\d{6}\.jpg$")
OPTIONAL = ("roll", "pitch", "z", "frame_age_s")  # keyframe fields kept when present (geometry.keyframe_c2w)
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


class Session:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.name = self.path.name

    def keyframes(self) -> List[Dict[str, Any]]:
        """Pose lines whose image exists, in order. A half-written last line is skipped."""
        out = []
        try:
            lines = (self.path / "poses.jsonl").read_text().splitlines()
        except FileNotFoundError:
            return out
        for line in lines:
            try:
                raw = json.loads(line)
                k = {"i": int(raw["i"]), "t": float(raw.get("t", 0.0)), "file": str(raw["file"]), "x": float(raw["x"]),
                     "y": float(raw["y"]), "yaw": float(raw["yaw"]), "moving": bool(raw.get("moving", False))}
            except (ValueError, KeyError, TypeError):
                continue
            for key in OPTIONAL:  # body tilt and height, frame age (memory.py), when recorded and finite
                try:
                    v = float(raw[key])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(v):
                    k[key] = v
            if FRAME_RE.match(k["file"]) and (self.path / k["file"]).exists():
                out.append(k)
        return out

    def landmarks(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads((self.path / "landmarks.json").read_text())
            return data if isinstance(data, list) else []
        except (FileNotFoundError, ValueError):
            return []

    def info(self) -> Dict[str, Any]:
        try:
            return json.loads((self.path / "session.json").read_text())
        except (FileNotFoundError, ValueError):
            return {}

    def camera(self, first_frame: Optional[Path] = None) -> CameraModel:
        """The head camera: the R1 fisheye, except for the old pinhole simulator (profile "ideal", 640 x 400 frames).

        The default simulator profile "r1air" renders the robot's own fisheye, so it gets the fisheye model too.
        Without session.json a 16:10 frame is taken to be the pinhole simulator."""
        if first_frame is None:
            kfs = self.keyframes()
            first_frame = self.path / kfs[0]["file"] if kfs else None
        w, h = (1280, 720)
        if first_frame is not None and first_frame.exists():
            with Image.open(first_frame) as im:
                w, h = im.size
        info = self.info()
        backend, profile = info.get("backend"), info.get("profile")
        pinhole_sim = backend == "sim" and profile in (None, "ideal")
        if abs(w / h - 1.6) < 0.02 and (pinhole_sim or backend is None):
            return sim_pinhole(w, h)
        return r1_fisheye(w, h, sim=backend == "sim")

    def frame_path(self, file: str) -> Path:
        if not FRAME_RE.match(file):
            raise ValueError("not a keyframe name")
        return self.path / file

    def summary(self) -> Dict[str, Any]:
        kfs = self.keyframes()
        meta = _read_json(self.path / "recon" / "meta.json")
        live = _read_json(self.path / "live" / "status.json")
        return {"name": self.name, "frames": len(kfs), "started": kfs[0]["t"] if kfs else None,
                "recon": bool(meta), "live_points": (live or {}).get("points", 0)}


def _read_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        return None


def list_sessions(root: Path) -> List[Dict[str, Any]]:
    root = Path(root)
    if not root.is_dir():
        return []
    out = [Session(p).summary() for p in sorted(root.iterdir(), reverse=True) if p.is_dir() and NAME_RE.match(p.name)]
    return out


def open_session(root: Path, name: str) -> Session:
    """A session by folder name under root; refuses anything that isn't a plain child folder."""
    if not NAME_RE.match(name or "") or name in (".", ".."):
        raise ValueError("bad session name")
    p = Path(root) / name
    if not p.is_dir():
        raise FileNotFoundError(name)
    return Session(p)
