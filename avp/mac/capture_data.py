"""Causal, robot-neutral AVP observations. No simulator, model, network or hardware access.

Raw coordinates are ARKit world metres; quaternions are xyzw. Camera extrinsics
are retained in the source's column-major convention, without inventing a rig transform.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import wire

SIDES = ("left", "right")
ALL_JOINTS = (1 << len(wire.JOINTS)) - 1
# Common 21-keypoint convention: wrist, then four joints for each finger.
HAND21 = ["wrist"] + [
    name for finger in ("thumb", "indexFinger", "middleFinger", "ringFinger", "littleFinger")
    for name in (["thumbKnuckle", "thumbIntermediateBase", "thumbIntermediateTip", "thumbTip"]
                 if finger == "thumb" else [f"{finger}Knuckle", f"{finger}IntermediateBase", f"{finger}IntermediateTip", f"{finger}Tip"])
]
HAND21_INDEX = [wire.J[name] for name in HAND21]


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_packets(path: Path) -> None:
    """A truncated capture is salvageable for inspection, never silently a complete dataset."""
    with path.open("rb") as stream:
        while prefix := stream.read(2):
            if len(prefix) != 2:
                raise ValueError(f"{path.name}: truncated packet length")
            size = int.from_bytes(prefix, "little")
            raw = stream.read(size)
            if len(raw) != size or wire.decode(raw) is None:
                raise ValueError(f"{path.name}: truncated or invalid packet")


@dataclass
class Camera:
    name: str
    video: Path
    metadata: Path
    rows: list[dict]
    times: np.ndarray

    @classmethod
    def load(cls, folder: Path, name: str) -> "Camera":
        video = folder / f"cam_{name}.mov"
        metadata = folder / f"cam_{name}.frames.jsonl"
        if not video.is_file() or not metadata.is_file():
            raise ValueError(f"native stereo requires cam_{name}.mov and its .frames.jsonl")
        rows = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
        if len(rows) < 2:
            raise ValueError(f"{metadata.name}: need at least two frames")
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("i") != i:
                raise ValueError(f"{metadata.name}: frame indices must be contiguous from zero")
            numeric = [row.get(k) for k in ("t", "fx", "fy", "cx", "cy")]
            try:
                finite = np.isfinite(np.asarray(numeric, dtype=float)).all()
                extrinsics = np.asarray(row["extrinsics"], dtype=float)
                exposure = float(row.get("mid_exposure", row["t"]))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{metadata.name}: missing/invalid frame calibration") from error
            if not finite or not math.isfinite(exposure) or extrinsics.shape != (16,) or not np.isfinite(extrinsics).all():
                raise ValueError(f"{metadata.name}: nonfinite or malformed calibration")
            if row["fx"] <= 0 or row["fy"] <= 0:
                raise ValueError(f"{metadata.name}: focal lengths must be positive")
            transform = extrinsics.reshape(4, 4, order="F")
            rotation = transform[:3, :3]
            if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-4)
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.005)
                    or not np.isclose(np.linalg.det(rotation), 1.0, atol=0.005)):
                raise ValueError(f"{metadata.name}: extrinsics must be a rigid homogeneous transform")
        times = np.asarray([r["t"] for r in rows], dtype=np.float64)
        if not np.all(np.diff(times) > 0):
            raise ValueError(f"{metadata.name}: timestamps must be strictly increasing; split clock resets")
        return cls(name, video, metadata, rows, times)

    def index_at(self, now: float, max_age_s: float) -> int:
        index = int(np.searchsorted(self.times, now, side="right")) - 1
        if index < 0 or now - self.times[index] > max_age_s:
            raise ValueError(f"{self.name}: missing/stale frame at device time {now:.6f}")
        return index

    def observation(self, index: int, now: float) -> dict[str, np.ndarray]:
        row = self.rows[index]
        prefix = f"observation.camera.{self.name}"
        return {
            f"{prefix}.intrinsics": np.asarray([row[k] for k in ("fx", "fy", "cx", "cy")], np.float32),
            f"{prefix}.extrinsics": np.asarray(row["extrinsics"], np.float32),
            f"{prefix}.source_time": np.asarray([row["t"]], np.float64),
            f"{prefix}.mid_exposure": np.asarray([row.get("mid_exposure", row["t"])], np.float64),
            f"{prefix}.age_s": np.asarray([now - row["t"]], np.float32),
            f"{prefix}.source_index": np.asarray([index], np.int64),
        }


def _sample(tr: wire.Tracks, name: str, now: float, max_age_s: float):
    times = tr.t[name]
    index = int(np.searchsorted(times, now, side="right")) - 1
    if index < 0:
        return None, None, False, -1.0
    age = float(now - times[index])
    pose = tr.pose[name][index].copy()
    fresh = age <= max_age_s and bool(tr.tracked[name][index])
    mask = int(tr.mask[name][index]) if name in SIDES else None
    return pose, mask, fresh, age


def observation_at(tr: wire.Tracks, now: float, max_age_s: float = 0.2) -> dict[str, np.ndarray]:
    """Only samples at or before now. Invalid numeric fills always carry explicit masks."""
    if not math.isfinite(now) or not math.isfinite(max_age_s) or max_age_s <= 0:
        raise ValueError("time must be finite and maximum age positive")
    out = {"observation.device_time": np.asarray([now], np.float64)}
    head, _, valid, age = _sample(tr, "head", now, max_age_s)
    if head is None:
        head = np.zeros(7)
    if valid and not np.isfinite(head).all():
        raise ValueError("nonfinite tracked head pose")
    if valid and not np.isclose(np.linalg.norm(head[3:]), 1.0, atol=0.05):
        raise ValueError("tracked head quaternion is not unit length")
    out.update({"observation.head.pose": np.nan_to_num(head, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32),
                "observation.head.valid": np.asarray([valid], bool),
                "observation.head.age_s": np.asarray([age], np.float32)})
    for side in SIDES:
        pose, bits, fresh, age = _sample(tr, side, now, max_age_s)
        if pose is None:
            pose, bits = np.zeros((27, 7)), 0
        mask = np.asarray([bool((bits or 0) & (1 << j)) for j in range(27)]) & fresh
        finite = np.isfinite(pose).all(axis=1)
        if np.any(mask & ~finite):
            raise ValueError(f"{side}: nonfinite tracked joint")
        norms = np.linalg.norm(pose[:, 3:], axis=1)
        if np.any(mask & ~np.isclose(norms, 1.0, atol=0.05)):
            raise ValueError(f"{side}: tracked joint quaternion is not unit length")
        pose = np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        prefix = f"observation.human.{side}"
        out.update({f"{prefix}.joints27": pose.reshape(-1), f"{prefix}.mask27": mask,
                    f"{prefix}.joints21": pose[HAND21_INDEX].reshape(-1), f"{prefix}.mask21": mask[HAND21_INDEX],
                    f"{prefix}.tracked": np.asarray([fresh], bool), f"{prefix}.age_s": np.asarray([age], np.float32)})
    return out


def features(cameras: dict[str, tuple[int, int]]) -> dict:
    """Named source features, deliberately no action vector or simulator truth."""
    out = {}
    def add(key, dtype, names):
        out[key] = {"dtype": dtype, "shape": (len(names),), "names": names}
    add("observation.device_time", "float64", ["device_time_s"])
    add("observation.head.pose", "float32", ["x", "y", "z", "qx", "qy", "qz", "qw"])
    add("observation.head.valid", "bool", ["valid"])
    add("observation.head.age_s", "float32", ["age_s"])
    for side in SIDES:
        prefix = f"observation.human.{side}"
        for n, joints in ((27, wire.JOINTS), (21, HAND21)):
            add(f"{prefix}.joints{n}", "float32", [f"{j}.{v}" for j in joints for v in ("x", "y", "z", "qx", "qy", "qz", "qw")])
            add(f"{prefix}.mask{n}", "bool", list(joints))
        add(f"{prefix}.tracked", "bool", ["tracked"])
        add(f"{prefix}.age_s", "float32", ["age_s"])
    for name, (height, width) in cameras.items():
        out[f"observation.images.{name}"] = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
        prefix = f"observation.camera.{name}"
        add(f"{prefix}.intrinsics", "float32", ["fx", "fy", "cx", "cy"])
        add(f"{prefix}.extrinsics", "float32", [f"column{c}.row{r}" for c in range(4) for r in range(4)])
        for key in ("source_time", "mid_exposure"):
            add(f"{prefix}.{key}", "float64", [f"{key}_s"])
        add(f"{prefix}.age_s", "float32", ["age_s"])
        add(f"{prefix}.source_index", "int64", ["source_index"])
    return out


class VideoFrames:
    """Forward-only decoding; metadata indices must match decoded frames and PTS."""
    def __init__(self, camera: Camera, pts_tolerance_s: float = 0.005):
        import av
        self.camera = camera
        self.container = av.open(str(camera.video))
        self.decoder = iter(self.container.decode(video=0))
        stream = self.container.streams.video[0]
        self.size = (stream.height, stream.width)
        self.index = -1
        self.image = None
        self.first_pts = None
        self.tolerance = pts_tolerance_s

    def at(self, index: int):
        if index < self.index:
            raise ValueError("video decoding cannot seek backwards")
        while self.index < index:
            try:
                frame = next(self.decoder)
            except StopIteration as error:
                raise ValueError(f"{self.camera.name}: video shorter than its frame metadata") from error
            self.index += 1
            if self.index >= len(self.camera.rows) or frame.pts is None:
                raise ValueError(f"{self.camera.name}: frame metadata/PTS mismatch")
            pts = float(frame.pts * frame.time_base)
            if self.first_pts is None:
                self.first_pts = pts
            elapsed = self.camera.times[self.index] - self.camera.times[0]
            if abs(pts - self.first_pts - elapsed) > self.tolerance:
                raise ValueError(f"{self.camera.name}: video PTS disagree with source timestamps")
            self.image = frame.to_ndarray(format="rgb24")
        return self.image

    def finish(self):
        self.at(len(self.camera.rows) - 1)
        if next(self.decoder, None) is not None:
            raise ValueError(f"{self.camera.name}: video has frames missing from metadata")

    def close(self):
        self.container.close()
