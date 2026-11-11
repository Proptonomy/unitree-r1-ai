"""Export native AVP stereo + full hand masks through the upstream LeRobot v3 writer.

Offline only. Creates a NEW local dataset; never uploads, controls a robot or edits
the source. Human motion is retained as observations, not fabricated robot actions.
Install avp/requirements-dataset.txt in an isolated Python 3.12 environment.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from capture_data import Camera, VideoFrames, check_packets, features, file_hash, observation_at, read_json
import take_report
import wire


def prepare_take(folder: Path, allow_sources: set[str], include_failed: bool, stereo: bool) -> dict:
    if not folder.is_dir():
        raise ValueError("supply a take directory, including metadata and original files")
    tracks = next((folder / n for n in ("tracks.avp", "avp.tracks.avp") if (folder / n).is_file()), None)
    if tracks is None:
        raise ValueError(f"{folder.name}: no tracking file")
    raw_paths = [tracks, folder / "meta.json"]
    if stereo:
        raw_paths += [folder / f"cam_{side}{suffix}" for side in ("left", "right") for suffix in (".mov", ".frames.jsonl")]
    if (folder / "avp.sync.jsonl").exists():
        raw_paths.append(folder / "avp.sync.jsonl")
    source_files = {p.name: {"sha256": file_hash(p), "bytes": p.stat().st_size} for p in raw_paths}
    check_packets(tracks)
    sync = folder / "avp.sync.jsonl"
    tr = wire.load(tracks, sync if sync.exists() else None)
    if tr.source == "synthetic" or tr.source not in allow_sources:
        raise ValueError(f"{folder.name}: source {tr.source!r} not allowed; synthetic is never training data")
    if tr.stale:
        raise ValueError(f"{folder.name}: tracking clock reset; split and calibrate the take first")
    if len(tr.t["head"]) < 2:
        raise ValueError(f"{folder.name}: head tracking is required")
    meta = read_json(folder / "meta.json")
    task = meta.get("task_text") or meta.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"{folder.name}: task or task_text is required")
    report = take_report.report(folder)
    if not include_failed and (report["verdict"] == "fail" or meta.get("outcome") in ("bad", "test")):
        raise ValueError(f"{folder.name}: failed/test take; inspect QC or explicitly use --include-failed for failure research")
    cameras = {name: Camera.load(folder, name) for name in ("left", "right")} if stereo else {}
    return {"folder": folder, "tracks_path": tracks, "tracks": tr, "meta": meta,
            "task": task.strip(), "report": report, "cameras": cameras,
            "raw_paths": raw_paths, "source_files": source_files}


def export(inputs: list[Path], out: Path, *, fps: int = 30, stereo: bool = True,
           allow_sources: set[str] | None = None, include_failed: bool = False,
           pair_tolerance_s: float = 0.005, max_frame_age_s: float = 0.05,
           archive_raw: bool = False) -> dict:
    if not isinstance(fps, int) or isinstance(fps, bool) or not 1 <= fps <= 120:
        raise ValueError("fps must be an integer in 1..120")
    for value in (pair_tolerance_s, max_frame_age_s):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("timing tolerances must be finite and positive")
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    if not inputs:
        raise ValueError("at least one take is required")
    # Validate the whole selection before creating a writer. No silently omitted takes/cameras.
    takes = [prepare_take(Path(p), allow_sources if allow_sources is not None else {"arkit"}, include_failed, stereo) for p in inputs]
    identities = [t["source_files"][t["tracks_path"].name]["sha256"] for t in takes]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate source tracking content; do not count derivatives as independent episodes")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs import RGBEncoderConfig

    out.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        root = Path(temp) / "dataset"
        writer = None
        camera_sizes = None
        try:
            for episode_index, (take, identity) in enumerate(zip(takes, identities, strict=True)):
                tr, cams = take["tracks"], take["cameras"]
                with ExitStack() as stack:
                    readers = {}
                    for name, camera in cams.items():
                        reader = VideoFrames(camera)
                        stack.callback(reader.close)
                        readers[name] = reader
                    sizes = {k: r.size for k, r in readers.items()}
                    if camera_sizes is not None and camera_sizes != sizes:
                        raise ValueError("camera resolutions differ across takes; use separate datasets or an explicit calibrated resize")
                    camera_sizes = sizes
                    if writer is None:
                        writer = LeRobotDataset.create(repo_id="local/avp-human", root=root, fps=fps,
                            features=features(sizes), robot_type="human_avp", video_backend="pyav",
                            encoder_threads=1, rgb_encoder=RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p"))
                    t0 = max([float(tr.t["head"][0])] + [float(c.times[0]) for c in cams.values()])
                    end = min([float(tr.t["head"][-1])] + [float(c.times[-1]) for c in cams.values()])
                    count = math.floor((end - t0) * fps + 1e-8) + 1
                    if count < 2:
                        raise ValueError("tracking and cameras do not share two frames")
                    max_skew, max_age = 0.0, 0.0
                    used = set()
                    for i in range(count):
                        now = t0 + i / fps
                        frame = observation_at(tr, now)
                        indices = {k: c.index_at(now, max_frame_age_s) for k, c in cams.items()}
                        times = [cams[k].times[j] for k, j in indices.items()]
                        if times:
                            skew = float(max(times) - min(times))
                            if skew > pair_tolerance_s:
                                raise ValueError(f"stereo skew {skew * 1000:.2f} ms exceeds tolerance at frame {i}")
                            max_skew = max(max_skew, skew)
                            max_age = max(max_age, now - min(times))
                        for k, j in indices.items():
                            frame.update(cams[k].observation(j, now))
                            frame[f"observation.images.{k}"] = readers[k].at(j)
                            used.add((k, j))
                        writer.add_frame({**frame, "task": take["task"]})
                    for reader in readers.values():
                        reader.finish()
                    writer.save_episode(parallel_encoding=False)
                raw_paths, raw = take["raw_paths"], take["source_files"]
                if any(file_hash(p) != raw[p.name]["sha256"] for p in raw_paths):
                    raise ValueError("source capture changed during export; finish recording before exporting")
                if archive_raw:
                    archive = root / "raw" / identity
                    archive.mkdir(parents=True)
                    for p in raw_paths:
                        shutil.copyfile(p, archive / p.name)
                        if file_hash(archive / p.name) != raw[p.name]["sha256"]:
                            raise ValueError("raw archive changed during copy")
                summary.append({"episode_index": episode_index, "episode_id": identity,
                    "source": tr.source, "source_files": raw, "task": take["task"], "capture_metadata": take["meta"],
                    "quality": take["report"] | {"tracks": take["tracks_path"].name},
                    "first_device_time": t0, "frames": count, "max_pair_skew_s": max_skew,
                    "max_camera_age_s": max_age, "unique_source_camera_frames": len(used)})
            writer.finalize()
            writer = None
            manifest = {"schema": "r1ai.avp_capture.v1", "lerobot": importlib.metadata.version("lerobot"),
                "dependencies": {name: importlib.metadata.version(name) for name in ("lerobot", "numpy", "av")},
                "format": "v3.0", "fps": fps, "stereo": stereo, "raw_archived": archive_raw,
                "coordinates": {"human": "ARKit world; metres; quaternion xyzw", "camera_extrinsics": "source column-major; verify SDK/rig transform direction before geometry fusion"},
                "sampling": "latest source sample at or before device_time; no future interpolation; invalid numeric fills have masks",
                "hand21_mapping": "wrist, thumb 4, index 4, middle 4, ring 4, little 4; ARKit named joints",
                "schema_boundary": "LeRobot v3 source capture; not the Human-1M camera-frame schema or a robot policy dataset",
                "robot_actions": "none; human observations are not robot commands",
                "annotation_scope": "capture metadata/outcomes are offline provenance, never observation features",
                "limits": {"pair_tolerance_s": pair_tolerance_s, "max_frame_age_s": max_frame_age_s},
                "episodes": summary}
            (root / "meta/capture_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            if out.exists():
                raise FileExistsError(f"refusing to overwrite {out}")
            os.rename(root, out)
        finally:
            if writer is not None:
                writer.finalize()
    return {"episodes": len(summary), "frames": sum(e["frames"] for e in summary), "stereo": stereo, "output": str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--tracks-only", action="store_true", help="explicitly export no video; never silently drop cameras")
    parser.add_argument("--allow-source", action="append", default=[], choices=["dataset", "video", "webxr"])
    parser.add_argument("--include-failed", action="store_true", help="preserve failed real takes for recovery research")
    parser.add_argument("--archive-raw", action="store_true", help="copy byte-identical originals into the new private output")
    args = parser.parse_args()
    print(json.dumps(export(args.takes, args.out, fps=args.fps, stereo=not args.tracks_only,
        allow_sources={"arkit", *args.allow_source}, include_failed=args.include_failed, archive_raw=args.archive_raw), indent=2))


if __name__ == "__main__":
    main()
