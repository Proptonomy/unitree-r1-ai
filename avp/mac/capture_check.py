"""Preflight a native stereo take, without importing a simulator or LeRobot.

python avp/mac/capture_check.py TAKE --decode-video --json
Checks source integrity and timing, not real-world reprojection accuracy or task success.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np

from capture_data import VideoFrames, read_json
from export_v3 import prepare_take


def report(folder: Path, *, decode_video: bool = False, fps: int = 30,
           pair_tolerance_s: float = 0.005, max_frame_age_s: float = 0.05) -> dict:
    out = {"take": Path(folder).name, "verdict": "fail", "fails": [], "warnings": [],
           "decoded_video": decode_video, "checks_not_measured": ["physical stereo calibration/reprojection", "metric room registration", "task outcome"]}
    try:
        take = prepare_take(Path(folder), {"arkit"}, True, True)
        tr, cameras = take["tracks"], take["cameras"]
        out["tracking"] = take["report"] | {"tracks": take["tracks_path"].name}
        out["fails"].extend(take["report"]["fails"])
        out["warnings"].extend(take["report"]["warnings"])
        if take["meta"].get("outcome") in ("bad", "test"):
            out["warnings"].append("marked failed/test: retain as such; not a successful demonstration")
        t0 = max([float(tr.t["head"][0])] + [float(c.times[0]) for c in cameras.values()])
        end = min([float(tr.t["head"][-1])] + [float(c.times[-1]) for c in cameras.values()])
        count = math.floor((end - t0) * fps + 1e-8) + 1
        if count < 2:
            raise ValueError("tracking/stereo overlap is shorter than two output frames")
        max_skew, max_age = 0.0, 0.0
        for now in t0 + np.arange(count) / fps:
            times = [c.times[c.index_at(float(now), max_frame_age_s)] for c in cameras.values()]
            max_skew = max(max_skew, float(max(times) - min(times)))
            max_age = max(max_age, float(now - min(times)))
        if max_skew > pair_tolerance_s:
            out["fails"].append(f"stereo skew {max_skew * 1000:.2f} ms exceeds {pair_tolerance_s * 1000:.2f} ms")
        out["stereo"] = {"output_frames": count, "first_device_time": t0,
            "max_pair_skew_s": max_skew, "max_frame_age_s": max_age,
            "source_frames": {k: len(c.rows) for k, c in cameras.items()},
            "largest_source_gap_s": {k: float(np.diff(c.times).max()) for k, c in cameras.items()}}
        if any("rectification" not in row for c in cameras.values() for row in c.rows):
            out["warnings"].append("rectification mode absent from original metadata; resolve before stereo geometry fusion")
        out["video_writers"] = {}
        for name, camera in cameras.items():
            summary = camera.video.with_suffix(".video.json")
            if not summary.exists():
                out["warnings"].append(f"{name}: recorder completion/loss summary absent (older capture)")
                continue
            value = read_json(summary)
            out["video_writers"][name] = value
            if (value.get("schema") != "avpcapture.video.v1" or value.get("completed") is not True
                    or type(value.get("frames")) is not int or value["frames"] != len(camera.rows)
                    or type(value.get("dropped")) is not int or value["dropped"] < 0):
                out["fails"].append(f"{name}: incomplete or inconsistent recorder summary")
            elif value["dropped"]:
                out["warnings"].append(f"{name}: recorder dropped {value['dropped']} frames; inspect timing gaps")
        if decode_video:
            with ExitStack() as stack:
                for c in cameras.values():
                    reader = VideoFrames(c)
                    stack.callback(reader.close)
                    reader.finish()
        else:
            out["warnings"].append("video decode/frame-count/PTS not checked; use --decode-video before export")
    except (ValueError, OSError, KeyError, TypeError) as error:
        out["fails"].append(str(error))
    out["verdict"] = "fail" if out["fails"] else "warn" if out["warnings"] else "pass"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", type=Path, nargs="+")
    parser.add_argument("--decode-video", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    reports = [report(folder, decode_video=args.decode_video) for folder in args.takes]
    for result in reports:
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print(f"{result['take']}: {result['verdict'].upper()}")
            for kind in ("fails", "warnings"):
                for message in result[kind]:
                    print(f"  {kind}: {message}")
    raise SystemExit(1 if any(r["fails"] for r in reports) else 0)


if __name__ == "__main__":
    main()
