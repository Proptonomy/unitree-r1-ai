"""Put the offline hand tracks (tools/video_collect/track_hands.py: WiLoR + YOLO pose, run on the 4070) into a take's
episodes, next to the live MediaPipe rows, and compare how often each finds the hands.

    uv run python tools/demo_recorder/attach_tracks.py <take_dir> mac=<mac.hands.npz> cam-j07=<phone.hands.npz>

The npz must come from the camera's whole recording (its times are that video's seconds). Each episode gets
<cam>.wilor.npz (the samples inside it, `t_ep` seconds from the episode's start added), and episode.json gets
cameras.<cam>.wilor: the share of frames with the left hand, the right hand and both (detector or pose box), against
MediaPipe's share of rows with any hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PER_FRAME = ("t", "frame", "pose", "src", "conf", "fg", "box", "kp2d", "kp3d", "cam_t", "glob", "hpose", "betas")


def attach(take: Path, tracks: dict[str, Path]) -> list[dict]:
    out = []
    for ep_json in sorted(take.glob("episodes/*/episode.json")):
        ep = json.loads(ep_json.read_text())
        row = {"episode": ep["episode"]}
        for cam, npz in tracks.items():
            c = ep["cameras"].get(cam)
            if not c:
                continue
            z = np.load(npz)
            t = z["t"]
            sel = (t >= c["video_t0_s"]) & (t <= c["video_t0_s"] + ep["duration_s"])
            part = {k: z[k][sel] for k in PER_FRAME if k in z.files}
            part["t_ep"] = t[sel] - c["video_t0_s"]
            np.savez_compressed(ep_json.parent / f"{cam}.wilor.npz", **part,
                                **{k: z[k] for k in ("fps", "size", "stride", "focal_wilor") if k in z.files})
            src = part["src"]
            w = {"frames": int(sel.sum()), "left": round(float((src[:, 0] > 0).mean()), 3),
                 "right": round(float((src[:, 1] > 0).mean()), 3), "both": round(float((src > 0).all(1).mean()), 3),
                 "any": round(float((src > 0).any(1).mean()), 3),
                 "detector_any": round(float((src == 1).any(1).mean()), 3)}
            c["wilor"] = w
            mp = c["hand_rows"] / max(c["pose_rows"], 1)
            row[cam] = f"WiLoR any {w['any']:.0%} (both {w['both']:.0%}) vs MediaPipe {mp:.0%}"
        ep_json.write_text(json.dumps(ep, indent=1))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("tracks", nargs="+", help="cam=path.npz")
    a = ap.parse_args()
    for r in attach(Path(a.take), {k: Path(v) for k, v in (s.split("=", 1) for s in a.tracks)}):
        print(r)


if __name__ == "__main__":
    main()
