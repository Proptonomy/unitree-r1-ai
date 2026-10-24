"""Webcam -> MediaPipe Pose -> R1 joint targets -> bridge.

Starts PAUSED. In the preview window:
  SPACE  toggle live / paused (paused = nothing is sent; the bridge hands the arms back after ~2 s)
  r      release the arms to the robot right away
  m      toggle mirror mode
  q/ESC  quit (releases the arms)
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..filters import OneEuroDict
from .retarget import RetargetOptions, retarget

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{0}/float16/latest/pose_landmarker_{0}.task"

# Skeleton edges for drawing (MediaPipe pose indices)
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (0, 7), (0, 8)]


def model_path(size: str) -> Path:
    cache = Path.home() / ".cache" / "r1ai"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ("pose_landmarker_%s.task" % size)
    if not path.exists():
        print("downloading MediaPipe pose model (%s)..." % size)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL.format(size), tmp)
        tmp.rename(path)
    return path


class PoseTracker:
    def __init__(self, size: str = "full") -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path(size))),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def __call__(self, rgb: np.ndarray, t: float):
        """Returns (image landmarks Nx2 normalised, world landmarks Nx3, visibility N) or None."""
        ts = max(int(t * 1000), self._last_ts + 1)  # VIDEO mode needs strictly increasing timestamps
        self._last_ts = ts
        res = self._lm.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.pose_world_landmarks:
            return None
        img = np.array([[p.x, p.y] for p in res.pose_landmarks[0]])
        world = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]])
        vis = np.array([min(p.visibility or 0.0, p.presence or 1.0) for p in res.pose_landmarks[0]])
        return img, world, vis

    def close(self) -> None:
        self._lm.close()


class BridgeSender:
    def __init__(self, url: str, token: Optional[str]) -> None:
        import httpx

        self._http = httpx.Client(base_url=url.rstrip("/"), headers={"X-R1-Token": token} if token else {}, timeout=1.0)
        self.error = ""

    def send(self, targets: Dict[str, float]) -> None:
        try:
            r = self._http.post("/api/arms", json={"targets": targets, "hold_s": 0.0})
            self.error = "" if r.status_code < 400 else r.json().get("detail", r.text)[:80]
        except Exception as e:
            self.error = str(e)[:80]

    def release(self) -> None:
        try:
            self._http.post("/api/arms/release")
        except Exception:
            pass


def _draw(cv2, frame: np.ndarray, img_lm: Optional[np.ndarray], vis: Optional[np.ndarray], lines) -> None:
    h, w = frame.shape[:2]
    if img_lm is not None and vis is not None:
        pts = [(int(x * w), int(y * h)) for x, y in img_lm]
        for a, b in EDGES:
            if vis[a] > 0.5 and vis[b] > 0.5:
                cv2.line(frame, pts[a], pts[b], (80, 220, 255), 3, cv2.LINE_AA)
        for i, p in enumerate(pts):
            if vis[i] > 0.5 and i in (0, 11, 12, 13, 14, 15, 16, 23, 24):
                cv2.circle(frame, p, 5, (255, 255, 255), -1, cv2.LINE_AA)
    y = 28
    for text, color in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        y += 24


def main(args: argparse.Namespace) -> None:
    try:
        import cv2
    except ImportError:
        raise SystemExit("pip install 'r1ai[mimic]' (needs mediapipe and opencv-python)")

    source = int(args.camera) if str(args.camera).isdigit() else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("could not open camera %r (on macOS, allow camera access for your terminal)" % (source,))
    tracker = PoseTracker(args.model)
    sender = None if args.dry_run else BridgeSender(args.bridge, args.token)
    opts = RetargetOptions(mirror=args.mirror, waist=not args.no_waist, head=args.head)
    smooth = OneEuroDict(min_cutoff=1.2, beta=0.4)
    live = bool(args.live) and sender is not None
    prev: Dict[str, float] = {}
    last_send = 0.0
    fps, t_prev = 0.0, time.monotonic()
    print(__doc__)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            now = time.monotonic()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            det = tracker(rgb, now)
            targets: Dict[str, float] = {}
            img_lm = vis = None
            if det is not None:
                img_lm, world, vis = det
                raw = retarget(world, vis, opts, prev)
                if raw:
                    targets = smooth(raw, now)
                    prev.update(raw)
            if live and sender is not None and targets and now - last_send >= 1.0 / args.rate:
                sender.send(targets)
                last_send = now
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now

            view = cv2.flip(bgr, 1)  # selfie view is easier to follow; landmarks were computed on the unflipped frame
            if img_lm is not None:
                img_lm = img_lm.copy()
                img_lm[:, 0] = 1.0 - img_lm[:, 0]
            status = "LIVE" if live else ("DRY RUN" if sender is None else "PAUSED (space = go live)")
            lines = [
                ("%s  %.0f fps  %s" % (status, fps, "mirror" if opts.mirror else "copy"), (60, 220, 60) if live else (60, 200, 255)),
            ]
            if not targets:
                lines.append(("no person / shoulders not visible", (80, 80, 255)))
            for side in ("left", "right"):
                keys = [side + "_shoulder_pitch", side + "_shoulder_roll", side + "_elbow"]
                if all(k in targets for k in keys):
                    lines.append(("robot %s: pitch %+.0f roll %+.0f elbow %+.0f" % ((side,) + tuple(np.degrees([targets[k] for k in keys]))), (255, 255, 255)))
            if "waist_yaw" in targets:
                lines.append(("waist yaw %+.0f" % np.degrees(targets["waist_yaw"]), (255, 255, 255)))
            if sender is not None and sender.error:
                lines.append(("bridge: " + sender.error, (80, 80, 255)))
            _draw(cv2, view, img_lm, vis, lines)
            cv2.imshow("r1ai mimic", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" ") and sender is not None:
                live = not live
                if not live:
                    sender.release()
            elif key == ord("r") and sender is not None:
                live = False
                sender.release()
            elif key == ord("m"):
                opts.mirror = not opts.mirror
                prev.clear()
    finally:
        if sender is not None:
            sender.release()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
