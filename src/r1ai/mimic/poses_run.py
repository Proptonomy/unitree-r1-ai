"""Webcam -> MediaPipe Pose -> pose label -> the robot's built-in gesture (POST /api/gesture only).

Starts PAUSED: poses are recognised and shown, nothing is sent. In the preview window:
  SPACE  toggle live / paused
  m      toggle mirror mode (your left hand -> the robot's right_hand_up)
  q/ESC  quit
Without a window (--no-window) there are no keys: pass --live to send.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

from .poses import GESTURES, GestureSender, GestureTrigger, PoseClassifier, PoseOptions
from .run import PoseTracker, _draw

GREEN, ORANGE, RED, WHITE, GREY = (60, 220, 60), (60, 200, 255), (80, 80, 255), (255, 255, 255), (170, 170, 170)
RESULT_COLORS = {"sent": GREEN, "unconfirmed": ORANGE, "dry-run": ORANGE, "paused": ORANGE, "sending": WHITE, "refused": RED, "error": RED}


class PoseGestures:
    """One frame at a time: classify, debounce, send. No camera or window, so tests can drive it."""

    def __init__(self, sender: GestureSender, mirror: bool = False, live: bool = False, trigger: Optional[GestureTrigger] = None) -> None:
        self.sender = sender
        self.classifier = PoseClassifier(PoseOptions(mirror=mirror))
        self.trigger = trigger or GestureTrigger(allowed=())
        self.live = live
        self.label: Optional[str] = None
        self.person = False
        self.events: List[Tuple[float, str]] = []
        self._last_fetch = float("-inf")
        self._fetch: Optional[threading.Thread] = None
        self._apply_allowed()

    def _apply_allowed(self) -> None:
        allowed = self.sender.allowed
        # until the bridge has said which gestures this robot has, nothing fires (dry run: show all)
        self.trigger.allowed = set(allowed) if allowed is not None else (set(GESTURES) if self.sender.dry_run else set())

    def refresh(self, wall: float) -> None:
        """Ask the bridge for its gesture list until it answers (GET /api/state every 2 s, off the frame loop)."""
        fetching = self._fetch is not None and self._fetch.is_alive()
        if self.sender.allowed is None and not fetching and wall - self._last_fetch >= 2.0:
            self._last_fetch = wall
            self._fetch = threading.Thread(target=self.sender.fetch_allowed, name="gesture-list", daemon=True)
            self._fetch.start()
        self._apply_allowed()

    def step(self, det, now: float) -> Optional[str]:
        """det: PoseTracker output (img, world, vis) or None. Returns the gesture fired this frame."""
        self.person = det is not None
        self.label = self.classifier.update(det[1], det[2], now) if det is not None else None
        if self.sender.busy:
            self.trigger.hold_off(now + 1.0)  # the robot hasn't answered the last gesture yet
        fired = self.trigger.update(self.label, now)
        if fired is None:
            return None
        if self.live or self.sender.dry_run:
            if self.sender.send(fired):
                what = self.sender.result[1] if self.sender.dry_run else "send %s" % fired
            else:
                what = "dropped %s: %s" % (fired, self.sender.result[1] if self.sender.result[0] == "refused" else "previous gesture still in flight")
        else:
            what = "paused: %s not sent" % fired
            self.sender.result = ("paused", what)
        self.events.append((now, what))
        return fired

    def set_mirror(self, mirror: bool) -> None:
        self.classifier.opts.mirror = mirror
        self.classifier.reset()

    def overlay(self, now: float, fps: float) -> List[Tuple[str, Tuple[int, int, int]]]:
        mode = "DRY RUN" if self.sender.dry_run else ("LIVE" if self.live else "PAUSED (space = go live)")
        lines = [("%s  %.0f fps  %s" % (mode, fps, "mirror" if self.classifier.opts.mirror else "copy"), GREEN if self.live else ORANGE)]
        if not self.person:
            lines.append(("no person / shoulders not visible", RED))
        else:
            lines.append(("pose: %s" % (self.label or "-"), WHITE))
        st = self.trigger.status(now)
        if st.candidate is not None:
            if not st.allowed:
                lines.append(("%s: not one of this robot's gestures" % st.candidate, GREY))
            elif st.blocked:
                lines.append(("%s: done; lower both hands to repeat" % st.candidate, GREY))
            elif st.cooldown_left == 0:
                bar = "#" * int(round(st.progress * 10))
                lines.append(("hold %s [%-10s] %.0f%%" % (st.candidate, bar, st.progress * 100), GREEN))
        if st.cooldown_left > 0:
            lines.append(("cooldown %.1f s (robot is playing)" % st.cooldown_left, ORANGE))
        kind, text = self.sender.result
        if kind:
            lines.append((text if kind in ("dry-run", "paused") else "bridge: %s %s" % (kind, text), RESULT_COLORS.get(kind, WHITE)))
        if self.sender.allowed is None and not self.sender.dry_run:
            lines.append(("waiting for the bridge's gesture list...", RED))
        elif self.sender.allowed is not None:
            usable = [g for g in GESTURES if g in self.sender.allowed]
            lines.append(("robot gestures: %s" % (", ".join(usable) or "none we can detect"), GREY))
        return lines


def main(args: argparse.Namespace) -> None:
    try:
        import cv2
    except ImportError:
        raise SystemExit("pip install 'r1ai[mimic]' (needs mediapipe and opencv-python)")

    source = int(args.camera) if str(args.camera).isdigit() else args.camera
    from_file = isinstance(source, str) and os.path.isfile(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("could not open camera %r (on macOS, allow camera access for your terminal)" % (source,))
    file_fps = cap.get(cv2.CAP_PROP_FPS) if from_file else 0.0
    sender = GestureSender(args.bridge, args.token, dry_run=args.dry_run)
    trigger = GestureTrigger(allowed=(), hold_s=args.hold, cooldown_s=args.cooldown)
    app = PoseGestures(sender, mirror=args.mirror, live=bool(args.live) and not args.dry_run, trigger=trigger)
    tracker = PoseTracker(args.model)
    window = not args.no_window
    fps, t_prev = 0.0, time.monotonic()
    t0 = time.monotonic()
    printed, last_result = 0, sender.result
    frames = seen = 0
    known = None
    print(__doc__)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            wall = time.monotonic()
            # a video file plays in its own time (and in real time), so holds and cooldowns match a live run
            now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if from_file else wall
            if from_file and file_fps > 0:
                ahead = now - (wall - t0)
                if ahead > 0:
                    time.sleep(ahead)
            app.refresh(wall)
            if sender.allowed != known:
                known = sender.allowed
                print("bridge gestures: %s (we detect: %s)" % (", ".join(known), ", ".join(g for g in GESTURES if g in known) or "none"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            det = tracker(rgb, now)
            app.step(det, now)
            frames += 1
            seen += det is not None
            for t, what in app.events[printed:]:
                print("[%7.2f s] %s" % (t, what))
            printed = len(app.events)
            if sender.result != last_result and sender.result[0] not in ("sending", "dry-run", "paused"):
                print("            bridge: %s %s" % sender.result)
            last_result = sender.result
            fps = 0.9 * fps + 0.1 / max(wall - t_prev, 1e-3)
            t_prev = wall
            if not window:
                continue

            view = cv2.flip(bgr, 1)  # selfie view; landmarks were computed on the unflipped frame
            img_lm = vis = None
            if det is not None:
                img_lm, _, vis = det
                img_lm = img_lm.copy()
                img_lm[:, 0] = 1.0 - img_lm[:, 0]
            _draw(cv2, view, img_lm, vis, app.overlay(now, fps))
            cv2.imshow("r1ai poses", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" ") and not args.dry_run:
                app.live = not app.live
            elif key == ord("m"):
                app.set_mirror(not app.classifier.opts.mirror)
    finally:
        sender.close()
        print("%d frames, a person in %d" % (frames, seen))
        if sender.result[0]:
            print("last bridge answer: %s %s" % sender.result)
        tracker.close()
        cap.release()
        if window:
            cv2.destroyAllWindows()
