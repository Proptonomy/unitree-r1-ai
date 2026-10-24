"""Scripted demo against a running bridge (sim or real). Watch it in the browser viewer.

    r1ai bridge                     # terminal 1 (simulator)
    python scripts/demo.py          # terminal 2; open http://127.0.0.1:8765 to watch

1. Looks around with the head.
2. Finds a red object in the camera image by colour, turns to centre it and
   walks up to it in small steps: a closed loop on the camera alone, the same
   loop an AI runs through the MCP tools.
3. Arm poses through the arm_sdk path (T-pose, reach forward, goalpost), a
   built-in wave, and hands the arms back.

Options: --bridge URL, --token TOKEN, --skip-walk, --skip-arms.
On a real robot: robot in locomotion mode, clear floor, someone on the e-stop.
"""

from __future__ import annotations

import argparse
import io
import time

import httpx
import numpy as np
from PIL import Image


def say(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Bridge:
    def __init__(self, url: str, token: str = "") -> None:
        self.http = httpx.Client(base_url=url.rstrip("/"), headers={"X-R1-Token": token} if token else {}, timeout=10)

    def post(self, path: str, **body):
        r = self.http.post(path, json=body)
        r.raise_for_status()
        return r.json()

    def frame(self) -> np.ndarray:
        r = self.http.get("/api/frame.jpg", params={"width": 480})
        r.raise_for_status()
        return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))

    def move(self, forward_m=0.0, left_m=0.0, turn_deg=0.0) -> None:
        res = self.post("/api/move", forward_m=forward_m, left_m=left_m, turn_deg=turn_deg)
        time.sleep(res.get("duration", 0.0) + 0.3)

    def arms(self, targets, seconds: float) -> None:
        """Hold a pose for `seconds`, refreshing it like a live client would."""
        end = time.time() + seconds
        while time.time() < end:
            self.post("/api/arms", targets=targets, hold_s=0.5)
            time.sleep(0.2)


def find_red(img: np.ndarray):
    """(horizontal offset -1..1 with left negative, fraction of the image that is red) or None."""
    rgb = img.astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (r > 120) & (r > g + 60) & (r > b + 60)
    frac = float(mask.mean())
    if frac < 0.002:
        return None
    xs = np.nonzero(mask)[1]
    return (xs.mean() / img.shape[1]) * 2 - 1, frac


def walk_to_red(br: Bridge, fov_deg: float = 100.0) -> None:
    say("Scanning for something red...")
    for _ in range(12):  # up to a full turn
        if find_red(br.frame()):
            break
        br.move(turn_deg=30)
    else:
        say("No red object in view; giving up.")
        return
    for step in range(25):
        hit = find_red(br.frame())
        if hit is None:
            say("Lost it; turning to look again.")
            br.move(turn_deg=20)
            continue
        offset, size = hit
        say("red at %+.2f of the image width, %.1f%% of the frame" % (offset, size * 100))
        if size > 0.12:
            say("Close enough. Arrived.")
            return
        if abs(offset) > 0.15:
            br.move(turn_deg=-offset * fov_deg / 2 * 0.8)  # image right = turn right (negative)
        else:
            br.move(forward_m=0.4 if size < 0.05 else 0.2)
    say("Did not get there within 25 steps.")


def arm_show(br: Bridge) -> None:
    say("Arms: T-pose")
    br.arms({"left_shoulder_pitch": 0.25, "left_shoulder_roll": 1.6, "left_shoulder_yaw": 0.0, "left_elbow": 1.4,
             "right_shoulder_pitch": 0.25, "right_shoulder_roll": -1.6, "right_shoulder_yaw": 0.0, "right_elbow": 1.4}, 3.0)
    say("Arms: reach forward")
    br.arms({"left_shoulder_pitch": -1.45, "left_shoulder_roll": 0.25, "left_elbow": 1.4,
             "right_shoulder_pitch": -1.45, "right_shoulder_roll": -0.25, "right_elbow": 1.4}, 3.0)
    say("Arms: goalpost, head tilted")
    br.arms({"left_shoulder_pitch": -0.4, "left_shoulder_roll": 1.55, "left_shoulder_yaw": 1.4, "left_elbow": -0.1,
             "right_shoulder_pitch": -0.4, "right_shoulder_roll": -1.55, "right_shoulder_yaw": -1.4, "right_elbow": -0.1,
             "head_pitch": -0.2}, 3.0)
    say("Arms: try to clap (the self-collision guard should stop the hands apart)")
    br.arms({"left_shoulder_pitch": -1.3, "right_shoulder_pitch": -1.3, "left_shoulder_roll": -0.1, "right_shoulder_roll": 0.1,
             "left_shoulder_yaw": -0.5, "right_shoulder_yaw": 0.5, "left_elbow": 0.9, "right_elbow": 0.9, "head_pitch": 0.0}, 3.0)
    st = br.http.get("/api/state").json()["arms"]
    say("  arm controller says: blocked_by=%r" % st.get("blocked_by"))
    say("Handing the arms back to the robot")
    br.post("/api/arms/release")
    time.sleep(1.5)
    say("Built-in gesture: wave")
    br.post("/api/gesture", name="wave")
    time.sleep(4.5)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bridge", default="http://127.0.0.1:8765")
    p.add_argument("--token", default="")
    p.add_argument("--skip-walk", action="store_true")
    p.add_argument("--skip-arms", action="store_true")
    a = p.parse_args()
    br = Bridge(a.bridge, a.token)
    try:
        say("Looking around with the head")
        for yaw in (45, -45, 0):
            br.post("/api/head", yaw_deg=yaw, hold_s=1.5)
            time.sleep(1.6)
        if not a.skip_walk:
            walk_to_red(br)
        if not a.skip_arms:
            arm_show(br)
        say("Demo done.")
    finally:
        br.post("/api/stop")
        br.post("/api/arms/release")


if __name__ == "__main__":
    main()
