"""Drive the G1 around the apartment yourself, in a MuJoCo window (macOS: run with mjpython).

    .venv/bin/mjpython drive.py

Keys (the window must have focus): arrow up / down walk forward / back, arrow left / right turn, Page Up / Page Down
step sideways, Home raises both arms forward, End drops them. A key press walks for 0.4 s, like the bridge's capped
walks; hold the key to keep going. Mouse: drag to orbit, scroll to zoom (the camera follows the robot).
"""

from __future__ import annotations

import time

import numpy as np

from sim import Fell, Sim

HOLD_S = 0.4
# turns: Unitree's G1 net ignores turn commands under about 0.5; 0.8 with a slow creep turns 0.24 rad/s (sim.py)
KEYS = {265: (0.6, 0, 0), 264: (-0.4, 0, 0), 263: (0.1, 0, 0.8), 262: (0.1, 0, -0.8), 266: (0, 0.3, 0), 267: (0, -0.3, 0)}
HOME, END = 268, 269


def main():
    state = {"cmd": np.zeros(3), "until": 0.0, "arms": None}

    def on_key(key):
        if key in KEYS:
            state["cmd"] = np.array(KEYS[key], dtype=float)
            state["until"] = time.time() + HOLD_S
        elif key == HOME:
            state["arms"] = "up"
        elif key == END:
            state["arms"] = "down"

    sim = Sim(start=(1.0, 0.8, np.pi / 2), live=True, realtime=True, speed=1.0, key_callback=on_key)
    sim.wall0 = time.time() - sim.t
    print(__doc__)
    try:
        while sim.viewer.is_running():
            sim.r.cmd = state["cmd"] if time.time() < state["until"] else np.zeros(3)
            if state["arms"] == "up":
                yaw = sim.r.yaw(sim.d)
                p = sim.r.base_pos(sim.d)
                fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
                left = np.array([-fwd[1], fwd[0], 0.0])
                goals = {s: p + 0.45 * fwd + k * 0.2 * left + [0, 0, 0.25] for s, k in (("left", 1), ("right", -1))}
                state["arms"] = None
                sim.reach(goals, 1.0)
            elif state["arms"] == "down":
                state["arms"] = None
                sim.arms_home()
            sim.tick()
    except Fell as e:
        print("fell:", e)
        time.sleep(3)
    except KeyboardInterrupt:
        pass
    sim.close()


if __name__ == "__main__":
    main()
