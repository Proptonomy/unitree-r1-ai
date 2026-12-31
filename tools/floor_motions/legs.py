"""One leg at a time, lying on the back: left bends, lifts and comes down, then the right. Ran on the real robot 31.12.2026.

    python legs.py        writes out/legs_lying.csv and .onnx (arms stay soft where they are)
"""
from pathlib import Path
import numpy as np
from slot import J, DEF, ARM, FPS, N, write

REST = {"hip_pitch": -0.10, "hip_roll": 0.12, "knee": 0.50, "ankle_pitch": -0.10}
LIFT = {"hip_pitch": -1.50, "hip_roll": 0.12, "knee": 1.70, "ankle_pitch": -0.10}
FLAT = {"hip_pitch": -0.05, "hip_roll": 0.12, "knee": 0.05, "ankle_pitch": -0.10}
MOVES = {"left": (0.8, 2.0, 2.0, 3.2), "right": (3.2, 4.4, 4.4, 5.6)}      # up starts, up done, down starts, down done (s)
FLATTEN = (5.5, 6.1)


def ease(x):
    x = np.clip(x, 0, 1); return x * x * x * (10 - 15 * x + 6 * x * x)


def poses():
    Q = np.tile(DEF.astype(float), (N, 1)); t = np.arange(N) / FPS
    f = ease((t - FLATTEN[0]) / (FLATTEN[1] - FLATTEN[0]))
    for side, (u0, u1, d0, d1) in MOVES.items():
        a = ease((t - u0) / (u1 - u0)) - ease((t - d0) / (d1 - d0))
        for k in REST:
            v = REST[k] + a * (LIFT[k] - REST[k]) + f * (FLAT[k] - REST[k])
            Q[:, J.index(f"{side}_{k}")] = -v if (side == "right" and k == "hip_roll") else v
    return Q


if __name__ == "__main__":
    write("legs_lying", poses(), Path(__file__).parent / "out", soft_arms=True); print("wrote out/legs_lying.csv and .onnx")
