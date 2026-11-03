"""Fit pull-stroke shapes and parameter distributions over every pinch in Unitree's real G1 bed-making recordings
(LeRobot WBT datasets cached in ~/.cache/r1ai/household/datasets/, docs/unitree-bed-dataset.md), not just the 16
snippets in data/unitree_bed_strokes.json. Writes data/unitree_stroke_fit.json, which strokes.py reads as the
"g1_fit" family.

Per pinch (thumb + index + middle closure, closed above 0.3, open below 0.15, held at least 0.3 s, as in the doc):
the grasp point in the room = the dataset's own gripper pose in the pelvis frame (`*_ee_pose_gripper_base`) moved
0.04 m further along the gripper's x (our grasp point is 0.15 m from wrist_yaw_link, theirs 0.11), turned and moved by
the pelvis pose from odometry, then put in the gravity-aligned frame of the pelvis heading at the pinch. Kinds:
bimanual_pull (the other hand pinches for over half the hold, stepping or not), step_pull (one hand, the pelvis moves
over 0.2 m while holding),
pull_to_robot (the stroke points more than 45 deg backwards), else stand_pull. Strokes under 0.1 m horizontal are
regrasps and are left out.

    .venv/bin/python fit_strokes.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import strokes

ROOT = Path.home() / ".cache/r1ai/household/datasets"
SETS = ("Make_The_Bed", "Make_Bed", "Tidy_The_Bed")
FPS = 30
COLS = ["episode_index", "frame_index", "observation.state.hand_state", "observation.state.state_base_pose",
        "observation.state.left_ee_pose_gripper_base", "observation.state.right_ee_pose_gripper_base"]


def rot_xyz(rpy: np.ndarray) -> np.ndarray:
    """Extrinsic x-y-z roll-pitch-yaw -> rotation matrices (N x 3 x 3): R = Rz @ Ry @ Rx."""
    r, p, y = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
                     np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
                     np.stack([-sp, cp * sr, cp * cr], -1)], -2)


def quat_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def pinches(closure: np.ndarray) -> list[tuple[int, int]]:
    out, on, i0 = [], False, 0
    for i, c in enumerate(closure):
        if not on and c > 0.3:
            on, i0 = True, i
        elif on and c < 0.15:
            on = False
            if i - i0 >= 0.3 * FPS:
                out.append((i0, i))
    return out


def episode(df) -> list[dict]:
    hs = np.stack(df["observation.state.hand_state"].to_numpy())
    bp = np.stack(df["observation.state.state_base_pose"].to_numpy())
    Rb, pb = quat_mat(bp[:, 3:7]), bp[:, :3]
    grasp, closed = {}, {}
    for k, side in enumerate(("left", "right")):
        ee = np.stack(df[f"observation.state.{side}_ee_pose_gripper_base"].to_numpy())
        p = ee[:, :3] + rot_xyz(ee[:, 3:6])[:, :, 0] * 0.04
        grasp[side] = np.einsum("nij,nj->ni", Rb, p) + pb
        closed[side] = hs[:, [6 * k, 6 * k + 2, 6 * k + 3]].mean(axis=1)
    out = []
    for side, other in (("left", "right"), ("right", "left")):
        for i0, i1 in pinches(closed[side]):
            fx = Rb[i0][:, 0]
            yaw = np.arctan2(fx[1], fx[0])
            c, s = np.cos(-yaw), np.sin(-yaw)
            H = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            D = (grasp[side][i0:i1] - grasp[side][i0]) @ H.T
            O = (grasp[other][i0:i1] - grasp[side][i0]) @ H.T
            end = D[-1, :2]
            if np.linalg.norm(end) < 0.1:
                continue
            moved = float(np.linalg.norm(pb[i1 - 1, :2] - pb[i0, :2]))
            both = float((closed[other][i0:i1] > 0.3).mean())
            e = end / np.linalg.norm(end)
            kind = ("bimanual_pull" if both > 0.5 else "step_pull" if moved > 0.2 else
                    "pull_to_robot" if e[0] < -0.7 else "stand_pull")
            sh = strokes._shape("", "g1_fit", kind, np.arange(i1 - i0) / FPS, D, O)
            if sh is None:
                continue
            spd = np.linalg.norm(np.diff(D, axis=0), axis=1) * FPS
            out.append({"kind": kind, "a": sh.a, "lat": sh.lat, "up": sh.up, "length": sh.length, "dur": sh.dur,
                        "lift": float(sh.up.max()), "end_up": float(sh.up[-1]), "lat_max": float(np.abs(sh.lat).max()),
                        "peak_speed": float(np.percentile(spd, 90)), "spacing": float(np.linalg.norm(D - O, axis=1).mean()),
                        "two_hand": both > 0.5, "moved": moved})
    return out


def main():
    allp = {}
    for name in SETS:
        d = ROOT / f"G1_WBT_Brainco_{name}" / "data"
        rows = []
        for f in sorted(d.rglob("*.parquet")):
            df = pq.read_table(f, columns=COLS).to_pandas()
            for _, g in df.groupby("episode_index"):
                rows += episode(g.sort_values("frame_index"))
        allp[name] = rows
        print(name, len(rows), {k: sum(r["kind"] == k for r in rows) for k in strokes.KINDS})
    q = lambda v: [round(float(x), 3) for x in np.percentile(v, [10, 50, 90])]
    fit = {"source": "fit_strokes.py over " + ", ".join(f"G1_WBT_Brainco_{s} ({len(allp[s])} strokes)" for s in SETS),
           "tau": [round(float(t), 4) for t in strokes.TAU], "kinds": {}}
    rows = [r for v in allp.values() for r in v]
    for kind in strokes.KINDS:
        sel = [r for r in rows if r["kind"] == kind]
        if not sel:
            continue
        A = np.array([np.r_[r["a"], r["lat"], r["up"]] for r in sel])
        mu = A.mean(axis=0)
        # the main ways real strokes of this kind differ from the mean (principal components, scaled by their std)
        _, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
        n = len(TAU := strokes.TAU)
        fit["kinds"][kind] = {
            "n": len(sel), "by_dataset": {s: sum(r["kind"] == kind for r in allp[s]) for s in SETS},
            "mean": {"a": mu[:n].round(4).tolist(), "lat": mu[n:2 * n].round(4).tolist(), "up": mu[2 * n:].round(4).tolist()},
            "pc": [{"std": round(float(S[i] / np.sqrt(len(sel))), 4), "a": Vt[i, :n].round(4).tolist(),
                    "lat": Vt[i, n:2 * n].round(4).tolist(), "up": Vt[i, 2 * n:].round(4).tolist()} for i in range(2)],
            "p10_p50_p90": {k: q([r[k] for r in sel]) for k in
                            ("length", "dur", "lift", "end_up", "lat_max", "peak_speed", "spacing", "moved")},
        }
    out = Path(__file__).parent / "data" / "unitree_stroke_fit.json"
    out.write_text(json.dumps(fit, indent=1))
    for k, v in fit["kinds"].items():
        print(k, v["n"], v["p10_p50_p90"])


if __name__ == "__main__":
    main()
