"""An EgoDex episode (Apple's Vision Pro dataset, ARKit's joints from real people) as a tracks.avp, to test our pipeline
on real tracking before we have a take of our own.

    uv run --no-project --with h5py --with numpy python avp/mac/from_egodex.py <episode>.hdf5 -o out.avp [--calibrate]

The dataset is CC-BY-NC-ND: research use, no sharing of adaptations. Keep it and anything made from it out of the repo
(~/.cache/r1ai/egodex_sample) and do not train a product on it without checking the licence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

import retarget as RT  # noqa: E402
import wire  # noqa: E402

FPS = 30.0


def joint_name(side: str, ours: str) -> str:
    """Our (ARKit's) joint name to EgoDex's: leftIndexFingerTip for indexFingerTip; the wrist is leftHand."""
    if ours in ("wrist", "forearmWrist"):
        return f"{side}Hand"
    return side + ours[0].upper() + ours[1:]


def convert(path: Path) -> tuple[list, dict]:
    h = h5py.File(path, "r")
    T, C = h["transforms"], h["confidences"] if "confidences" in h else None
    n = T["camera"].shape[0]
    packets, seq = [], 0
    stats = {"frames": n, "left_seen": 0, "right_seen": 0}
    # EgoDex's camera has y down and z forward; a device anchor has y up and z back
    flip = np.diag([1.0, -1.0, -1.0])
    for i in range(n):
        t = i / FPS
        cam = T["camera"][i]
        q = RT.mat_to_quat_wxyz(cam[:3, :3] @ flip)
        head = np.concatenate([cam[:3, 3], [q[1], q[2], q[3], q[0]]]).astype("<f4")
        seq += 1
        packets.append(wire.encode(wire.HEAD, t, head.tobytes(), source=wire.DATASET, tracked=1, seq=seq))
        for side_i, side in enumerate(("left", "right")):
            joints = np.zeros((27, 7))
            joints[:, 6] = 1.0
            mask = 0
            for ji, ours in enumerate(wire.JOINTS):
                if ours == "forearmArm":
                    continue
                name = joint_name(side, ours)
                joints[ji, :3] = T[name][i][:3, 3]
                if C is None or C[name][i] > 0:
                    mask |= 1 << ji
            # ARKit's forearmArm sits on the forearm; here the elbow gives the same direction: put it the same distance back
            wrist, elbow = T[f"{side}Hand"][i][:3, 3], T[f"{side}Forearm"][i][:3, 3]
            joints[wire.J["forearmArm"], :3] = wrist + 0.09 * RT.unit(elbow - wrist)
            mask |= 1 << wire.J["forearmArm"]
            seen = C is None or float(C[f"{side}Hand"][i]) > 0
            stats[f"{side}_seen"] += int(seen)
            payload = int(mask).to_bytes(4, "little") + joints.astype("<f4").tobytes()
            seq += 1
            packets.append(wire.encode(wire.HAND, t, payload, source=wire.DATASET, side=side_i, tracked=int(seen), seq=seq))
    return packets, stats


def calibrate(path: Path) -> dict:
    """Against EgoDex's own upper-body estimate: where our head-based shoulder centre lands, and the person's arm."""
    h = h5py.File(path, "r")
    T = h["transforms"]
    n = T["camera"].shape[0]
    flip = np.diag([1.0, -1.0, -1.0])
    m = RT.Mapper(RT.Geometry())
    err, hw, arm, up, fore = [], [], [], [], []
    for i in range(0, n, 2):
        cam = T["camera"][i]
        q = RT.mat_to_quat_wxyz(cam[:3, :3] @ flip)
        head = np.concatenate([cam[:3, 3], [q[1], q[2], q[3], q[0]]])
        c, yaw = m.shoulder_center(head)
        la, ra = T["leftArm"][i][:3, 3], T["rightArm"][i][:3, 3]
        truth = RT.AR2R @ ((la + ra) / 2)
        # the error in the person's frame: forward, left, up
        err.append(RT.rotz(-yaw) @ (c - truth))
        hw.append(np.linalg.norm(la - ra) / 2)
        for s, a in (("left", la), ("right", ra)):
            e, w = T[f"{s}Forearm"][i][:3, 3], T[f"{s}Hand"][i][:3, 3]
            arm.append(np.linalg.norm(w - a))
            up.append(np.linalg.norm(e - a))
            fore.append(np.linalg.norm(w - e))
    e = np.array(err)
    return {"shoulder_center_err_m": {"forward": round(float(np.median(e[:, 0])), 3), "left": round(float(np.median(e[:, 1])), 3),
                                      "up": round(float(np.median(e[:, 2])), 3), "p95_abs": round(float(np.percentile(np.linalg.norm(e, axis=1), 95)), 3)},
            "half_shoulder_m": round(float(np.median(hw)), 3), "arm_median_m": round(float(np.median(arm)), 3),
            "arm_p99_m": round(float(np.percentile(arm, 99)), 3), "upper_arm_m": round(float(np.median(up)), 3),
            "forearm_m": round(float(np.median(fore)), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hdf5")
    ap.add_argument("-o", "--out")
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()
    if args.calibrate:
        print(json.dumps(calibrate(Path(args.hdf5))))
    if args.out:
        packets, stats = convert(Path(args.hdf5))
        with open(args.out, "wb") as f:
            for p in packets:
                f.write(len(p).to_bytes(2, "little") + p)
        print(json.dumps(stats))


if __name__ == "__main__":
    main()
