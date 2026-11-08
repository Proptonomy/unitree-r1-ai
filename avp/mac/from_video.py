"""Pose tracking from a camera to the same track format as the headset: a demo_recorder take's MediaPipe rows (or any
camera's) become a tracks.avp the retargeter and G1 can use.

    uv run --no-project --with numpy python avp/mac/from_video.py <take>/mac.pose.jsonl -o <take>/mac.tracks.avp

MediaPipe's body "world" points are metres from the hips (x image right, y down, z away from the camera) and estimated
from one view, so this is coarser than the headset and blind to where the hips go. The take's heading comes from the
shoulder line. No head landmark is used: the framing often cuts the head off and MediaPipe invents one. Hand joints come from the hand landmarks, placed at the body's wrist; a frame without a hand has it
marked untracked, with the wrist and forearm from the body when those are visible and no fingers. Packets carry source
"video", so they can't be taken for headset data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import retarget as RT  # noqa: E402
import wire  # noqa: E402

J = wire.J
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
MIN_VIS = 0.3
# MediaPipe hand landmark -> ARKit joint
HAND_MAP = {
    0: "wrist", 1: "thumbKnuckle", 2: "thumbIntermediateBase", 3: "thumbIntermediateTip", 4: "thumbTip",
    5: "indexFingerKnuckle", 6: "indexFingerIntermediateBase", 7: "indexFingerIntermediateTip", 8: "indexFingerTip",
    9: "middleFingerKnuckle", 10: "middleFingerIntermediateBase", 11: "middleFingerIntermediateTip", 12: "middleFingerTip",
    13: "ringFingerKnuckle", 14: "ringFingerIntermediateBase", 15: "ringFingerIntermediateTip", 16: "ringFingerTip",
    17: "littleFingerKnuckle", 18: "littleFingerIntermediateBase", 19: "littleFingerIntermediateTip", 20: "littleFingerTip",
}


def mp_axes() -> np.ndarray:
    """MediaPipe axes to a provisional upright frame: x image right, y image up, z toward the camera. Right-handed."""
    return np.diag([1.0, -1.0, -1.0])


def heading_rotation(rows: list) -> np.ndarray:
    """From the provisional frame to robot axes (x the person's forward, y their left, z up), from the median shoulder
    line: the person's left is +y whichever way they faced the camera."""
    A = mp_axes()
    lines = []
    for r in rows:
        b = r.get("body")
        if not b:
            continue
        w = np.array(b["world"], float)
        lines.append(A @ (w[L_SHOULDER][:3] - w[R_SHOULDER][:3]))
    if not lines:
        raise ValueError("no body in this take")
    v = np.median(np.array(lines), axis=0)
    left = RT.unit(np.array([v[0], 0.0, v[2]]))    # its horizontal part
    up = np.array([0.0, 1.0, 0.0])
    # robot axes (x forward, y left, z up): x = y x z. The provisional frame's "up" is its y.
    forward = np.cross(left, up)
    return np.vstack([forward, left, up])          # rows: provisional -> robot axes


def assign_hands(row: dict) -> dict:
    """side -> hand, by which body wrist each hand's wrist is nearer in the image: MediaPipe's own labels are mirrored
    for a camera facing the person and wrong when a hand is alone."""
    b = row.get("body")
    out = {}
    if not b:
        return out
    lm = np.array(b["lm"], float)
    best: dict = {}
    for h in row.get("hands") or []:
        p = np.array(h["lm"][0][:2], float)
        dl = np.linalg.norm(p - lm[L_WRIST][:2])
        dr = np.linalg.norm(p - lm[R_WRIST][:2])
        side, dist = ("left", dl) if dl <= dr else ("right", dr)
        if dist < 0.15 and (side not in best or dist < best[side][0]):
            best[side] = (dist, h)
    return {s: v[1] for s, v in best.items()}


def convert(rows: list) -> tuple[list, dict]:
    Rot = heading_rotation(rows) @ mp_axes()
    to_ar = RT.AR2R.T                    # robot axes -> ARKit axes
    packets = []
    stats = {"frames": 0, "body": 0, "left_hand": 0, "right_hand": 0, "left_arm": 0, "right_arm": 0}
    seq = 0
    # the hips are at the origin; stand them where a standing person's hips are, so the head has a sensible height
    hips = np.array([0.0, 0.0, 0.95])
    for r in rows:
        stats["frames"] += 1
        b = r.get("body")
        if not b:
            continue
        stats["body"] += 1
        t = float(r["t"]) / 1000.0
        w = np.array(b["world"], float)
        vis = np.array(b["lm"], float)[:, 3] if np.array(b["lm"], float).shape[1] > 3 else np.ones(len(w))
        pts = (Rot @ w[:, :3].T).T + hips
        hands = assign_hands(r)
        # The camera may not see the head (hands-on-the-bed framing cuts it off, and MediaPipe then invents one), so
        # no head landmark is used: a level head at the place that puts Mapper's shoulder centre on the real shoulders.
        center = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2
        g = RT.Geometry()
        eye = center + np.array([g.neck_back_m + g.shoulder_back_m, 0.0, g.neck_down_m + g.shoulder_down_m])
        head = np.concatenate([to_ar @ eye, [0.0, 0.0, 0.0, 1.0]]).astype("<f4")
        seq += 1
        packets.append(wire.encode(wire.HEAD, t, head.tobytes(), source=wire.VIDEO, tracked=1, seq=seq))
        for side, wi, ei in (("left", L_WRIST, L_ELBOW), ("right", R_WRIST, R_ELBOW)):
            arm_seen = vis[wi] > MIN_VIS and vis[ei] > MIN_VIS
            joints = np.zeros((27, 7))
            joints[:, 6] = 1.0
            wrist = pts[wi]
            joints[:, :3] = wrist
            mask = 0
            hand = hands.get(side)
            if arm_seen:
                stats[f"{side}_arm"] += 1
                joints[J["forearmArm"], :3] = wrist + RT.unit(pts[ei] - wrist) * 0.09
                mask |= 1 << J["wrist"] | 1 << J["forearmWrist"] | 1 << J["forearmArm"]
            if hand:
                stats[f"{side}_hand"] += 1
                hw = (Rot @ np.array(hand["world"], float)[:, :3].T).T
                hw = hw - hw[0]
                for i, name in HAND_MAP.items():
                    joints[J[name], :3] = wrist + hw[i]
                    mask |= 1 << J[name]
                for f in ("index", "middle", "ring", "little"):
                    joints[J[f + "FingerMetacarpal"], :3] = wrist + 0.45 * (joints[J[f + "FingerKnuckle"], :3] - wrist)
            else:
                # no fingers seen: a hand straight along the forearm, flat, thumb up, open
                along = RT.unit(wrist - pts[ei])
                side_v = RT.unit(np.cross(along, [0, 0, 1.0]), [0, 1, 0])
                up_v = RT.unit(np.cross(side_v, along))
                for f, ac in (("index", 0.03), ("middle", 0.01), ("ring", -0.01), ("little", -0.03)):
                    for k, d in (("FingerMetacarpal", 0.04), ("FingerKnuckle", 0.09), ("FingerIntermediateBase", 0.12),
                                 ("FingerIntermediateTip", 0.145), ("FingerTip", 0.165)):
                        joints[J[f + k], :3] = wrist + d * along + ac * up_v
                joints[J["thumbTip"], :3] = wrist + 0.09 * along + 0.09 * up_v
            joints[:, :3] = (to_ar @ joints[:, :3].T).T
            payload = int(mask).to_bytes(4, "little") + joints.astype("<f4").tobytes()
            seq += 1
            packets.append(wire.encode(wire.HAND, t, payload, source=wire.VIDEO, side=0 if side == "left" else 1,
                                       tracked=1 if arm_seen else 0, seq=seq))
    return packets, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose", help="<cam>.pose.jsonl")
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(x) for x in Path(args.pose).read_text().splitlines() if x.strip()]
    packets, stats = convert(rows)
    with open(args.out, "wb") as f:
        for p in packets:
            f.write(len(p).to_bytes(2, "little") + p)
    tr = wire.load(Path(args.out))
    if len(tr.t["left"]):
        # the person faces the work: hands mostly in front of the shoulders. If not, the heading above is backwards.
        c = (RT.AR2R @ tr.pose["head"][:, :3].T).T
        n = min(len(c), len(tr.pose["left"]))
        w = (RT.AR2R @ tr.pose["left"][:n, 0, :3].T).T
        stats["median_wrist_forward_m"] = round(float(np.median(w[:, 0] - c[:n, 0])), 3)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
