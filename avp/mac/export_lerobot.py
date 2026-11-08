"""Takes to a LeRobot v2.1 dataset (the layout of sim/teleop/export_lerobot.py), 30 Hz: the person in a robot-neutral form and the
G1 joints that copy them.

    sim/household/.venv/bin/python avp/mac/export_lerobot.py <take dir or tracks file> ... --out <dir>

Only the headset's own tracking goes in unless --allow-source names others (video, dataset, webxr): another source's data in a
training set must be a decision. Synthetic never does. Prefers the lossless tracks.avp if a take has one, over the live copy.

observation.state (61), all in the person's body frame (x forward, y left, z up, heading from the head, origin at the shoulders):
    head position + quaternion wxyz (7), then per hand: wrist position + quaternion (7), the 5 fingertips in the wrist's frame (15),
    forearm direction (3), seen (1), grip 0..1 (1).
observation.markers (32): per printed marker position + quaternion (7) and seen (1); zeros when never seen.
action (17): G1 arm joints (7 + 7, motor order) by IK, grips (2), crouch in m (1). Replayed on the dynamic robot by g1_live.py.
A hidden hand holds its last values with seen = 0: mask on that, a policy should not learn from invented motion.
Videos are not copied: meta/episodes.jsonl gives each take's folder and clock offset to line them up.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import g1_live as L  # noqa: E402
import retarget as RT  # noqa: E402
import wire  # noqa: E402

J = wire.J
FPS = 30
TIPS = ("thumbTip", "indexFingerTip", "middleFingerTip", "ringFingerTip", "littleFingerTip")
SIDES = ("left", "right")
N_MARKERS = 4


def state_names() -> list[str]:
    names = [f"head.{a}" for a in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    for s in SIDES:
        names += [f"{s}.wrist.{a}" for a in ("x", "y", "z", "qw", "qx", "qy", "qz")]
        names += [f"{s}.{t}.{a}" for t in TIPS for a in "xyz"]
        names += [f"{s}.forearm.{a}" for a in "xyz"] + [f"{s}.seen", f"{s}.grip"]
    return names


def action_names() -> list[str]:
    return [f"{s}_{j}" for s in SIDES for j in L.ARM] + ["left_grip", "right_grip", "crouch"]


def marker_names() -> list[str]:
    return [f"marker{i}.{a}" for i in range(N_MARKERS) for a in ("x", "y", "z", "qw", "qx", "qy", "qz", "seen")]


def body_quat(R: np.ndarray) -> np.ndarray:
    return RT.mat_to_quat_wxyz(R)


def take_rows(tr: wire.Tracks, ik: L.ArmIK, standing: np.ndarray, arm_m: float) -> dict:
    g = RT.Geometry(human_arm_m=arm_m)
    m = RT.Mapper(g, anchor="head")
    rp = L.Replay(tr)
    n = int(rp.duration * FPS)
    arm_q = {s: standing[ik.qa[s]].copy() for s in SIDES}
    S, A, M = [], [], []
    last = {s: np.zeros(27) for s in SIDES}
    for i in range(n):
        t = i / FPS
        head, hands = rp.at(t)
        tg = m.update(head, hands, 1.0 / FPS)
        center, _ = m.shoulder_center(head)
        Rb = RT.rotz(-m.yaw)
        Rh = Rb @ RT.AR2R @ RT.quat_xyzw_to_mat(head[3:7])
        row = list(Rb @ (RT.AR2R @ head[:3] - center)) + list(body_quat(Rh))
        for s in SIDES:
            joints, seen = hands[s]
            if joints is not None and seen:
                p = np.array([Rb @ (RT.AR2R @ joints[k, :3] - center) for k in range(27)])
                Rw = RT.hand_frame(p)
                wrist = p[J["wrist"]]
                tips = np.concatenate([Rw.T @ (p[J[x]] - wrist) for x in TIPS])
                fore = RT.unit(p[J["forearmWrist"]] - p[J["forearmArm"]])
                last[s] = np.concatenate([wrist, body_quat(Rw), tips, fore, [0.0], [RT.pinch_closed(p)]])
            v = last[s].copy()
            v[25] = 1.0 if (joints is not None and seen) else 0.0
            row += list(v)
        S.append(row)
        mk = []
        now = rp.t0 + t
        for k in range(N_MARKERS):
            ts = tr.t.get(f"marker{k}")
            j = int(np.searchsorted(ts, now, side="right")) - 1 if ts is not None and len(ts) else -1
            if j >= 0 and now - ts[j] < 0.2 and tr.tracked[f"marker{k}"][j]:
                pose = tr.pose[f"marker{k}"][j]
                mk += list(Rb @ (RT.AR2R @ pose[:3] - center)) + list(body_quat(Rb @ RT.AR2R @ RT.quat_xyzw_to_mat(pose[3:7]))) + [1.0]
            else:
                mk += [0.0] * 8
        M.append(mk)
        wrists = {s: tg.wrist_pose(s) for s in SIDES}
        want = ik.solve(standing, arm_q, wrists, tg.elbow)
        lim = L.MAX_JOINT_SPEED / FPS
        for s in SIDES:
            arm_q[s] = arm_q[s] + np.clip(want[s] - arm_q[s], -lim, lim)
        A.append(list(arm_q["left"]) + list(arm_q["right"]) + [tg.closed["left"], tg.closed["right"], min(L.MAX_CROUCH, tg.crouch)])
    return {"observation.state": np.array(S, np.float32), "observation.markers": np.array(M, np.float32), "action": np.array(A, np.float32)}


def find_tracks(p: Path) -> tuple[Path, Path, Path | None]:
    """(tracks file, take folder, sync file) for a take folder or a tracks file."""
    if p.is_file():
        return p, p.parent, None
    for name in ("tracks.avp", "avp.tracks.avp"):      # the headset's lossless copy first
        if (p / name).exists():
            sync = p / "avp.sync.jsonl"
            return p / name, p, sync if sync.exists() else None
    raise SystemExit(f"no tracks in {p}")


def stats(x: np.ndarray) -> dict:
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "count": [len(x)]}


def export(inputs: list[Path], out: Path, allow: set[str], arm_m: float) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    model = L.build_scene()
    ik = L.ArmIK(model)
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    robot = L.G1M.G1(model)
    robot.place(d, 0.0, 0.0, 0.0)
    d.qpos[robot.root_q + 2] = 0.793         # the frame Mapper's targets are in
    d.qpos[robot.qadr[:15]] = 0.0            # waist and legs straight
    standing = d.qpos.copy()
    tasks: dict[str, int] = {}
    ep_meta, ep_stats, skipped = [], [], []
    gi = 0
    for path in inputs:
        tracks, folder, sync = find_tracks(path)
        tr = wire.load(tracks, sync)
        if tr.source == "synthetic" or (tr.source != "arkit" and tr.source not in allow):
            skipped.append({"take": str(path), "source": tr.source})
            continue
        A = take_rows(tr, ik, standing, arm_m)
        meta_p = folder / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        task = meta.get("task_text") or meta.get("task") or "demonstration"
        ti = tasks.setdefault(task, len(tasks))
        e, m = len(ep_meta), len(A["action"])
        cols = {k: pa.array(list(v), type=pa.list_(pa.float32())) for k, v in A.items()}
        ts = (np.arange(m) / FPS).astype(np.float32)
        cols.update({"timestamp": pa.array(ts), "frame_index": pa.array(np.arange(m, dtype=np.int64)),
                     "episode_index": pa.array(np.full(m, e, np.int64)), "index": pa.array(np.arange(gi, gi + m, dtype=np.int64)),
                     "task_index": pa.array(np.full(m, ti, np.int64)), "next.done": pa.array(np.arange(m) == m - 1)})
        pq.write_table(pa.table(cols), out / "data/chunk-000" / f"episode_{e:06d}.parquet")
        gi += m
        ep_meta.append({"episode_index": e, "tasks": [task], "length": m, "source": tr.source, "take": str(folder),
                        "outcome": meta.get("outcome"), "note": meta.get("note"), "offset_ms": tr.offset_ms, "lost_packets": tr.lost,
                        "seen": {s: round(float(A["observation.state"][:, state_names().index(f"{s}.seen")].mean()), 3) for s in SIDES}})
        ep_stats.append({"episode_index": e, "stats": {k: stats(v) for k, v in A.items()}})
    info = {"codebase_version": "v2.1", "robot_type": "human, Apple Vision Pro; action retargeted to Unitree G1", "fps": FPS,
            "total_episodes": len(ep_meta), "total_frames": gi, "total_tasks": len(tasks), "total_videos": 0, "total_chunks": 1, "chunks_size": 1000,
            "splits": {"train": f"0:{len(ep_meta)}"}, "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", "video_path": None,
            "features": {"observation.state": {"dtype": "float32", "shape": [len(state_names())], "names": state_names()},
                         "observation.markers": {"dtype": "float32", "shape": [len(marker_names())], "names": marker_names()},
                         "action": {"dtype": "float32", "shape": [len(action_names())], "names": action_names()},
                         "timestamp": {"dtype": "float32", "shape": [1], "names": None}, "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                         "episode_index": {"dtype": "int64", "shape": [1], "names": None}, "index": {"dtype": "int64", "shape": [1], "names": None},
                         "task_index": {"dtype": "int64", "shape": [1], "names": None}, "next.done": {"dtype": "bool", "shape": [1], "names": None}}}
    (out / "meta/info.json").write_text(json.dumps(info, indent=1))
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_meta))
    (out / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    (out / "meta/tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in tasks.items()))
    return {"episodes": len(ep_meta), "frames": gi, "skipped": skipped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("takes", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-source", action="append", default=[], choices=["video", "dataset", "webxr"])
    ap.add_argument("--arm", type=float, default=RT.Geometry.human_arm_m, help="the person's shoulder to wrist length in m")
    a = ap.parse_args()
    print(json.dumps(export([Path(x) for x in a.takes], Path(a.out), set(a.allow_source), a.arm)))


if __name__ == "__main__":
    main()
