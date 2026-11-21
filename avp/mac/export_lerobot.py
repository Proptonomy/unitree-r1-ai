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

--videos adds observation.images.<role or camera>: each take's cameras, cut and re-encoded to the rows at 30 fps by the clock they share
with the headset (avp.sync.jsonl), so frame k and row k are the same moment. Rows outside what every camera saw are dropped. Only the
cameras every exported take has; a take without clock sync or those cameras is left out and listed. Without --videos,
meta/episodes.jsonl gives each take's folder and clock offset to line them up later.

Takes take_report.py fails, and takes marked test or bad, are left out and listed, unless --include-failed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import g1_live as L  # noqa: E402
import retarget as RT  # noqa: E402
import take_report  # noqa: E402
import wire  # noqa: E402

J = wire.J
FPS = 30
TIPS = ("thumbTip", "indexFingerTip", "middleFingerTip", "ringFingerTip", "littleFingerTip")
SIDES = ("left", "right")
N_MARKERS = 4
MARKER_STALE_S = 1.5     # ARKit is reported to update printed images about once a second. Measure on a headset (take_report.py).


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


def take_rows(tr: wire.Tracks, ik: L.ArmIK, standing: np.ndarray, arm_m: float, bridge_in_bag: bool = True,
              slowdown: float = 1.0, bulky_hands: bool = False, max_joint_speed: float = L.MAX_JOINT_SPEED) -> dict:
    slowdown = max(0.25, float(slowdown))
    g_obs = RT.Geometry(human_arm_m=arm_m)
    g_act = RT.Geometry.for_bulky_robot(human_arm_m=arm_m) if bulky_hands else RT.Geometry(human_arm_m=arm_m)
    m_obs = RT.Mapper(g_obs, anchor="head")
    m_act = RT.Mapper(g_act, anchor="head")
    rp = L.Replay(tr, bridge_in_bag=bridge_in_bag)
    n = int(rp.duration * slowdown * FPS)
    arm_q = {s: standing[ik.qa[s]].copy() for s in SIDES}
    S, A, M = [], [], []
    last = {s: np.zeros(27) for s in SIDES}
    dt_robot = 1.0 / FPS
    dt_human = dt_robot / slowdown
    for i in range(n):
        t = (i / FPS) / slowdown
        head, hands = rp.at(t)
        _ = m_obs.update(head, hands, dt_human)
        center, _ = m_obs.shoulder_center(head)
        Rb = RT.rotz(-m_obs.yaw)
        Rh = Rb @ RT.AR2R @ RT.quat_xyzw_to_mat(head[3:7])
        row = list(Rb @ (RT.AR2R @ head[:3] - center)) + list(body_quat(Rh))
        for s in SIDES:
            joints, seen = hands[s]
            if joints is not None and seen:
                p = np.array([Rb @ (RT.AR2R @ joints[k, :3] - center) for k in range(27)])
                Rw = RT.hand_frame(p)
                wrist = p[J["wrist"]]
                tips = np.concatenate([Rw.T @ (p[J[x]] - wrist) for x in TIPS])
                fore_v = p[J["forearmWrist"]] - p[J["forearmArm"]]      # zero when it wasn't tracked: unknown, not a guess
                fore = RT.unit(fore_v) if np.linalg.norm(fore_v) > 0.01 else np.zeros(3)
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
            if j >= 0 and now - ts[j] < MARKER_STALE_S and tr.tracked[f"marker{k}"][j]:
                pose = tr.pose[f"marker{k}"][j]
                mk += list(Rb @ (RT.AR2R @ pose[:3] - center)) + list(body_quat(Rb @ RT.AR2R @ RT.quat_xyzw_to_mat(pose[3:7]))) + [1.0]
            else:
                mk += [0.0] * 8
        M.append(mk)
        head_a, hands_a, grip_override = rp.at_bridged(t)
        tg = m_act.update(head_a, hands_a, dt_robot)
        for s in SIDES:
            if grip_override[s] is not None:
                tg.closed[s] = float(grip_override[s])
                m_act.closed_state[s] = float(grip_override[s])
        wrists = {s: tg.wrist_pose(s) for s in SIDES}
        want = ik.solve(standing, arm_q, wrists, tg.elbow)
        lim = max_joint_speed / FPS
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


def video_seconds(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def take_cameras(folder: Path) -> dict[str, dict]:
    """key -> the camera's file and clock, from the demo recorder's <cam>.json."""
    out = {}
    for p in sorted(folder.glob("*.json")):
        try:
            c = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(c, dict) or "rec_start_ms" not in c or "file" not in c or not (folder / c["file"]).exists():
            continue
        key = str(c.get("role") or c.get("name") or p.stem).replace(" ", "_").replace(".", "_")
        out[key] = {"file": folder / c["file"], "rec_start_ms": float(c["rec_start_ms"]), "name": c.get("name", p.stem)}
    return out


def overlap_rows(tr: wire.Tracks, t0: float, n: int, cams: dict[str, dict]) -> tuple[int, int]:
    """The rows every camera saw, [first, last). Row i is at headset time t0 + i / FPS."""
    first, last = 0, n
    for c in cams.values():
        start = (c["rec_start_ms"] - tr.offset_ms) / 1000.0 - t0     # the camera's first frame, in take seconds
        first = max(first, math.ceil(start * FPS))
        last = min(last, math.floor((start + video_seconds(c["file"])) * FPS))
    return first, max(first, last)


def cut_video(c: dict, tr: wire.Tracks, t0: float, first_row: int, rows: int, out: Path, width: int, height: int):
    """Exactly `rows` frames at FPS, the first being the moment of `first_row`. Re-encoded: a copy can only cut at keyframes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    at = (t0 + first_row / FPS) * 1000.0 + tr.offset_ms
    seek = (at - c["rec_start_ms"]) / 1000.0
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{seek:.4f}", "-i", str(c["file"]), "-an",
                    "-vf", f"fps={FPS},scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,tpad=stop_mode=clone:stop_duration=1",
                    "-frames:v", str(rows), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-g", "2", "-pix_fmt", "yuv420p", str(out)], check=True)


def source_size(path: Path, height: int) -> tuple[int, int]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    w, h = (int(x) for x in r.stdout.strip().split(",")[:2])
    return (round(w * height / h / 2) * 2, height)


def video_stats(path: Path) -> dict:
    """LeRobot's per-episode image stats, 0..1, channels first, from a few frames."""
    size = 96
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps=2,scale={size}:{size}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    x = np.frombuffer(r.stdout, np.uint8).reshape(-1, 3).astype(np.float32) / 255.0
    def shaped(v):
        return [[[float(a)]] for a in v]
    return {"min": shaped(x.min(0)), "max": shaped(x.max(0)), "mean": shaped(x.mean(0)), "std": shaped(x.std(0)), "count": [len(x) // (size * size)]}


def export(inputs: list[Path], out: Path, allow: set[str], arm_m: float | None, videos: bool = False, video_height: int = 480,
           include_failed: bool = False, bridge_in_bag: bool = True, slowdown: float = 1.0,
           bulky_hands: bool = False, max_joint_speed: float = L.MAX_JOINT_SPEED) -> dict:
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
    # decide first which takes go in: the videos need the cameras they all have
    chosen = []
    for path in inputs:
        tracks, folder, sync = find_tracks(path)
        tr = wire.load(tracks, sync)
        meta_p = folder / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        if tr.source == "synthetic" or (tr.source != "arkit" and tr.source not in allow):
            skipped.append({"take": str(path), "source": tr.source})
            continue
        rep = take_report.report(path)
        if tr.duration() <= 0:
            skipped.append({"take": str(path), "report": ["empty"]})
            continue
        if not include_failed and rep["verdict"] == "fail":
            skipped.append({"take": str(path), "report": rep["fails"]})
            continue
        if not include_failed and meta.get("outcome") in ("test", "bad"):
            skipped.append({"take": str(path), "outcome": meta["outcome"]})
            continue
        cams = take_cameras(folder) if videos else {}
        if videos and (tr.offset_ms is None or not cams):
            skipped.append({"take": str(path), "videos": "no clock sync" if tr.offset_ms is None else "no cameras"})
            continue
        if videos and (rep.get("sync") or {}).get("offset_jump_ms", 0) > take_report.CLOCK_JUMP_MS:
            skipped.append({"take": str(path), "videos": f"the headset's clock jumped {rep['sync']['offset_jump_ms']} ms in the take: one offset can't line it up"})
            continue
        chosen.append((path, folder, tr, meta, rep, cams))
    keys = sorted(set.intersection(*[set(c[5]) for c in chosen])) if videos and chosen else []
    if videos and chosen and not keys:
        raise SystemExit("--videos: no camera is in every take: " + "; ".join(f"{c[1].name}: {sorted(c[5])}" for c in chosen))
    sizes = {k: source_size(chosen[0][5][k]["file"], video_height) for k in keys}
    for path, folder, tr, meta, rep, cams in chosen:
        ep_arm_m = arm_m if arm_m else RT.fit_arm_length_tracks(tr)
        A = take_rows(tr, ik, standing, ep_arm_m, bridge_in_bag=bridge_in_bag, slowdown=slowdown,
                      bulky_hands=bulky_hands, max_joint_speed=max_joint_speed)
        rp0 = L.Replay(tr, bridge_in_bag=bridge_in_bag)
        t0 = rp0.t0
        first, last = 0, len(A["action"])
        cams = {k: cams[k] for k in keys}
        if videos:
            first, last = overlap_rows(tr, t0, last, cams)
            if last - first < FPS:
                skipped.append({"take": str(path), "videos": f"the cameras and tracks share only {(last - first) / FPS:.2f} s"})
                continue
            A = {k: v[first:last] for k, v in A.items()}
        task = meta.get("task_text") or meta.get("task") or "demonstration"
        ti = tasks.setdefault(task, len(tasks))
        e, m = len(ep_meta), len(A["action"])
        vstats = {}
        for k in keys:
            mp4 = out / "videos/chunk-000" / f"observation.images.{k}" / f"episode_{e:06d}.mp4"
            cut_video(cams[k], tr, t0, first, m, mp4, *sizes[k])
            vstats[f"observation.images.{k}"] = video_stats(mp4)
        cols = {k: pa.array(list(v), type=pa.list_(pa.float32())) for k, v in A.items()}
        ts = (np.arange(m) / FPS).astype(np.float32)
        cols.update({"timestamp": pa.array(ts), "frame_index": pa.array(np.arange(m, dtype=np.int64)),
                     "episode_index": pa.array(np.full(m, e, np.int64)), "index": pa.array(np.arange(gi, gi + m, dtype=np.int64)),
                     "task_index": pa.array(np.full(m, ti, np.int64)), "next.done": pa.array(np.arange(m) == m - 1)})
        pq.write_table(pa.table(cols), out / "data/chunk-000" / f"episode_{e:06d}.parquet")
        gi += m
        pulls_summary = {
            s: [{"t_in_s": round(seg["t_in"] - float(t0), 3), "t_out_s": round(seg["t_out"] - float(t0), 3),
                 "duration_s": seg["duration_s"], "disp_m": seg["disp_m"], "grip": round(seg["grip"], 3)}
                for seg in rp0.in_bag[s]]
            for s in SIDES if rp0.in_bag[s]
        }
        ep_meta.append({"episode_index": e, "tasks": [task], "length": m, "source": tr.source, "take": str(folder),
                        "pillowcase_opening": meta.get("pillowcase_opening", "unspecified"),
                        "in_bag_pulls": pulls_summary,
                        "human_arm_m": round(float(ep_arm_m), 3),
                        "slowdown": round(float(slowdown), 2),
                        "bulky_hands": bool(bulky_hands),
                        "max_joint_speed_rad_s": round(float(max_joint_speed), 2),
                        "outcome": meta.get("outcome"), "note": meta.get("note"), "offset_ms": tr.offset_ms, "lost_packets": tr.lost,
                        "seen": {s: round(float(A["observation.state"][:, state_names().index(f"{s}.seen")].mean()), 3) for s in SIDES},
                        "report": rep["verdict"], "warnings": rep["warnings"], "t0_device_s": float(t0), "first_row_in_take_s": round(first / FPS, 3),
                        "cameras": {k: cams[k]["name"] for k in keys}})
        ep_stats.append({"episode_index": e, "stats": {**{k: stats(v) for k, v in A.items()}, **vstats}})
    info = {"codebase_version": "v2.1", "robot_type": "human, Apple Vision Pro; action retargeted to Unitree G1", "fps": FPS,
            "total_episodes": len(ep_meta), "total_frames": gi, "total_tasks": len(tasks), "total_videos": len(ep_meta) * len(keys), "total_chunks": 1, "chunks_size": 1000,
            "splits": {"train": f"0:{len(ep_meta)}"}, "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4" if keys else None,
            "features": {"observation.state": {"dtype": "float32", "shape": [len(state_names())], "names": state_names()},
                         "observation.markers": {"dtype": "float32", "shape": [len(marker_names())], "names": marker_names()},
                         "action": {"dtype": "float32", "shape": [len(action_names())], "names": action_names()},
                         **{f"observation.images.{k}": {"dtype": "video", "shape": [sizes[k][1], sizes[k][0], 3], "names": ["height", "width", "channels"],
                                                        "info": {"video.height": sizes[k][1], "video.width": sizes[k][0], "video.codec": "h264", "video.pix_fmt": "yuv420p",
                                                                 "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}} for k in keys},
                         "timestamp": {"dtype": "float32", "shape": [1], "names": None}, "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                         "episode_index": {"dtype": "int64", "shape": [1], "names": None}, "index": {"dtype": "int64", "shape": [1], "names": None},
                         "task_index": {"dtype": "int64", "shape": [1], "names": None}, "next.done": {"dtype": "bool", "shape": [1], "names": None}}}
    (out / "meta/info.json").write_text(json.dumps(info, indent=1))
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_meta))
    (out / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    (out / "meta/tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in tasks.items()))
    return {"episodes": len(ep_meta), "frames": gi, "videos": len(ep_meta) * len(keys), "cameras": keys, "skipped": skipped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("takes", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-source", action="append", default=[], choices=["video", "dataset", "webxr"])
    ap.add_argument("--arm", type=float, default=None, help="the person's shoulder to wrist length in m (default: time-aligned fit per take)")
    ap.add_argument("--videos", action="store_true", help="add the cameras, cut to the rows by the shared clock")
    ap.add_argument("--video-height", type=int, default=480)
    ap.add_argument("--include-failed", action="store_true", help="also takes the report fails, and takes marked test or bad")
    ap.add_argument("--no-bridge-in-bag", action="store_true", help="do not bridge bimanual occluded in-pillowcase corner pulls in action targets")
    ap.add_argument("--robot-pace", action="store_true", help="slow human trajectories 2.2x, cap joint speed at 1.6 rad/s, and enforce bulky robot hand clearance & grip slew")
    ap.add_argument("--slowdown", type=float, default=0.0, help="time-dilation factor from human seconds to robot seconds (default 1.0, --robot-pace 2.2)")
    ap.add_argument("--max-joint-speed", type=float, default=0.0, help="arm joint speed limit in rad/s (default 3.0, --robot-pace 1.6)")
    a = ap.parse_args()
    slowdown = a.slowdown if a.slowdown > 0 else (2.2 if a.robot_pace else 1.0)
    max_js = a.max_joint_speed if a.max_joint_speed > 0 else (1.6 if a.robot_pace else L.MAX_JOINT_SPEED)
    if a.videos and abs(slowdown - 1.0) > 1e-6:
        ap.error("--videos requires --slowdown 1.0 (use --robot-pace on state/action exports or re-timed video)")
    print(json.dumps(export([Path(x) for x in a.takes], Path(a.out), set(a.allow_source), a.arm, a.videos, a.video_height,
                            a.include_failed, bridge_in_bag=not a.no_bridge_in_bag, slowdown=slowdown,
                            bulky_hands=a.robot_pace, max_joint_speed=max_js)))


if __name__ == "__main__":
    main()
