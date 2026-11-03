"""Export the saved teleop episodes (sim/household/data/teleop/<task>/<id>/) as a LeRobot v2.1 dataset, in the layout
tools/video_collect/collect.py writes for the human pillowcase data: data/chunk-000/episode_NNNNNN.parquet and
meta/info.json, episodes.jsonl, tasks.jsonl, episodes_stats.jsonl.

    sim/household/.venv/bin/python sim/teleop/export_lerobot.py [--out sim/household/data/teleop/lerobot]
        [--task cover_on] [--success-only] [--include-tests]

Per row (30 Hz of simulated time):
  action               18: per hand the commanded wrist position (3) and orientation (quaternion w x y z, 4), then
                       both grips (0/1) and both grip modes (0 auto, 1 duvet only)
  observation.state    20: per hand the wrist pose the physics applied (after the speed and height limits; 7), both
                       hands' pinched cloth points, then the cover's share of the duvet's length, the duvet's share on
                       the bed, success (0/1), and the input source (0 keyboard, 1 gamepad, 2 webcam, 3 script)
  observation.cloth    the duvet tasks: every duvet vertex then every cover vertex, x y z each; the pillow tasks: every
                       case vertex, then the pillow's pose (x y z, quaternion w x y z); world frame, metres. One
                       export holds one kind of task (--kind cover | case), so the feature has one shape
World frame: the household apartment's (x across the bed, y toward its head, z up; the mattress top at z 0.55 m).
Episodes tagged pipeline_test (smoke.py, and the developer's own checks) are left out unless --include-tests, and
episodes recorded under an older grip rule (meta.json grip_rule, e.g. through_cloth_v1) unless --include-old-grips.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import scene as S

DATA = S.HOUSEHOLD / "data" / "teleop"
SRC = {"keyboard": 0, "gamepad": 1, "webcam": 2, "script": 3}


def action_names() -> list[str]:
    out = []
    for s in S.HANDS:
        out += [f"{s}_wrist_{a}" for a in ("x", "y", "z")] + [f"{s}_wrist_q{a}" for a in ("w", "x", "y", "z")]
    return out + [f"{s}_grip" for s in S.HANDS] + [f"{s}_grip_duvet_only" for s in S.HANDS]


def state_names() -> list[str]:
    out = []
    for s in S.HANDS:
        out += [f"{s}_wrist_{a}" for a in ("x", "y", "z")] + [f"{s}_wrist_q{a}" for a in ("w", "x", "y", "z")]
    return out + [f"{s}_pinched_points" for s in S.HANDS] + ["cover_inside", "duvet_on_bed", "success", "input_source"]


OBS_KEYS = ("duvet", "cover", "case")


def cloth_names(row: dict) -> list[str]:
    names = [f"{c}_{k}_{a}" for c in OBS_KEYS if c in row for k in range(len(row[c]) // 3) for a in "xyz"]
    if "pillow" in row:
        names += [f"pillow_{a}" for a in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    return names


def arrays(rows: list[dict]) -> dict[str, np.ndarray]:
    act, st, cl = [], [], []
    for r in rows:
        a = r["action"]
        act.append([*a["left"]["pos"], *a["left"]["quat"], *a["right"]["pos"], *a["right"]["quat"],
                    a["left"]["grip"], a["right"]["grip"],
                    a["left"]["mode"] == "duvet", a["right"]["mode"] == "duvet"])
        w, sc = r["wrist"], r["score"]
        st.append([*w["left"]["pos"], *w["left"]["quat"], *w["right"]["pos"], *w["right"]["quat"],
                   r["held"]["left"], r["held"]["right"], sc["inside"], sc["on_bed"], sc["success"],
                   SRC.get(r["src"], -1)])
        cl.append([v for c in OBS_KEYS if c in r for v in r[c]] + list(r.get("pillow", [])))
    return {"action": np.asarray(act, np.float32), "observation.state": np.asarray(st, np.float32),
            "observation.cloth": np.asarray(cl, np.float32)}


def stats(x: np.ndarray) -> dict:
    x = x.reshape(len(x), -1)
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
            "count": [len(x)]}


def export(out: Path, episodes: list[Path]) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    for old in (out / "data" / "chunk-000").glob("episode_*.parquet"):
        old.unlink()
    tasks: dict[str, int] = {}
    ep_meta, ep_stats = [], []
    gi, names = 0, []
    for e, ep in enumerate(episodes):
        meta = json.loads((ep / "meta.json").read_text())
        rows = [json.loads(line) for line in open(ep / "episode.jsonl")]
        task = f"{meta['task_text']} (teleoperated in simulation: two floating hands, household cloth)"
        ti = tasks.setdefault(task, len(tasks))
        A = arrays(rows)
        names = cloth_names(rows[0])
        m = len(rows)
        cols = {k: pa.array(list(v), type=pa.list_(pa.float32())) for k, v in A.items()}
        t = (np.arange(m) / S.HZ).astype(np.float32)         # row k is the state after tick k (rows[k]["t"])
        cols.update({
            "timestamp": pa.array(t),
            "frame_index": pa.array(np.arange(m, dtype=np.int64)),
            "episode_index": pa.array(np.full(m, e, np.int64)),
            "index": pa.array(np.arange(gi, gi + m, dtype=np.int64)),
            "task_index": pa.array(np.full(m, ti, np.int64)),
            "next.done": pa.array(np.arange(m) == m - 1),
        })
        pq.write_table(pa.table(cols), out / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
        gi += m
        ep_meta.append({"episode_index": e, "tasks": [task], "length": m, "episode_id": meta["episode_id"],
                        "task_name": meta["task"], "seed": meta["seed"], "success": meta["success"],
                        "first_success_t": meta.get("first_success_t"), "start_score": meta["start_score"],
                        "end_score": meta["end_score"], "sources": meta["sources"], "edges": meta.get("edges", True),
                        "versions": meta.get("versions"), "cloth": meta.get("cloth"),
                        "grip_rule": meta.get("grip_rule", "through_cloth_v1"), "tags": meta.get("tags", [])})
        ep_stats.append({"episode_index": e, "stats": {
            **{k: stats(v) for k, v in A.items()}, "timestamp": stats(t[:, None]),
            "frame_index": stats(np.arange(m, dtype=np.float64)[:, None]),
            "episode_index": stats(np.full((m, 1), e, np.float64)), "index": stats(np.arange(gi - m, gi, dtype=np.float64)[:, None]),
            "task_index": stats(np.full((m, 1), ti, np.float64))}})
    info = {
        "codebase_version": "v2.1", "robot_type": "two floating Unitree Dex5-1 hands (simulation teleop)", "fps": S.HZ,
        "total_episodes": len(episodes), "total_frames": gi, "total_tasks": len(tasks), "total_videos": 0,
        "total_chunks": 1, "chunks_size": 1000, "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", "video_path": None,
        "features": {
            "action": {"dtype": "float32", "shape": [len(action_names())], "names": action_names()},
            "observation.state": {"dtype": "float32", "shape": [len(state_names())], "names": state_names()},
            "observation.cloth": {"dtype": "float32", "shape": [len(names)], "names": names},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None}},
        "note": "SIMULATION TELEOP, NOT ROBOT DATA. A person steered two floating hands (mocap wrists with a palm box; "
                "fingers drawn, not simulated) over the household MuJoCo duvet and cover (sim/household linen.py). "
                "Cloth is held with manip.Pinch (the points near the grasp point follow the hand, sliding past the "
                "grip's force limit). action = the commanded wrist poses and grips; observation.state = the applied "
                "wrist poses (speed and height limited), pinches and score. Each episode replays exactly with "
                "sim/teleop/replay.py on the same linen VERSION.",
        "frame": "household apartment world frame: x across the bed, y toward its head, z up, metres; bed centre "
                 f"{list(S.A.L.bed_center)}, mattress top z {S.A.L.mattress_top}",
        "wrist_frame": "manip.py / dex5.py wrist_yaw_link: the hand points along +x, the palm faces -y (left hand) / "
                       "+y (right hand); dex5.GRASP is the grasp point in this frame",
        "success_rule": {"cover_on": f"cover inside >= {S.SUCCESS['cover_on']} and duvet on bed >= {S.ON_BED}",
                         "cover_off": f"cover inside <= {S.SUCCESS['cover_off']} and duvet on bed >= {S.ON_BED}"},
    }
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=1))
    (out / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_meta))
    (out / "meta" / "episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    (out / "meta" / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                                     for t, i in tasks.items()))
    return {"out": str(out), "episodes": len(episodes), "frames": gi, "tasks": list(tasks)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA / "lerobot"))
    ap.add_argument("--task", choices=list(S.TASKS))
    ap.add_argument("--kind", choices=["cover", "case"], default="cover",
                    help="which tasks: the duvet's (cover_on/off, default) or the pillow's (case_on/off)")
    ap.add_argument("--success-only", action="store_true")
    ap.add_argument("--include-tests", action="store_true", help="also episodes tagged pipeline_test")
    ap.add_argument("--include-unsaved", action="store_true",
                    help="also episodes that ended discarded or abandoned (kept for analysis, not demonstrations)")
    ap.add_argument("--data", default=str(DATA), help="the episodes' folder (a second server's --data)")
    ap.add_argument("--include-old-grips", action="store_true",
                    help="also episodes recorded under an old grip rule (through_cloth_v1: the duvet held through a "
                         "cover that stayed free, not possible with a real hand)")
    a = ap.parse_args()
    eps = []
    for meta in sorted(Path(a.data).glob("*/*/meta.json")):
        m = json.loads(meta.read_text())
        if (a.task and m["task"] != a.task) or S.kind_of(m["task"]) != (S.kind_of(a.task) if a.task else a.kind) or \
                (a.success_only and not m["success"]) or \
                ("pipeline_test" in m.get("tags", []) and not a.include_tests) or \
                (m.get("grip_rule", "through_cloth_v1") != S.GRIP_RULE and not a.include_old_grips) or \
                (m.get("end_reason", "saved") != "saved" and not a.include_unsaved):
            continue
        eps.append(meta.parent)
    print(json.dumps(export(Path(a.out), eps)))


if __name__ == "__main__":
    main()
