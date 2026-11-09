"""Recordings to a LeRobot v2.1 dataset, one per task (the layout of avp/mac/export_lerobot.py and sim/teleop/export_lerobot.py), state-based, 10 Hz. Only attempts that passed their check, split by seed.

    sim/household/.venv/bin/python avp/training/export.py <recordings root> --out <dir> [--tasks all] [--val-frac 0.1]

State and action: see observe.py. meta/split.json: which seeds are train and which val. Only recordings whose model hash is this model's go in: another model's numbers mean something else.
Marked robot_type "G1 in MuJoCo", and each episode's `person` says who played, "scripted" for the stand-in.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import observe as O  # noqa: E402
import recording as R  # noqa: E402
import scene  # noqa: E402,F401
import tasks as T  # noqa: E402


def stats(x: np.ndarray) -> dict:
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "count": [len(x)]}


HELDOUT = range(9000, 10000)        # evaluation's seeds: never data
NOT_DATA = {"desktop_stand_in", "owner-take", "noone", "policy", "test"}     # keyboard and mouse with a made-up hand, takes not made for the task, no one
MAX_ASSIST = 0.1                    # the app's balance assist working more than this share of an attempt: that wasn't the robot's own balance


def export_task(folders: list[Path], task: dict, out: Path, val_frac: float) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    (out / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    good, skipped = [], []
    model_hash = scene.model_for(task)[1]
    for f in folders:
        meta = json.loads((f / "meta.json").read_text())
        if not meta["success"]:
            skipped.append({"folder": f.name, "why": "did not pass"})
            continue
        if meta["person"] in NOT_DATA:
            skipped.append({"folder": f.name, "why": f"person {meta['person']}"})
            continue
        if float(meta.get("assist_seconds", 0.0)) > MAX_ASSIST * float(meta["seconds"]):
            skipped.append({"folder": f.name, "why": "the balance assist did it"})
            continue
        if meta["robot"] != "g1":
            skipped.append({"folder": f.name, "why": f"robot {meta['robot']}: this exporter's state is the G1's"})
            continue
        if meta["seed"] in HELDOUT:
            skipped.append({"folder": f.name, "why": "held-out seed"})
            continue
        if meta["world"] == R.WORLD_SYNTHETIC and meta.get("model_hash") != model_hash:      # a world package's recording is checked against its own physics when it's read
            skipped.append({"folder": f.name, "why": "another model"})
            continue
        good.append((meta["seed"], f))
    good.sort(key=lambda x: (x[0], str(x[1])))
    seeds = sorted({s for s, _ in good})
    every = max(2, round(1 / val_frac))     # by seed, and through demonstrations and takeovers alike
    val_seeds = {s for s in seeds if s % every == 0} if len(seeds) > 1 else set()
    eps, ep_stats = [], []
    gi = 0
    names = O.state_names(task)
    for seed, f in good:
        e = len(eps)
        rec = R.Recording(f)
        S, A = O.from_recording(rec)
        if S.shape[1] != len(names):
            raise ValueError(f"state of {S.shape[1]}, names {len(names)}")
        if len(S) < 5:
            skipped.append({"folder": f.name, "why": "no demonstration in it"})
            continue
        m = len(S)
        ts = (np.arange(m) / O.FPS).astype(np.float32)
        cols = {"observation.state": pa.array(list(S), type=pa.list_(pa.float32())), "action": pa.array(list(A), type=pa.list_(pa.float32())),
                "timestamp": pa.array(ts), "frame_index": pa.array(np.arange(m, dtype=np.int64)), "episode_index": pa.array(np.full(m, e, np.int64)),
                "index": pa.array(np.arange(gi, gi + m, dtype=np.int64)), "task_index": pa.array(np.zeros(m, np.int64)), "next.done": pa.array(np.arange(m) == m - 1)}
        pq.write_table(pa.table(cols), out / "data/chunk-000" / f"episode_{e:06d}.parquet")
        gi += m
        eps.append({"episode_index": e, "tasks": [task["title"]], "length": m, "seed": seed, "person": rec.meta["person"], "take": str(f), "model_hash": rec.meta["model_hash"],
                    "seconds": rec.meta["seconds"], "split": "val" if seed in val_seeds else "train"})
        ep_stats.append({"episode_index": e, "stats": {"observation.state": stats(S), "action": stats(A)}})
    info = {"codebase_version": "v2.1", "robot_type": "Unitree G1 with Dex5 hands, in MuJoCo, simulated", "fps": O.FPS, "total_episodes": len(eps), "total_frames": gi, "total_tasks": 1, "total_videos": 0,
            "total_chunks": 1, "chunks_size": 1000, "splits": {"train": f"0:{len(eps)}"}, "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", "video_path": None,
            "features": {"observation.state": {"dtype": "float32", "shape": [len(names)], "names": names}, "action": {"dtype": "float32", "shape": [O.ACTION_DIM], "names": O.action_names()},
                         "timestamp": {"dtype": "float32", "shape": [1], "names": None}, "frame_index": {"dtype": "int64", "shape": [1], "names": None}, "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                         "index": {"dtype": "int64", "shape": [1], "names": None}, "task_index": {"dtype": "int64", "shape": [1], "names": None}, "next.done": {"dtype": "bool", "shape": [1], "names": None}}}
    (out / "meta/info.json").write_text(json.dumps(info, indent=1))
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    (out / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_stats))
    (out / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task["title"]}) + "\n")
    (out / "meta/split.json").write_text(json.dumps({"train_seeds": [s for s in seeds if s not in val_seeds], "val_seeds": sorted(val_seeds)}))
    (out / "meta/task.json").write_text(json.dumps(task))
    return {"task": task["id"], "episodes": len(eps), "frames": gi, "skipped_failed": sum(1 for s in skipped if s["why"] == "did not pass"), "skipped_heldout": sum(1 for s in skipped if s["why"] == "held-out seed"), "skipped_other_model": sum(1 for s in skipped if s["why"] == "another model")}


def load_dataset(root: Path) -> dict:
    """{"episodes": [(state, action, split, seed)], "task": ..., "names": ...} from a dataset folder, for training and tests."""
    import pyarrow.parquet as pq
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    eps = []
    for line in (root / "meta/episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        t = pq.read_table(root / "data/chunk-000" / f"episode_{e['episode_index']:06d}.parquet", columns=["observation.state", "action"])
        S = np.array(t["observation.state"].to_pylist(), np.float32)
        A = np.array(t["action"].to_pylist(), np.float32)
        eps.append((S, A, e["split"], e["seed"]))
    return {"episodes": eps, "task": json.loads((root / "meta/task.json").read_text()), "names": info["features"]["observation.state"]["names"], "action_names": info["features"]["action"]["names"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--val-frac", type=float, default=0.1)
    a = ap.parse_args()
    by_id = T.synthetic_by_id()
    ids = sorted(by_id) if a.tasks == "all" else a.tasks.split(",")
    roots = [Path(r).expanduser() for r in a.recordings]
    for tid in ids:
        # the synthetic tasks, played here or in the app's package of them (apartment_train): the same bodies, the same state
        folders = [f for root in roots for world in (R.WORLD_SYNTHETIC, "apartment_train") for f in R.find(root / world / tid)]
        print(json.dumps(export_task(folders, by_id[tid], Path(a.out).expanduser() / tid, a.val_frac)), flush=True)


if __name__ == "__main__":
    main()
