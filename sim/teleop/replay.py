"""Re-run a saved teleop episode's actions in the same scene and check that it reproduces: the same wrist poses, the
same cloth (every duvet and cover vertex, each row) and the same score. MuJoCo on the CPU is deterministic, and the
game applies each action through a pure function of the state (scene.Scene.tick), so it should match to the rounding
of the recorded numbers (0.1 mm).

    sim/household/.venv/bin/python sim/teleop/replay.py sim/household/data/teleop/cover_on/<episode_id> [...]
    sim/household/.venv/bin/python sim/teleop/replay.py --all          # every saved episode
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import scene as S

DATA = S.HOUSEHOLD / "data" / "teleop"
TOL = 1e-3      # m: the recorded vertices are rounded to 0.1 mm


def replay(ep: Path, threads: int | None = None) -> dict:
    """threads: MuJoCo's thread pool (default: as recorded)."""
    meta = json.loads((ep / "meta.json").read_text())
    if threads is None:
        threads = meta.get("threads", 0)
    rows = [json.loads(line) for line in open(ep / "episode.jsonl")]
    sc = S.make_scene(meta["task"], threads=threads, edges=meta.get("edges", True),
                      iterations=(meta.get("cloth") or {}).get("iterations"))
    sc.reset(meta["task"], meta["seed"])
    t0 = time.time()
    keys = [k for k in ("duvet", "cover", "case", "pillow") if k in rows[0]]
    dev = {"wrist": 0.0, **{k: 0.0 for k in keys}}
    first_bad = None
    for r in rows:
        applied = sc.tick(r["action"])
        for s in S.HANDS:
            dev["wrist"] = max(dev["wrist"], float(np.abs(np.subtract(applied[s]["pos"], r["wrist"][s]["pos"])).max()))
        now = sc.obs()
        for c in keys:
            e = float(np.abs(np.asarray(now[c]) - np.asarray(r[c])).max())
            dev[c] = max(dev[c], e)
            if e > TOL and first_bad is None:
                first_bad = {"k": r["k"], "t": r["t"], "cloth": c, "dev_m": round(e, 5)}
    end = sc.score()
    rec = rows[-1]["score"]
    now = {"teleop": S.VERSION, "linen": S.L.VERSION, "mujoco": S.mujoco.__version__}
    # an episode recorded on other cloth (a linen VERSION bump) or another MuJoCo is not expected to reproduce
    changed = {k: [meta.get("versions", {}).get(k), v] for k, v in now.items() if meta.get("versions", {}).get(k) != v}
    return {"episode": meta["episode_id"], "task": meta["task"], "rows": len(rows), "edges": sc.edges, "threads": threads,
            "start_score_match": sc.start_score == meta["start_score"] if "start_score" in meta else None,
            "recorded_end": rec, "replayed_end": end,
            "score_reproduces": abs(end["inside"] - rec["inside"]) < 1e-9 and end["success"] == rec["success"],
            "max_dev_m": {k: round(v, 6) for k, v in dev.items()}, "first_divergence": first_bad,
            "reproduces": first_bad is None and max(dev.values()) <= TOL, "versions_changed": changed or None,
            "sim_s": round(sc.t, 2), "wall_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--threads", type=int, help="MuJoCo thread pool (default: as recorded)")
    a = ap.parse_args()
    eps = [Path(p) for p in a.episodes]
    if a.all:
        eps += sorted(p.parent for p in DATA.glob("*/*/meta.json"))
    if not eps:
        ap.error("no episodes")
    bad = 0
    for ep in eps:
        r = replay(ep, a.threads)
        bad += not r["reproduces"]
        print(json.dumps(r), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
