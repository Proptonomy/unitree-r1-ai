"""collect.py with a stall timeout, for long sweeps on another machine (the hand sweep, docs/hand-sweep.md).

    python avp/training/sweep_collect.py --tasks all --seeds 9000:9060 --workers 12 --out <dir> [--stall 300]

Same attempts and rows as collect.py. One attempt in 420 hung for over 30 minutes on the 4070 PC and held up the
whole cell; here, if no attempt finishes for --stall seconds, the pool is ended and the attempts still out are
written as failures with reason "timeout". Resumes: attempts already in <out>/results.jsonl are not run again.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import collect as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="9000:9060")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stall", type=float, default=300.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import tasks as T
    ids = sorted(T.synthetic_by_id()) if a.tasks == "all" else a.tasks.split(",")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    done = {(r["task"], r["seed"]) for r in rows}
    jobs = [{"task": t, "seed": s, "who": "scripted", "dart": 0.0, "tremor": 1.0, "record": None}
            for t in ids for s in C.parse_seeds(a.seeds) if (t, s) not in done]
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(a.workers, maxtasksperchild=25)
    it = pool.imap_unordered(C._one, jobs, chunksize=1)
    got = set()
    with open(path, "a") as f:
        for _ in jobs:
            try:
                r = it.next(timeout=a.stall)
            except mp.TimeoutError:
                break
            rows.append(r)
            got.add((r["task"], r["seed"]))
            f.write(json.dumps(r) + "\n")
            f.flush()
            if len(got) % 21 == 0:
                print(f"{len(got)}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)
        for j in jobs:
            if (j["task"], j["seed"]) not in got:
                r = {"task": j["task"], "seed": j["seed"], "who": "scripted", "success": False, "reason": "timeout", "counted": 0, "total": 0}
                rows.append(r)
                f.write(json.dumps(r) + "\n")
    pool.terminate()
    print(C.table(rows))
    (out / "summary.txt").write_text(C.table(rows) + "\n")


if __name__ == "__main__":
    main()
