"""Attempts in parallel: scripted, do-nothing, later a policy. One JSON line per attempt in <out>/results.jsonl, and a table.

    sim/household/.venv/bin/python avp/training/collect.py --tasks all --seeds 0:20 --who scripted --out ~/.cache/r1ai/avp_training/runs/x [--record] [--workers 4] [--dart 1]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("R1AI_G1_POLICY", "groot")


def _one(job: dict) -> dict:
    import numpy as np  # noqa: F401
    import play as PL
    import scripted as B
    import tasks as T
    layouts = job.get("layouts", "synthetic")
    use_proc = layouts == "procedural" or (layouts == "mixed" and int(job["seed"]) % 3 != 0)
    task = T.procedural_task(job["task"], job["seed"]) if use_proc else T.synthetic_by_id()[job["task"]]
    if job["who"] == "scripted":
        fac = PL.scripted_driver(tremor=job.get("tremor", 1.0), dart=job.get("dart", 0.0))
    elif job["who"] == "noone":
        fac = lambda m, s: B.NoOne(m, s)  # noqa: E731
    else:
        raise ValueError(job["who"])
    try:
        grace = 4.0 if job["who"] == "scripted" else task["seconds"]
        att = PL.Attempt(task, job["seed"], fac, job["who"], Path(job["record"]) if job.get("record") else None, grace=grace)
        if att.rec and task.get("layout_id"):
            att.rec.world = "procedural"
        return att.run()
    except Exception as e:  # noqa: BLE001 - one broken attempt is a result, not the end of the batch
        return {"task": job["task"], "seed": job["seed"], "who": job["who"], "success": False, "reason": f"error: {type(e).__name__}: {e}"[:300], "counted": 0, "total": 0}


def parse_seeds(text: str) -> list[int]:
    if ":" in text:
        a, b = text.split(":")
        return list(range(int(a), int(b)))
    return [int(x) for x in text.split(",")]


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        t = out.setdefault(r["task"], {"n": 0, "ok": 0, "fell": 0, "seconds": [], "reasons": {}, "counted": []})
        t["n"] += 1
        t["ok"] += bool(r["success"])
        t["fell"] += bool(r.get("fell"))
        t["reasons"][r["reason"]] = t["reasons"].get(r["reason"], 0) + 1
        if r["success"]:
            t["seconds"].append(r["seconds"])
        if r.get("total"):
            t["counted"].append(r["counted"] / r["total"])
    return out


def table(rows: list[dict]) -> str:
    s = summarize(rows)
    lines = []
    for task, t in sorted(s.items()):
        secs = sum(t["seconds"]) / len(t["seconds"]) if t["seconds"] else 0
        frac = sum(t["counted"]) / len(t["counted"]) if t["counted"] else 0
        lines.append(f'{task:20s} {t["ok"]:4d}/{t["n"]:<4d} = {100 * t["ok"] / t["n"]:5.1f}%  fell {t["fell"]:3d}  mean {secs:5.1f} s when passed  counted {frac:.2f}  {t["reasons"]}')
    return "\n".join(lines)


def run(jobs: list[dict], out: Path, workers: int, quiet: bool = False) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    rows = []
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, maxtasksperchild=25) as pool, open(path, "a") as f:
        for r in pool.imap_unordered(_one, jobs, chunksize=1):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if not quiet and (len(rows) % max(1, len(jobs) // 20) == 0 or len(rows) == len(jobs)):
                print(f"{len(rows)}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="0:10")
    ap.add_argument("--who", default="scripted", choices=["scripted", "noone"])
    ap.add_argument("--dart", type=float, default=0.0)
    ap.add_argument("--tremor", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", action="store_true", help="keep the recordings under <out>/recordings")
    ap.add_argument("--layouts", default="synthetic", choices=["synthetic", "procedural", "mixed"],
                    help="procedural/mixed varies room orientation, surface heights and walk geometry per seed")
    a = ap.parse_args()
    import tasks as T
    ids = sorted(T.synthetic_by_id()) if a.tasks == "all" else a.tasks.split(",")
    out = Path(a.out).expanduser()
    jobs = [{"task": t, "seed": s, "who": a.who, "dart": a.dart, "tremor": a.tremor, "layouts": a.layouts,
             "record": str(out / "recordings") if a.record else None} for t in ids for s in parse_seeds(a.seeds)]
    rows = run(jobs, out, a.workers)
    print(table(rows))
    (out / "summary.txt").write_text(table(rows) + "\n")


if __name__ == "__main__":
    main()
