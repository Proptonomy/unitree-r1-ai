"""The R1 AIR with a bolted-on hand (r1air.py) against the R1 EDU, on the household tasks the R1 already does.

    .venv/bin/python r1air_bench.py --tasks wipe_counter,strip_bed --pitches -60,-30,0,30,60 --workers 6

One run per task and variant (the household tasks have no seed: a run is deterministic); results in
out/r1air/<task>__<variant>.json and a table on stdout. docs/hand-sweep.md has the findings.
"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out/r1air"


def _one(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mod = importlib.import_module(job["task"])
    summary = OUT / f'{job["task"]}__{job["variant"]}.json'
    opts = {"robot": "r1", "video": job.get("video"), "params": job["params"]}
    try:
        out = mod.run(opts, str(summary))
    except Exception as e:  # noqa: BLE001 - a broken run is a result
        out = {"error": f"{type(e).__name__}: {e}"[:300]}
    keep = ("fell", "error", "counter_wiped_share", "crumbs_end", "sheet_on_bed_after_pull", "sheet_on_bed_end",
            "sheet_in_basket", "linen_in_basket", "score")
    return {"task": job["task"], "variant": job["variant"], **{k: out.get(k) for k in keep if k in out}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="wipe_counter,strip_bed")
    ap.add_argument("--pitches", default="-60,-30,0,30,60", help="hand mount pitch, degrees")
    ap.add_argument("--hand-kg", type=float, default=0.383)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in a.tasks.split(","):
        jobs.append({"task": t, "variant": "edu_dex3", "params": {}})
        for p in a.pitches.split(","):
            jobs.append({"task": t, "variant": f"air_pitch{p}",
                         "params": {"r1_air": 1, "mount_pitch_deg": float(p), "hand_kg": a.hand_kg}})
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_one, jobs, chunksize=1)
    (OUT / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
