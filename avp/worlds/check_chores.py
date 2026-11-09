"""The task library's scripted player on every chore of a world, against its package: what's there has been done, or says it hasn't. On this Mac only, as the worlds are.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/worlds/check_chores.py [<id> ...]     # all worlds without arguments

Writes each result into world.json: `checks.chores` {task: {"seed": s, "result": "passed" | "time" | "stopped" | "fell" | "error..."}} and the task's own `done_by_script`.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("R1AI_WORLDS", Path.home() / ".cache/r1ai/avp_worlds"))
sys.path[:0] = [str(ROOT / "avp/training"), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]
os.environ.setdefault("R1AI_G1_POLICY", "groot")
os.environ.setdefault("OMP_NUM_THREADS", "1")
SEEDS = (1, 2)


def attempt(job: tuple) -> tuple:
    import scene  # noqa: F401
    import play as PL

    world, task, seed = job
    try:
        res = PL.Attempt({**task, "world_dir": str(CACHE / world)}, seed, PL.scripted_driver(), "scripted").run()
        return world, task["id"], seed, "passed" if res.get("success") else str(res.get("reason"))
    except Exception as e:  # noqa: BLE001 - one chore's failure is a result, not the end of the run
        return world, task["id"], seed, f"error: {type(e).__name__}: {e}"[:200]


def main():
    ids = sys.argv[1:] or [p.name for p in sorted(CACHE.iterdir()) if (p / "world.json").exists() and (p / "scene.xml").exists() and p.name != "apartment"]
    docs = {w: json.loads((CACHE / w / "world.json").read_text()) for w in ids}
    jobs = [(w, t, s) for w, d in docs.items() for t in d["tasks"] if t.get("plan") for s in SEEDS]
    results: dict = {}
    with mp.get_context("spawn").Pool(int(os.environ.get("WORKERS", 5))) as pool:
        for w, task, seed, out in pool.imap_unordered(attempt, jobs):
            print(w, task, seed, out, flush=True)
            results.setdefault(w, {}).setdefault(task, {})[str(seed)] = out
    for w, d in docs.items():
        d.setdefault("checks", {})["chores"] = results.get(w, {})
        for t in d["tasks"]:
            r = results.get(w, {}).get(t["id"], {})
            t["done_by_script"] = sum(v == "passed" for v in r.values())
            line = f"the scripted player didn't finish {t['id']} ("
            d["notes"] = [n for n in d.get("notes", []) if not n.startswith(line)]
            if r and not t["done_by_script"]:
                d["notes"].append(line + ", ".join(sorted(set(r.values())))[:80] + "): its parts are all within a standing robot's reach by construction, but it hasn't been shown done")
        (CACHE / w / "world.json").write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
