"""Run household-simulation tasks on this Mac at low priority (nice 10), the counterpart of pc_worker.py / m1_worker.py.
The runs use a copy of the committed code (HEAD, git archive), so edits made while they run cannot reach them.

    sim/household/.venv/bin/python sim/teleop/local_worker.py --cfgs-file cfgs.json [--parallel 5] [--max-busy 0.75]

No new run starts while the CPU is busier than --max-busy or under 3 GB of memory is free. Logs and summaries:
~/projects/r1ai-runs/<stamp>/ (<i>.log, <i>.jsonl).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from pc_worker import RUN

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = HERE.parent / "household" / ".venv" / "bin" / "python"


def busy() -> float:
    out = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "1"], capture_output=True, text=True).stdout
    m = re.findall(r"CPU usage: .*?([\d.]+)% idle", out)
    return 1.0 - float(m[-1]) / 100.0 if m else 1.0


def free_gb() -> float:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    val = lambda k: int(re.search(rf"{k}:\s+(\d+)", out).group(1))
    return (val("Pages free") + val("Pages inactive") + val("Pages speculative")) * page / 2 ** 30


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfgs-file", required=True)
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--max-busy", type=float, default=0.75)
    a = ap.parse_args()
    cfgs = json.load(open(a.cfgs_file))
    d = Path.home() / "projects" / "r1ai-runs" / time.strftime("%Y%m%d-%H%M%S")
    (d / "code").mkdir(parents=True)
    tar = subprocess.Popen(["git", "archive", "HEAD", "sim/household", "sim/teleop"], cwd=ROOT, stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(d / "code")], stdin=tar.stdout, check=True)
    tar.wait()
    (d / "run_cfg.py").write_text(RUN)
    (d / "cfgs.json").write_text(json.dumps(cfgs))
    cwd = d / "code" / "sim" / "household"
    env = dict(os.environ, OMP_NUM_THREADS="1", R1AI_MJ_THREADS="1", PYTHONUNBUFFERED="1")
    print("launched", d.name, len(cfgs), "configs", flush=True)
    running, i = {}, 0
    while i < len(cfgs) or running:
        for k, p in list(running.items()):
            if p.poll() is not None:
                del running[k]
                print("done", k, p.returncode, flush=True)
        if i < len(cfgs) and len(running) < a.parallel and busy() < a.max_busy and free_gb() > 3.0:
            log = open(d / f"{i}.log", "w")
            running[i] = subprocess.Popen(["nice", "-n", "10", str(PY), str(d / "run_cfg.py"), str(d / "cfgs.json"), str(i)],
                                          cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
            i += 1
            time.sleep(5)
        else:
            time.sleep(8)
    for k in range(len(cfgs)):
        lines = [ln for ln in open(d / f"{k}.log", errors="replace") if '"type":"summary"' in ln or '"type":"rating"' in ln or "Traceback" in ln]
        (d / f"{k}.jsonl").write_text("".join(lines))
    vids = cwd / "out" / "videos"
    if vids.exists():
        target = HERE.parent / "household" / "out" / "videos"
        target.mkdir(parents=True, exist_ok=True)
        for v in vids.glob("*.mp4"):
            shutil.copy2(v, target / v.name)
    shutil.rmtree(d / "code", ignore_errors=True)
    print("finished", d, flush=True)


if __name__ == "__main__":
    main()
