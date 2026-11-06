"""The long unattended job on the 4070 PC (while nobody watches): demonstrations, training and closed-loop evaluations
for the learned pillow skills (docs/autonomy-plan.md), stage after stage, all on the PC itself. Launched detached; the
laptop can be offline.

    C:\\r1ai\\repo\\sim\\household\\.venv\\Scripts\\python.exe longjob.py [--from STAGE]

Writes C:/r1ai/longjob/log.txt (everything) and C:/r1ai/longjob/status.md (one line per stage, results), and keeps going
when a stage fails. Each simulation is its own localbot.py / planner.py process, at most PARALLEL at once, killed after
JOB_TIMEOUT.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("C:/r1ai")
PY = str(ROOT / "repo/sim/household/.venv/Scripts/python.exe")
TELEOP = ROOT / "repo/sim/teleop"
OUT = ROOT / "longjob"
POL = ROOT / "policies"
DEMOS = ROOT / "demos"
PARALLEL = 8
JOB_TIMEOUT = 45 * 60
ENV = {**os.environ, "R1AI_HOUSEHOLD_CACHE": "C:/r1ai/cache/household", "PYTHONUNBUFFERED": "1"}


def log(msg: str):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(msg: str):
    log("STATUS " + msg)
    with open(OUT / "status.md", "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%m-%d %H:%M')} {msg}\n")


def free_gb() -> float:
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], capture_output=True, text=True)
    try:
        return int(r.stdout.strip()) / 1024 / 1024
    except ValueError:
        return 0.0


def wait_memory(need_gb: float = 18.0, max_s: float = 3 * 3600):
    """Before a stage: wait until need_gb is free (the PC allows 34 GB of commitments: 32 GB RAM + a 2 GB page file;
    on 2026-11-06 at 14:43 memory ran out and every later stage failed within a minute)."""
    t0 = time.time()
    while free_gb() < need_gb and time.time() - t0 < max_s:
        log(f"waiting for memory: {free_gb():.1f} GB free, need {need_gb}")
        time.sleep(300)


def jobs_running(pattern: str) -> int:
    ps = (f"@(Get-CimInstance Win32_Process -Filter \"Name='cmd.exe'\" | Where-Object {{ $_.CommandLine -match '{pattern}' }})"
          f".Count")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    try:
        return int(r.stdout.strip() or 0)
    except ValueError:
        return 0


def run_batch(name: str, cmds: dict, parallel: int = PARALLEL) -> dict:
    """cmds: key -> argument list for python (cwd teleop). Returns key -> 'SUCCESS...' / 'not yet...' / error."""
    wait_memory(10.0)
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    todo, running, done = list(cmds.items()), {}, {}
    while todo or running:
        while todo and len(running) < parallel:
            k, args = todo.pop(0)
            f = open(d / f"{k}.log", "w", encoding="utf-8")
            running[k] = (subprocess.Popen([PY, *args], cwd=TELEOP, env=ENV, stdout=f, stderr=subprocess.STDOUT), f,
                          time.time())
        time.sleep(10)
        for k, (p, f, t0) in list(running.items()):
            if p.poll() is None and time.time() - t0 < JOB_TIMEOUT:
                continue
            if p.poll() is None:
                p.kill()
            f.close()
            text = (d / f"{k}.log").read_text(encoding="utf-8", errors="replace")
            m = [l for l in text.splitlines() if l.startswith(("SUCCESS", "not yet"))]
            done[k] = m[-1] if m else ("timeout" if time.time() - t0 >= JOB_TIMEOUT else "crashed: " + text.strip()[-200:])
            del running[k]
    ok = sum(v.startswith("SUCCESS") for v in done.values())
    (d / "results.txt").write_text("\n".join(f"{k}: {v}" for k, v in sorted(done.items())), encoding="utf-8")
    return {"ok": ok, "n": len(done), "results": done}


def train(out: str, demos: str, skill: str | None = None, epochs: int = 30) -> str:
    args = [PY, "policy_bc.py", "train", "--demos", demos, "--out", str(POL / out), "--epochs", str(epochs),
            "--batch", "64", "--max-frames", "80000"] + (["--skill", skill] if skill else [])
    for attempt in range(2):                            # one retry after waiting for memory
        wait_memory(18.0)
        with open(OUT / f"train_{Path(out).stem}.log", "w", encoding="utf-8") as f:
            p = subprocess.run(args, cwd=TELEOP, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        if p.returncode == 0:
            break
        log(f"training {out} failed (exit {p.returncode}), attempt {attempt + 1}")
    text = (OUT / f"train_{Path(out).stem}.log").read_text(encoding="utf-8", errors="replace")
    keep = [l for l in text.splitlines() if re.search(r"successful|epoch \d+/\d+:|saved|Error", l)]
    return f"exit {p.returncode}; " + " | ".join(keep[:1] + keep[-2:])


SWAP_SKILLS = ("take_off_case", "reposition", "put_on_case")
FIXED = "take_off_case:25,reposition:15,put_on_case:120"


def swap_eval(name: str, tag: str, seeds: range) -> dict:
    sk = [f"--skill={s}={POL / f'swap_{s}{tag}.pt'}" for s in SWAP_SKILLS]
    return run_batch(name, {f"s{s}": ["planner.py", "--task", "case_swap", "--seed", str(s), "--fixed", FIXED,
                                      "--limit", "170", *sk] for s in seeds})       # no frames saved: 6 GB a run


def stage_wait():
    while jobs_running("demos/swap") > 0:
        time.sleep(120)
    status("the 240 labelled swap demos (3000-3239) finished")


def stage_takeoff_v2():
    status("train takeoff_v2 (demos + 195 DAgger corrections): " +
           train("takeoff_v2.pt", f"{DEMOS / 'takeoff'},{DEMOS / 'takeoff_dagger'}"))
    if not (POL / "takeoff_v2.pt").exists():
        status("take-off v2 eval skipped: no model")
        return
    r = run_batch("eval_takeoff_v2", {f"s{s}": ["localbot.py", "--task", "case_off", "--strategy", "case_off_lift",
                                                "--seed", str(s), "--policy", str(POL / "takeoff_v2.pt"), "--limit", "40"]
                                      for s in range(5000, 5024)})
    status(f"take-off v2 (with DAgger) in 24 unseen rooms 5000-5023: {r['ok']}/{r['n']} (v1: 23/24)")


def stage_swap_skills(tag: str = "", demos: str = str(DEMOS / "swap")):
    for s in SWAP_SKILLS:
        status(f"train swap_{s}{tag}: " + train(f"swap_{s}{tag}.pt", demos, skill=s))


def stage_swap_eval(tag: str = ""):
    missing = [s for s in SWAP_SKILLS if not (POL / f"swap_{s}{tag}.pt").exists()]
    if missing:
        status(f"full-swap eval{tag} skipped: no model for {', '.join(missing)}")
        return
    r = swap_eval(f"eval_swap{tag}", tag, range(7000, 7024))
    status(f"FULL SWAP with the learned skills{tag} (fixed order {FIXED}), 24 unseen rooms 7000-7023: {r['ok']}/{r['n']}")


def stage_expert_swap():
    r = run_batch("eval_swap_expert", {f"s{s}": ["localbot.py", "--task", "case_swap", "--strategy", "case_swap",
                                                 "--seed", str(s)] for s in range(7000, 7024)})
    status(f"scripted swap expert on the same 24 rooms 7000-7023: {r['ok']}/{r['n']}")


def stage_more_swap_demos():
    r = run_batch("demos_swap2", {f"s{s}": ["localbot.py", "--task", "case_swap", "--strategy", "case_swap",
                                            "--seed", str(s), "--demo", str(DEMOS / "swap")] for s in range(3240, 3640)})
    status(f"400 more labelled swap demos (3240-3639): {r['ok']}/{r['n']} successful")


STAGES = [("wait", stage_wait), ("takeoff_v2", stage_takeoff_v2), ("swap_skills", stage_swap_skills),
          ("swap_eval", stage_swap_eval), ("expert_swap", stage_expert_swap), ("more_demos", stage_more_swap_demos),
          ("swap_skills_v2", lambda: stage_swap_skills("_v2")), ("swap_eval_v2", lambda: stage_swap_eval("_v2"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default=STAGES[0][0], choices=[s for s, _ in STAGES])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = [s for s, _ in STAGES]
    status(f"long job started at stage {a.start} (stages: {', '.join(names)})")
    for name, fn in STAGES[names.index(a.start):]:
        log(f"=== stage {name}")
        try:
            fn()
        except Exception:
            status(f"stage {name} FAILED: " + traceback.format_exc().strip().splitlines()[-1])
            log(traceback.format_exc())
    status("long job finished")


if __name__ == "__main__":
    main()
