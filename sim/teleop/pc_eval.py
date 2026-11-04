"""Evaluate a bot strategy over many start positions on the 4070 PC, in-process (localbot.py, no game server): one
process per start seed, a few at a time, each recording its episode; then the results and the recordings are fetched,
and a report lists every start's outcome.

    sim/household/.venv/bin/python sim/teleop/pc_eval.py --task case_swap --seeds 0-7 [--strategy S] [--set k=v ...]
        [--parallel 4] [--threads 2] [--sync] [--note "..."]

Through the game server a scripted episode waits for a frame round trip every tick (two cases: ~0.1x real time on
the PC in lockstep); in-process it runs at the physics' own speed. Recordings land in
sim/household/data/teleop/pc_eval/<stamp>/ (render one with render_episode.py), the report in
docs/teleop-trials/<stamp>-eval-<task>.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import trials as T

DATA = T.HERE.parent / "household" / "data" / "teleop" / "pc_eval"

START = r"""
New-Item -ItemType Directory -Force C:/r1ai/pc_eval/STAMP | Out-Null
$seeds = @(SEEDS)
$running = @()
foreach ($s in $seeds) {
  # a slot per job, counted by its cmd wrapper: its command line always has the stamp (the log path); python's has it
  # only with --record (with --no-record the count stayed 0 and all 300 demo jobs started at once: 130 processes,
  # the PC out of memory)
  while (@(Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" | Where-Object { $_.CommandLine -match 'localbot[.]py.*STAMP' }).Count -ge PARALLEL) { Start-Sleep 5 }
  $cmd = "cmd.exe /c `"set R1AI_HOUSEHOLD_CACHE=C:/r1ai/cache/household&& set PYTHONUNBUFFERED=1&& ENVSET cd /d C:\r1ai\repo\sim\teleop&& C:\r1ai\repo\sim\household\.venv\Scripts\python.exe localbot.py --task TASK --strategy STRAT --seed $s --threads THREADS RECORD SET EXTRA > C:\r1ai\pc_eval\STAMP\s$s.log 2>&1`""
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd } | Out-Null
  Start-Sleep 3
}
"started"
"""


def parse_seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--strategy", default=None)
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--env", nargs="*", default=[], help="K=V for the runs, e.g. R1AI_PILLOW=fluffy")
    ap.add_argument("--extra", default="", help="more localbot.py arguments, e.g. '--demo C:/r1ai/demos/takeoff'")
    ap.add_argument("--no-record", action="store_true", help="no replay recordings (the demos carry what training needs)")
    ap.add_argument("--detach", action="store_true", help="launch and return (no polling, no fetch): for big"
                    " batches such as demo generation; watch with the stamp's logs on the PC")
    ap.add_argument("--timeout", type=int, default=10800)
    a = ap.parse_args()
    head = T.sync() if a.sync else subprocess.run(["git", "log", "--oneline", "-1"], cwd=T.REPO, capture_output=True,
                                                  text=True).stdout.strip()
    seeds = parse_seeds(a.seeds)
    stamp = time.strftime("%Y%m%d-%H%M")
    strat = a.strategy or a.task
    sets = ("--set " + " ".join(a.set)) if a.set else ""
    # the launcher runs detached: it waits for free slots itself (a slot: the cmd wrapper and python)
    script = (START.replace("STAMP", stamp).replace("SEEDS", ",".join(map(str, seeds))).replace("TASK", a.task)
              .replace("STRAT", strat).replace("THREADS", str(a.threads)).replace("PARALLEL", str(a.parallel))
              .replace("ENVSET ", "".join(f"set {kv}&& " for kv in a.env)).replace(" EXTRA", (" " + a.extra) if a.extra else "")
              .replace("RECORD", "" if a.no_record else "--record C:/r1ai/pc_eval/STAMP/s$s")
              .replace("SET", sets))
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False) as f:
        f.write(script)
    subprocess.run(T.SCP + [f.name, f"gpu4070:C:/r1ai/pc_eval_{stamp}.ps1"], check=True, timeout=120)
    launch = (f"Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = "
              f"'powershell -NoProfile -ExecutionPolicy Bypass -File C:/r1ai/pc_eval_{stamp}.ps1' }} | Out-Null; 'launched'")
    print(T.ps(launch).strip(), stamp, f"{len(seeds)} seeds")
    if a.detach:
        return
    t0, done = time.time(), {}
    while time.time() - t0 < a.timeout and len(done) < len(seeds):
        time.sleep(60)
        for s in seeds:
            if s in done:
                continue
            try:
                r = subprocess.run(T.SSH + [f"powershell -NoProfile -Command Get-Content C:/r1ai/pc_eval/{stamp}/s{s}.log -Tail 3"],
                                   capture_output=True, text=True, timeout=60).stdout
            except subprocess.TimeoutExpired:
                continue
            line = next((x for x in r.splitlines() if x.startswith(("SUCCESS:", "not yet:"))), None)
            if line or "Traceback" in r:
                done[s] = line or "crashed: " + r.strip().splitlines()[-1]
                print(f"seed {s}: {done[s]}", flush=True)
    dst = DATA / stamp
    dst.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as f:
        subprocess.run(T.SSH + [f"tar -czf - -C C:/r1ai/pc_eval {stamp}"], stdout=f, timeout=1800)
    try:
        with tarfile.open(f.name) as t:
            t.extractall(DATA, filter="data")
    except tarfile.TarError as e:
        print("fetch failed:", e)
    ok = sum(1 for v in done.values() if v.startswith("SUCCESS"))
    lines = [f"# PC evaluation {stamp}: {a.task} ({strat})", "", f"- code: `{head}`",
             f"- settings: {' '.join(a.set) or 'defaults'}", *([f"- environment: {' '.join(a.env)}"] if a.env else []), f"- start seeds: {a.seeds} (in-process, localbot.py)",
             *([f"- tries: {a.note}"] if a.note else []), f"- **{ok}/{len(seeds)} succeeded**", "",
             "| seed | result |", "|---|---|"]
    for s in seeds:
        lines.append(f"| {s} | {done.get(s, 'no result (timeout)')} |")
    lines += ["", f"Recordings: `sim/household/data/teleop/pc_eval/{stamp}/s<seed>/` (render_episode.py)."]
    out = T.REPORTS / f"{stamp}-eval-{a.task}.md"
    out.write_text("\n".join(lines) + "\n")
    with open(T.REPORTS / "README.md", "a") as f:
        f.write(f"| [{stamp}]({out.name}) | {a.task} ({strat}) eval | {len(seeds)} | {ok}/{len(seeds)} | – | "
                f"{' '.join(a.set) or '–'} | {a.note or '–'} |\n")
    print("report:", out, f"{ok}/{len(seeds)}")


if __name__ == "__main__":
    main()
