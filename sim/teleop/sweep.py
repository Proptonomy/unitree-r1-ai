"""Several bot variants at once on the 4070 PC: one game server per variant (ports 8801...), each with its own episode
folder, the bots run side by side, then every episode is fetched and analysed and one report compares the variants.

    sim/household/.venv/bin/python sim/teleop/sweep.py --task case_on --strategy case_on_strokes --episodes 2 \\
        --variants "draw=0.10 stroke=0.06" "draw=0.06" [--sync] [--note "..."]

The PC has 20 threads: four variants at 4 threads each leave room for the bots. The demo server on :8799 (the one the
page watches) is left alone. Report: docs/teleop-trials/<time>-sweep-<strategy>.md, and a line in README.md.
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
import analyze

DATA = T.HERE.parent / "household" / "data" / "teleop" / "sweep"

START = r"""
New-Item -ItemType Directory -Force C:/r1ai/sweep/STAMP | Out-Null
$i = 0
foreach ($v in VARIANTS) {
  $port = BASEPORT + $i
  $d = "C:/r1ai/sweep/STAMP/v$i"
  $srv = "cmd.exe /c `"set R1AI_HOUSEHOLD_CACHE=C:/r1ai/cache/household&& set PYTHONUNBUFFERED=1&& set R1AI_TELEOP_LOCKSTEP=1&& cd /d C:\r1ai\repo&& C:\r1ai\repo\sim\household\.venv\Scripts\python.exe sim\teleop\server.py --port $port --threads THREADS --data $d --tag sweep > C:\r1ai\sweep\STAMP\srv$i.log 2>&1`""
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $srv } | Out-Null
  $i++
}
Start-Sleep 60
$i = 0
foreach ($v in VARIANTS) {
  $port = BASEPORT + $i
  $set = if ($v) { "--set $v" } else { "" }
  $bot = "cmd.exe /c `"set R1AI_HOUSEHOLD_CACHE=C:/r1ai/cache/household&& set PYTHONUNBUFFERED=1&& cd /d C:\r1ai\repo\sim\teleop&& C:\r1ai\repo\sim\household\.venv\Scripts\python.exe bot.py --url ws://127.0.0.1:$port/ws --task TASK --strategy STRAT --episodes EPS --seed 1 --save $set > C:\r1ai\sweep\STAMP\bot$i.log 2>&1`""
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $bot } | Out-Null
  $i++
}
"started"
"""

STOP = r"""
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'server[.]py --port 88(0[1-9]|1[0-9])' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
"stopped"
"""


def logs(stamp: str, n: int) -> list[str]:
    out = []
    for i in range(n):
        r = subprocess.run(T.SSH + [f"powershell -NoProfile -Command Get-Content C:/r1ai/sweep/{stamp}/bot{i}.log"],
                           capture_output=True, text=True, timeout=60)
        out.append(r.stdout)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--strategy", default=None)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--variants", nargs="+", required=True, help='each "k=v k=v" (an empty string: the defaults)')
    ap.add_argument("--base-port", type=int, default=8801)
    ap.add_argument("--threads", type=int, default=1, help="MuJoCo threads per server (4 servers x 4 threads + bots ran"
                    " each at 0.025x real time on the 10-core PC, ten times slower than one server alone)")
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    head = T.sync() if a.sync else subprocess.run(["git", "log", "--oneline", "-1"], cwd=T.REPO, capture_output=True,
                                                  text=True).stdout.strip()
    stamp = time.strftime("%Y%m%d-%H%M")
    strat = a.strategy or a.task
    vs = "@(" + ", ".join(f'"{v}"' for v in a.variants) + ")"
    print(T.ps(START.replace("STAMP", stamp).replace("VARIANTS", vs).replace("BASEPORT", str(a.base_port))
               .replace("TASK", a.task).replace("STRAT", strat).replace("EPS", str(a.episodes))
               .replace("THREADS", str(a.threads)), 200).strip())
    t0, ls = time.time(), []
    while time.time() - t0 < a.timeout:
        time.sleep(30)
        try:
            ls = logs(stamp, len(a.variants))
        except subprocess.TimeoutExpired:
            continue
        if all(("BATCH DONE" in x) or ("Traceback" in x) for x in ls):
            break
    print(T.ps(STOP).strip())
    dst = DATA / stamp
    dst.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as f:
        subprocess.run(T.SSH + [f"tar -czf - -C C:/r1ai/sweep {stamp}"], stdout=f, check=True, timeout=1200)
    with tarfile.open(f.name) as t:
        t.extractall(DATA, filter="data")
    lines = [f"# Sweep {stamp}: {a.task} ({strat})", "", f"- code: `{head}`", f"- episodes per variant: {a.episodes}",
             *( [f"- tries: {a.note}"] if a.note else []), "",
             "| variant | settings | success | inside end (best) per episode | area end (best) | at reach L/R |",
             "|---|---|---|---|---|---|"]
    details = []
    for i, v in enumerate(a.variants):
        eps = sorted(p.parent for p in (dst / f"v{i}").rglob("meta.json"))
        reps = [analyze.analyze(e) for e in eps]
        ok = sum(r["success"] for r in reps)
        ins = ", ".join(f"{r['inside']['end']} ({r['inside']['best']})" for r in reps) or "–"
        ar = ", ".join(f"{r['area']['end']} ({r['area']['best']})" for r in reps if r.get("area")) or "–"
        rc = ", ".join(f"{r['at_reach']['left']:.0%}/{r['at_reach']['right']:.0%}" for r in reps if r.get("at_reach")) or "–"
        lines.append(f"| v{i} | {v or 'defaults'} | {ok}/{len(reps)} | {ins} | {ar} | {rc} |")
        tail = "\n".join(ls[i].strip().splitlines()[-14:]) if i < len(ls) else ""
        details += ["", f"## v{i}: {v or 'defaults'}", "", analyze.to_md(reps).replace("# Teleop episodes: what happened", "").strip(),
                    "", "Bot log (tail):", "", "```", tail, "```"]
    out = T.REPORTS / f"{stamp}-sweep-{strat}.md"
    out.write_text("\n".join(lines + details) + "\n")
    with open(T.REPORTS / "README.md", "a") as f:
        f.write(f"| [{stamp}]({out.name}) | {a.task} ({strat}) sweep | {len(a.variants)} variants × {a.episodes} | see report | – | "
                f"{' / '.join(v or 'defaults' for v in a.variants)} | {a.note or '–'} |\n")
    print("report:", out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
