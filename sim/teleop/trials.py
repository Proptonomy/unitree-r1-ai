"""Run a batch of bot trials on the demo server and keep a report of every batch: what happened, why it failed, what
went well and what to change in the next version.

    sim/household/.venv/bin/python sim/teleop/trials.py --task case_on --episodes 4 [--set mouth=0.15 push=0.25]
                                                         [--sync] [--restart] [--note "what this batch tries"]

On the 4070 PC (ssh gpu4070; the demo game server on :8799, episodes in C:/r1ai/teleop_bot, every one tagged bot):
--sync copies the committed household + teleop code there (HEAD, not the working tree), --restart restarts the demo
server, then the bot plays the batch (bot.py --save: every episode is kept with the bot's settings and events). This
waits for the bot's "BATCH DONE", fetches the episodes, runs analyze.py on this batch only and writes
docs/teleop-trials/<time>-<task>.md, plus one line per batch in docs/teleop-trials/README.md (the log of all batches).
Watch a batch live in the game's page pointed at the demo server (Vite on :5198, over an ssh tunnel to :8799).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE.parent / "household" / "data" / "teleop" / "pcbot"
REPORTS = REPO / "docs" / "teleop-trials"
SSH = ["ssh", "-o", "ControlMaster=no", "-o", "ControlPath=none", "gpu4070"]
SCP = ["scp", "-q", "-C", "-o", "ControlMaster=no", "-o", "ControlPath=none"]
PY = "C:/r1ai/repo/sim/household/.venv/Scripts/python.exe"

sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

START_SERVER = r"""
# a forced stop skips the server's own shutdown save on Windows: wait until no episode runs and no hand is claimed
for ($i = 0; $i -lt 24; $i++) {
  try { $s = Invoke-RestMethod -TimeoutSec 5 http://127.0.0.1:8799/api/state } catch { break }
  $claimed = $s.claims -and (($s.claims.left -ne $null) -or ($s.claims.right -ne $null))
  if (-not $s.running -and -not $claimed) { break }
  Start-Sleep 5
}
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'teleop.server[.]py --port 8799' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
Start-Sleep 2
New-Item -ItemType Directory -Force C:/r1ai/teleop_bot | Out-Null
$cmd = 'cmd.exe /c "set R1AI_HOUSEHOLD_CACHE=C:/r1ai/cache/household&& set PYTHONUNBUFFERED=1&& set R1AI_TELEOP_LOCKSTEP=1&& cd /d C:\r1ai\repo&& C:\r1ai\repo\sim\household\.venv\Scripts\python.exe sim\teleop\server.py --port 8799 --threads 4 --data C:/r1ai/teleop_bot --tag bot --watch-hz 10 > C:\r1ai\teleop8799.log 2> C:\r1ai\teleop8799.err"'
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd } | Out-Null
Start-Sleep 45
Get-Content C:/r1ai/teleop8799.log -Tail 2
"""

START_BOT = r"""
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'bot[.]py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
$cmd = 'cmd.exe /c "set R1AI_HOUSEHOLD_CACHE=C:/r1ai/cache/household&& set PYTHONUNBUFFERED=1&& cd /d C:\r1ai\repo\sim\teleop&& C:\r1ai\repo\sim\household\.venv\Scripts\python.exe bot.py --url ws://127.0.0.1:8799/ws --task TASK --strategy STRAT --episodes EPS --save SET > C:\r1ai\bot.log 2>&1"'
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd } | Out-Null
"started"
"""


def ps(script: str, timeout: int = 300) -> str:
    """Run a PowerShell script on the PC (sent as a file: inline quoting through ssh breaks)."""
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False) as f:
        f.write(script)
    # a file of its own per call: batches running side by side overwrote one shared step file and could run each
    # other's fetch (2026-11-07); errors="replace": PowerShell's Norwegian error text is not UTF-8 and crashed a fetch
    remote = f"C:/r1ai/steps/{Path(f.name).name}"
    subprocess.run(SSH + ["powershell -NoProfile -Command New-Item -ItemType Directory -Force C:/r1ai/steps | Out-Null"],
                   capture_output=True, timeout=120)
    subprocess.run(SCP + [f.name, f"gpu4070:{remote}"], check=True, timeout=120)
    r = subprocess.run(SSH + [f"powershell -NoProfile -ExecutionPolicy Bypass -File {remote}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    subprocess.run(SSH + [f"powershell -NoProfile -Command Remove-Item {remote} -ErrorAction SilentlyContinue"],
                   capture_output=True, timeout=120)
    return r.stdout + r.stderr


def sync():
    """The committed code (HEAD) to the PC: never another agent's half-done working tree. Only the files changed since
    the commit the PC last got (C:/r1ai/repo/.synced): the link is relayed and a full copy took minutes."""
    out = Path(tempfile.mkdtemp())
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    sha = git("rev-parse", "HEAD")
    last = subprocess.run(SSH + ["powershell -NoProfile -Command Get-Content C:/r1ai/repo/.synced"], capture_output=True,
                          text=True, timeout=60).stdout.strip()
    changed = None
    if last and subprocess.run(["git", "cat-file", "-e", last], cwd=REPO).returncode == 0:
        changed = set(git("diff", "--name-only", last, "HEAD").split())
    for sub in ("household", "teleop"):
        (out / sub).mkdir()
        files = git("ls-files", f"sim/{sub}/*.py").split()
        files = [f for f in files if changed is None or f in changed]
        for f in files:
            (out / sub / Path(f).name).write_bytes(subprocess.run(["git", "show", f"HEAD:{f}"], cwd=REPO, capture_output=True).stdout)
        if files:
            subprocess.run(SCP + [*map(str, (out / sub).glob("*.py")), f"gpu4070:C:/r1ai/repo/sim/{sub}/"], check=True, timeout=600)
    subprocess.run(SSH + [f"powershell -NoProfile -Command Set-Content C:/r1ai/repo/.synced {sha}"], timeout=60)
    head = git("log", "--oneline", "-1")
    print("synced", head, f"({'all' if changed is None else len([c for c in changed if c.startswith('sim/')])} files)")
    return head


def bot_log() -> str:
    r = subprocess.run(SSH + ["powershell -NoProfile -Command Get-Content C:/r1ai/bot.log"], capture_output=True, text=True,
                       timeout=60)
    return r.stdout


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as f:
        subprocess.run(SSH + ["tar -czf - -C C:/r1ai teleop_bot"], stdout=f, check=True, timeout=600)
    with tarfile.open(f.name) as t:
        t.extractall(DATA, filter="data")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--strategy", default=None, help="the bot's strategy (default: the task's own)")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--note", default="", help="what this batch tries (goes into the report)")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--report-only", default="", metavar="SINCE",
                    help="don't start a batch: wait for the running one, then report episodes created since SINCE (ISO)")
    a = ap.parse_args()
    head = sync() if a.sync else subprocess.run(["git", "log", "--oneline", "-1"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    if a.restart and not a.report_only:
        print(ps(START_SERVER, 200).strip())
    t_start = a.report_only or time.strftime("%Y-%m-%dT%H:%M:%S")
    if not a.report_only:
        sets = ("--set " + " ".join(a.set)) if a.set else ""
        print(ps(START_BOT.replace("TASK", a.task).replace("STRAT", a.strategy or a.task).replace("EPS", str(a.episodes))
                 .replace("SET", sets)).strip())
    t0, log, last = time.time(), "", None
    while time.time() - t0 < a.timeout:
        time.sleep(20)
        try:
            log = bot_log()
        except subprocess.TimeoutExpired:
            continue                       # a slow link: try again (a failed check must not end the wait)
        if "BATCH DONE" in log or "Traceback" in log:
            break
        if a.report_only:                  # an older bot without the marker: done when its log stops growing
            if log == last:
                break
            last = log
    fetch()
    eps = sorted(p.parent for p in (DATA / "teleop_bot" / a.task).rglob("meta.json"))
    reps = [analyze.analyze(e) for e in eps if json.loads((e / "meta.json").read_text()).get("created", "") >= t_start]
    stamp = time.strftime("%Y%m%d-%H%M")
    REPORTS.mkdir(parents=True, exist_ok=True)
    md = analyze.to_md(reps)
    head_md = (f"# Trial batch {stamp}: {a.task}" + (f" ({a.strategy})" if a.strategy else "") +
               f"\n\n- code: `{head}`\n- settings: {' '.join(a.set) or 'defaults'}\n"
               f"- episodes: {len(reps)} (asked {a.episodes})\n" + (f"- tries: {a.note}\n" if a.note else "") +
               ("- **the bot crashed**: see the log tail below\n" if "Traceback" in log else "") + "\n")
    tail = "\n".join(log.strip().splitlines()[-12:])
    out = REPORTS / f"{stamp}-{a.strategy or a.task}.md"
    out.write_text(head_md + md.replace("# Teleop episodes: what happened", "## Episodes") + f"\n## Bot log (tail)\n\n```\n{tail}\n```\n")
    ok = sum(r["success"] for r in reps)
    best = max((r["inside"]["best"] for r in reps), default=None) if ("_on" in a.task or a.task == "case_swap") else \
        min((r["inside"]["best"] for r in reps), default=None)
    idx = REPORTS / "README.md"
    if not idx.exists():
        idx.write_text("# Teleop trial batches\n\nEvery bot batch run by sim/teleop/trials.py, newest last. Each report says "
                       "what happened, why it failed, what went well and what to change next.\n\n"
                       "| batch | task | episodes | success | best | settings | tries |\n|---|---|---|---|---|---|---|\n")
    with open(idx, "a") as f:
        f.write(f"| [{stamp}]({out.name}) | {a.task}{' (' + a.strategy + ')' if a.strategy else ''} | {len(reps)} | {ok}/{len(reps)} | {best} | {' '.join(a.set) or '–'} | {a.note or '–'} |\n")
    print(f"report: {out}\n{ok}/{len(reps)} succeeded, best {best}")


if __name__ == "__main__":
    main()
