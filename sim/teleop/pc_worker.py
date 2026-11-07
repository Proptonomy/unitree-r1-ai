"""Run household-simulation tasks (sim/household/worker.py: the dynamic G1 with Unitree's walking policy, arms through
their motors) on the 4070 PC, several configs side by side, and fetch only their summary and rating lines (a run
streams a frame line per frame: too much to pull over the relayed link). The laptop runs nothing.

    sim/household/.venv/bin/python sim/teleop/pc_worker.py --cfg '{"task": "pillow_off", "robot": "g1",
        "hands": "five", "params": {"off_mode": "lift"}}' [--cfg ...] [--parallel 4] [--sync] [--note "..."]

Prints one line per config: pass, the rating's checks, and the events that are not plain reaches.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time

import trials as T

RUN = r'''
import json, os, runpy, sys
sys.path.insert(0, os.getcwd())      # sim/household (the wrapper itself lives elsewhere)
cfgs = json.load(open(sys.argv[1]))
cfg = dict(cfgs[int(sys.argv[2])])
os.environ.update({k: str(v) for k, v in (cfg.pop("env", None) or {}).items()})   # e.g. R1AI_G1_POLICY=groot
sys.argv = ["worker.py", json.dumps(cfg)]


class _NoFrames:
    """Drop the per-frame lines (the browser replay's; ~25 MB a run: 418 runs filled the PC's disk, 2026-11-07)."""
    def __init__(self, s):
        self.s, self.buf = s, ""

    def write(self, t):
        self.buf += t
        *lines, self.buf = self.buf.split("\n")
        for ln in lines:
            if '"type":"frame"' not in ln:
                self.s.write(ln + "\n")
        return len(t)

    def flush(self):
        self.s.flush()


sys.stdout = _NoFrames(sys.stdout)
runpy.run_path("worker.py", run_name="__main__")
'''

START = r"""
New-Item -ItemType Directory -Force C:/r1ai/pcw/STAMP | Out-Null
foreach ($i in 0..LAST) {
  while (@(Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" | Where-Object { $_.CommandLine -match 'run_cfg.*STAMP' }).Count -ge PARALLEL) { Start-Sleep 5 }
  $cmd = "cmd.exe /c `"set R1AI_HOUSEHOLD_CACHE=C:/r1ai/cache/household&& set PYTHONUNBUFFERED=1&& cd /d C:\r1ai\repo\sim\household&& C:\r1ai\repo\sim\household\.venv\Scripts\python.exe C:/r1ai/pcw/run_cfg.py C:/r1ai/pcw/STAMP/cfgs.json $i > C:\r1ai\pcw\STAMP\$i.log 2>&1`""
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd } | Out-Null
  Start-Sleep 3
}
"""

FETCH = r"""
foreach ($i in 0..LAST) {
  $f = "C:/r1ai/pcw/STAMP/$i.log"
  $r = Select-String -Path $f -Pattern '"type":"(summary|rating)"' -ErrorAction SilentlyContinue | ForEach-Object { $_.Line }
  $err = Select-String -Path $f -Pattern 'Traceback|Error' -ErrorAction SilentlyContinue | Select-Object -Last 1 | ForEach-Object { $_.Line }
  "### $i"
  $r
  if ($err) { "ERR " + $err }
}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", action="append", required=True)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    cfgs = [json.loads(c) for c in a.cfg]
    if a.sync:
        T.sync()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in (("run_cfg.py", RUN), ("cfgs.json", json.dumps(cfgs)),
                           ("start.ps1", START.replace("STAMP", stamp).replace("LAST", str(len(cfgs) - 1))
                            .replace("PARALLEL", str(a.parallel)))):
            open(f"{tmp}/{name}", "w").write(text)
        T.ps("New-Item -ItemType Directory -Force C:/r1ai/pcw/" + stamp + " | Out-Null")
        subprocess.run(T.SCP + [f"{tmp}/run_cfg.py", "gpu4070:C:/r1ai/pcw/run_cfg.py"], check=True, timeout=120)
        subprocess.run(T.SCP + [f"{tmp}/cfgs.json", f"gpu4070:C:/r1ai/pcw/{stamp}/cfgs.json"], check=True, timeout=120)
        subprocess.run(T.SCP + [f"{tmp}/start.ps1", f"gpu4070:C:/r1ai/pcw/{stamp}/start.ps1"], check=True, timeout=120)
    T.ps("Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "
         f"'powershell -NoProfile -ExecutionPolicy Bypass -File C:/r1ai/pcw/{stamp}/start.ps1' }} | Out-Null")
    print("launched", stamp, len(cfgs), "configs", flush=True)
    fetch = FETCH.replace("STAMP", stamp).replace("LAST", str(len(cfgs) - 1))
    t0, out = time.time(), ""
    while time.time() - t0 < a.timeout:
        time.sleep(60)
        try:
            out = T.ps(fetch, 120)
        except subprocess.TimeoutExpired:
            continue
        blocks = out.split("### ")[1:]
        if len(blocks) == len(cfgs) and all('"type":"rating"' in b or "ERR " in b for b in blocks):
            break
    for b in out.split("### ")[1:]:
        i, _, rest = b.partition("\n")
        cfg = cfgs[int(i.strip())]
        rating = next((json.loads(l) for l in rest.splitlines() if '"type":"rating"' in l), None)
        summ = next((json.loads(l) for l in rest.splitlines() if '"type":"summary"' in l), None)
        err = next((l for l in rest.splitlines() if l.startswith("ERR ")), None)
        print(f"== {json.dumps(cfg.get('params', {}))} hands={cfg.get('hands', 'dex3')} env={cfg.get('env', {})}")
        if rating:
            print("  pass", rating["pass"], [(c["check"], c["value"]) for c in rating["checks"]])
        if summ:
            ev = [(e["t"], e["event"], {k: v for k, v in e.items() if k not in ("t", "event")})
                  for e in summ.get("events", []) if e.get("event") not in ("reached", "posture")]
            print("  rtf", summ.get("realtime_factor"), "events", ev[:10])
            pin = [(e["t"], e["side"], e["vertices"], e.get("nearest_m"), e.get("farthest_m"))
                   for e in summ.get("events", []) if e.get("event") == "pinch"]
            if pin:
                print("  pinches (t, side, points, nearest m, farthest m):", pin)
        if err:
            print("  " + err[:300])


if __name__ == "__main__":
    main()
