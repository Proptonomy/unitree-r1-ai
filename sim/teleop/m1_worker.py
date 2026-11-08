"""Run household-simulation tasks on the idle M1 Max over Tailscale, several configs side by side, the Mac counterpart
of pc_worker.py. The runs survive a dropped ssh (nohup, caffeinate keeps the M1 awake) and use committed code only: the
M1's checkout is fast-forwarded to this checkout's HEAD, and the launch stops if it cannot get there.

    sim/household/.venv/bin/python sim/teleop/m1_worker.py --cfgs-file cfgs.json [--parallel 6] [--wait]
    sim/household/.venv/bin/python sim/teleop/m1_worker.py --fetch 20261108-120000

Logs on the M1: ~/r1ai-runs/<stamp>/<i>.log; --fetch copies each run's summary and rating lines to out/m1/<stamp>/.
Results from the M1 and the PC are different chaotic trajectories (other CPU, other libm): compare pass rates, not runs.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pc_worker import RUN

HOST = "mathias@100.70.150.86"       # Tailscale; the Thunderbolt bridge's self-assigned address changes
REPO = "Documents/GitHub/unitree-r1-ai"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", HOST]

DRIVER = r"""#!/bin/bash
cd "$HOME/REPO/sim/household" || exit 1
export OMP_NUM_THREADS=1 R1AI_MJ_THREADS=1 PYTHONUNBUFFERED=1
D="$HOME/r1ai-runs/STAMP"
# no new run under 25 % battery (on a weak charger 7 runs took it from 96 % to 28 % in 70 minutes, plugged in)
cat > "$D/one.sh" <<'ONE'
#!/bin/bash
D="$1"; i="$2"
while [ "$(pmset -g batt | grep -Eo '[0-9]+%' | head -1 | tr -d %)" -lt 25 ]; do sleep 120; done
.venv/bin/python "$D/run_cfg.py" "$D/cfgs.json" "$i" > "$D/$i.log" 2>&1
echo "$i $?" >> "$D/done.txt"
ONE
chmod +x "$D/one.sh"
seq 0 LAST | xargs -P PARALLEL -I{} "$D/one.sh" "$D" {}
echo finished > "$D/finished"
nohup caffeinate -i -t 7200 > /dev/null 2>&1 &     # awake for the next batch (it slept minutes after the first ended)
"""


def ssh(cmd: str, timeout: int = 120, stdin: str | None = None) -> str:
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout, input=stdin)
    if r.returncode:
        raise SystemExit(f"ssh failed ({r.returncode}): {r.stderr.strip()}")
    return r.stdout


def sync() -> str:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    pushed = subprocess.run(["git", "branch", "-r", "--contains", sha], cwd=ROOT, capture_output=True, text=True).stdout
    if "origin/main" not in pushed:
        raise SystemExit(f"{sha[:7]} is not on origin/main: push it first")
    # a bundle from here: over ssh the M1's keychain is locked, so it cannot fetch from GitHub itself
    have = ssh(f"cd {REPO} && git rev-parse HEAD").strip()
    if have != sha:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "bundle", "create", "-q", f"{tmp}/s.bundle", "HEAD", f"^{have}"], cwd=ROOT, check=True)
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{tmp}/s.bundle", f"{HOST}:r1ai-sync.bundle"], check=True, timeout=300)
        ssh(f"cd {REPO} && git pull -q --ff-only ~/r1ai-sync.bundle HEAD && rm ~/r1ai-sync.bundle", 180)
    got = ssh(f"cd {REPO} && git rev-parse HEAD").strip()
    if got != sha:
        raise SystemExit(f"M1 is at {got[:7]}, this checkout at {sha[:7]}")
    return sha


def preflight():
    """The policies whole before anything starts (a half-written file failed every run started after it)."""
    check = ("import onnxruntime as ort, g1; [ort.InferenceSession(str(p)) for p in g1.groot_policies()]; print('policies ok')")
    cmd = f"cd {REPO}/sim/household && .venv/bin/python -W ignore -c {shlex.quote(check)}"
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=600)
    if "policies ok" not in r.stdout:
        ssh("rm -rf .cache/r1ai/household/groot_wbc")
        print(ssh(cmd, 600).strip(), "(fetched again)", flush=True)


def launch(cfgs: list, parallel: int) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = f"r1ai-runs/{stamp}"
    ssh(f"mkdir -p {d}")
    ssh(f"cat > {d}/run_cfg.py", stdin=RUN)
    ssh(f"cat > {d}/cfgs.json", stdin=json.dumps(cfgs))
    drv = (DRIVER.replace("STAMP", stamp).replace("REPO", REPO).replace("LAST", str(len(cfgs) - 1))
           .replace("PARALLEL", str(parallel)))
    ssh(f"cat > {d}/driver.sh && chmod +x {d}/driver.sh", stdin=drv)
    ssh(f"nohup caffeinate -i {shlex.quote(d + '/driver.sh')} > {d}/driver.log 2>&1 < /dev/null & echo started")
    return stamp


def fetch(stamp: str) -> Path:
    out = HERE.parent / "household" / "out" / "m1" / stamp
    out.mkdir(parents=True, exist_ok=True)
    d = f"r1ai-runs/{stamp}"
    n = len(json.loads(ssh(f"cat {d}/cfgs.json")))
    (out / "cfgs.json").write_text(ssh(f"cat {d}/cfgs.json"))
    print(ssh(f"cat {d}/done.txt 2>/dev/null; test -e {d}/finished && echo FINISHED || echo running"), end="")
    for i in range(n):
        (out / f"{i}.jsonl").write_text(ssh(f"grep -E '\"type\":\"(summary|rating)\"|Traceback|Error' {d}/{i}.log || true"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfgs-file")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--fetch")
    ap.add_argument("--wait", action="store_true", help="stay until all runs are done, then fetch")
    ap.add_argument("--timeout", type=int, default=14400)
    a = ap.parse_args()
    if a.fetch:
        print(fetch(a.fetch))
        return
    if not a.cfgs_file:
        sys.exit("--cfgs-file or --fetch")
    cfgs = json.load(open(a.cfgs_file))
    print("synced", sync()[:7], flush=True)
    preflight()
    stamp = launch(cfgs, a.parallel)
    print("launched", stamp, len(cfgs), "configs", flush=True)
    if a.wait:
        t0 = time.time()
        while time.time() - t0 < a.timeout:
            time.sleep(60)
            try:
                if "yes" in ssh(f"test -e r1ai-runs/{stamp}/finished && echo yes || echo no"):
                    break
            except (SystemExit, subprocess.TimeoutExpired):      # a dropped link: the runs go on
                continue
        print(fetch(stamp))


if __name__ == "__main__":
    main()
