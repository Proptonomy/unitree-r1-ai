"""The loop in one command: play, record, validate, export, train, evaluate, learn from where the policy went wrong, evaluate again. Simulation only: nothing here commands a robot.

    sim/household/.venv/bin/python avp/training/run_loop.py --name r1 [--tasks all] [--demos 300] [--heldout 50] [--workers 8] [--train-on pc] [--rounds 2] [--from-step train]

Everything goes under ~/.cache/r1ai/avp_training/<name>/ and nothing in it goes in git. Runs from a copy of the committed code, so that editing or another agent's commit can't change it half way.
Seeds: demonstrations 0.., takeovers 20000.. per round; evaluation 9000.. never touch training: export refuses them.
Only generic synthetic scenes and numbers go to the PC, never a world from a real plan.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = ROOT / "sim/household/.venv/bin/python"
CACHE = Path.home() / ".cache/r1ai/avp_training"
PC = "gpu4070"
PC_PY = "C:/r1ai/repo/sim/household/.venv/Scripts/python.exe"
PC_DIR = "C:/r1ai/avp_training"
HELDOUT_FROM = 9000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def snapshot() -> Path:
    """The committed code, in a folder of its own."""
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    s = CACHE / "snap" / sha
    if not (s / "avp/training/run_loop.py").exists():
        s.mkdir(parents=True, exist_ok=True)
        tar = subprocess.Popen(["git", "archive", "HEAD", "avp/training", "avp/mac", "sim/household", "sim/teleop"], cwd=ROOT, stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(s)], stdin=tar.stdout, check=True)
        tar.wait()
    return s


def run(snap: Path, script: str, *args, threads: int = 1, nice: int = 10, logfile: Path | None = None):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "R1AI_G1_POLICY": "groot", "PYTHONWARNINGS": "ignore"}
    cmd = ["nice", "-n", str(nice), str(PY), "-W", "ignore", script, *map(str, args)]
    log("run", script, *map(str, args))
    with (open(logfile, "a") if logfile else subprocess.DEVNULL) as f:
        r = subprocess.run(cmd, cwd=snap / "avp/training", env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"{script} failed ({r.returncode}), see {logfile}")


def ssh(cmd: str, timeout: int = 3600) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", PC, cmd], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"ssh {cmd[:80]}: {r.stderr.strip()[:400]}")
    return r.stdout


def train_on_pc(snap: Path, data_root: Path, policies: Path, tasks: list[str], epochs: int, logfile: Path):
    """Each task's numbers to the PC, in its own folder, at low priority, on its GPU; the weights back. A dropped link costs the task it was on: it falls back to here."""
    tag = data_root.parent.name + "_" + data_root.name
    remote = f"{PC_DIR}/{tag}"
    free = ssh("(Get-PSDrive C).Free")
    if int(free.strip()) < 2_000_000_000:
        raise RuntimeError(f"the PC has only {int(free) // 10**6} MB free: not writing to it")
    ssh(f"New-Item -ItemType Directory -Force -Path {remote} | Out-Null")
    subprocess.run(["scp", "-q", str(snap / "avp/training/train_bc.py"), f"{PC}:{remote}/train_bc.py"], check=True, timeout=120)
    sys.path.insert(0, str(snap / "avp/training"))
    packer = f"import sys;sys.path.insert(0,'.');import train_bc as T;from pathlib import Path;[T.pack_npz(Path(a),Path(b)) for a,b in zip(sys.argv[1::2],sys.argv[2::2])]"
    pairs = []
    for t in tasks:
        pairs += [str(data_root / t), str(data_root / f"{t}.npz")]
    subprocess.run([str(PY), "-c", packer, *pairs], cwd=snap / "avp/training", check=True)
    for t in tasks:
        subprocess.run(["scp", "-q", str(data_root / f"{t}.npz"), f"{PC}:{remote}/{t}.npz"], check=True, timeout=600)
        ps = (f"$p = Start-Process -FilePath {PC_PY} -ArgumentList '{remote}/train_bc.py','--data','{remote}/{t}.npz','--out','{remote}/{t}.pt','--epochs','{epochs}','--batch','1024','--device','cuda' "
              f"-NoNewWindow -PassThru -RedirectStandardOutput {remote}/{t}.log -RedirectStandardError {remote}/{t}.err -WorkingDirectory {remote}; $p.PriorityClass = 'BelowNormal'; $p.WaitForExit(); $p.ExitCode")
        out = ssh(ps, timeout=3000)
        code = out.strip().splitlines()[-1] if out.strip() else "?"
        subprocess.run(["scp", "-q", f"{PC}:{remote}/{t}.log", str(policies / f"{t}.pc.log")], timeout=120)
        r = subprocess.run(["scp", "-q", f"{PC}:{remote}/{t}.pt", str(policies / f"{t}.pt")], timeout=600)
        if r.returncode:
            raise RuntimeError(f"no weights back for {t} (exit {code})")
        log("trained on the PC:", t, "exit", code)
    ssh(f"Remove-Item -Recurse -Force {remote}/*.npz")


def train(snap: Path, data_root: Path, policies: Path, tasks: list[str], epochs: int, where: str, logfile: Path):
    policies.mkdir(parents=True, exist_ok=True)
    if where == "pc":
        try:
            train_on_pc(snap, data_root, policies, tasks, epochs, logfile)
            return
        except (RuntimeError, subprocess.SubprocessError, OSError) as e:
            log("the PC didn't do it:", e, "- training here")
    for t in tasks:
        run(snap, "train_bc.py", "--data", data_root / t, "--out", policies / f"{t}.pt", "--epochs", epochs, "--device", "cpu", threads=6, nice=5, logfile=logfile)


def export(snap: Path, roots: list[Path], out: Path, tasks: list[str], logfile: Path):
    run(snap, "export.py", *roots, "--out", out, "--tasks", ",".join(tasks), logfile=logfile)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--demos", type=int, default=300, help="scripted attempts per task; only passes become data")
    ap.add_argument("--heldout", type=int, default=50, help="evaluation seeds per task")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--train-on", default="pc", choices=["pc", "local"])
    ap.add_argument("--rounds", type=int, default=2, help="rounds of takeover after the first training")
    ap.add_argument("--takeovers", type=int, default=200, help="takeover attempts per task per round")
    ap.add_argument("--dart", type=float, default=0.5)
    ap.add_argument("--from-step", default="collect", choices=["collect", "train", "eval"])
    a = ap.parse_args()
    home = CACHE / a.name
    home.mkdir(parents=True, exist_ok=True)
    logfile = home / "loop.log"
    snap = snapshot()
    (home / "code.txt").write_text(str(snap) + "\n")
    ids = sorted(json.loads(subprocess.run([str(PY), "-c", "import sys,json;sys.path.insert(0,'.');import tasks;print(json.dumps(list(tasks.synthetic_by_id())))"], cwd=snap / "avp/training", capture_output=True, text=True, check=True).stdout)) if a.tasks == "all" else a.tasks.split(",")
    heldout = f"{HELDOUT_FROM}:{HELDOUT_FROM + a.heldout}"
    roots = [home / "demos/recordings"]
    if a.from_step == "collect":
        run(snap, "collect.py", "--tasks", ",".join(ids), "--seeds", f"0:{a.demos}", "--who", "scripted", "--dart", a.dart, "--workers", a.workers, "--record", "--out", home / "demos", logfile=logfile)
        run(snap, "recording.py", "validate", home / "demos/recordings", logfile=logfile)
    if a.from_step in ("collect", "train"):
        export(snap, roots, home / "ds0", ids, logfile)
        train(snap, home / "ds0", home / "pol0", ids, a.epochs, a.train_on, logfile)
    run(snap, "evaluate.py", "--policies", home / "pol0", "--data", home / "ds0", "--tasks", ",".join(ids), "--seeds", heldout, "--who", "policy,scripted,noone,replay", "--workers", a.workers, "--out", home / "eval0", logfile=logfile)
    log((home / "eval0/summary.txt").read_text())
    for r in range(1, a.rounds + 1):
        out = home / f"takeover{r}"
        seeds = f"{20000 + (r - 1) * 1000}:{20000 + (r - 1) * 1000 + a.takeovers}"
        run(snap, "evaluate.py", "--policies", home / f"pol{r - 1}", "--tasks", ",".join(ids), "--seeds", seeds, "--who", "takeover", "--workers", a.workers, "--dart", a.dart, "--record", out / "recordings", "--out", out, logfile=logfile)
        roots.append(out / "recordings")
        export(snap, roots, home / f"ds{r}", ids, logfile)
        train(snap, home / f"ds{r}", home / f"pol{r}", ids, a.epochs, a.train_on, logfile)
        run(snap, "evaluate.py", "--policies", home / f"pol{r}", "--tasks", ",".join(ids), "--seeds", heldout, "--who", "policy", "--workers", a.workers, "--out", home / f"eval{r}", logfile=logfile)
        log((home / f"eval{r}/summary.txt").read_text())
    log("done:", home)


if __name__ == "__main__":
    main()
    base64  # noqa: B018
