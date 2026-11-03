"""The feedback loop: keep every worker slot busy, rate every run, steer the next runs toward what scored best.

    .venv/bin/python autoloop.py --local 5 --host gpu4070=8 --arms duvet_cover:g1,duvet_cover:r1,pillowcase:g1

Runs go through the backend (server.py, POST /api/runs), so the web app shows each one live and keeps it for replay
(`?follow=latest` follows the newest). Per arm (task + robot) it keeps every result and samples the next run's task
parameters (each task's PARAMS: defaults and ranges) from the best so far:

  - the first run of an arm uses the defaults;
  - a quarter of the runs, and every run until 6 results exist, try a random point in the ranges (exploration);
  - the rest mutate one of the five best-scoring parameter sets (numbers: a step of 15 % of the range, half of them
    each time; choices: switched one time in seven).

The reviewer is judge.py, run by the backend on every run: the measured checks against the bars give a score 0..1
(judge.score) and pass/fail; the vision judge looks at the still frames only when the measured checks pass. Results go
to out/loop/results.jsonl, the summary the web app shows to out/loop/state.json. Before runs start on a remote host
the task code is copied there whenever it changed (scp), so a code change reaches every worker at its next run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "out" / "loop"
sys.path.insert(0, str(HERE))


def api(server: str, path: str, body: dict | None = None):
    req = urllib.request.Request(server + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def task_params(task: str) -> dict:
    try:
        import trials
        if task in trials.BASE:
            task = trials.BASE[task]
        return getattr(importlib.import_module(task), "PARAMS", {})
    except Exception:  # noqa: BLE001
        return {}


class Arm:
    def __init__(self, task: str, robot: str):
        self.task, self.robot = task, robot
        self.key = f"{task}:{robot}"
        self.space = task_params(task)
        self.results: list[dict] = []
        self.extra: list = []      # arms whose results are parents too (a full task learns from its skill trial)

    def defaults(self) -> dict:
        return {k: v[0] for k, v in self.space.items()}

    def random(self) -> dict:
        p = {}
        for k, (d, rng) in self.space.items():
            if isinstance(rng, list):
                p[k] = random.choice(rng)
            else:
                lo, hi = rng
                v = random.uniform(lo, hi)
                p[k] = int(round(v)) if isinstance(d, int) else round(v, 3)
        return p

    def mutate(self, base: dict) -> dict:
        p = dict(self.defaults(), **base)
        for k, (d, rng) in self.space.items():
            if isinstance(rng, list):
                if random.random() < 1 / 7:
                    p[k] = random.choice(rng)
            elif random.random() < 0.5:
                lo, hi = rng
                v = min(hi, max(lo, float(p[k]) + random.gauss(0, 0.15 * (hi - lo))))
                p[k] = int(round(v)) if isinstance(d, int) else round(v, 3)
        return p

    def next_params(self, code: str = "") -> dict:
        if not self.space:
            return {}
        done = [r for x in [self] + self.extra for r in x.results if r.get("score") is not None]
        same = [r for r in done if r.get("code") == code]
        if len(same) >= 3:          # parents from runs on the current code (physics and scoring change between)
            done = same
        if not self.results:
            return self.defaults()
        if len(done) < 6 or random.random() < 0.25:
            return self.random()
        top = sorted(done, key=lambda r: r["score"], reverse=True)[:5]
        return self.mutate(random.choice(top)["params"])

    def summary(self) -> dict:
        done = [r for r in self.results if r.get("score") is not None]
        best = max(done, key=lambda r: r["score"], default=None)
        fails: dict[str, int] = {}
        for r in done[-50:]:
            for f in r.get("failed") or []:
                fails[f] = fails.get(f, 0) + 1
        return {"runs": len(self.results), "passes": sum(1 for r in done if r.get("pass")),
                "falls": sum(1 for r in done if r.get("fell")), "errors": sum(1 for r in self.results if r.get("error")),
                "best_score": best and best["score"], "best_run": best and best["id"],
                "best_params": best and best["params"],
                "mean_last20": round(sum(r["score"] for r in done[-20:]) / max(1, len(done[-20:])), 4),
                "timeline": [[i, r["score"]] for i, r in enumerate(done)][-300:],
                "failed_last50": fails}


def cpu_busy() -> float:
    """This machine's CPU use, 0..1: the sum of every process's %CPU over the cores (ps)."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "%cpu="], capture_output=True, text=True, timeout=10).stdout
        return sum(float(x) for x in out.split()) / (100.0 * (os.cpu_count() or 8))
    except Exception:  # noqa: BLE001
        return 0.0


def code_hash(skip=("autoloop.py", "server.py", "refs.py", "drive.py", "simready.py")) -> str:
    h = hashlib.sha1()
    for p in sorted(HERE.glob("*.py")):
        if p.name not in skip:
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def sync(host: dict, name: str, state: dict):
    """Copy the task code to a remote host when it changed since the last copy."""
    hc = code_hash()
    if state.get(name) == hc:
        return
    files = [str(p) for p in sorted(HERE.glob("*.py"))]
    r = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", *files, f"{host['ssh']}:{host['dir']}/"],
                       capture_output=True, text=True, timeout=300)
    if r.returncode == 0:
        state[name] = hc
        print(f"synced code to {name}", flush=True)
    else:
        print(f"sync to {name} failed: {r.stderr[-300:]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8790")
    ap.add_argument("--local", type=int, default=4, help="worker slots on this machine")
    ap.add_argument("--host", action="append", default=[], help="remote slots, name=N (out/hosts.json)")
    ap.add_argument("--arms", default="duvet_cover:g1,duvet_cover:r1")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--solver-iters", type=int, default=30)
    ap.add_argument("--max-runs", type=int, default=100000)
    ap.add_argument("--max-cpu", type=float, default=0.8,
                    help="no new local run while this machine's CPU is busier than this share (0..1)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    hosts_cfg = json.loads((HERE / "out" / "hosts.json").read_text()) if (HERE / "out" / "hosts.json").exists() else {}
    slots = {"local": a.local}
    for h in a.host:
        name, _, n = h.partition("=")
        slots[name] = int(n or 1)
    by_key: dict[str, Arm] = {}
    rotation = []                     # an arm listed twice gets twice the runs
    for x in a.arms.split(","):
        if x not in by_key:
            by_key[x] = Arm(*x.split(":"))
        rotation.append(by_key[x])
    arms = list(by_key.values())
    try:
        import trials
        for trial, full in trials.BASE.items():
            for arm in arms:
                if arm.task == full and f"{trial}:{arm.robot}" in by_key:
                    arm.extra.append(by_key[f"{trial}:{arm.robot}"])
    except Exception as e:  # noqa: BLE001
        print(f"no trial families: {e}", flush=True)
    # resume: results of earlier loops count for the same arms
    res_path = OUT / "results.jsonl"
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("arm") in by_key:
                by_key[r["arm"]].results.append(r)
    running: dict[str, dict] = {}        # run id -> {host, arm, params, started}
    try:     # a restarted loop adopts the runs the backend still has going (and those it finished meanwhile)
        seen = {r["id"] for arm in arms for r in arm.results}
        for info in api(a.server, "/api/runs"):
            s = info.get("settings", {})
            key = f"{s.get('task')}:{s.get('robot')}"
            if key in by_key and info["id"] not in seen and s.get("params") is not None and s.get("start") == "room" \
                    and info["started"] > time.time() - 7200:
                running[info["id"]] = {"host": s.get("host", "local"), "arm": key, "params": s.get("params") or {},
                                       "started": info["started"]}
        print(f"adopted {len(running)} runs", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"could not adopt runs: {e}", flush=True)
    synced: dict[str, str] = {}
    host_errors = {h: 0 for h in slots}
    host_down = {h: h != "local" for h in slots}   # one probe run at a time until one succeeds (remote: checked first)
    paused_until = {h: 0.0 for h in slots}
    started_total = 0
    t0 = time.time()
    turn = 0
    while True:
        # collect finished runs
        for rid, job in list(running.items()):
            try:
                info = api(a.server, f"/api/runs/{rid}")
            except Exception:  # noqa: BLE001 - the server may be restarting
                continue
            if info.get("running"):
                if time.time() - job["started"] > 900:           # stuck or far too slow: stop it
                    try:
                        api(a.server, f"/api/runs/{rid}/stop", {})
                    except Exception:  # noqa: BLE001
                        pass
                continue
            arm = by_key[job["arm"]]
            r = {"id": rid, "arm": arm.key, "host": job["host"], "params": job["params"], "code": job.get("code", ""),
                 "score": info.get("score"),
                 "pass": info.get("pass"), "failed": info.get("failed"), "fell": info.get("fell"),
                 "error": info.get("error") if info.get("score") is None else "",
                 "wall": round(time.time() - job["started"], 1), "sim_seconds": info.get("sim_seconds"),
                 "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            arm.results.append(r)
            with open(res_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            del running[rid]
            if r["error"]:
                host_errors[job["host"]] += 1
                if "connect to host" in r["error"] or "Connection reset" in r["error"] or "Broken pipe" in r["error"]:
                    host_down[job["host"]] = True
                if host_errors[job["host"]] >= 4:
                    paused_until[job["host"]] = time.time() + 300
                    host_errors[job["host"]] = 0
                    print(f"{job['host']}: 4 errors in a row, pausing 5 min ({r['error'][:200]})", flush=True)
            else:
                host_errors[job["host"]] = 0
                host_down[job["host"]] = False
            print(f"done {rid} on {job['host']}: score {r['score']} pass {r['pass']} {r['error'][:120]}", flush=True)
        # fill free slots
        for host, n in slots.items():
            if time.time() < paused_until[host]:
                continue
            burst = 0
            # at most 3 new ssh connections per tick: 16 at once tripped sshd's MaxStartups (connection reset)
            cap = 1 if host_down[host] else n
            while sum(1 for j in running.values() if j["host"] == host) < cap and started_total < a.max_runs \
                    and (host == "local" or burst < 3):
                burst += 1
                if host == "local" and cpu_busy() > a.max_cpu:
                    # keep this laptop under about 95 % CPU (the user's limit): no new local run while the CPU is
                    # busier than max_cpu (the load average is no use on macOS: 220 on 10 cores with the ssh pipes)
                    break
                if host != "local":
                    if host_down[host]:
                        # a quick check first: a sync to a host that does not answer blocked the whole loop (and
                        # the local slots with it) for up to 5 minutes every probe
                        ok = subprocess.run(["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes",
                                             "-o", "ControlMaster=no", "-o", "ControlPath=none",
                                             hosts_cfg[host]["ssh"], "echo ok"], capture_output=True, timeout=20)
                        if ok.returncode != 0:
                            paused_until[host] = time.time() + 300
                            break
                    sync(hosts_cfg[host], host, synced)
                arm = rotation[turn % len(rotation)]
                turn += 1
                code = code_hash()
                params = arm.next_params(code)
                settings = {"task": arm.task, "robot": arm.robot, "host": host, "fps": a.fps, "start": "room",
                            "judge": "pass", "solver_iters": a.solver_iters, "params": params}
                try:
                    info = api(a.server, "/api/runs", settings)
                except Exception as e:  # noqa: BLE001
                    print(f"could not start a run on {host}: {e}", flush=True)
                    paused_until[host] = time.time() + 30
                    break
                running[info["id"]] = {"host": host, "arm": arm.key, "params": params, "started": time.time(),
                                       "code": code}
                started_total += 1
        # state for the web app
        state = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                                                                          time.localtime(t0)),
                 "slots": slots, "running": [{"id": k, **{x: v[x] for x in ("host", "arm", "params")}}
                                             for k, v in running.items()],
                 "total": sum(len(arm.results) for arm in arms),
                 "by_host": {h: sum(1 for arm in arms for r in arm.results if r["host"] == h) for h in slots},
                 "paused": {h: round(paused_until[h] - time.time()) for h in slots if paused_until[h] > time.time()},
                 "arms": {arm.key: arm.summary() for arm in arms},
                 "recent": [r for arm in arms for r in arm.results][-0:][-40:]}
        state["recent"] = sorted(state["recent"], key=lambda r: r["at"])[-40:]
        tmp = OUT / "state.json.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(OUT / "state.json")
        time.sleep(5)


if __name__ == "__main__":
    main()
