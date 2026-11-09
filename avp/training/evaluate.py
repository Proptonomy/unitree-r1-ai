"""A trained policy in the simulation, scored by the same check on seeds it never saw, beside the scripted player and the do-nothing baseline. Simulation only.

    sim/household/.venv/bin/python avp/training/evaluate.py --policies <dir with <task>.pt> --seeds 9000:9050 --out <dir> [--workers 8] [--video-best <dir>]

The policy runs at 10 Hz: state in, action out through PolicyInput into G1Mirror.step, the very path a person's poses take after Mapper and Walker. Between its updates the action is held.
A baseline that passes means the check is broken. `replay` plays one recorded action sequence blind, whatever the state: if that passes as often as the policy, the policy isn't reacting to anything.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("R1AI_G1_POLICY", "groot")


class PolicyDriver:
    """Plugs into play.Attempt: next_input() runs the policy when due and returns what G1Mirror.step needs."""
    source = "policy"
    wait_for_time = True

    def __init__(self, mirror, policy, seed: int = 0):
        import observe as O
        import scene as Sc
        self.O = O
        self.m = mirror
        self.obs = O.Observer(mirror.m, mirror.task, mirror.home)
        self.pi = Sc.PolicyInput(mirror)
        self.policy = policy
        self.policy.reset()
        self.ticks = 0
        self.done = False
        self.events = []
        from scene import SIDES as S2
        g = mirror.map.g
        self.pi.set({s: Sc.rest_wrist(s, g) for s in S2}, {s: 0.0 for s in S2}, 0.0, [0, 0, 0])

    def next_input(self):
        if self.ticks % self.O.EVERY == 0:
            s = self.obs.state(self.m.d, self.m.hands.holding, self.m.t, self.pi.closed)
            a = self.policy.act(s)
            wrists, closed, crouch, cmd = self.O.targets_from_action(a)
            for side in closed:         # a pinch is on or off: a net's 0.55 would never close the hand, which reads anything under 0.7 as open
                closed[side] = 1.0 if closed[side] > 0.5 else 0.0
            cmd = cmd.copy()
            if float(abs(cmd).max()) < 0.04:       # the demonstrations stand still at exactly zero; a net's near-zero is standing too
                cmd[:] = 0.0
            self.pi.set(wrists, closed, crouch, cmd)
        self.ticks += 1
        return self.pi.HEAD, self.pi.NO_HANDS


class TakeoverDriver:
    """A policy for a while, then the scripted player from wherever it got to. What the player does from there are demonstrations in the states the policy really reaches (DAgger's idea, by takeover: labels
    only after the switch, and it has to finish the task to count)."""
    source = None

    def __init__(self, mirror, policy, seed: int, switch_s: float, dart: float = 0.0):
        self.m = mirror
        self.policy_driver = PolicyDriver(mirror, policy, seed)
        self.seed, self.dart = seed, dart
        self.switch_s = switch_s
        self.player = None
        self.done = False
        self.events = []

    def next_input(self):
        import scripted as B
        if self.m.t < self.switch_s:
            return self.policy_driver.next_input()
        if self.player is None:
            self.policy_driver.pi.detach()
            self.player = B.Takeover(self.m, self.seed, dart=self.dart)
            self.events = self.player.events
            self.player.note("takeover", self.m.t)
        out = self.player.next_input()
        self.done = self.player.done
        return out


class ReplayDriver:
    """One demonstration's actions, blind."""
    source = "policy"
    wait_for_time = True

    def __init__(self, mirror, actions, seed: int = 0):
        import observe as O
        import scene as Sc
        self.O = O
        self.m = mirror
        self.pi = Sc.PolicyInput(mirror)
        self.actions = actions
        self.ticks = 0
        self.done = False

    def next_input(self):
        if self.ticks % self.O.EVERY == 0:
            i = min(self.ticks // self.O.EVERY, len(self.actions) - 1)
            wrists, closed, crouch, cmd = self.O.targets_from_action(self.actions[i])
            self.pi.set(wrists, closed, crouch, cmd)
        self.ticks += 1
        return self.pi.HEAD, self.pi.NO_HANDS


_cached_policy = {}


def _one(job: dict) -> dict:
    import numpy as np
    import play as PL
    import scripted as B
    import tasks as T
    import train_bc as TB
    task = T.synthetic_by_id()[job["task"]]
    who, seed = job["who"], job["seed"]
    try:
        if who == "policy":
            key = job["policy"]
            if key not in _cached_policy:
                _cached_policy[key] = TB.Policy(key)
            pol = _cached_policy[key]
            res = PL.Attempt(task, seed, lambda m, s: PolicyDriver(m, pol, s), "policy", Path(job["record"]) if job.get("record") else None, video=job.get("video"), start_noise=job.get("start_noise", 1.0)).run()
        elif who == "takeover":
            key = job["policy"]
            if key not in _cached_policy:
                _cached_policy[key] = TB.Policy(key)
            pol = _cached_policy[key]
            frac = float(np.random.default_rng(seed + 77).uniform(0.02, job.get("max_frac", 0.7)))
            sw = frac * float(job.get("typical_s") or task["seconds"])
            res = PL.Attempt(task, seed, lambda m, s: TakeoverDriver(m, pol, s, sw, dart=job.get("dart", 0.3)), "scripted", Path(job["record"]) if job.get("record") else None, note={"takeover_s": sw}).run()
        elif who == "scripted":
            res = PL.Attempt(task, seed, PL.scripted_driver(), "scripted", video=job.get("video"), start_noise=job.get("start_noise", 1.0)).run()
        elif who == "noone":
            res = PL.Attempt(task, seed, lambda m, s: B.NoOne(m, s), "noone", grace=task["seconds"]).run()
        elif who == "replay":
            import export as E
            if job["data"] not in _cached_policy:
                _cached_policy[job["data"]] = E.load_dataset(Path(job["data"]))["episodes"]
            eps = _cached_policy[job["data"]]
            pick = eps[seed % len(eps)]
            res = PL.Attempt(task, seed, lambda m, s: ReplayDriver(m, pick[1], s), "replay").run()
        else:
            raise ValueError(who)
        return res
    except Exception as e:  # noqa: BLE001
        return {"task": job["task"], "seed": seed, "who": who, "success": False, "reason": f"error: {type(e).__name__}: {e}"[:300], "counted": 0, "total": 0}
    finally:
        np.set_printoptions()


def table(rows: list[dict]) -> str:
    out = {}
    for r in rows:
        k = (r["task"], r["who"])
        t = out.setdefault(k, {"n": 0, "ok": 0, "fell": 0, "reasons": {}, "seconds": [], "counted": []})
        t["n"] += 1
        t["ok"] += bool(r["success"])
        t["fell"] += bool(r.get("fell"))
        t["reasons"][r["reason"]] = t["reasons"].get(r["reason"], 0) + 1
        if r["success"]:
            t["seconds"].append(r["seconds"])
        if r.get("total"):
            t["counted"].append(r["counted"] / r["total"])
    lines = [f"{'task':20s} {'who':9s} {'passed':>9s} {'rate':>7s} {'fell':>5s} {'s (pass)':>8s} {'counted':>8s}  reasons"]
    for (task, who), t in sorted(out.items()):
        s = sum(t["seconds"]) / len(t["seconds"]) if t["seconds"] else 0
        c = sum(t["counted"]) / len(t["counted"]) if t["counted"] else 0
        lines.append(f'{task:20s} {who:9s} {t["ok"]:4d}/{t["n"]:<4d} {100 * t["ok"] / t["n"]:6.1f}% {t["fell"]:5d} {s:8.1f} {c:8.2f}  {t["reasons"]}')
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", help="folder of <task>.pt")
    ap.add_argument("--data", help="dataset root, for the replay baseline")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seeds", default="9000:9030")
    ap.add_argument("--who", default="policy,scripted,noone")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dart", type=float, default=0.3)
    ap.add_argument("--start-noise", type=float, default=1.0, help="how wide the starts are, against what the demonstrations had (1)")
    ap.add_argument("--record", help="takeover: keep the recordings here")
    a = ap.parse_args()
    import collect as C
    import tasks as T
    ids = sorted(T.synthetic_by_id()) if a.tasks == "all" else a.tasks.split(",")
    seeds = C.parse_seeds(a.seeds)
    jobs = []
    for t in ids:
        for who in a.who.split(","):
            if who in ("policy", "takeover"):
                p = Path(a.policies).expanduser() / f"{t}.pt"
                if not p.exists():
                    print("no policy for", t)
                    continue
                jobs += [{"task": t, "seed": s, "who": who, "policy": str(p), "dart": a.dart, "record": a.record} for s in seeds]
            elif who == "replay":
                jobs += [{"task": t, "seed": s, "who": who, "data": str(Path(a.data).expanduser() / t)} for s in seeds]
            else:
                jobs += [{"task": t, "seed": s, "who": who} for s in seeds]
    for j in jobs:
        j["start_noise"] = a.start_noise
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, maxtasksperchild=20) as pool, open(out / "results.jsonl", "a") as f:
        for r in pool.imap_unordered(_one, jobs, chunksize=1):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if len(rows) % max(1, len(jobs) // 10) == 0:
                print(f"{len(rows)}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)
    print(table(rows))
    (out / "summary.txt").write_text(table(rows) + "\n")


if __name__ == "__main__":
    main()
