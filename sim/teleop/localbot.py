"""Run a bot.py strategy in this process against the scene itself (no game server, no page): for developing a strategy
with the state at hand after every step, or on a machine without the demo server.

    sim/household/.venv/bin/python sim/teleop/localbot.py --task case_on --strategy case_on_strokes [--set k=v ...]
        [--threads 2] [--watch]

--watch prints, after every line the bot says, where the case's opening layers and the pillow are. The episode is
not recorded (use the server for data).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

import bot as B
import scene as S
import bags


class LocalBot(B.Bot):
    def __init__(self, task: str, threads: int = 2, watch: bool = False, record: str | None = None):
        super().__init__("local://", "localbot")
        self.rows, self.record, self.seed = [], record, 0
        self.sc = S.make_scene(task, threads=threads)
        self.task, self.watch = task, watch
        self.bodies = ["pillow1"] if "pillow1" in [self.sc.m.body(i).name for i in range(self.sc.m.nbody)] else []
        self.action = None
        self.demo = None
        self.direct = None

    def _frame(self):
        sc = self.sc
        b = []
        if self.bodies:
            i = sc.m.body("pillow1").id
            b = list(sc.d.xpos[i]) + list(sc.d.xquat[i])
        self.frame = {"t": sc.t, "f": {c: sc.cloth(c).ravel().tolist() for c in sc.cloths}, "b": b,
                      "wrists": sc.wrists(), "hands": sc.hand_state(), "score": sc.score(), "acks": {},
                      **({"stance": sc.stance().tolist(), "stance_dy": float(sc.stance_dy),
                         "stance_dx": float(sc.stance_dx)} if hasattr(sc, "stance_dy") else {})}

    async def reset(self, task: str):
        self.sc.reset(task, self.seed)
        self.status = {"id": f"local-{task}", "task": task, "running": False}
        self._frame()
        self.sync()
        for s in S.HANDS:
            self.tgt[s].update(grip=0, mode="auto", yaw=np.pi / 2, roll=0.0, pitch=0.0)

    async def tick(self):
        if self.direct is not None:                     # a learned policy's command: wrist poses, grips, steps
            a = np.asarray(self.direct, float)
            hands = {}
            for k, s in enumerate(S.HANDS):
                o = 8 * k
                q = a[o + 3:o + 7] / (np.linalg.norm(a[o + 3:o + 7]) or 1.0)
                mode = "auto"
                if len(a) >= 24:                        # a policy that also chooses the grip's mode (demo_rec)
                    import demo_rec
                    mode = demo_rec.GRIP_MODES[int(np.argmax(a[18 + 3 * k:21 + 3 * k]))]
                hands[s] = {"pos": [float(v) for v in a[o:o + 3]], "quat": [float(v) for v in q],
                            "grip": int(a[o + 7] > 0.5), "mode": mode}
            self.robot_dy, self.robot_dx = float(a[16]), float(a[17])
            robot = {"dy": self.robot_dy, "dx": self.robot_dx}
            applied = self.sc.tick({**hands, "robot": robot})
            self._frame()
            if self.demo is not None:
                self.demo.record(hands, robot)
            if self.record:
                self.rows.append({"k": self.sc.k, "t": round(self.sc.t, 4), "action": hands, "wrist": applied,
                                  "score": self.frame["score"], **self.sc.obs()})
            return
        hands = {}
        for s in S.HANDS:
            t = self.tgt[s]
            q = B.hand_quat(s, t["yaw"], t["roll"], t.get("pitch", 0.0))
            wrist = np.asarray(t["grasp"]) - B.rotate(q, B.dex5.GRASP[s])
            hands[s] = {"pos": [float(v) for v in wrist], "quat": [float(v) for v in q], "grip": t["grip"], "mode": t["mode"]}
        robot = {"dy": self.robot_dy, "dx": self.robot_dx}
        applied = self.sc.tick({**hands, "robot": robot})
        self._frame()
        if self.demo is not None:
            self.demo.record(hands, robot, getattr(self, "skill", ""))
        if self.record:
            self.rows.append({"k": self.sc.k, "t": round(self.sc.t, 4), "action": hands, "wrist": applied,
                              "score": self.frame["score"], **self.sc.obs()})

    def say(self, *a):
        super().say(*a)
        if self.watch:
            print("      " + state(self.sc), flush=True)


_, _, TOP, BOT = bags.bag_points((1.0, 1.0), S.CASE_SPEC.case_count, 0.01)
OT = [int(TOP[i, 0]) for i in range(S.CASE_SPEC.case_count[0])]
OB = [int(BOT[i, 0]) for i in range(S.CASE_SPEC.case_count[0])]


def state(sc) -> str:
    out = []
    if "pillow1" in [sc.m.body(i).name for i in range(sc.m.nbody)]:
        b = sc.m.body("pillow1").id
        out.append(f"pillow {np.round(sc.d.xpos[b], 3).tolist()}")
    for c in sc.cloths:
        C = sc.cloth(c)
        out.append(f"{c}: opening top z {np.median(C[OT, 2]):.3f} y {np.median(C[OT, 1]):.3f} | bottom z "
                   f"{np.median(C[OB, 2]):.3f} y {np.median(C[OB, 1]):.3f} | closed y {C[bags.closed_end(S.CASE_SPEC.case_count), 1].mean():.3f}")
    return " ; ".join(out)


def demo_rec_new(b):
    import demo_rec
    return demo_rec.DemoRecorder(b.sc)


async def run_policy(b: LocalBot, path: str, limit: float, execute: int = 5) -> bool:
    """The learned policy in the loop: every `execute` samples (0.5 s) it sees the head camera and the robot's state,
    predicts the next second of commands, and the first half is carried out (3 physics ticks each). Stops at success
    (held 2 s) or at `limit` seconds."""
    import demo_rec
    import policy_bc
    rec = b.demo or demo_rec.DemoRecorder(b.sc)
    runner = policy_bc.Runner(path, rec, {"state_names": demo_rec.state_names(),
                                          "stance0": [float(v) for v in b.sc.stance0()]})
    ok_since = None
    while b.sc.t < limit:
        for a in runner.chunk()[:execute]:
            for _ in range(demo_rec.DEMO_EVERY):
                b.direct = a
                await b.tick()
        ok = bool(b.sc.score().get("success"))
        ok_since = (ok_since or b.sc.t) if ok else None
        if ok_since is not None and b.sc.t - ok_since >= 2.0:
            break
    b.direct = None
    b.say("policy done:", "SUCCESS" if b.sc.score().get("success") else "not yet")
    return bool(b.sc.score().get("success"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--strategy")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None, help="the start seed: the room it draws (scene.WORLD: the robot's"
                    " stance, the pillow and cases, mass, friction); 0: as prepared; default: a new random one")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--policy", help="drive the robot with this trained policy (policy_bc.py) instead of a script")
    ap.add_argument("--limit", type=float, default=60.0, help="with --policy: seconds of simulated time")
    ap.add_argument("--takeover", action="store_true", help="with --policy: DAgger. The policy acts for a random 4-14 s,"
                    " then the scripted strategy takes over from wherever it left things; --demo then records only the"
                    " expert's part (corrections from the states the policy reaches)")
    ap.add_argument("--demo", help="save the episode as a demonstration (demo_rec.py: head camera, state, action) in"
                    " this folder, as s<seed>.npz")
    ap.add_argument("--record", help="write the episode here (episode.jsonl + meta.json) for render_episode.py")
    a = ap.parse_args()
    strat = a.strategy or a.task
    for kv in a.set:
        k, v = kv.split("=")
        B._settings(strat)[k] = float(v)

    async def run():
        b = LocalBot(a.task, a.threads, a.watch, a.record)
        b.seed = S.fresh_seed() if a.seed is None else a.seed
        await b.reset(a.task)
        if a.demo:
            import demo_rec
            b.demo = demo_rec.DemoRecorder(b.sc)
        print(f"seed {b.seed}: world {getattr(b.sc, 'world', {})}", flush=True)
        t0 = time.time()
        b.say(f"local episode: {a.task} ({strat})")
        if a.policy and a.takeover:
            demo, b.demo = b.demo, None
            hand_over = float(np.random.default_rng(b.seed + 7).uniform(4.0, 14.0))
            ok = await run_policy(b, a.policy, hand_over)
            if not ok:
                b.say(f"takeover at {b.sc.t:.1f} s: the script finishes from here")
                b.sync()
                for s_ in S.HANDS:
                    b.tgt[s_].update(grip=0, mode="auto", yaw=np.pi / 2, roll=0.0, pitch=0.0)
                b.demo = demo_rec_new(b) if demo is not None else None
                ok = await B.STRATEGIES[strat](b)
            else:
                b.demo = None                           # nothing to learn: the policy did it alone
        elif a.policy:
            ok = await run_policy(b, a.policy, a.limit)
        else:
            ok = await B.STRATEGIES[strat](b)
        if b.demo is not None and b.demo.images:
            out = Path(a.demo) / f"s{b.seed}.npz"
            b.demo.save(out, {"task": a.task, "strategy": strat, "seed": b.seed, "world": getattr(b.sc, "world", None),
                              "pillow": os.environ.get("R1AI_PILLOW", "foam"), "success": bool(ok),
                              "score": b.sc.score()})
            print("demo", out, len(b.demo.images), "samples")
        print(f"{'SUCCESS' if ok else 'not yet'}: {b.sc.t:.1f} s simulated in {time.time() - t0:.0f} s, score {b.sc.score()}")
        if a.record:
            d = Path(a.record)
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "episode.jsonl", "w") as f:
                for r in b.rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            (d / "meta.json").write_text(json.dumps({"episode_id": d.name, "task": a.task, "seed": b.seed, "strategy": strat,
                                                     "world": getattr(b.sc, "world", None),
                                                     "pillow": os.environ.get("R1AI_PILLOW", "foam"),
                                                     "settings": dict(B._settings(strat)), "events": b.events}, indent=1))
            print("recorded", d)
    asyncio.run(run())


if __name__ == "__main__":
    main()
