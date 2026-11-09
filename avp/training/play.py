"""One attempt at a task: a driver sends poses or a policy's numbers, physics answers, the check scores it, the recorder keeps it. Simulation only.

    sim/household/.venv/bin/python avp/training/play.py <task> [--seed 0] [--out dir] [--video x.mp4] [--who scripted|noone]
    sim/household/.venv/bin/python avp/training/play.py <task> --replay <folder of tracks.avp>      # real human motion through the same path
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import recording as R  # noqa: E402
import scene as Sc  # noqa: E402
import scripted as B  # noqa: E402
import tasks as T  # noqa: E402

CACHE = Path.home() / ".cache/r1ai/avp_training"


def peek(mirror) -> dict:
    d, r = mirror.d, mirror.r
    base = d.qpos[r.root_q:r.root_q + 3]
    return {"t": round(mirror.t, 2), "base": [round(float(v), 3) for v in base], "yaw": round(r.yaw(d), 3), "holding": dict(mirror.hands.holding), "tilt": round(mirror.max_tilt, 1)}


class Attempt:
    """Runs one attempt until the check has held, or the task's time is up, or the robot falls."""

    def __init__(self, task: dict, seed: int, driver_factory, who: str, out: Path | None = None, video: str | None = None, verbose: bool = False, start_noise: float = 1.0, grace: float = 4.0, note: dict | None = None):
        self.seed = seed
        self.mirror = Sc.TaskMirror(task, seed, video=video, start_noise=start_noise)
        self.task = task = self.mirror.task     # with its target where this seed moved it
        if video:
            cam = self.mirror.cam
            cam.distance, cam.elevation, cam.azimuth = 2.0, -28, np.degrees(self.mirror.home[2]) + 28
        self.driver = driver_factory(self.mirror, seed)
        self.who = who
        self.state = T.MjState(self.mirror.m, self.mirror.d, self.mirror.hands.is_held)
        self.rec = R.Recorder(self.mirror, out, who, source=getattr(self.driver, "source", None) if isinstance(getattr(self.driver, "source", None), int) else None) if out else None
        self.verbose = verbose
        self.grace = grace
        self.note = note or {}
        self.start_noise = start_noise

    def run(self) -> dict:
        m, task = self.mirror, self.task
        wall = time.perf_counter()
        t0 = m.t
        held_for = 0.0
        done_at = None
        counted = last = T.check(task["success"], self.state)
        ok = False
        best = last["counted"]
        reason = "time"
        next_print = 0.0
        ticks = 0
        while m.t - t0 < task["seconds"]:
            head, hands = self.driver.next_input()
            if m.writer:        # the video keeps the robot in frame
                base, _ = m.base()
                m.cam.lookat[:] = (base[0], base[1], 0.85)
            m.step(head, hands)
            ticks += 1
            if self.rec:
                is_policy = getattr(self.driver, "source", None) == "policy"
                self.rec.tick(None if is_policy else head, None if is_policy else hands)
            last = T.check(task["success"], self.state)
            best = max(best, last["counted"])
            held_for = held_for + m.r.step_dt if last["pass"] else 0.0
            if m.fell():
                reason = "fell"
                break
            if m.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:      # MuJoCo reset the state after it blew up: nothing after this is physics
                reason = "diverged"
                break
            if held_for >= T.SUCCESS_HOLD_S:
                ok, reason = True, "passed"
                break
            if getattr(self.driver, "done", False):
                done_at = m.t if done_at is None else done_at
                if m.t - done_at > self.grace and not getattr(self.driver, "wait_for_time", False):
                    reason = "stopped"
                    break
            if self.verbose and m.t >= next_print:
                next_print = m.t + 2.0
                print(peek(m), last["counted"], "/", last["total"], flush=True)
            if len(m.err) > 100:
                del m.err[:50]
        counted = last
        result = {"success": bool(ok and not m.fell() and reason != "diverged"), "reason": reason, "seconds": round(m.t - t0, 2), "counted": counted["counted"], "needed": counted["needed"], "total": counted["total"], "best_counted": best,
                  "check_at_end": bool(counted["pass"]), "max_tilt_deg": round(m.max_tilt, 1), "fell": bool(m.fell()), "seed": self.seed, "task": task["id"], "who": self.who,
                  "wall_s": round(time.perf_counter() - wall, 1), "ticks": ticks,
                  "grip_gap_m": round(m.hands.grip_gap, 3), "peak_grip_n": round(m.hands.peak_n, 1), "peak_grip_nm": round(m.hands.peak_nm, 2), "start_noise": self.start_noise,
                  "realism": sorted(m.realism), "dyn": m.dyn, "slips": getattr(m.hands, "slips", 0), "lost_grips": getattr(m.hands, "lost", 0)}
        result.update(self.note)
        if getattr(self.driver, "events", None):
            result["events"] = [list(e) for e in self.driver.events]
        if self.rec:
            result["folder"] = str(self.rec.close(result))
        m.close()
        return result


class TakeDriver:
    """A real take from the headset through the same path: its head and hands, by time, into G1Mirror.step. The takes so far weren't made for these tasks and show no objects: they prove the path, not a task."""
    source = None

    def __init__(self, mirror, tracks):
        import g1_live as L
        import wire
        self.mirror = mirror
        self.replay = L.Replay(tracks)
        self.source = {v: k for k, v in wire.SOURCE_NAMES.items()}.get(tracks.source)
        self.done = False

    def next_input(self):
        if self.mirror.t >= self.replay.duration:
            self.done = True
        head, hands = self.replay.at(min(self.mirror.t, self.replay.duration))
        return head, hands


def scripted_driver(tremor=1.0, dart=0.0):
    return lambda mirror, seed: B.Player(mirror, seed, tremor=tremor, dart=dart)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--video")
    ap.add_argument("--who", default="scripted", choices=["scripted", "noone"])
    ap.add_argument("--dart", type=float, default=0.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--replay", help="a take's tracks.avp, through the same path instead of a scripted player")
    a = ap.parse_args()
    task = T.synthetic_by_id()[a.task]
    fac = scripted_driver(dart=a.dart) if a.who == "scripted" else (lambda m, s: B.NoOne(m, s))
    who = a.who
    if a.replay:
        import wire
        tracks = wire.load(Path(a.replay))
        fac = lambda m, s: TakeDriver(m, tracks)  # noqa: E731
        who = "owner-take"
    res = Attempt(task, a.seed, fac, who, Path(a.out) if a.out else None, a.video, verbose=a.verbose, grace=0.0).run() if a.replay else Attempt(task, a.seed, fac, who, Path(a.out) if a.out else None, a.video, verbose=a.verbose).run()
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
