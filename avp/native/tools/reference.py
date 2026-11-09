"""What the Swift port has to match: avp/mac/g1_live.py run on a real take, written out tick by tick.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/reference.py --tracks <tracks.avp> --name first
    ... --compare     also run the full model and report how far the app's cut-down physics model (export_assets.py) is from it

Writes to ~/.cache/r1ai/avp_native/parity/<name>/ (outside the repo, it holds a person's motion and the policy's numbers):
meta.json, trace.bin (per tick: qpos, then both arm targets, then both hands' targets, float64), policy_{balance,walk}.bin (cases:
input 516 float32 + output 15 float32), report.json (g1_live's own report).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import g1_live  # noqa: E402
import retarget as RT  # noqa: E402
import wire  # noqa: E402

PARITY = Path.home() / ".cache/r1ai/avp_native/parity"
ASSETS = ROOT / "avp/native/G1Assets/robots/g1"


class RecordingSession:
    """An ONNX session that remembers what it was asked."""

    def __init__(self, sess, keep_every: int = 25):
        self.sess, self.cases, self.n, self.every = sess, [], 0, keep_every

    def get_inputs(self):
        return self.sess.get_inputs()

    def run(self, names, feed):
        out = self.sess.run(names, feed)
        if self.n % self.every == 0:
            x = next(iter(feed.values()))
            self.cases.append(np.concatenate([x.astype("<f4").ravel(), out[0].astype("<f4").ravel()]))
        self.n += 1
        return out


def arm_length(tr: wire.Tracks, g: RT.Geometry) -> float:
    """g1_live.run_replay's fit."""
    n = min(len(tr.t["left"]), len(tr.t["right"]), len(tr.t["head"]))
    good = np.flatnonzero(tr.tracked["left"][:n] & tr.tracked["right"][:n])
    if len(good) < 10:
        return g.human_arm_m
    idx = good[np.linspace(0, len(good) - 1, min(len(good), 500)).astype(int)]
    return RT.fit_arm_length(tr.pose["left"][idx], tr.pose["right"][idx], tr.pose["head"][idx], g)


def run(model: mujoco.MjModel, tr: wire.Tracks, arm: float, seconds: float, record: bool, walk: bool = False):
    """The take through G1Mirror on this model. (mirror, qpos per tick, rows for trace.bin, seconds per tick)."""
    g1_live.build_scene = lambda five=False: model
    g = RT.Geometry()
    g.human_arm_m = arm
    mirror = g1_live.G1Mirror(g, anchor="head", five_fingers=True, walk=walk) if walk else g1_live.G1Mirror(g, anchor="head", five_fingers=True)
    if record:
        mirror.r.g_bal, mirror.r.g_walk = RecordingSession(mirror.r.g_bal), RecordingSession(mirror.r.g_walk)
    mirror.settle()
    settled = mirror.d.qpos.copy()
    rp = g1_live.Replay(tr)
    dur = min(rp.duration, seconds or rp.duration)
    rows, wall = [], 0.0
    while mirror.t < dur and not mirror.fell():
        head, hands = rp.at(mirror.t)
        t0 = time.perf_counter()
        mirror.step(head, hands)
        wall += time.perf_counter() - t0
        rows.append(np.concatenate([mirror.d.qpos, mirror.arm_q["left"], mirror.arm_q["right"], mirror.r.hand_target["left"], mirror.r.hand_target["right"]]))
    return mirror, settled, np.array(rows), wall / max(1, len(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--walk", action="store_true", help="with avp/mac/walk.py's walking, from the take's head")
    args = ap.parse_args()
    tr = wire.load(Path(args.tracks))
    arm = arm_length(tr, RT.Geometry())
    print(f"take {args.tracks}: {tr.duration():.1f} s, source {tr.source}, fitted arm {arm:.3f} m")
    phys = mujoco.MjModel.from_binary_path(str(ASSETS / "bare.mjb"))
    mirror, settled, rows, per_tick = run(phys, tr, arm, args.seconds, record=True, walk=args.walk)
    report = {**mirror.report(), "human_arm_m": arm, "tick_ms_python": round(per_tick * 1e3, 2)}
    print(json.dumps(report))

    # Walking inputs: Balance alone never sees them. A command forward, sideways and turning, on the same model.
    walker = g1_live.G1Mirror(RT.Geometry(), anchor="head", five_fingers=True)
    walker.r.g_bal, walker.r.g_walk = RecordingSession(walker.r.g_bal), RecordingSession(walker.r.g_walk, keep_every=5)
    walker.settle()
    for cmd, secs in (((0.4, 0, 0), 3.0), ((0, 0.3, 0), 2.0), ((0, 0, 0.8), 2.0), ((0.3, 0, 0.4), 2.0)):
        walker.r.cmd = np.array(cmd)
        for _ in range(int(secs / walker.r.step_dt)):
            walker.idle_step()
    print(f"walk probe: fell={walker.fell()}, base {walker.d.qpos[:3].round(2).tolist()}")

    out = PARITY / args.name
    out.mkdir(parents=True, exist_ok=True)
    rows.astype("<f8").tofile(out / "trace.bin")
    for name, cases in (("balance", mirror.r.g_bal.cases + walker.r.g_bal.cases), ("walk", walker.r.g_walk.cases)):
        np.array(cases, "<f4").tofile(out / f"policy_{name}.bin")
    (out / "meta.json").write_text(json.dumps({"tracks": str(args.tracks), "ticks": len(rows), "row": rows.shape[1], "nq": phys.nq, "human_arm_m": arm,
                                               "settled_qpos": settled.tolist(), "report": report, "t0": g1_live.Replay(tr).t0}))
    print(f"wrote {out}: {len(rows)} ticks, {len(mirror.r.g_bal.cases) + len(walker.r.g_bal.cases)} balance cases, {len(walker.r.g_walk.cases)} walk cases")

    if args.compare:
        import export_assets
        mirror2, _, rows2, per_tick2 = run(export_assets.scene_spec().compile(), tr, arm, args.seconds, record=False)
        n = min(len(rows), len(rows2))
        diff = np.abs(rows[:n, :phys.nq] - rows2[:n, :phys.nq])
        print(json.dumps({"full_model": mirror2.report(), "tick_ms_full": round(per_tick2 * 1e3, 2), "ticks_compared": n,
                          "qpos_max_diff": round(float(diff.max()), 6), "qpos_p99_diff": round(float(np.percentile(diff, 99)), 6),
                          "base_xy_max_diff_m": round(float(diff[:, :2].max()), 6),
                          "left_wrist_median_diff_m": round(abs(mirror.report()["wrist_error_m"]["left"]["median"] - mirror2.report()["wrist_error_m"]["left"]["median"]), 4)}))


if __name__ == "__main__":
    main()
