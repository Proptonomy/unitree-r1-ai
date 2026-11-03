"""Where a household run spends its time, and what the cheap solver options buy (docs/household-sim.md, "GPU and CPU
benchmark (2026-11-03)"). Runs a task's own code (the same Sim arguments worker.py gives it) for a few simulated
seconds, with MuJoCo's per-stage timers and the Python side timed, then prints one JSON line.

    python perf_bench.py duvet_trial --sec 8                      # baseline: the options the tasks use
    python perf_bench.py duvet_trial --sec 8 --iters 15 --dt 0.005 --cone pyramidal --threads 4

The cloth (every flex vertex) and the robot's pose are saved at --snap seconds (out/perf/<tag>.npz), so variants can
be compared with the baseline: `python perf_bench.py --compare out/perf/a.npz out/perf/b.npz`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)

import mujoco  # noqa: E402

TIMED = defaultdict(float)   # name -> seconds
CALLS = defaultdict(int)


class Done(BaseException):
    """Ends the run at --sec (BaseException: the tasks catch Exception subclasses like Fell and RuntimeError)."""


def timed(obj, name: str, label: str):
    fn = getattr(obj, name)

    def wrap(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            TIMED[label] += time.perf_counter() - t0
            CALLS[label] += 1
    setattr(obj, name, wrap)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", default="duvet_trial")
    ap.add_argument("--robot", default="g1")
    ap.add_argument("--sec", type=float, default=8.0, help="simulated seconds")
    ap.add_argument("--snap", type=float, default=5.0, help="save the cloth and the robot at this time")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--dt", type=float, default=0.004)
    ap.add_argument("--cone", choices=("elliptic", "pyramidal"), default="elliptic")
    ap.add_argument("--noslip", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="mju_threadpool size (0 = none)")
    ap.add_argument("--no-island", action="store_true")
    ap.add_argument("--libccd", action="store_true", help="mjDSBL_NATIVECCD: the older libccd narrowphase")
    ap.add_argument("--ccd-iters", type=int, default=0, help="opt.ccd_iterations (0 = keep)")
    ap.add_argument("--sleep", action="store_true", help="mjENBL_SLEEP")
    ap.add_argument("--solver", choices=("CG", "Newton", "PGS"), default="CG")
    ap.add_argument("--emit", action="store_true", help="encode the browser stream like worker.py (JSON, dropped)")
    ap.add_argument("--perturb", type=float, default=0.0, help="noise on the cloth's start velocities (chaos floor)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--export", help="save the compiled model (.mjb) and its start state (.npz) here and stop")
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)

    import apartment as A
    import manip
    import sim as S
    import stream
    import trials
    import worker

    mujoco.set_mjcb_time(time.perf_counter)     # MuJoCo fills d.timer only with a time callback
    Robot = __import__("r1").R1 if a.robot == "r1" else __import__("g1").G1
    timed(Robot, "policy_step", "policy (obs + ONNX)")
    timed(Robot, "apply_pd", "PD law")
    timed(mujoco, "mj_step", "mj_step")
    timed(manip.ArmIK, "solve", "arm IK")
    timed(manip.Pinch, "slip", "pinch slip check")
    timed(manip.Pinch, "close", "pinch close")
    timed(stream, "frame", "stream frame")
    timed(S.Sim, "_frame", "video frame")
    state = {}
    orig_init, orig_tick = S.Sim.__init__, S.Sim.tick

    def init(self, *args, **kw):
        t0 = time.perf_counter()
        orig_init(self, *args, **kw)
        state["build_s"] = time.perf_counter() - t0
        m, d = self.m, self.d
        state["model"] = dict(nv=m.nv, nbody=m.nbody, ngeom=m.ngeom, nflex=m.nflex, nflexvert=m.nflexvert,
                              neq=m.neq, nmesh=m.nmesh)
        m.opt.iterations = a.iters
        m.opt.timestep = a.dt
        self.dec = int(round(self.r.step_dt / m.opt.timestep))
        m.opt.cone = getattr(mujoco.mjtCone, f"mjCONE_{a.cone.upper()}")
        m.opt.solver = getattr(mujoco.mjtSolver, f"mjSOL_{a.solver.upper()}")
        m.opt.noslip_iterations = a.noslip
        if a.no_island:
            m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
        if a.libccd:
            m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        if a.ccd_iters:
            m.opt.ccd_iterations = a.ccd_iters
        if a.sleep:
            m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_SLEEP
        if a.threads:
            mujoco.mju_threadpool(d, a.threads)
        if a.perturb:
            rng = np.random.default_rng(0)
            for i in range(m.nbody):
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                if any(nm.startswith(c + "_") for c in ("duvet1", "duvet2", "cover1", "cover2", "case1", "case2",
                                                         "sheet")) and m.body_dofnum[i]:
                    j = m.body_dofadr[i]
                    d.qvel[j:j + m.body_dofnum[i]] += rng.normal(0, a.perturb, m.body_dofnum[i])
        if a.export:
            mujoco.mj_saveModel(m, a.export + ".mjb", None)
            np.savez(a.export + ".npz", qpos=d.qpos, qvel=d.qvel, act=d.act, ctrl=d.ctrl, mocap_pos=d.mocap_pos,
                     mocap_quat=d.mocap_quat, eq_active=d.eq_active)
            raise Done
        # timers count from here (the cached linen start ran before)
        for i in range(len(d.timer)):
            d.timer[i].duration = 0.0
            d.timer[i].number = 0
        state.update(sim=self, stats=defaultdict(float), n=0, wall0=time.perf_counter())

    def tick(self):
        orig_tick(self)
        d, st = self.d, state["stats"]
        st["ncon"] += d.ncon
        st["nefc"] += d.nefc
        st["nisland"] += d.nisland
        st["niter"] += int(np.sum(d.solver_niter[:max(1, d.nisland)]))
        state["n"] += 1
        if "snap" not in state and self.t >= a.snap - 1e-9:
            state["snap"] = {f"cloth_{mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_FLEX, f)}":
                             self.cloth_xyz(mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_FLEX, f))
                             for f in range(self.m.nflex)}
            state["snap"]["pelvis"] = self.r.base_pos(self.d).copy()
            for nm in ("pillow1", "pillow2"):
                b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, nm)
                if b >= 0:
                    state["snap"][nm] = self.d.xpos[b].copy()
        if self.t >= a.sec - 1e-9:
            raise Done

    S.Sim.__init__, S.Sim.tick = init, tick

    lay = A.L
    opts = dict(robot=a.robot, layout=lay, video=None, solver_iters=30, params={}, realtime=False, speed=1.0)
    if a.emit:
        opts.update(emit=lambda msg: json.dumps(msg, separators=(",", ":")), stream_fps=25.0)
        timed(json, "dumps", "JSON encode")
    if worker.TASK_ROOM.get(a.task) == "bed" or a.task == "robot_only":
        opts["rooms"] = ("bedroom",)
    if a.task == "robot_only":       # the robot standing in the bedroom, no cloth, no tools
        def run(o, _):
            s = S.Sim(**{**o, "start": worker.ROOM_START["bed"](lay)}, cloths=(), tools=(), linen=())
            while True:
                s.tick()
    elif a.task in trials.BASE:
        run = trials.runner(a.task)
    else:
        opts.update(start=worker.ROOM_START[worker.TASK_ROOM[a.task]](lay), skip_routes=True)
        run = __import__(a.task).run
    err = None
    try:
        run(opts, None)
    except Done:
        if a.export:
            return print(json.dumps({"exported": a.export, **state.get("model", {})}))
    except Exception as e:      # noqa: BLE001  (a fall before --sec still gives a profile)
        err = repr(e)
    wall = time.perf_counter() - state["wall0"]
    sim, d, n = state["sim"], state["sim"].d, max(1, state["n"])
    T = mujoco.mjtTimer
    tm = {t.name[8:].lower(): d.timer[t].duration for t in
          (T.mjTIMER_STEP, T.mjTIMER_FORWARD, T.mjTIMER_POSITION, T.mjTIMER_POS_KINEMATICS, T.mjTIMER_POS_INERTIA,
           T.mjTIMER_POS_COLLISION, T.mjTIMER_COL_BROAD, T.mjTIMER_COL_NARROW, T.mjTIMER_POS_MAKE,
           T.mjTIMER_POS_PROJECT, T.mjTIMER_VELOCITY, T.mjTIMER_ACTUATION, T.mjTIMER_CONSTRAINT,
           T.mjTIMER_ADVANCE)}
    step = tm["step"] or 1e-9
    nstep = d.timer[T.mjTIMER_STEP].number
    out = dict(task=a.task, robot=a.robot, tag=a.tag, iters=a.iters, dt=a.dt, cone=a.cone, solver=a.solver,
               noslip=a.noslip, threads=a.threads, libccd=a.libccd, ccd_iters=a.ccd_iters, island=not a.no_island, sleep=a.sleep, emit=a.emit,
               sim_s=round(sim.t, 3), wall_s=round(wall, 2), x_realtime=round(sim.t / wall, 3),
               build_s=round(state["build_s"], 1), steps=nstep, ms_per_step=round(1000 * step / max(1, nstep), 3),
               mj_share={k: round(v / step, 3) for k, v in tm.items() if k != "step"},
               python={k: round(v / wall, 4) for k, v in TIMED.items()},
               mj_step_share_of_wall=round(TIMED["mj_step"] / wall, 3),
               per_tick={k: round(v / n, 1) for k, v in state["stats"].items()},
               model=state["model"], fell=err)
    print(json.dumps(out))
    if "snap" in state:
        Path("out/perf").mkdir(parents=True, exist_ok=True)
        tag = a.tag or f"{a.task}_{a.robot}_i{a.iters}_dt{a.dt}_{a.cone}_ns{a.noslip}_th{a.threads}"
        np.savez(f"out/perf/{tag}.npz", **state["snap"])


def compare(p: str, q: str):
    """Mean and largest vertex distance per cloth (cm) between two snapshots, and the robot's pelvis offset."""
    A, B = np.load(p), np.load(q)
    out = {}
    for k in A.files:
        if k not in B.files or A[k].shape != B[k].shape:
            continue
        diff = np.linalg.norm(np.atleast_2d(A[k]) - np.atleast_2d(B[k]), axis=-1)
        if k.startswith("cloth_"):
            out[k[6:]] = dict(mean_cm=round(100 * float(diff.mean()), 2), max_cm=round(100 * float(diff.max()), 2),
                              centroid_cm=round(100 * float(np.linalg.norm(A[k].mean(0) - B[k].mean(0))), 2))
        elif k in ("pelvis", "pillow1", "pillow2"):
            out[k + "_cm"] = round(100 * float(np.linalg.norm(A[k] - B[k])), 2)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
