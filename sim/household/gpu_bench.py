"""MuJoCo Warp on the 4070: load an exported scene (perf_bench.py --export), check what it rejects, time steps/s for
N parallel worlds and compare one world's physics with CPU MuJoCo from the same start.

    python gpu_bench.py models/duvet_trial [--worlds 1,64,512,2048] [--agree 250] [--steps 200]
"""
import argparse, json, sys, time, traceback
import numpy as np
import mujoco
import warp as wp
import mujoco_warp as mjw

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--worlds", default="1,64,512,2048")
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--agree", type=int, default=250, help="steps for the CPU/GPU comparison (250 = 1 s)")
ap.add_argument("--strip", default="", help="comma list: noflex (remove cloth), nocc (no cloth-cloth contact)")
ap.add_argument("--njmax", type=int, default=0)
ap.add_argument("--nconmax", type=int, default=0)
ap.add_argument("--cone", default="")
ap.add_argument("--solver", default="")
ap.add_argument("--iters", type=int, default=0)
a = ap.parse_args()
wp.init()

m = mujoco.MjModel.from_binary_path(a.model + ".mjb")
st = np.load(a.model + ".npz")
if a.cone:
    m.opt.cone = getattr(mujoco.mjtCone, "mjCONE_" + a.cone.upper())
if a.solver:
    m.opt.solver = getattr(mujoco.mjtSolver, "mjSOL_" + a.solver.upper())
if a.iters:
    m.opt.iterations = a.iters


def fresh():
    d = mujoco.MjData(m)
    for k in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "eq_active"):
        getattr(d, k)[:] = st[k]
    mujoco.mj_forward(m, d)
    return d


d0 = fresh()
info = dict(model=a.model, nv=m.nv, nbody=m.nbody, ngeom=m.ngeom, nflex=m.nflex, nflexvert=m.nflexvert, neq=m.neq,
            ncon=int(d0.ncon), nefc=int(d0.nefc), integrator=int(m.opt.integrator), cone=int(m.opt.cone),
            solver=int(m.opt.solver), jacobian=int(m.opt.jacobian))
t0 = time.perf_counter()
try:
    mm = mjw.put_model(m)
except Exception as e:  # noqa: BLE001
    info["put_model"] = f"{type(e).__name__}: {e}"
    print(json.dumps(info)); sys.exit(0)
info["put_model"] = f"ok {time.perf_counter() - t0:.1f}s"
print(json.dumps(info), flush=True)

nconmax = a.nconmax or int(1.5 * max(d0.ncon, 50) + 100)
njmax = a.njmax or int(1.5 * max(d0.nefc, 100) + 200)
info["nconmax"], info["njmax"] = nconmax, njmax

# physics agreement: one world, the same start and the same (constant) controls on both; the CPU run again with
# 1e-4 m/s noise on every velocity is the chaos floor (how far two CPU runs drift apart from a tiny difference)
def cloth_diff(x, y):
    r = {}
    for f in range(m.nflex):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f)
        s, n = m.flex_vertadr[f], m.flex_vertnum[f]
        r[nm] = round(100 * float(np.linalg.norm(x.flexvert_xpos[s:s + n] - y.flexvert_xpos[s:s + n], axis=1).mean()), 2)
    r["pelvis"] = round(100 * float(np.linalg.norm(x.qpos[:3] - y.qpos[:3])), 2)
    return r


try:
    dg = mjw.put_data(m, d0, nworld=1, nconmax=nconmax, njmax=njmax)
    t0 = time.perf_counter()
    mjw.step(mm, dg); wp.synchronize()
    first = time.perf_counter() - t0
    dc, dp = fresh(), fresh()
    dp.qvel[:] += np.random.default_rng(0).normal(0, 1e-4, m.nv)
    mujoco.mj_step(m, dc); mujoco.mj_step(m, dp)
    agree = {"first_step_s": round(first, 1)}
    for k in range(1, a.agree):
        mjw.step(mm, dg); mujoco.mj_step(m, dc); mujoco.mj_step(m, dp)
        if k + 1 in (50, a.agree):
            wp.synchronize()
            out = fresh(); mjw.get_data_into(out, m, dg)
            agree[f"step{k + 1}"] = {"gpu_vs_cpu_cm": cloth_diff(out, dc), "cpu_floor_cm": cloth_diff(dp, dc),
                                     "cpu_moved_cm": cloth_diff(dc, d0), "ncon_gpu_cpu": [int(out.ncon), int(dc.ncon)],
                                     "finite": bool(np.isfinite(out.qpos).all())}
    t0 = time.perf_counter()
    for _ in range(100):
        mujoco.mj_step(m, dc)
    agree["cpu_steps_per_s"] = round(100 / (time.perf_counter() - t0), 1)
    print(json.dumps({"agreement": agree}), flush=True)
except Exception as e:  # noqa: BLE001
    print(json.dumps({"agreement_error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}), flush=True)

for nw in [int(x) for x in a.worlds.split(",")]:
    try:
        dg = mjw.put_data(m, d0, nworld=nw, nconmax=nconmax, njmax=njmax)
        mjw.step(mm, dg); wp.synchronize()
        with wp.ScopedCapture() as cap:
            mjw.step(mm, dg)
        wp.capture_launch(cap.graph); wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        dt = time.perf_counter() - t0
        rec = dict(worlds=nw, steps_per_s=round(a.steps / dt, 1), world_steps_per_s=round(nw * a.steps / dt),
                   x_realtime_total=round(nw * a.steps / dt * m.opt.timestep, 2))
        for k in ("nacon", "ncollision"):
            if hasattr(dg, k):
                try:
                    rec[k] = int(np.asarray(getattr(dg, k).numpy()).max())
                except Exception:  # noqa: BLE001
                    pass
        try:
            rec["nefc_max"] = int(dg.nefc.numpy().max()); rec["njmax"] = njmax
        except Exception:  # noqa: BLE001
            pass
        print(json.dumps(rec), flush=True)
        del dg, cap
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"worlds": nw, "error": f"{type(e).__name__}: {str(e)[:400]}"}), flush=True)
        break
