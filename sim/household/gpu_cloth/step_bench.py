"""Steps/s of an exported scene (export_bench.py) in MuJoCo Warp at N worlds, the controls held constant: the cost
of the scene itself before any driver logic. Also the first step's compile time and the contact/constraint peaks.

    run_pc.sh --model out/gpu/pillow_on step_bench.py models/pillow_on --worlds 1,256,1024,4096
"""
import argparse, json, time
import numpy as np
import mujoco
import warp as wp
import mujoco_warp as mjw

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--worlds", default="1,256,1024")
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--nconmax", type=int, default=0)
ap.add_argument("--njmax", type=int, default=0)
a = ap.parse_args()
wp.init()
m = mujoco.MjModel.from_binary_path(a.model + ".mjb")
st = np.load(a.model + ".npz")
d = mujoco.MjData(m)
for k in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "eq_active"):
    getattr(d, k)[:] = st[k]
if "eq_data" in st:
    m.eq_data[:] = st["eq_data"]
mujoco.mj_forward(m, d)
t0 = time.perf_counter()
mm = mjw.put_model(m)
info = dict(model=a.model, nv=m.nv, ngeom=m.ngeom, nmesh=m.nmesh, neq=m.neq, ncon=int(d.ncon), nefc=int(d.nefc),
            put_model_s=round(time.perf_counter() - t0, 1))
nconmax = a.nconmax or int(2 * max(d.ncon, 50) + 100)
njmax = a.njmax or int(2 * max(d.nefc, 100) + 3 * m.neq + 200)
info.update(nconmax=nconmax, njmax=njmax)
print(json.dumps(info), flush=True)
for nw in [int(x) for x in a.worlds.split(",")]:
    try:
        dg = mjw.put_data(m, d, nworld=nw, nconmax=nconmax, njmax=njmax)
        t0 = time.perf_counter()
        mjw.step(mm, dg); wp.synchronize()
        first = time.perf_counter() - t0
        with wp.ScopedCapture() as cap:
            mjw.step(mm, dg)
        wp.capture_launch(cap.graph); wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        el = time.perf_counter() - t0
        free = wp.get_device().free_memory if hasattr(wp.get_device(), "free_memory") else None
        print(json.dumps(dict(worlds=nw, first_step_s=round(first, 1), steps_per_s=round(a.steps / el, 1),
                              world_steps_per_s=round(nw * a.steps / el), x_realtime=round(nw * a.steps / el * m.opt.timestep, 1),
                              nacon_max_per_world=int(dg.nacon.numpy()[0]) // nw, nefc_max=int(dg.nefc.numpy().max()),
                              overflow_bits=int(dg.overflow.numpy().max()), finite=bool(np.isfinite(dg.qpos.numpy()).all()),
                              gpu_free_gb=round(free / 1e9, 1) if free else None)), flush=True)
        del dg, cap
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"worlds": nw, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
        break
