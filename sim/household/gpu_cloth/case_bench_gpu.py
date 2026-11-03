"""Pillow-in-case bench on MuJoCo Warp vs CPU MuJoCo: mattress box, rigid pillow, one case (linen.case_xml), two
floating mocap hands pinching the case's opening corners (connect equalities) and pulling it over the pillow.

    MJW_FLEX_CAP=50 python case_bench_gpu.py --worlds 256,1024,4096
(not the hand bench in ../pillow_bench.py: mocap boxes with connect pinches, no fingers)
"""
import argparse, json, os, sys, time
from collections import Counter
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # sim/household
import bags, linen

ap = argparse.ArgumentParser()
ap.add_argument("--worlds", default="256,1024,4096")
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--agree", type=int, default=500, help="steps for the CPU/GPU comparison (4 ms each)")
ap.add_argument("--speed", type=float, default=0.2, help="hand speed toward the pillow's bare end, m/s")
a = ap.parse_args()

spec = linen.S
TOP = 0.5
pz = TOP + spec.pillow_half[2] + 0.002
support = {"half": [0.8, 1.0, TOP / 2], "center": [0.0, 0.0], "places": [[0.0, 0.0, pz]]}
# linen._side_model("case") but with the case started half on: opening at the pillow's middle, closed end beyond
# the pillow's far end
sx, sy, sz = support["half"]
s = mujoco.MjSpec.from_string(f"""<mujoco><option timestep="0.004" integrator="implicitfast" solver="CG" jacobian="sparse"
 iterations="30" cone="elliptic"/><worldbody><geom type="plane" size="6 6 .1"/>
<geom name="support" type="box" size="{sx} {sy} {sz}" pos="0 0 {sz}" friction="0.9 0.01 0.001" priority="2"/>
</worldbody></mujoco>""")
linen.add_pillow(s, spec, "pillow1", support["places"][0])
case_c = [0.0, spec.case_size[1] / 2, pz]
s = linen._with_flex(s, [linen.case_xml(spec, "case1", case_c)])
nx, ny = spec.case_count
P, _, top, bot = bags.bag_points(spec.case_size, spec.case_count, spec.case_gap)
W = P + np.array(case_c)
grip = {"handL": [top[0, 0], top[1, 0], bot[1, 0]], "handR": [top[nx - 1, 0], top[nx - 2, 0], bot[nx - 2, 0]]}
for h, vs in grip.items():
    c = W[vs].mean(0)
    b = s.worldbody.add_body(name=h, mocap=True, pos=list(c))
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.02, 0.01], contype=0, conaffinity=0, rgba=[0.9, 0.7, 0.6, 1])
    for v in vs:
        s.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=h, name2=f"case1_{v}",
                       data=list(W[v] - c) + [0] * 9)
m = s.compile()
d0 = mujoco.MjData(m)
mujoco.mj_forward(m, d0)
hand_ids = [m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, h)] for h in grip]
V = np.array([0.0, -a.speed, 0.0])
dt = m.opt.timestep

info = dict(nv=m.nv, nflexvert=m.nflexvert, nflex=m.nflex, neq=m.neq, ncon=int(d0.ncon), nefc=int(d0.nefc),
            case_verts=int(m.flex_vertnum[0]), mujoco=mujoco.__version__)


def kinds(m, d):
    def nm(c, i):
        if c.geom[i] >= 0:
            return "geom:" + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom[i]) or "plane")
        return "flex:" + mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, c.flex[i])
    return Counter(" | ".join(sorted((nm(d.contact[i], 0), nm(d.contact[i], 1)))) for i in range(d.ncon))


def dedup_count(d, tol=1e-3):
    keep = []
    for i in range(d.ncon):
        p = d.contact[i].pos
        if all(np.linalg.norm(p - q) >= tol for q in keep):
            keep.append(p.copy())
    return len(keep)


def cpu_step(d):
    d.mocap_pos[hand_ids] += V * dt
    mujoco.mj_step(m, d)


def diff(x, y):
    a_, n = m.flex_vertadr[0], m.flex_vertnum[0]
    pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    return {"case_cm": round(100 * float(np.linalg.norm(x.flexvert_xpos[a_:a_ + n] - y.flexvert_xpos[a_:a_ + n], axis=1).mean()), 2),
            "pillow_cm": round(100 * float(np.linalg.norm(x.xpos[pb] - y.xpos[pb])), 2)}


def covered(d):
    a_, n = m.flex_vertadr[0], m.flex_vertnum[0]
    pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pillow1")
    ymin = d.flexvert_xpos[a_:a_ + n, 1].min()
    return round(float(np.clip((d.xpos[pb][1] + spec.pillow_half[1] - ymin) / (2 * spec.pillow_half[1]), 0, 1)), 3)


# CPU reference, chaos floor, contacts and CPU speed
dc, dp = mujoco.MjData(m), mujoco.MjData(m)
for x in (dc, dp):
    x.qpos[:], x.qvel[:], x.mocap_pos[:] = d0.qpos, d0.qvel, d0.mocap_pos
dp.qvel[:] += np.random.default_rng(0).normal(0, 1e-4, m.nv)
mujoco.mj_forward(m, dc); mujoco.mj_forward(m, dp)
cpu_ncon = []
t0 = time.perf_counter()
traj = {}
for k in range(1, a.agree + 1):
    cpu_step(dc); cpu_step(dp)
    cpu_ncon.append(dc.ncon)
    if k in (50, 250, a.agree):
        traj[k] = (dc.flexvert_xpos.copy(), dc.xpos.copy(), diff(dp, dc), covered(dc), dict(kinds(m, dc)), dedup_count(dc),
                   int(dc.nefc))
info["cpu_two_runs_steps_per_s"] = round(2 * a.agree / (time.perf_counter() - t0), 1)
info["cpu_ncon_max"] = int(max(cpu_ncon))
print(json.dumps(info), flush=True)

import warp as wp
import mujoco_warp as mjw
from mujoco_warp._src import collision_flex as cf
wp.init()


@wp.kernel
def move_hands(mocap_pos: wp.array2d[wp.vec3], ids: wp.array[int], v: wp.vec3, dt: float):
    w, j = wp.tid()
    mocap_pos[w, ids[j]] = mocap_pos[w, ids[j]] + v * dt


mm = mjw.put_model(m)
ids = wp.array(hand_ids, dtype=int)
nconmax = int(2 * max(info["cpu_ncon_max"], 50) + 50)
njmax = int(2 * max(info["ncon"], 50) * 4 + 4 * m.neq + 200)


def gstep(dg, nw):
    wp.launch(move_hands, dim=(nw, len(hand_ids)), inputs=[dg.mocap_pos, ids, wp.vec3(*V), dt])
    mjw.step(mm, dg)


dg = mjw.put_data(m, d0, nworld=1, nconmax=nconmax, njmax=njmax)
agree = {"flex_cap": cf._FLEX_CAP, "nconmax": nconmax, "njmax": njmax}
t0 = time.perf_counter()
for k in range(1, a.agree + 1):
    gstep(dg, 1)
    if k in traj:
        wp.synchronize()
        o = mujoco.MjData(m); mjw.get_data_into(o, m, dg)
        fv, xp, floor, cov, kc, dd, nefc = traj[k]
        ref = mujoco.MjData(m); ref.flexvert_xpos[:] = fv; ref.xpos[:] = xp
        agree[f"step{k}"] = {"gpu_vs_cpu": diff(o, ref), "cpu_floor": floor, "covered_cpu_gpu": [cov, covered(o)],
                             "contacts_cpu": kc, "cpu_deduped_1mm": dd, "contacts_gpu": dict(kinds(m, o)),
                             "nefc_cpu_gpu": [nefc, int(o.nefc)], "overflow_bits": int(dg.overflow.numpy().max()),
                             "finite": bool(np.isfinite(o.qpos).all())}
agree["wall_incl_compile_s"] = round(time.perf_counter() - t0, 1)
print(json.dumps({"agreement": agree}), flush=True)

for nw in [int(x) for x in a.worlds.split(",")]:
    try:
        dg = mjw.put_data(m, d0, nworld=nw, nconmax=nconmax, njmax=njmax)
        gstep(dg, nw); wp.synchronize()
        with wp.ScopedCapture() as cap:
            gstep(dg, nw)
        wp.capture_launch(cap.graph); wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        el = time.perf_counter() - t0
        print(json.dumps(dict(worlds=nw, steps_per_s=round(a.steps / el, 1), world_steps_per_s=round(nw * a.steps / el),
                              x_realtime_total=round(nw * a.steps / el * dt, 1), nacon=int(dg.nacon.numpy()[0]),
                              nefc_max=int(dg.nefc.numpy().max()), overflow_bits=int(dg.overflow.numpy().max()),
                              finite=bool(np.isfinite(dg.qpos.numpy()).all()))), flush=True)
        del dg, cap
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"worlds": nw, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
        break
