"""python contacts_by_pair.py models/duvet_trial 4000 (a perf_bench.py --export model; MJW_FLEX_CAP with patch_cap_all.py)

Contacts CPU MuJoCo vs MuJoCo Warp from the same state, by pair kind, with the overflow bits and the flex
candidate count. Set MJW_FLEX_CAP before running (patched collision_flex.py)."""
import json, os, sys
from collections import Counter
import numpy as np, mujoco, warp as wp, mujoco_warp as mjw
from mujoco_warp._src import collision_flex as cf
wp.init()
path, nconmax = sys.argv[1], int(sys.argv[2])
m = mujoco.MjModel.from_binary_path(path + ".mjb"); st = np.load(path + ".npz")
d = mujoco.MjData(m)
for k in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "eq_active"):
    getattr(d, k)[:] = st[k]
mujoco.mj_forward(m, d)
def gname(g):
    b = m.geom_bodyid[g]
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
    return nm.split("_")[0] if any(nm.startswith(c) for c in ("duvet", "cover", "case", "sheet")) else nm
def kind(c):
    g, f = c.geom, c.flex
    a = f"flex:{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f[0])}" if g[0] < 0 else f"geom:{gname(g[0])}"
    b = f"flex:{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, f[1])}" if g[1] < 0 else f"geom:{gname(g[1])}"
    a, b = sorted((a, b))
    return "geom-geom" if a.startswith("geom") and b.startswith("geom") else f"{a} | {b}"
cpu = Counter(kind(d.contact[i]) for i in range(d.ncon))
mm = mjw.put_model(m)
dg = mjw.put_data(m, d, nworld=1, nconmax=nconmax, njmax=max(12000, 3 * nconmax))
mjw.forward(mm, dg); wp.synchronize()
o = mujoco.MjData(m); mjw.get_data_into(o, m, dg)
gpu = Counter(kind(o.contact[i]) for i in range(o.ncon))
def dedup(kd, ctr, data, tol=1e-3):
    pos = [data.contact[i].pos.copy() for i in range(data.ncon) if kind(data.contact[i]) == kd]
    keep = []
    for p in pos:
        if all(np.linalg.norm(p - q) >= tol for q in keep):
            keep.append(p)
    return len(keep)
rows = sorted(set(cpu) | set(gpu), key=lambda k: -cpu[k])
ov = int(dg.overflow.numpy().max()) if hasattr(dg, "overflow") else None
print(json.dumps({"model": os.path.basename(path), "cap": cf._FLEX_CAP, "nconmax": nconmax, "naconmax": int(dg.naconmax),
                  "overflow_bits": ov, "cpu_ncon": int(d.ncon), "gpu_ncon": int(o.ncon), "cpu_nefc": int(d.nefc),
                  "gpu_nefc": int(o.nefc), "by_kind [cpu, cpu deduped 1 mm, gpu]": {k: [cpu[k], dedup(k, cpu, d), gpu[k]] for k in rows if cpu[k] + gpu[k] >= 5}, "geom_types": {gname(g): int(m.geom_type[g]) for g in range(m.ngeom) if gname(g) in ("bed", "pillow")}}))
