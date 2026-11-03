"""Export pillow_bench.Bench's compiled scene for the GPU: <out>.mjb (the model), <out>.npz (the start state, as
gpu_bench.py reads it) and <out>.json (the ids and constants batch_bench.py drives it with). The GPU side then needs
no URDFs, dex5, g1 or apartment: it runs exactly the model the CPU bench runs.

    sim/household/.venv/bin/python gpu_cloth/export_bench.py --state on       # -> out/gpu/pillow_on.*
    sim/household/.venv/bin/python gpu_cloth/export_bench.py --state started  # -> out/gpu/pillow_started.*
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import mujoco
import numpy as np

HH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HH)
import bags          # noqa: E402
import dex5          # noqa: E402
import g1            # noqa: E402
import linen as L    # noqa: E402
import manip         # noqa: E402
import pillow_bench as PB   # noqa: E402


def center_on_bed(b) -> list:
    """Move the pillow and its case together so the pillow's centre is over the bed's centre (the bench puts them at
    the foot edge, where any stroke toward the foot drags the pillow off). Returns the shift."""
    m, d = b.m, b.d
    cx, cy = b.lay.bed_center
    pb = m.body("pillow1").id
    q = m.jnt_qposadr[m.body_jntadr[pb]]
    shift = np.array([cx - d.qpos[q], cy - d.qpos[q + 1], 0.0])
    d.qpos[q:q + 3] += shift
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "case1")
    for v in range(m.flex_vertnum[f]):
        vb = m.flex_vertbodyid[m.flex_vertadr[f] + v]
        for j in range(m.body_jntadr[vb], m.body_jntadr[vb] + m.body_jntnum[vb]):   # three slide joints
            d.qpos[m.jnt_qposadr[j]] += shift @ m.jnt_axis[j]
    mujoco.mj_forward(m, d)
    return shift.tolist()


def edges_on(m, d) -> list:
    """Turn the cloth's edge equalities (mjEQ_FLEX) back on. Bench.__init__ (and linen.prepare) clear every
    equality to drop the helpers, which also leaves the case without its edge constraints: limp and stretchy (a pull
    stretched it 0.82 -> 1.18 m long at under 24 N, measured). The robot scenes keep them on."""
    ids = [e for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_FLEX]
    d.eq_active[ids] = 1
    mujoco.mj_forward(m, d)
    return ids


def export(state: str, out: str, settle: float = 0.0, center: bool = False, edges: bool = True) -> dict:
    b = PB.Bench(state)
    flex_eq = edges_on(b.m, b.d) if edges else []
    shift = center_on_bed(b) if center else [0.0, 0.0, 0.0]
    if settle:
        b.step(settle)
    m, d = b.m, b.d
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    mujoco.mj_saveModel(m, out + ".mjb", None)
    np.savez(out + ".npz", qpos=d.qpos, qvel=d.qvel, act=d.act, ctrl=d.ctrl, mocap_pos=d.mocap_pos,
             mocap_quat=d.mocap_quat, eq_active=d.eq_active, eq_data=m.eq_data)
    lay = b.lay
    meta = {
        "state": state, "settle_s": settle, "shift": shift, "flex_edges_on": flex_eq, "timestep": m.opt.timestep, "ks": list(b.ks),
        "hands": list(PB.HANDS),
        "mocap": {s: int(b.mocap[s]) for s in PB.HANDS},
        "wrist_body": {s: int(b.pinch.wrist[s]) for s in PB.HANDS},
        "grasp_site": {s: int(b.pinch.site[s]) for s in PB.HANDS},
        "grasp_offset": {s: dex5.GRASP[s].tolist() for s in PB.HANDS},
        "palm_down_quat": {s: PB.Bench.palm_down_quat(s).tolist() for s in PB.HANDS},
        "fingers": {s: [[int(qa), int(va), int(a)] for qa, va, a in b.fingers[s]] for s in PB.HANDS},
        "hand_closed": {s: dex5.hand_pose(s, 1.0).tolist() for s in PB.HANDS},   # hand_pose is linear in `closed`
        "hand_kp": g1.HAND_KP, "hand_kd": g1.HAND_KD,
        "pinch_r": manip.PINCH_R, "pinch_max": manip.PINCH_MAX, "slip_n": manip.SLIP_N, "fist_n": manip.FIST_N,
        "cloth": {}, "pillow": {}, "grip": {},
        "case_count": list(L.S.case_count), "pillow_half": list(L.S.pillow_half),
        "opening": bags.opening(L.S.case_count), "closed_end": bags.closed_end(L.S.case_count),
        "bed_center": list(lay.bed_center), "bed_size": list(lay.bed_size), "mattress_top": lay.mattress_top,
    }
    for c, (bodies, eqs) in b.pinch.verts.items():
        f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, c)
        meta["cloth"][c] = {"flex": int(f), "vertadr": int(m.flex_vertadr[f]), "vertnum": int(m.flex_vertnum[f]),
                            "bodies": [int(x) for x in bodies], "pinch_eq": {s: [int(x) for x in eqs[s]] for s in eqs}}
    for k in b.ks:
        p = f"pillow{k}"
        meta["pillow"][p] = int(m.body(p).id)
        meta["grip"][p] = {s: int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grip_{s}_{p}")) for s in PB.HANDS}
    with open(out + ".json", "w") as fh:
        json.dump(meta, fh)
    return {"out": out, "nv": m.nv, "neq": m.neq, "nmocap": m.nmocap, "nflexvert": m.nflexvert, "ncon": int(d.ncon),
            "nefc": int(d.nefc), "mb": round(os.path.getsize(out + ".mjb") / 1e6, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="on", choices=["on", "started"])
    ap.add_argument("--settle", type=float, default=0.0, help="seconds stepped on CPU before export")
    ap.add_argument("--center", action="store_true", help="pillow and case moved to the middle of the bed")
    ap.add_argument("--no-edges", action="store_true", help="keep Bench's state: the case's edge equalities off")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name = f"pillow_{a.state}" + ("_mid" if a.center else "")
    print(json.dumps(export(a.state, a.out or os.path.join(HH, "out", "gpu", name), a.settle, a.center, not a.no_edges)))
