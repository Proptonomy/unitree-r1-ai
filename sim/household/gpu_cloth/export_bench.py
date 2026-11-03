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
import sim as SIM            # noqa: E402


def _move_case(b, shift):
    m, d = b.m, b.d
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "case1")
    for v in range(m.flex_vertnum[f]):
        vb = m.flex_vertbodyid[m.flex_vertadr[f] + v]
        for j in range(m.body_jntadr[vb], m.body_jntadr[vb] + m.body_jntnum[vb]):   # three slide joints
            d.qpos[m.jnt_qposadr[j]] += np.asarray(shift) @ m.jnt_axis[j]
    mujoco.mj_forward(m, d)


def place_apart(b, settle: float = 1.5):
    """pillow_on's start (pillow_scenes._layout(apart=True), apartment's LN.CASE_APART): the case lies flat beyond the
    pillow's head end, its opening facing the pillow 3 cm (pillow_scenes.GAP) away; settled as Sim.hold(1.5)."""
    import pillow_scenes as PS
    _move_case(b, [0.0, 2 * L.S.pillow_half[1] + PS.GAP, -0.06])
    b.step(settle)


def center_on_bed(b, dy: float = 0.0, in_x: float | None = None) -> list:
    """Move the pillow and its case together so the pillow's centre is over the bed's centre line, `dy` from the middle
    (the bench puts them at the foot edge, where any stroke toward the foot drags the pillow off). Returns the shift."""
    m, d = b.m, b.d
    cx, cy = b.lay.bed_center
    q = m.jnt_qposadr[m.body_jntadr[m.body("pillow1").id]]
    x = cx if in_x is None else cx - b.lay.bed_size[0] / 2 + in_x     # in_x: from the mattress's -x edge, as the scenes
    shift = np.array([x - d.qpos[q], cy + dy - d.qpos[q + 1], 0.0])
    d.qpos[q:q + 3] += shift
    _move_case(b, shift)
    return shift.tolist()


def export(state: str, out: str, settle: float = 0.0, center: bool = False, in_x: float | None = None) -> dict:
    apart = state == "apart"
    b = PB.Bench("on" if apart else state)
    # apart: pillow and case end to end as in pillow_scenes._layout (their junction 0.3 m toward the foot of the middle)
    import pillow_scenes as PS
    dy = -0.3 - PS.GAP / 2 - L.S.pillow_half[1] if apart else 0.0
    shift = center_on_bed(b, dy, in_x) if center else [0.0, 0.0, 0.0]
    if apart:
        place_apart(b)
    if settle:
        b.step(settle)
    m, d = b.m, b.d
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    mujoco.mj_saveModel(m, out + ".mjb", None)
    np.savez(out + ".npz", qpos=d.qpos, qvel=d.qvel, act=d.act, ctrl=d.ctrl, mocap_pos=d.mocap_pos,
             mocap_quat=d.mocap_quat, eq_active=d.eq_active, eq_data=m.eq_data)
    lay = b.lay
    meta = {
        "state": state, "settle_s": settle, "shift": shift, "in_x": in_x, "timestep": m.opt.timestep, "ks": list(b.ks),
        "hands": list(PB.HANDS),
        "mocap": {s: int(b.mocap[s]) for s in PB.HANDS},
        "wrist_body": {s: int(b.pinch.wrist[s]) for s in PB.HANDS},
        "grasp_site": {s: int(b.pinch.site[s]) for s in PB.HANDS},
        "grasp_offset": {s: dex5.GRASP[s].tolist() for s in PB.HANDS},
        "palm_down_quat": {s: PB.Bench.palm_down_quat(s).tolist() for s in PB.HANDS},
        "fingers": {s: [[int(qa), int(va), int(a)] for qa, va, a in b.fingers[s]] for s in PB.HANDS},
        "hand_closed": {s: dex5.hand_pose(s, 1.0).tolist() for s in PB.HANDS},   # hand_pose is linear in `closed`
        "hand_kp": g1.HAND_KP, "hand_kd": g1.HAND_KD,
        "tool_slip_n": SIM.TOOL_SLIP_N,
        "pinch_r": manip.PINCH_R, "pinch_max": manip.PINCH_MAX, "slip_n": manip.SLIP_N, "fist_n": manip.FIST_N,
        "cloth": {}, "pillow": {}, "grip": {},
        "case_count": list(L.S.case_count), "pillow_half": list(L.S.pillow_half),
        "opening": bags.opening(L.S.case_count), "closed_end": bags.closed_end(L.S.case_count),
        "bed_center": list(lay.bed_center), "bed_size": list(lay.bed_size), "mattress_top": lay.mattress_top,
    }
    meta["hand_geoms"] = {s: [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and
                              (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith(
                                  (f"{s}_hand_", f"{s}_wrist_"))] for s in PB.HANDS}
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
    ap.add_argument("--state", default="on", choices=["on", "started", "apart"])
    ap.add_argument("--settle", type=float, default=0.0, help="seconds stepped on CPU before export")
    ap.add_argument("--center", action="store_true", help="pillow and case moved to the middle of the bed")
    ap.add_argument("--in-x", type=float, default=None, help="with --center: the pillow's centre this far from the "
                    "mattress's long edge (pillow_scenes in_x, 0.25) instead of the middle")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name = f"pillow_{a.state}" + ("_mid" if a.center else "") + (f"_x{int(round(a.in_x * 100))}" if a.in_x is not None else "")
    print(json.dumps(export(a.state, a.out or os.path.join(HH, "out", "gpu", name), a.settle, a.center, a.in_x)))
