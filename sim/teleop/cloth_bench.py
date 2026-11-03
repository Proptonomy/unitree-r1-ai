"""Does the duvet cover slide? One cloth variant per run, in the teleop scene (linen's side model with the frame,
headboard and wall), two measures:

  settle   the cover fully on (as the side model builds it), nothing held, 10 s: the duvet's top and the cover's
           peak (a flat duvet in its cover lies at about the mattress top + 0.06 m)
  squeeze  at the cover_on start: the duvet's contacts with the cover and with the mattress, summed normal force (the
           duvet rests on the cover's bottom layer, never on the mattress; it weighs 8.8 N)
  pull     the docs' bench stroke (docs/household-sim.md): from linen.prepare("cover"), the whole opening (both layers)
           pinned to one hand and pulled 0.3 m toward the foot, 5 strokes; inside per stroke and the duvet's travel.
           Free, a pull on both layers carries the duvet along (it lies on the bottom layer); so also
  held     the same with the duvet held where it is (a person holding it): inside per stroke and the peak force on
           the hand (the fist slides at manip.FIST_N = 40 N)

Variants change the cover's friction (bags.BAG_FRICTION), the edge constraints' time constant (bags.EDGE_SOLREF), the
edge constraints on/off, the duvet's width and the cover's grid across (linen.S). Start states are rebuilt per variant
in a cache of their own (the cache key holds linen.S, not the bags constants).

    sim/household/.venv/bin/python sim/teleop/cloth_bench.py --mu 0.1 [--edge-tc 0.02] [--edges off]
        [--duvet-w 0.66] [--cover-nx 7] [--gap 0.05]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mu", type=float, help="cover friction (bags.BAG_FRICTION)")
    ap.add_argument("--edge-tc", type=float, help="edge constraints' time constant (bags.EDGE_SOLREF)")
    ap.add_argument("--edges", choices=["on", "off"], default="on")
    ap.add_argument("--duvet-w", type=float)
    ap.add_argument("--cover-nx", type=int, help="cover grid points across")
    ap.add_argument("--gap", type=float, help="cover layers' half-gap (linen.S.cover_gap)")
    ap.add_argument("--strokes", type=int, default=5)
    a = ap.parse_args()
    if any(v is not None for v in (a.mu, a.edge_tc, a.duvet_w, a.cover_nx, a.gap)):
        os.environ["R1AI_HOUSEHOLD_CACHE"] = tempfile.mkdtemp(prefix="clothbench-")
    import numpy as np

    import scene as S
    L, bags = S.L, S.bags
    if a.mu is not None:
        d = list(bags.bag_xml.__defaults__)
        d[-1] = a.mu                         # friction: the last default (bound when bag_xml was defined)
        bags.bag_xml.__defaults__ = tuple(d)
        bags.BAG_FRICTION = a.mu
    if a.edge_tc is not None:
        bags.EDGE_SOLREF = a.edge_tc
    spec = L.S
    if a.duvet_w is not None:
        spec = dataclasses.replace(spec, duvet_size=(a.duvet_w, spec.duvet_size[1]))
    if a.cover_nx is not None:
        spec = dataclasses.replace(spec, cover_count=(a.cover_nx, spec.cover_count[1]))
    if a.gap is not None:
        spec = dataclasses.replace(spec, cover_gap=a.gap)
    L.S = spec
    L.prepare.__defaults__ = (spec,)
    out = {"variant": {"mu": bags.BAG_FRICTION, "edge_tc": bags.EDGE_SOLREF, "edges": a.edges,
                       "duvet_size": spec.duvet_size, "cover_size": spec.cover_size, "cover_count": spec.cover_count,
                       "duvet_count": spec.duvet_count, "cover_gap": spec.cover_gap}}
    # clearance: per side across, and the headroom over the duvet's long edge (top layer between the seam at
    # mid-height and the first inner column at +gap) against the duvet's and the cover's radii (0.02 + 0.008)
    cw, dw, nx, gap = spec.cover_size[0], spec.duvet_size[0], spec.cover_count[0], spec.cover_gap
    col = cw / (nx - 1)
    over = (cw - dw) / 2
    out["clearance"] = {"per_side_m": round(over, 3), "grid_across_m": round(col, 3),
                        "headroom_at_duvet_edge_m": round(gap * min(1.0, over / col), 4), "needed_m": 0.028}
    t0 = time.time()
    sc = S.Scene(edges=a.edges == "on")
    import mujoco
    m, d = sc.m, sc.d
    # settle: fully on, nothing held, 10 s
    mujoco.mj_resetData(m, d)
    sc._constraints()
    sc._park()
    top0 = L.cover_places(sc.lay)[0][2]
    trace = []
    for k in range(10):
        for _ in range(250):
            mujoco.mj_step(m, d)
        trace.append(round(float(sc.cloth("duvet1")[:, 2].max()), 3))
    C, D = sc.cloth("cover1"), sc.cloth("duvet1")
    out["settle"] = {"duvet_top_m": round(float(D[:, 2].max()), 3), "cover_peak_m": round(float(C[:, 2].max()), 3),
                     "duvet_top_per_s": trace, "flat_duvet_z": round(top0, 3),
                     "vmax": round(float(np.abs(d.qvel).max()), 3), "inside": sc.score()["inside"],
                     "squeeze": squeeze(sc)}
    S.manip.FIST_N = 1e6
    out["pull"] = pull(sc, a.strokes, held=False)
    out["held_pull"] = pull(sc, a.strokes, held=True)
    out["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(out))


def squeeze(sc) -> dict:
    """Contacts between the duvet and the cover, and with anything rigid: count, summed normal force (N). The duvet
    weighs 0.9 kg (8.8 N): a normal force far above that is the cover squeezing it."""
    import mujoco
    import numpy as np
    m, d = sc.m, sc.d
    fc, fd = sc._flex["cover1"], sc._flex["duvet1"]
    out = {"cover": [0, 0.0], "rigid": [0, 0.0]}
    F = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if fd not in (c.flex[0], c.flex[1]):
            continue
        mujoco.mj_contactForce(m, d, i, F)
        o = out["cover" if fc in (c.flex[0], c.flex[1]) else "rigid"]
        o[0] += 1
        o[1] += float(F[0])
    return {k: [v[0], round(v[1], 1)] for k, v in out.items()}


def pull(sc, n: int, held: bool) -> dict:
    """The whole opening pinned to the right hand, 0.3 m a stroke toward the foot. held: the duvet kept where it is
    (every vertex, kinematically: a person holding it), and the peak force on the hand per stroke."""
    import mujoco
    import numpy as np
    S = sys.modules["scene"]
    m, d = sc.m, sc.d
    sc.reset("cover_on")
    for s in S.HANDS:
        sc.palm_contact(s, False)
    act = sc.home()
    for _ in range(15):
        sc.tick(act)
    sq = squeeze(sc)
    hem = sc.hem
    f = sc._flex["duvet1"]
    bodies = m.flex_vertbodyid[m.flex_vertadr[f]:m.flex_vertadr[f] + m.flex_vertnum[f]]
    qa = np.array([m.jnt_qposadr[m.body_jntadr[b] + k] for b in bodies for k in range(3)])
    va = np.array([m.jnt_dofadr[m.body_jntadr[b] + k] for b in bodies for k in range(3)])
    q0 = d.qpos[qa].copy()
    tick = sc.tick
    if held:
        def tick(a):          # noqa: F811 - the held duvet, re-placed after every tick
            r = sc.tick(a)
            d.qpos[qa], d.qvel[va] = q0, 0
            mujoco.mj_forward(m, d)
            return r
    strokes = []
    for k in range(n):
        E = sc.cloth("cover1")[hem]
        c = E.mean(axis=0)
        R = S._quat_mat(act["right"]["quat"])
        act["right"]["pos"] = (c + [0, 0, 0.02] - R @ S.dex5.GRASP["right"]).tolist()
        for _ in range(40):
            tick(act)
        sc.pinch.close(sc.d, "right", ("cover1",), {"cover1": hem}, radius=2.0, max_pts=len(hem))
        sc.grip["right"], act["right"]["grip"] = 1.0, 1
        o0, d0 = np.median(sc.cloth("cover1")[hem][:, 1]), sc.cloth("duvet1")[:, 1].mean()
        p0 = np.asarray(act["right"]["pos"])
        peak = 0.0
        for j in range(1, 46):
            act["right"]["pos"] = (p0 + [0, -0.3 * j / 45, 0]).tolist()
            tick(act)
            rows = np.isin(d.efc_id, sc.pinch.held["right"]) & (d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
            peak = max(peak, float(np.linalg.norm(d.efc_force[rows].reshape(-1, 3).sum(axis=0))) if rows.any() else 0)
        sc.pinch.open(sc.d, "right")
        sc.grip["right"], act["right"]["grip"] = 0.0, 0
        act["right"]["pos"] = (np.asarray(act["right"]["pos"]) + [0, 0, 0.15]).tolist()
        for _ in range(20):
            tick(act)
        sco = sc.score()
        strokes.append({"inside": sco["inside"], "on_bed": sco["on_bed"], "peak_n": round(peak, 1),
                        "opening_m": round(float(np.median(sc.cloth("cover1")[hem][:, 1]) - o0), 3),
                        "duvet_m": round(float(sc.cloth("duvet1")[:, 1].mean() - d0), 3)})
    return {"start_inside": sc.start_score["inside"], "squeeze": sq, "strokes": strokes}


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
