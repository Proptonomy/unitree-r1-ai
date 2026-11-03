"""Does the duvet cover slide? One cloth variant per run, in the teleop scene (linen's side model with the frame,
headboard and wall, one duvet and cover centred on the bed: scene.SPEC), these measures:

  settle   the cover fully on (as the side model builds it), nothing held, 10 s: the duvet's top and the cover's
           peak against the duvet lying flat (its place height); the duvet's squeeze at rest
  squeeze  the duvet's contacts with the cover and with the mattress, summed normal force (the duvet rests on the
           cover's bottom layer, never on the mattress; compare with its weight)
  pull     the docs' bench stroke (docs/household-sim.md): from the cover_on start, the whole opening (both layers)
           pinned to one hand and pulled 0.3 m toward the foot; inside per stroke and the duvet's travel. Free, a pull
           on both layers carries the duvet along (it lies on the bottom layer); so also
  held     the same with the whole duvet held still (kinematically), and the peak force on the hand
  honest   a scripted player with the game's own grips (scene.grab: line of sight, fist limit): the left hand goes in
           through the opening at the duvet's height and holds the duvet (duvet first), the right hand takes the
           opening's edge from the foot side and pulls it 0.3 m toward the foot; both let go; again. Inside per stroke
           and what each grip became

Variants: the cover's friction (bags.BAG_FRICTION), the edge constraints' time constant (bags.EDGE_SOLREF), edges
on/off, and any linen.Spec field (--spec JSON over scene.SPEC, or --nordic for linen.NORDIC). Start states are
rebuilt per variant in a cache of their own.

    sim/household/.venv/bin/python sim/teleop/cloth_bench.py [--nordic] [--spec '{"cover_gap": 0.07}'] [--mu 0.1]
        [--edge-tc 0.02] [--edges off] [--strokes 5] [--skip pull,held]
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
    ap.add_argument("--nordic", action="store_true", help="start from linen.NORDIC instead of scene.SPEC")
    ap.add_argument("--spec", default="{}", help="linen.Spec fields to override, as JSON")
    ap.add_argument("--strokes", type=int, default=5)
    ap.add_argument("--skip", default="", help="measures to skip: pull, held, honest, settle")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=None, help="the solver's iteration cap (default: the model's 30)")
    ap.add_argument("--hold", choices=["inside", "head"], default="head",
                    help="honest player's holding hand: in through the opening (the duvet alone), or the cover and the "
                         "duvet together at the head end (a stack grip: the closed end stays on the duvet's head)")
    a = ap.parse_args()
    over = json.loads(a.spec)
    os.environ["R1AI_HOUSEHOLD_CACHE"] = tempfile.mkdtemp(prefix="clothbench-")
    import numpy as np

    import scene as S
    L, bags = S.L, S.bags
    S.CACHE = L.CACHE.parent / "teleop"
    if a.mu is not None:
        d = list(bags.bag_xml.__defaults__)
        d[-1] = a.mu                         # friction: the last default (bound when bag_xml was defined)
        bags.bag_xml.__defaults__ = tuple(d)
        bags.BAG_FRICTION = a.mu
    if a.edge_tc is not None:
        bags.EDGE_SOLREF = a.edge_tc
    spec = L.NORDIC if a.nordic else S.SPEC
    spec = dataclasses.replace(spec, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in over.items()})
    S.SPEC = spec
    skip = set(filter(None, a.skip.split(",")))
    out = {"variant": {"mu": bags.BAG_FRICTION, "edge_tc": bags.EDGE_SOLREF, "edges": a.edges,
                       "iterations": a.iterations, **spec.__dict__}}
    # clearance: per side across, and the headroom over the duvet's long edge (top layer between the seam at
    # mid-height and the first inner column at +gap) against the duvet's and the cover's radii
    cw, dw, nx, gap = spec.cover_size[0], spec.duvet_size[0], spec.cover_count[0], spec.cover_gap
    col = cw / (nx - 1)
    side = (cw - dw) / 2
    out["clearance"] = {"per_side_m": round(side, 3), "grid_across_m": round(col, 3),
                        "headroom_at_duvet_edge_m": round(gap * min(1.0, side / col), 4),
                        "needed_m": round(spec.duvet_radius + spec.cover_radius, 4),
                        "mouth_room_for_palm_m": round(2 * gap - 2 * spec.cover_radius - 2 * spec.duvet_radius, 4)}
    t0 = time.time()
    sc = S.Scene(edges=a.edges == "on", threads=a.threads, iterations=a.iterations)
    out["verts"] = {"duvet": len(sc.cloth("duvet1")), "cover": len(sc.cloth("cover1"))}
    out["variant"]["iterations"] = int(sc.m.opt.iterations)
    out["weight_n"] = round(spec.duvet_mass * 9.81, 1)
    import mujoco
    m, d = sc.m, sc.d
    if "settle" not in skip:
        mujoco.mj_resetData(m, d)
        sc._constraints()
        sc._park()
        top0 = S._support(sc.lay, spec)["places"][0][2]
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
    fist = S.manip.FIST_N
    if "honest" not in skip:
        th = time.time()
        out["honest"] = honest(sc, max(a.strokes, 8), a.hold)
        out["honest"]["rtf"] = round(out["honest"]["sim_s"] / (time.time() - th), 2)
        out["honest"]["ncon_end"] = int(sc.d.ncon)
    S.manip.FIST_N = 1e6
    if "pull" not in skip:
        out["pull"] = pull(sc, a.strokes, held=False)
    if "held" not in skip:
        out["held_pull"] = pull(sc, a.strokes, held=True)
    S.manip.FIST_N = fist
    out["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(out))


def honest(sc, n: int, hold: str = "head") -> dict:
    """The scripted player with the game's grips (see the module docstring). Returns inside per stroke and the grips."""
    import numpy as np
    S = sys.modules["scene"]
    sc.reset("cover_on")
    act = sc.home()
    q = {s: np.asarray(act[s]["quat"]) for s in S.HANDS}
    G = {s: S._quat_mat(q[s]) @ S.dex5.GRASP[s] for s in S.HANDS}
    # palm centre and palm bottom relative to the wrist, for a palm-down hand
    P = {s: S._quat_mat(q[s]) @ np.array([S.PALM_POS[0], (-1 if s == "left" else 1) * S.PALM_POS[1], 0]) for s in S.HANDS}

    def gp(s):
        return np.asarray(act[s]["pos"]) + G[s]

    def move_wrist(goals, sec):
        st = {s: np.asarray(act[s]["pos"]) for s in goals}
        k = max(1, int(sec * S.HZ))
        for i in range(1, k + 1):
            u = i / k
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                act[s]["pos"] = (st[s] + u * (np.asarray(g) - st[s])).tolist()
            sc.tick(act)

    def move(goals, sec):          # grasp points to world points
        move_wrist({s: np.asarray(g) - G[s] for s, g in goals.items()}, sec)

    def grip(s, on, mode="auto"):
        act[s]["grip"], act[s]["mode"] = int(on), mode
        sc.tick(act)
        return sc.grip_kind[s] if sc.pinch.held[s] else ""

    strokes = []
    for k in range(n):
        C, D = sc.cloth("cover1"), sc.cloth("duvet1")
        x0 = float(D[:, 0].mean())
        E = C[sc.hem]
        ey = float(np.median(E[:, 1]))
        near = np.abs(D[:, 1] - ey) < 0.3
        dtop = float(np.median(D[near, 2])) + sc.spec.duvet_radius if near.any() else sc.lay.mattress_top + 0.1
        xl = x0 - 0.3 * sc.spec.duvet_size[0] / 0.74 * 0.5
        if hold == "inside" or k == 0:
            if hold == "inside":
                # left hand: palm just over the duvet's top at the mouth, in front of it, then in through the opening
                wz = dtop + 0.006 + S.PALM_HALF[1] - P["left"][2]
                move_wrist({"left": [xl - P["left"][0], ey - 0.3, wz + 0.15]}, 0.5)
                move_wrist({"left": [xl - P["left"][0], ey - 0.3, wz]}, 0.4)
                move_wrist({"left": [xl - P["left"][0], ey + 0.12 - P["left"][1], wz]}, 0.7)
                lk = grip("left", True, "duvet")
            else:
                # left hand: on the stack 0.25 m from the duvet's head end, pressed onto it, closed: cover + duvet
                hy = float(D[:, 1].max()) - 0.25
                top = sc.surface_below(np.array([xl, hy, 2.0])) or dtop
                move_wrist({"left": [xl - P["left"][0], hy - P["left"][1], top + 0.15 - P["left"][2]]}, 0.5)
                move_wrist({"left": [xl - P["left"][0], hy - P["left"][1], top - 0.01 - P["left"][2]]}, 0.5)
                lk = grip("left", True)
        else:
            lk = sc.grip_kind["left"] if sc.pinch.held["left"] else ""
        # right hand: the opening's edge, from the foot side just above it
        E = sc.cloth("cover1")[sc.hem]
        xr = x0 + (x0 - xl) * (1 if k % 2 == 0 else -0.6)      # the opening's two sides take turns
        g = E[np.argmin(np.abs(E[:, 0] - xr) - 0.3 * E[:, 2])]
        move({"right": g + [0, -0.2, 0.06]}, 0.5)
        move({"right": g + [0, -0.08, 0.01]}, 0.4)
        move({"right": g + [0, 0.02, 0.0]}, 0.3)
        rk = grip("right", True)
        rpts = [k_ for c_, k_ in sc.held_points("right") if c_ == "cover1"]
        rlay = {"top": sum(k_ in sc.hem_top for k_ in rpts), "bottom": sum(k_ in sc.hem_bot and k_ not in sc.hem_top for k_ in rpts)}
        rdist = round(float(np.linalg.norm(gp("right") - g)), 3)
        move({"right": gp("right") + [0, -0.3, 0.04]}, 1.2)
        grip("right", False)
        move({"right": gp("right") + [0, 0, 0.15]}, 0.3)
        if hold == "inside":
            grip("left", False)
            move_wrist({"left": np.asarray(act["left"]["pos"]) + [0, -0.4, 0.0]}, 0.6)
            move_wrist({"left": np.asarray(act["left"]["pos"]) + [0, 0, 0.15]}, 0.3)
        sco = sc.score()
        strokes.append({"inside": sco["inside"], "on_bed": sco["on_bed"], "left": lk, "right": rk,
                        "right_points": len(rpts), "right_layers": rlay, "right_grasp_to_edge_m": rdist,
                        "duvet_y": round(float(sc.cloth("duvet1")[:, 1].mean()), 3)})
        if sco["success"]:
            break
    return {"hold": hold, "start_inside": sc.start_score["inside"], "strokes": strokes, "success": bool(sc.score()["success"]),
            "sim_s": round(sc.t, 1)}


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
