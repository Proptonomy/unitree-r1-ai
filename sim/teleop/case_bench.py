"""Can a pillow be drawn out of its case with honest grips? One game case spec (scene.CASE_SPEC) per run, two measures:

  pullout  case_off: the left hand holds the case's closed end, the right reaches in through the opening with its
           fingers pitched 45 degrees down (fingertips 1 cm short of the pillow's end), takes the pillow (grip mode
           duvet: the pillow) and draws it --pull m toward the foot, the left drawing the case --apart m toward the
           head meanwhile (both at ~0.35 m/s). The left hand's hold:
             seam   from above, 3 cm past the closed-end seam (the case's points there)
             level  fingers toward the foot, level with the seam, coming at it from the head side (both layers)
             in     from above, 2.5 cm in from the seam, over the case's empty end
  top      case_on: mode 'top' on the opening near the middle, lifted 0.12 m: the mouth at the hem over the bottom
           layer, and how far the bottom layer rose

Reported: the left's peak grip force and its points (top / bottom layer), the case's closed-end travel, the pillow's
travel, inside and the pillow on the bed after the pull; the case_on mouth.

    sim/household/.venv/bin/python sim/teleop/case_bench.py [--friction 0.5] [--width 0.60] [--hold seam|level|in]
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
    ap.add_argument("--friction", type=float, help="the case's friction (default: the game's, scene.CASE_SPEC, 0.5)")
    ap.add_argument("--width", type=float, help="the case's width, m (linen.S: 0.54)")
    ap.add_argument("--hold", choices=["seam", "level", "in"], default="seam")
    ap.add_argument("--case-nx", type=int, help="the case's grid points across (linen.S: 6)")
    ap.add_argument("--pitch", type=float, default=45.0)
    ap.add_argument("--pull", type=float, default=0.4, help="m the right hand draws the pillow toward the foot")
    ap.add_argument("--apart", type=float, default=0.0,
                    help="m the left hand draws the case toward the head meanwhile (hands moving apart)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stuff", action="store_true", help="case_on instead: hold the mouth open, stuff the pillow in")
    ap.add_argument("--mouth", type=float, default=0.16, help="stuff: m the opening's top layer is held over the bed")
    ap.add_argument("--push", type=float, default=0.25, help="stuff: m the pillow is pushed in per stroke")
    ap.add_argument("--draw", type=float, default=0.0, help="stuff: m the opening hand draws the case back per stroke")
    ap.add_argument("--tilt", type=float, default=0.0, help="stuff: degrees the pillow's entering end is lifted")
    ap.add_argument("--lift", type=float, default=0.0, help="stuff: m the held pillow is raised before the push")
    ap.add_argument("--regrip", action="store_true", help="stuff: the opening hand re-takes the top layer every stroke")
    ap.add_argument("--strokes", type=int, default=8)
    ap.add_argument("--liftpull", action="store_true",
                    help="case_on instead: raise the pillow's entering end, draw the case back over it (pillow_scenes"
                         "._lift_pull's method)")
    ap.add_argument("--hold-d", type=float, default=0.10, help="liftpull: m from the entering end the pillow is held")
    ap.add_argument("--raise", dest="raise_", type=float, default=0.06, help="liftpull: m the entering end is raised")
    ap.add_argument("--lp-pull", dest="pull_lp", type=float, default=0.35, help="liftpull: m the case is drawn per stroke")
    ap.add_argument("--task", default="case_on", help="the put-on task to play: case_on or case_on_started")
    ap.add_argument("--scoop-lift", type=float, default=0.0,
                    help="scoop: after stage 0, each stroke lifts the pillow's entering end this much (pivot about the "
                         "far bottom edge, held at its far end) while the left draws the case by the opening's corner "
                         "with both layers (auto, from the side); 0: draw the top layer over the pillow lying down")
    ap.add_argument("--corner-dx", type=float, default=0.30,
                    help="scoop-lift: m from the pillow's centre line to the left's grip on the opening's corner (the "
                         "case's side seam is at 0.27: just outside it the pillow is out of the fingers' reach)")
    ap.add_argument("--no-scoop", action="store_true", help="scoop: skip stage 0 (case_on_started: already in)")
    ap.add_argument("--air", action="store_true",
                    help="case_on instead: the right holds the bare pillow at its far end, lifted level --raise off the "
                         "bed, all episode; each stroke the left takes the opening (both layers, from the side) at the "
                         "pillow's height and draws the case --lp-pull m over it")
    ap.add_argument("--air-mode", default="auto", help="air: the left's grip mode at the opening (auto: both layers)")
    ap.add_argument("--scoop", action="store_true",
                    help="case_on instead: stroke 0 slides the case (both layers, low) under the pillow's raised "
                         "entering end and sets the pillow down on its bottom layer; then the top layer is drawn over "
                         "the held pillow")
    ap.add_argument("--scoop-z", type=float, default=0.02, help="scoop: m the opening is held over the bed")
    ap.add_argument("--scoop-in", type=float, default=0.15, help="scoop: m the opening ends under the raised end")
    ap.add_argument("--left-limit", type=float,
                    help="the opening (left) hand's fist limit, N, for this bench only (the game: manip.FIST_N, 40)")
    ap.add_argument("--level", action="store_true",
                    help="liftpull: raise the whole pillow level by --raise (instead of turning its entering end up)")
    ap.add_argument("--pin", action="store_true",
                    help="liftpull, two phases: draw only until the mouth is just past the raised end, set the pillow "
                         "down onto the bottom layer (pinning it), let go of it, then draw --pin-draw m more")
    ap.add_argument("--pin-draw", type=float, default=0.3, help="liftpull --pin: m drawn after the pillow is set down")
    ap.add_argument("--pin-hold", action="store_true",
                    help="liftpull --pin: the right hand takes the pillow again at its far end and holds it while the "
                         "left draws the second phase")
    ap.add_argument("--both-after", type=int, default=-1,
                    help="liftpull: from this stroke on the left takes both layers (auto) instead of the top one")
    a = ap.parse_args()
    os.environ["R1AI_HOUSEHOLD_CACHE"] = tempfile.mkdtemp(prefix="casebench-")
    import mujoco
    import numpy as np

    import scene as S
    L = S.L
    S.CACHE = L.CACHE.parent / "teleop"
    spec = S.CASE_SPEC
    if a.friction is not None:
        spec = dataclasses.replace(spec, case_friction=a.friction)
    if a.width is not None:
        spec = dataclasses.replace(spec, case_size=(a.width, spec.case_size[1]))
    if a.case_nx is not None:
        spec = dataclasses.replace(spec, case_count=(a.case_nx, spec.case_count[1]))
    S.CASE_SPEC = spec
    out = {"variant": {"task": a.task, "friction": L.CASE_FRICTION if spec.case_friction is None else spec.case_friction,
                       "case_size": spec.case_size, "case_count": spec.case_count, "hold": a.hold, "pitch": a.pitch,
                       "pull": a.pull,
                       "apart": a.apart}}
    t0 = time.time()
    if a.air:
        out["variant"].update({"raise": a.raise_, "draw": a.pull_lp, "air_mode": a.air_mode,
                               "left_limit": a.left_limit})
        out["air"] = air(S, a)
        out["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(out))
        return
    if a.scoop:
        out["variant"].update({"raise": a.raise_, "scoop_z": a.scoop_z, "scoop_in": a.scoop_in, "mouth": a.mouth,
                               "draw": a.pull_lp, "left_limit": a.left_limit, "scoop_lift": a.scoop_lift,
                               "no_scoop": a.no_scoop})
        out["scoop"] = scoop(S, a)
        out["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(out))
        return
    if a.liftpull:
        out["variant"].update({"mouth": a.mouth, "hold_d": a.hold_d, "raise": a.raise_, "pull": a.pull_lp,
                               "both_after": a.both_after, "pin": a.pin, "pin_draw": a.pin_draw,
                               "pin_hold": a.pin_hold, "level": a.level, "left_limit": a.left_limit})
        out["liftpull"] = liftpull(S, a)
        out["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(out))
        return
    if a.stuff:
        out["variant"].update({"mouth": a.mouth, "push": a.push, "draw": a.draw, "tilt": a.tilt, "lift": a.lift,
                               "regrip": a.regrip, "left_limit": a.left_limit})
        out["stuff"] = stuff(S, a)
        out["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(out))
        return

    def quat(side, yaw=np.pi / 2, pitch=0.0):
        q0 = S.palm_down_quat(side, yaw)
        ang = -np.radians(pitch) * (1 if abs(yaw - np.pi / 2) < 1e-6 else -1)
        qx = np.array([np.cos(ang / 2), np.sin(ang / 2), 0, 0])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qx, q0)
        return q

    # ---- pull-out ----
    sc = S.make_scene("case_off", threads=a.threads)
    sc.reset("case_off")
    act = sc.home()
    b = sc.m.body("pillow1").id
    hx, hy, hz = spec.pillow_half
    ql = quat("left", -np.pi / 2) if a.hold == "level" else quat("left")
    qr = quat("right", pitch=a.pitch)
    act["left"]["quat"], act["right"]["quat"] = ql.tolist(), qr.tolist()
    for _ in range(12):
        sc.tick(act)
    Gl = S._quat_mat(ql) @ S.dex5.GRASP["left"]
    FT = S._quat_mat(qr) @ np.array([S.FINGERS_POS[0] + S.FINGERS_HALF[0], S.FINGERS_POS[1], 0.0])

    def move(side, off, tgt, n):
        st = np.asarray(act[side]["pos"]) + off
        for i in range(1, n + 1):
            u = i / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            act[side]["pos"] = (st + u * (np.asarray(tgt) - st) - off).tolist()
            sc.tick(act)

    C = sc.cloth("case1")
    closed = S.bags.closed_end(spec.case_count)
    ce = C[closed].mean(axis=0)
    p0 = sc.d.xpos[b].copy()
    if a.hold == "seam":
        tgt = ce + [0, 0.03, 0.01]
        move("left", Gl, tgt + [0, 0, 0.12], 15)
        move("left", Gl, tgt, 12)
    elif a.hold == "level":
        tgt = ce + [0, 0.01, 0.0]
        move("left", Gl, tgt + [0, 0.20, 0.05], 15)
        move("left", Gl, tgt + [0, 0.06, 0.0], 12)
        move("left", Gl, tgt, 9)
    else:
        tgt = ce + [0, -0.025, 0.01]
        move("left", Gl, tgt + [0, 0, 0.12], 15)
        move("left", Gl, tgt, 12)
    act["left"]["grip"] = 1
    sc.tick(act)
    lk = sc.grip_kind["left"]
    lpts = [k for c, k in sc.held_points("left") if c == "case1"]
    lay = {"top": sum(k in sc.cover_top for k in lpts), "bottom": sum(k in sc.cover_bot and k not in sc.cover_top
                                                                       for k in lpts)}
    end = sc.d.xpos[b] + [0, -hy, 0]
    move("right", FT, end + [0, -0.15, 0.08], 18)
    move("right", FT, end + [0, -0.01, 0.0], 24)
    act["right"]["grip"], act["right"]["mode"] = 1, "duvet"
    sc.tick(act)
    rk = sc.grip_kind["right"]
    peak = 0.0
    st = np.asarray(act["right"]["pos"])
    sl = np.asarray(act["left"]["pos"])
    n = max(36, int((a.pull + a.apart) / 0.35 * 36))
    for i in range(1, n + 1):
        u = i / n
        u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        act["right"]["pos"] = (st + u * np.array([0, -a.pull, 0.02])).tolist()
        act["left"]["pos"] = (sl + u * np.array([0, a.apart, 0.01])).tolist()
        sc.tick(act)
        peak = max(peak, sc.hand_state()["left"]["grip_force"])
    left_after = len(sc.held_points("left"))
    for s in S.HANDS:
        act[s]["grip"] = 0
    for _ in range(15):
        sc.tick(act)
    sco = sc.score()
    out["pullout"] = {"left": lk, "left_points": lay, "left_points_after": left_after, "right": rk,
                      "left_peak_n": round(peak, 1), "left_limit_n": S.manip.FIST_N,
                      "case_end_travel_m": round(float(sc.cloth("case1")[closed].mean(axis=0)[1] - ce[1]), 3),
                      "pillow_travel_m": round(float(sc.d.xpos[b][1] - p0[1]), 3),
                      "inside": sco["inside"], "on_bed": sco["on_bed"], "success": sco["success"]}

    # ---- case_on, a top-only lift ----
    sc = S.make_scene(a.task, threads=a.threads)
    sc.reset(a.task)
    act = sc.home()
    G = S._quat_mat(np.asarray(act["right"]["quat"])) @ S.dex5.GRASP["right"]
    C = sc.cloth("case1")
    x0 = sc.place()[0]
    E = C[sc.hem_top]
    g = E[np.argmin(np.abs(E[:, 0] - x0))]
    nb = [k for k in sc.hem_bot if k not in sc.hem_top]
    inner = [k for k in sc.cover_bot if k not in sc.cover_top]
    z0 = C[inner, 2].copy()
    move("right", G, g + [0, 0, 0.12], 15)
    move("right", G, g + [0, 0, 0.025], 12)
    act["right"]["grip"], act["right"]["mode"] = 1, "top"
    sc.tick(act)
    pts = [k for c, k in sc.held_points("right") if c == "case1"]
    move("right", G, np.asarray(act["right"]["pos"]) + G + [0, 0, 0.12], 24)
    for _ in range(10):
        sc.tick(act)
    C = sc.cloth("case1")
    hz = float(C[pts, 2].mean()) if pts else float("nan")
    hxm = float(C[pts, 0].mean()) if pts else x0
    bz = float(C[nb, 2][np.argsort(np.abs(C[nb, 0] - hxm))[:2]].mean())
    out["top_lift"] = {"points": len(pts), "mouth_m": round(hz - bz, 3),
                       "bottom_rise_m": round(float((C[inner, 2] - z0).max()), 3)}
    out["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(out))


def air(S, a) -> dict:
    """case_on with the pillow off the bed (see --air): nothing presses the case's bottom layer onto the bed, so the
    whole case can slide over the pillow."""
    import numpy as np
    sc = S.make_scene(a.task, threads=a.threads)
    sc.reset(a.task)
    left_limit(sc, a)
    act = sc.home()
    hx, hy, hz = sc.spec.pillow_half
    b = sc.m.body("pillow1").id
    nb = [k for k in sc.hem_bot if k not in sc.hem_top]
    peak = [0.0]

    def g_off(side):
        return S._quat_mat(np.asarray(act[side]["quat"])) @ S.dex5.GRASP[side]

    def gp(side):
        return np.asarray(act[side]["pos"]) + g_off(side)

    def move(goals: dict, sec: float):
        st = {s: gp(s) for s in goals}
        n = max(1, int(sec * S.HZ))
        for i in range(1, n + 1):
            u = i / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                act[s]["pos"] = (st[s] + u * (np.asarray(g) - st[s]) - g_off(s)).tolist()
            sc.tick(act)
            peak[0] = max(peak[0], sc.hand_state()["left"]["grip_force"])

    def grip(side, on, mode="auto"):
        act[side]["grip"], act[side]["mode"] = int(on), mode
        sc.tick(act)
        return sc.grip_kind[side] if (sc.pinch.held[side] or sc.welded.get(side)) else ""

    x0 = sc.place()[0]
    p = sc.d.xpos[b].copy()
    fh = np.array([p[0] - 0.05, p[1] - hy + 0.06, p[2] + hz])
    move({"right": fh + [0, 0, 0.12]}, max(0.4, float(np.linalg.norm(fh + [0, 0, 0.12] - gp("right")))))
    move({"right": fh + [0, 0, -0.01]}, 0.4)
    rk = grip("right", True, "duvet")
    move({"right": gp("right") + [0, 0, a.raise_]}, 0.8)
    strokes = []
    for k in range(a.strokes):
        peak[0] = 0.0
        pz = float(sc.d.xpos[b][2])
        C = sc.cloth("case1")
        E = C[sc.hem]
        g = E[np.argmin(np.abs(E[:, 0] - x0) - 0.3 * E[:, 2])]
        # from the head side, level with the opening, fingers... the hand comes at the edge from above-front
        move({"left": g + [0, 0, 0.12]}, max(0.4, float(np.linalg.norm(g + [0, 0, 0.12] - gp("left")))))
        move({"left": g + [0, 0.02, 0.0]}, 0.4)
        lk = grip("left", True, a.air_mode)
        y0 = float(np.median(sc.cloth("case1")[nb, 1]))
        hem0 = float(np.median(sc.cloth("case1")[sc.hem_top, 1]))
        move({"left": [g[0], g[1], pz]}, 0.4)                                # the opening up to the pillow's height
        move({"left": gp("left") + [0, -a.pull_lp, 0.0]}, max(0.9, a.pull_lp / 0.3))
        grip("left", False)
        move({"left": gp("left") + [0, 0, 0.1]}, 0.3)
        C = sc.cloth("case1")
        sco = sc.score()
        strokes.append({"inside": sco["inside"], "on_bed": sco["on_bed"], "left": lk, "right": rk,
                        "right_holding": sc.hand_state()["right"]["holding"], "left_peak_n": round(peak[0], 1),
                        "pillow_z": round(float(sc.d.xpos[b][2]), 3),
                        "hem_dy": round(float(np.median(C[sc.hem_top, 1])) - hem0, 3),
                        "bottom_hem_dy": round(float(np.median(C[nb, 1])) - y0, 3)})
        if sco["inside"] >= 0.9:
            break
    # set the pillow down and let go
    move({"right": gp("right") - [0, 0, a.raise_]}, 0.8)
    grip("right", False)
    for _ in range(15):
        sc.tick(act)
    sco = sc.score()
    return {"start_inside": sc.start_score["inside"], "strokes": strokes, "end": sco, "success": bool(sco["success"]),
            "sim_s": round(sc.t, 1)}


def scoop(S, a) -> dict:
    """case_on: (0) the right hand takes the bare pillow 0.12 m from its entering end and turns it about its far
    bottom edge so that end rises --raise; the left takes the opening from above with every layer it reaches (auto:
    both), and drags the case toward the foot --scoop-z over the bed until the opening is --scoop-in under the raised
    end (the bottom layer slides under it); the pillow is set down on the bottom layer, both let go. (1..) the right
    holds the bare pillow at its far end; the left takes the opening's top layer (mode top), lifts it to --mouth and
    draws it --lp-pull m over the pillow; both let go."""
    import mujoco
    import numpy as np
    sc = S.make_scene(a.task, threads=a.threads)
    sc.reset(a.task)
    left_limit(sc, a)
    act = sc.home()
    hx, hy, hz = sc.spec.pillow_half
    b = sc.m.body("pillow1").id
    top_ = sc.lay.mattress_top
    nb = [k for k in sc.hem_bot if k not in sc.hem_top]
    peak = [0.0]

    def g_off(side):
        return S._quat_mat(np.asarray(act[side]["quat"])) @ S.dex5.GRASP[side]

    def gp(side):
        return np.asarray(act[side]["pos"]) + g_off(side)

    def move(goals: dict, sec: float, wrist: dict | None = None, quats: dict | None = None):
        st = {s: gp(s) for s in goals}
        sw = {s: np.asarray(act[s]["pos"]) for s in (wrist or {})}
        q0 = {s: np.asarray(act[s]["quat"]) for s in (quats or {})}
        n = max(1, int(sec * S.HZ))
        for i in range(1, n + 1):
            u = i / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, q1 in (quats or {}).items():
                act[s]["quat"] = S._slerp(q0[s], q1, u).tolist()
            for s, g in goals.items():
                act[s]["pos"] = (st[s] + u * (np.asarray(g) - st[s]) - g_off(s)).tolist()
            for s, w in (wrist or {}).items():
                act[s]["pos"] = (sw[s] + u * (np.asarray(w) - sw[s])).tolist()
            sc.tick(act)
            peak[0] = max(peak[0], sc.hand_state()["left"]["grip_force"])

    def far_time(side, g):
        return max(0.4, float(np.linalg.norm(np.asarray(g) - gp(side))))

    def grip(side, on, mode="auto"):
        act[side]["grip"], act[side]["mode"] = int(on), mode
        sc.tick(act)
        return sc.grip_kind[side] if (sc.pinch.held[side] or sc.welded.get(side)) else ""

    def log(stage, lk, rk, y_bot0, p):
        C = sc.cloth("case1")
        sco = sc.score()
        strokes.append({"stage": stage, "inside": sco["inside"], "on_bed": sco["on_bed"], "left": lk, "right": rk,
                        "left_peak_n": round(peak[0], 1), "pillow_dy": round(float(sc.d.xpos[b][1] - p[1]), 3),
                        "pillow_z": round(float(sc.d.xpos[b][2]), 3),
                        "bottom_hem_dy": round(float(np.median(C[nb, 1])) - y_bot0, 3),
                        "hem_y": round(float(np.median(C[sc.hem_top, 1])), 3),
                        "bottom_hem_y": round(float(np.median(C[nb, 1])), 3)})

    strokes = []
    x0 = sc.place()[0]
    # ---- stage 0: the scoop ----
    if not a.no_scoop:
        p = sc.d.xpos[b].copy()
        hold = np.array([p[0] - 0.05, p[1] + hy - 0.12, p[2] + hz])
        move({"right": hold + [0, 0, 0.12]}, far_time("right", hold + [0, 0, 0.12]))
        move({"right": hold + [0, 0, -0.01]}, 0.4)
        rk = grip("right", True, "duvet")
        far = np.array([p[0], p[1] - hy, top_])
        th = float(np.arcsin(min(0.9, a.raise_ / (2 * hy))))
        qr = np.array([np.cos(th / 2), np.sin(th / 2), 0, 0])
        w = np.asarray(act["right"]["pos"])
        w_up = far + S._quat_mat(qr) @ (w - far)
        q_up = np.zeros(4)
        mujoco.mju_mulQuat(q_up, qr, np.asarray(act["right"]["quat"]))
        move({}, 0.6, wrist={"right": w_up}, quats={"right": q_up})
        C = sc.cloth("case1")
        E = C[sc.hem_top]
        g = E[np.argmin(np.abs(E[:, 0] - x0))]
        move({"left": g + [0, 0, 0.10]}, far_time("left", g + [0, 0, 0.10]))
        move({"left": g + [0, 0, 0.025]}, 0.3)
        lk = grip("left", True, "auto")
        y_bot0 = float(np.median(sc.cloth("case1")[nb, 1]))
        end_y = float(sc.d.xpos[b][1] + hy * np.cos(th))
        hem_y = float(np.median(sc.cloth("case1")[sc.hem_top, 1]))
        d = max(0.0, hem_y - (end_y - a.scoop_in))
        gl = gp("left")
        move({"left": [gl[0], gl[1], top_ + a.scoop_z]}, 0.3)
        move({"left": [gl[0], gl[1] - d, top_ + a.scoop_z]}, max(0.8, d / 0.25))
        # set the pillow down on the bottom layer
        move({}, 0.6, wrist={"right": w}, quats={"right": S.palm_down_quat("right")})
        for s in S.HANDS:
            grip(s, False)
        move({"left": gp("left") + [0, 0, 0.1], "right": gp("right") + [0, 0, 0.1]}, 0.3)
        log("scoop", lk, rk, y_bot0, p)
    # ---- stages 1..: hold the pillow at its far end; draw the top layer over it lying down, or (--scoop-lift) lift
    # its entering end off the bottom layer and draw the case by the opening's corner with both layers ----
    for k in range(1, a.strokes + (1 if a.no_scoop else 0)):
        if sc.score()["success"]:
            break
        peak[0] = 0.0
        p = sc.d.xpos[b].copy()
        fh = np.array([p[0] - 0.05, p[1] - hy + 0.06, p[2] + hz])
        move({"right": fh + [0, 0, 0.1]}, far_time("right", fh + [0, 0, 0.1]))
        move({"right": fh + [0, 0, -0.01]}, 0.3)
        rk = grip("right", True, "duvet")
        C = sc.cloth("case1")
        if a.scoop_lift:
            far = np.array([p[0], p[1] - hy, top_])
            th = float(np.arcsin(min(0.9, a.scoop_lift / (2 * hy))))
            qr = np.array([np.cos(th / 2), np.sin(th / 2), 0, 0])
            w = np.asarray(act["right"]["pos"])
            q_up = np.zeros(4)
            mujoco.mju_mulQuat(q_up, qr, np.asarray(act["right"]["quat"]))
            move({}, 0.5, wrist={"right": far + S._quat_mat(qr) @ (w - far)}, quats={"right": q_up})
            E = C[sc.hem]
            g = E[np.argmin(np.abs(E[:, 0] - (x0 + a.corner_dx)) - 0.3 * E[:, 2])]     # the opening's corner
            tg = np.array([max(g[0], x0 + a.corner_dx), g[1], g[2]])     # from just outside the side seam
            move({"left": tg + [0, -0.2, 0.06]}, far_time("left", tg + [0, -0.2, 0.06]))
            move({"left": tg + [0, -0.08, 0.01]}, 0.4)
            move({"left": tg + [0, 0.02, 0.0]}, 0.3)
            lk = grip("left", True, "auto")
            y_bot0 = float(np.median(sc.cloth("case1")[nb, 1]))
            move({"left": gp("left") + [0, -a.pull_lp, 0.02]}, max(0.9, a.pull_lp / 0.3))
            grip("left", False)
            move({}, 0.5, wrist={"right": w}, quats={"right": S.palm_down_quat("right")})
        else:
            E = C[sc.hem_top]
            g = E[np.argmin(np.abs(E[:, 0] - x0))]
            move({"left": g + [0, 0, 0.10]}, far_time("left", g + [0, 0, 0.10]))
            move({"left": g + [0, 0, 0.025]}, 0.3)
            lk = grip("left", True, "top")
            y_bot0 = float(np.median(sc.cloth("case1")[nb, 1]))
            move({"left": [g[0], g[1], top_ + a.mouth]}, 0.5)
            move({"left": gp("left") + [0, -a.pull_lp, -a.mouth * 0.5]}, max(0.9, a.pull_lp / 0.3))
        for s in S.HANDS:
            grip(s, False)
        move({"left": gp("left") + [0, 0, 0.1], "right": gp("right") + [0, 0, 0.1]}, 0.3)
        log("draw", lk, rk, y_bot0, p)
    return {"start_inside": sc.start_score["inside"], "strokes": strokes, "success": bool(sc.score()["success"]),
            "sim_s": round(sc.t, 1)}


def left_limit(sc, a):
    """--left-limit: the opening hand's fist limit, set after every grip it makes (Scene._pin sets FIST_N)."""
    if not a.left_limit:
        return
    orig = sc._pin

    def pin(side, picks):
        n = orig(side, picks)
        if side == "left" and n:
            sc.pinch.hand_limit["left"] = a.left_limit
        return n
    sc._pin = pin


def liftpull(S, a) -> dict:
    """case_on as pillow_scenes._lift_pull: each stroke the right hand takes the bare pillow on top --hold-d m from
    its entering (head-ward) end (a pillow grip) and raises that end --raise m, the pillow pivoting about its far
    bottom edge (the far end stays on the bed); the left takes the opening's top layer (mode top; from --both-after on,
    every layer: auto), lifts it --mouth m over the bed, carries it over the raised end and draws the case --pull m
    back along the pillow (toward the foot); both let go and the pillow is set down."""
    import mujoco
    import numpy as np
    sc = S.make_scene(a.task, threads=a.threads)
    sc.reset(a.task)
    left_limit(sc, a)
    act = sc.home()
    hx, hy, hz = sc.spec.pillow_half
    b = sc.m.body("pillow1").id
    top_ = sc.lay.mattress_top
    nb = [k for k in sc.hem_bot if k not in sc.hem_top]

    def g_off(side):
        return S._quat_mat(np.asarray(act[side]["quat"])) @ S.dex5.GRASP[side]

    def gp(side):
        return np.asarray(act[side]["pos"]) + g_off(side)

    def move(goals: dict, sec: float, wrist: dict | None = None, quats: dict | None = None):
        """goals: grasp points; wrist: wrist positions (with quats, a turn about a pivot)."""
        st = {s: gp(s) for s in goals}
        sw = {s: np.asarray(act[s]["pos"]) for s in (wrist or {})}
        q0 = {s: np.asarray(act[s]["quat"]) for s in (quats or {})}
        n = max(1, int(sec * S.HZ))
        for i in range(1, n + 1):
            u = i / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, q1 in (quats or {}).items():
                act[s]["quat"] = S._slerp(q0[s], q1, u).tolist()
            for s, g in goals.items():
                act[s]["pos"] = (st[s] + u * (np.asarray(g) - st[s]) - g_off(s)).tolist()
            for s, w in (wrist or {}).items():
                act[s]["pos"] = (sw[s] + u * (np.asarray(w) - sw[s])).tolist()
            sc.tick(act)
            peak[0] = max(peak[0], sc.hand_state()["left"]["grip_force"])

    def grip(side, on, mode="auto"):
        act[side]["grip"], act[side]["mode"] = int(on), mode
        sc.tick(act)
        return sc.grip_kind[side] if (sc.pinch.held[side] or sc.welded.get(side)) else ""

    strokes = []
    peak = [0.0]
    x0 = sc.place()[0]
    for k in range(a.strokes):
        for s in S.HANDS:
            grip(s, False)
        peak[0] = 0.0
        act["right"]["quat"] = S.palm_down_quat("right").tolist()
        p = sc.d.xpos[b].copy()
        C = sc.cloth("case1")
        hem_y = float(np.median(C[sc.hem_top, 1]))
        # right: on top of the pillow, hold_d from its entering end, or just short of the opening if that has come
        # further (the case already over the end)
        hold_y = min(p[1] + hy - a.hold_d, hem_y - 0.08)
        hold = np.array([p[0] - 0.05, hold_y, p[2] + hz])
        move({"right": hold + [0, 0, 0.12]}, max(0.4, float(np.linalg.norm(hold + [0, 0, 0.12] - gp("right")))))
        move({"right": hold + [0, 0, -0.01]}, 0.4)
        rk = grip("right", True, "duvet")
        # raise the entering end: turn the hand (and the welded pillow) about the far bottom edge
        far = np.array([p[0], p[1] - hy, top_])
        L_ = (p[1] + hy) - far[1]
        th = 0.0 if a.level else float(np.arcsin(min(0.9, a.raise_ / L_)))
        qr = np.array([np.cos(th / 2), np.sin(th / 2), 0, 0])
        Rr = S._quat_mat(qr)
        w = np.asarray(act["right"]["pos"])
        w_new = far + Rr @ (w - far) + ([0, 0, a.raise_] if a.level else 0)
        q_new = np.zeros(4)
        mujoco.mju_mulQuat(q_new, qr, np.asarray(act["right"]["quat"]))
        move({}, 0.6, wrist={"right": w_new}, quats={"right": q_new})
        # left: the opening (top layer, or both from --both-after on), up to the mouth, over the raised end, back
        C = sc.cloth("case1")
        E = C[sc.hem_top]
        both = a.both_after >= 0 and k >= a.both_after
        # the middle of the opening; for both layers its corner beside the pillow (from outside over the pillow both
        # layers would be a stack, or the pillow itself)
        g = E[np.argmin(np.abs(E[:, 0] - (x0 + (hx + 0.04 if both else 0.0))))]
        if both:
            move({"left": g + [0, -0.2, 0.06]}, 0.5)
            move({"left": g + [0, -0.08, 0.01]}, 0.4)
            move({"left": g + [0, 0.02, 0.0]}, 0.3)
        else:
            move({"left": g + [0, 0, 0.10]}, max(0.4, float(np.linalg.norm(g + [0, 0, 0.10] - gp("left")))))
            move({"left": g + [0, 0, 0.025]}, 0.3)
        lk = grip("left", True, "auto" if both else "top")
        if both and lk not in ("hem", "case"):        # not the case: let go and try the top layer instead
            grip("left", False)
            lk = grip("left", True, "top")
        end_y = float(sc.d.xpos[b][1] + hy * np.cos(th))
        move({"left": [g[0], max(g[1], end_y + 0.02), top_ + a.mouth]}, 0.6)
        y_bot0 = float(np.median(sc.cloth("case1")[nb, 1]))
        if a.pin:
            # phase 1: only until the mouth (the top layer's hem) is 5 cm past the raised end
            hem_y = float(np.median(sc.cloth("case1")[sc.hem_top, 1]))
            end_y = float(sc.d.xpos[b][1] + hy * np.cos(th))
            d1 = float(np.clip(hem_y - (end_y - 0.05), 0.0, a.pull_lp))
            if d1 > 0.01:
                move({"left": gp("left") + [0, -d1, 0.0]}, max(0.5, d1 / 0.3))
            # set the pillow down onto the bottom layer inside the mouth, and let go of it
            move({}, 0.5, wrist={"right": w}, quats={"right": S.palm_down_quat("right")})
            grip("right", False)
            move({"right": gp("right") + [0, 0, 0.12]}, 0.3)
            if a.pin_hold:
                # hold the pillow at its far end (bare) while the case is drawn over it
                pp = sc.d.xpos[b].copy()
                fh = np.array([pp[0] - 0.05, pp[1] - hy + 0.06, pp[2] + hz])
                move({"right": fh + [0, 0, 0.1]}, 0.4)
                move({"right": fh + [0, 0, -0.01]}, 0.3)
                grip("right", True, "duvet")
            # phase 2: keep drawing the top layer over the pillow, lowering toward it
            move({"left": gp("left") + [0, -a.pin_draw, -max(0.0, a.mouth - 0.15) * 0.5]}, max(0.9, a.pin_draw / 0.3))
        else:
            move({"left": gp("left") + [0, -a.pull_lp, -max(0.0, a.mouth - 0.2) * 0.5]}, max(0.9, a.pull_lp / 0.3))
            # set the pillow down, let go
            move({}, 0.5, wrist={"right": w}, quats={"right": S.palm_down_quat("right")})
        for s in S.HANDS:
            grip(s, False)
        move({"left": gp("left") + [0, 0, 0.1], "right": gp("right") + [0, 0, 0.1]}, 0.3)
        C = sc.cloth("case1")
        sco = sc.score()
        strokes.append({"inside": sco["inside"], "on_bed": sco["on_bed"], "right": rk, "left": lk,
                        "left_peak_n": round(peak[0], 1),
                        "pillow_dy": round(float(sc.d.xpos[b][1] - p[1]), 3), "pillow_z": round(float(sc.d.xpos[b][2]), 3),
                        "bottom_hem_dy": round(float(np.median(C[nb, 1])) - y_bot0, 3),
                        "hem_y": round(float(np.median(C[sc.hem_top, 1])), 3)})
        if sco["success"]:
            break
    return {"start_inside": sc.start_score["inside"], "strokes": strokes, "success": bool(sc.score()["success"]),
            "sim_s": round(sc.t, 1)}


def stuff(S, a) -> dict:
    """case_on, the user's method: the left hand pinches the opening's top layer (mode top) and holds it up at --mouth
    over the bed; each stroke the right hand takes the bare pillow on top near its foot-ward end (a pillow grip),
    lifts its entering end by --tilt degrees (the wrist pitched up about the bed's x axis), pushes it --push m into the
    mouth while the left draws the case --draw m back over it, lets go; again from the pillow's new far end."""
    import mujoco
    import numpy as np
    sc = S.make_scene(a.task, threads=a.threads)
    sc.reset(a.task)
    left_limit(sc, a)
    act = sc.home()
    spec = sc.spec
    peak = [0.0]
    hx, hy, hz = spec.pillow_half
    b = sc.m.body("pillow1").id
    top_ = sc.lay.mattress_top

    def g_off(side):
        return S._quat_mat(np.asarray(act[side]["quat"])) @ S.dex5.GRASP[side]

    def gp(side):
        return np.asarray(act[side]["pos"]) + g_off(side)

    def move(goals: dict, sec: float, quats: dict | None = None):
        st = {s: gp(s) for s in goals}
        q0 = {s: np.asarray(act[s]["quat"]) for s in (quats or {})}
        n = max(1, int(sec * S.HZ))
        for i in range(1, n + 1):
            u = i / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, q1 in (quats or {}).items():
                act[s]["quat"] = S._slerp(q0[s], q1, u).tolist()
            for s, g in goals.items():
                act[s]["pos"] = (st[s] + u * (np.asarray(g) - st[s]) - g_off(s)).tolist()
            sc.tick(act)
            peak[0] = max(peak[0], sc.hand_state()["left"]["grip_force"])

    def grip(side, on, mode="auto"):
        act[side]["grip"], act[side]["mode"] = int(on), mode
        sc.tick(act)
        return sc.grip_kind[side] if (sc.pinch.held[side] or sc.welded.get(side)) else ""

    def tilted(deg):
        q0 = S.palm_down_quat("right")
        ang = np.radians(deg)                 # + about world x: the fingers (and the held pillow's front) go up
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(ang / 2), np.sin(ang / 2), 0, 0]), q0)
        return q

    # the left hand: the opening's top layer, near the middle, from above; mode top; up to the mouth height
    C = sc.cloth("case1")
    x0 = sc.place()[0]
    E = C[sc.hem_top]
    g = E[np.argmin(np.abs(E[:, 0] - x0))]
    move({"left": g + [0, 0, 0.12]}, 0.5)
    move({"left": g + [0, 0, 0.025]}, 0.4)
    lk = grip("left", True, "top")
    move({"left": [g[0], g[1], top_ + a.mouth]}, 0.6)
    nb = [k for k in sc.hem_bot if k not in sc.hem_top]
    strokes = []
    for k in range(a.strokes):
        peak[0] = 0.0
        if k and a.regrip:
            # the opening hand lets go and takes the top layer again where the opening is now, back up to the mouth
            grip("left", False)
            C = sc.cloth("case1")
            E = C[sc.hem_top]
            g = E[np.argmin(np.abs(E[:, 0] - x0))]
            move({"left": g + [0, 0, 0.10]}, 0.4)
            move({"left": g + [0, 0, 0.025]}, 0.3)
            lk = grip("left", True, "top")
            move({"left": [g[0], g[1], top_ + a.mouth]}, 0.5)
        p = sc.d.xpos[b].copy()
        far = np.array([p[0] + 0.08, p[1] - hy + 0.06, p[2] + hz])      # on top, 6 cm in from the far end
        move({"right": far + [0, 0, 0.12]}, 0.5)
        move({"right": far + [0, 0, -0.01]}, 0.4)
        rk = grip("right", True, "duvet")
        if a.tilt or a.lift:
            move({"right": gp("right") + [0, 0, a.lift]}, 0.4, {"right": tilted(a.tilt)} if a.tilt else None)
        y_bot0 = float(np.median(sc.cloth("case1")[nb, 1]))
        lp = gp("left")
        move({"right": gp("right") + [0, a.push, 0.0], "left": lp + [0, -a.draw, 0.0]}, max(0.8, (a.push + a.draw) / 0.3))
        grip("right", False)
        act["right"]["quat"] = S.palm_down_quat("right").tolist()
        move({"right": gp("right") + [0, 0, 0.15]}, 0.4)
        C = sc.cloth("case1")
        sco = sc.score()
        strokes.append({"inside": sco["inside"], "on_bed": sco["on_bed"], "right": rk,
                        "left": sc.grip_kind["left"] if sc.pinch.held["left"] else "", "left_peak_n": round(peak[0], 1),
                        "pillow_dy": round(float(sc.d.xpos[b][1] - p[1]), 3),
                        "pillow_z": round(float(sc.d.xpos[b][2]), 3),
                        "bottom_hem_dy": round(float(np.median(C[nb, 1])) - y_bot0, 3),
                        "mouth_m": round(float(np.median(C[sc.hem_top, 2]) - np.median(C[nb, 2])), 3)})
        if sco["success"]:
            break
    return {"left": lk, "start_inside": sc.start_score["inside"], "strokes": strokes,
            "success": bool(sc.score()["success"]), "sim_s": round(sc.t, 1)}


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
