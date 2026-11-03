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
    ap.add_argument("--friction", type=float, help="the case's friction (default: linen.CASE_FRICTION, 0.8)")
    ap.add_argument("--width", type=float, help="the case's width, m (linen.S: 0.54)")
    ap.add_argument("--hold", choices=["seam", "level", "in"], default="seam")
    ap.add_argument("--pitch", type=float, default=45.0)
    ap.add_argument("--pull", type=float, default=0.4, help="m the right hand draws the pillow toward the foot")
    ap.add_argument("--apart", type=float, default=0.0,
                    help="m the left hand draws the case toward the head meanwhile (hands moving apart)")
    ap.add_argument("--threads", type=int, default=2)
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
    S.CASE_SPEC = spec
    out = {"variant": {"friction": a.friction if a.friction is not None else L.CASE_FRICTION,
                       "case_size": spec.case_size, "hold": a.hold, "pitch": a.pitch, "pull": a.pull,
                       "apart": a.apart}}
    t0 = time.time()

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
    sc = S.make_scene("case_on", threads=a.threads)
    sc.reset("case_on")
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


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
