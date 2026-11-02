"""Task: put the duvet in its cover. The duvet lies on the made bed with the new cover started over its head end
(about 40 % on, linen.py); the robot pulls the cover down over the rest, standing beside the bed, the way one person
does it alone: grip a hand's width of the opening on both layers with each hand, pull 0.3 m toward the foot, let
go; two strokes, then walk round the foot of the bed and do the other side. One side alone stalls at 45 % (measured):
the two sides have to take turns.

    .venv/bin/python duvet_cover.py [--robot r1]

Measured: how much of the duvet's length is inside the cover, how far the duvet itself slid, falls.
"""

from __future__ import annotations

import json

import numpy as np

import apartment as A
import bags
import linen as L
from sim import Fell, Sim, cli

STROKE = 0.4          # m per pull (bench: 0.4 m strokes reached 88 % in 8, 0.3 m 83 %)
PER_SIDE = 2          # strokes before changing sides
GOAL = 0.95


def run(opts: dict, summary: str | None) -> dict:
    lay = opts.get("layout", A.L)
    sim = Sim(**opts, start=lay.start, linen=("cover",), cloths=("sheet",))
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    foot = cy - bl / 2
    top = lay.mattress_top
    op = bags.opening(L.S.cover_count)
    duvet_c = L.cover_place(lay)
    half = L.S.duvet_size[1] / 2
    result = {"task": "duvet_cover", "robot": sim.robot}

    def duvet_center():
        return sim.cloth_xyz("duvet").mean(axis=0)

    def inside():
        return L.inside(sim.m, sim.d, "cover", L.S.cover_count, duvet_center(), 0.0, half)

    def edge_y():
        return float(np.median(sim.cloth_xyz("cover")[op, 1]))

    def side_pose(side):
        sign = 1 if side == "right" else -1
        return cx + sign * (bw / 2 + 0.25), (np.pi if side == "right" else 0.0)

    try:
        sim.caption = "the duvet lies on the bed, the new cover started over its head end"
        sim.hold(1.0)
        d0 = duvet_center()
        result["inside_start"] = inside()
        sim.caption = "walk to the bedroom"
        for wx, wy in lay.route_bed:
            sim.walk_to(wx, wy, tol=0.15)
        side = "right"
        strokes, best, stale = 0, inside(), 0
        while strokes < 16 and inside() < GOAL and stale < 4:
            x_side, yaw = side_pose(side)
            sign = 1 if side == "right" else -1
            sim.caption = f"{side} side of the bed: pull the cover down ({inside():.0%} on)"
            sim.walk_to(x_side, edge_y() - STROKE / 2, heading=yaw, tol=0.06)
            for _ in range(PER_SIDE):
                ey = edge_y()
                ez = float(np.median(sim.cloth_xyz("cover")[op, 2])) + 0.02
                edge_x = cx + sign * bw / 2
                # the outer hand near the bed edge, the inner one 0.3 m in, 0.16 m apart along the bed so the arms
                # are not stacked; facing the bed from the right side the left hand is toward the foot (-y)
                outer = np.array([edge_x - sign * 0.06, ey + 0.08, ez])
                inner = np.array([edge_x - sign * 0.30, ey - 0.08, ez])
                grips = {"right": outer, "left": inner} if side == "right" else {"left": outer, "right": inner}
                sim.reach_over(grips, 1.6, waist=True, clear=0.04)
                got = {h: sim.grab(h, cloths=("cover",), verts={"cover": op}, radius=0.35, max_pts=10) for h in grips}
                if any(got.values()):
                    sim.reach({h: sim.grasp_point(h) + np.array([0.0, -STROKE, 0.03]) for h in grips}, 1.6,
                              waist=True)
                for h in grips:
                    sim.release(h)
                strokes += 1
                now = inside()
                result.setdefault("inside_after_stroke", []).append(now)
                stale = 0 if now > best + 0.01 else stale + 1
                best = max(best, now)
                if now >= GOAL or stale >= 4:
                    break
                # arms in before stepping (side-stepping with them still out over the bed tipped the G1 over), and
                # never more than half a metre at a time
                sim.arms_home(0.6)
                here = sim.r.base_pos(sim.d)
                sim.step_to(x_side, float(np.clip(edge_y() - STROKE / 2, here[1] - 0.5, here[1] + 0.2)), tol=0.05,
                            timeout=6)
            sim.arms_home(0.8)
            if inside() >= GOAL or stale >= 4:
                break
            # walk round the foot of the bed to the other side
            sim.caption = "walk round the foot of the bed"
            here = sim.r.base_pos(sim.d)
            sim.step_to(here[0], foot - 0.55, tol=0.08, timeout=10)
            side = "left" if side == "right" else "right"
            nx, nyaw = side_pose(side)
            sim.walk_to(nx, foot - 0.55, heading=nyaw, tol=0.1)
        result["strokes"] = strokes
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    result["inside_end"] = inside()
    result["duvet_moved_m"] = round(float(np.linalg.norm(duvet_center()[:2] - d0[:2])), 3) if "inside_start" in result else None
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "duvet_cover")
