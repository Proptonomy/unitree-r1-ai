"""Task: strip the bed, all of it: the bed as found has two pillows in their old pillowcases at the head, two duvets
in their old duvet covers and the old bottom sheet (old linen grey). The robot
  1. takes each pillow out of its case: holds the pillow (through the case) from the side of the bed and side-steps
     toward the foot, so the pillow slides out through the case's opening (bodiless bench: out in 3-4 strokes);
     the empty case goes into the laundry basket;
  2. takes each duvet out of its cover: at the foot of the bed one hand holds the cover's opening, the other pulls the
     duvet out over the foot edge, down and back, stroke after stroke (bench: about 7 % of the duvet a stroke; one
     long pull with the cover held empties it, but a robot cannot hold the cover still and walk 1.8 m back);
     the empty cover goes into the basket;
  3. takes the sheet off (pinch the hanging foot end, walk backwards) and brings it to the basket.
Success (judge.py): both pillows and both duvets out (at most 10 % inside), the sheet off the mattress, at least 60 %
of the old linen inside the laundry basket, no fall: "not just everything on the floor" (the user, 2026-11-03).

    .venv/bin/python strip_bed.py --video out/strip_bed.mp4 --summary out/strip_bed.json

Prints one JSON line per event and a summary: whether it fell, how much of the sheet is still on the bed and how
much is in the basket. Nothing is scripted in joint space: the walking is Unitree's policy driven by velocity
commands, the arms are inverse kinematics to points on the cloth found in the simulation.
"""

from __future__ import annotations

import json

import numpy as np

import apartment as A
import strokes
from sim import Fell, Sim, cli


def foot_points(sim: Sim, xs=(-0.25, 0.25)) -> dict:
    """One point on the sheet per hand at the foot of the bed (left = -x when facing +y), the one this robot's arm
    reaches best from where it stands: candidates on top of the mattress just behind its edge and where the sheet
    hangs over the edge, scored by the arm's inverse kinematics (the G1 reaches the top; the R1, shorter-armed with no
    waist pitch, takes the edge)."""
    p = sim.cloth_xyz()
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    top = sim.layout.mattress_top
    near = p[(p[:, 1] > foot - 0.08) & (p[:, 1] < foot + 0.3) & (p[:, 2] > top - 0.2)]
    out = {}
    for side, dx in zip(("left", "right"), xs):
        cand = near[np.argsort(np.abs(near[:, 0] - (cx + dx)))[:8]]
        scores = []
        for q in cand:
            sim.ik.solve(sim.d, {side: q + [0, 0, 0.01]}, waist=True, iters=60)
            scores.append(sim.ik.err[side] + 0.2 * abs(q[0] - (cx + dx)))
        out[side] = cand[int(np.argmin(scores))]
    return out


def strip(sim: Sim, result: dict):
    """The job itself from wherever the robot stands in the bedroom: to the foot of the bed, pinch, pull, let go
    beside the basket (autoclean.py chains it after navigating there)."""
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    sim.caption = "walk to the foot of the bed"
    sim.walk_to(cx, foot - 0.30, heading=np.pi / 2)

    sim.caption = "reach for the hanging end of the sheet"
    pts = foot_points(sim)
    result["grasp_targets"] = {s: [round(float(v), 3) for v in p] for s, p in pts.items()}
    err = sim.reach_over({s: p + np.array([0, 0.0, 0.01]) for s, p in pts.items()}, 2.5, waist=True)
    for _ in range(2):
        if max(err.values()) <= 0.06:
            break
        # out of reach from here (the R1 has shorter arms and no waist pitch): step closer and try again
        short = max(err.values())
        result["stepped_closer_m"] = round(result.get("stepped_closer_m", 0) + min(short, 0.12), 3)
        sim.arms_home(0.8)
        here = sim.r.base_pos(sim.d)
        sim.step_to(here[0], here[1] + min(short, 0.12), tol=0.03)
        pts = foot_points(sim)
        err = sim.reach_over({s: p + np.array([0, 0.0, 0.01]) for s, p in pts.items()}, 2.5, waist=True)
    for side in ("left", "right"):   # no cloth within the pinch yet: press the fingers down into it
        near = sim.pinch.nearest(sim.d, side)
        if near and near[0][0] > 0.09:
            sim.reach({side: sim.grasp_point(side) + np.array([0.0, 0.03, -0.05])}, 0.8, waist=True)
    sim.caption = "pinch"
    got = {s: sim.grab(s) for s in ("left", "right")}
    result["pinched_vertices"] = got
    if not any(got.values()):
        raise RuntimeError("nothing within reach to pinch")

    sim.caption = "pull: walk backwards holding the sheet"
    # No lift first: lifting the pinched end up and back tipped the G1 forward onto the bed (measured); walking
    # back with the hands where they pinched drags the sheet off at about 0.17 m/s, pillow and all.
    sim.walk_to(cx, max(foot - 2.3, sim.layout.bed_wall_y + 0.45), tol=0.12, timeout=40, backwards=True, vmax=0.3)
    result["sheet_on_bed_after_pull"] = sim.cloth_on_bed()

    sim.caption = "stand still"
    # the robot leans back against the sheet while it pulls; lifting the gathered sheet then pulled 20 N on each
    # pinch, both slipped and the G1 fell over backwards (measured). It carries it as it holds it instead.
    sim.hold(1.0)
    sim.caption = "side-step to the laundry basket"
    # Turning with the sheet in hand wraps it round the legs: the G1 tripped (measured). The basket is beside
    # the end of the pull, so the robot side-steps to it without turning and drops the sheet at its side.
    bx, by = sim.layout.basket
    held = [s for s in ("left", "right") if sim.pinch.held[s]]
    if held:   # the sheet is off the bed now and light: raise its edge a little so the feet don't step on it
        sim.reach({s: sim.grasp_point(s) + np.array([0.0, -0.05, 0.10]) for s in held}, 2.0)
    here = sim.r.base_pos(sim.d)
    if sim.robot != "r1":
        sim.step_to(bx - 0.3, here[1], tol=0.06, timeout=12)
    # (the R1 does not side-step with the sheet in hand: at 0.38, the least sideways command it steps at, it
    # tipped over dragging the sheet, and 0.3 m from the basket's centre its wider body hit the rim; it lets the
    # sheet go where it stands, off the bed beside the basket)
    sim.caption = "beside the basket, let go"
    held = [s for s in ("left", "right") if sim.pinch.held[s]]
    side = {"left": np.array([bx - 0.12, by + 0.05, 0.55]), "right": np.array([bx + 0.02, by - 0.02, 0.5])}
    if held:
        sim.reach({s: side[s] for s in held}, 2.0)
    for s in ("left", "right"):
        sim.release(s)
    sim.hold(1.5)
    sim.caption = "arms back"
    sim.arms_home()
    sim.hold(1.0)


OLD = (0.62, 0.62, 0.64, 1.0)
LINEN = ("sheet", "cover1", "cover2", "case1", "case2")
PARAMS = {   # the feedback loop's knobs (autoloop.py)
    "case_standoff": (0.15, (0.05, 0.35)),   # m from the bed side when pulling a pillow out
    "case_stroke": (0.5, (0.3, 0.8)),        # m the pillow is carried toward the foot per stroke
    "case_strokes": (8, (3, 10)),
    # two_hand: the foot-side hand holds the case's opening still while the head-side hand pulls the pillow out by arm
    # (bench: out in 3 strokes; with no hold the case was dragged 0.75 m along with the pillow); step: one hand on the
    # pillow and the robot side-steps toward the foot
    "case_mode": ("step", ["two_hand", "step"]),   # (two_hand on the R1: no progress in 8 strokes, measured)
    "cover_stand": (0.25, (0.12, 0.45)),     # m behind the foot edge for the duvet pulls
    "hold_dx": (0.2, (0.05, 0.35)),          # m to the side of the duvet's centre where the cover is held
    # mostly back, a little down: 0.15 back / 0.3 down pressed the duvet into the cover's bottom layer at the foot
    # edge and it did not move at 165 N; 0.4 back / 0.12 down: 100 -> 84 %% in 8 pulls on the R1 (measured)
    "pull_dy": (0.4, (0.15, 0.6)),           # m back (toward the robot) per duvet pull
    # negative = up: hotel staff pull the duvet out back and UP, lifting its end 0.25-0.35 m (docs/bed-stripping-research)
    "pull_dz": (-0.25, (-0.35, 0.35)),       # m down (+) or up (-) per duvet pull
    "pull_mode": ("arm", ["arm", "walk"]),   # walk: both hands keep their hold while the robot steps back
    "pull_r": (0.45, (0.2, 0.6)),            # m: the duvet points a pull hand takes
    "pulls": (20, (8, 30)),
    **strokes.PARAMS,    # line, or a recorded pull's shape (strokes.py) for the uncase and uncover strokes
}


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


def linen_inside(sim: Sim, kind: str, k: int) -> float:
    import linen as L
    if kind == "case":
        return L.inside(sim.m, sim.d, f"case{k}", L.S.case_count, sim.body_pos(f"pillow{k}"), 0.0, L.S.pillow_half[1])
    return L.inside(sim.m, sim.d, f"cover{k}", L.S.cover_count, sim.cloth_xyz(f"duvet{k}").mean(axis=0), 0.0,
                    L.S.duvet_size[1] / 2)


def on_bed(sim: Sim, what: str) -> float:
    """Share of a pillow (body) or duvet (cloth) lying on the mattress: they stay on the bed (or a chair) when their
    linen comes off, never on the floor (housekeeping SOPs, docs/bed-stripping-research.md)."""
    lay = sim.layout
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    P = sim.body_pos(what)[None, :] if what.startswith("pillow") else sim.cloth_xyz(what)
    on = (np.abs(P[:, 0] - cx) < bw / 2 + 0.05) & (np.abs(P[:, 1] - cy) < bl / 2 + 0.05) & \
         (P[:, 2] > lay.mattress_top - 0.02)
    return round(float(on.mean()), 3)


def to_basket(sim: Sim, cloth: str, result: dict):
    """Gather a piece of old linen and put it in the laundry basket: a fistful in each hand, walk to the basket (the
    robot passes through cloth, so it can turn with it), hands over the basket, let go."""
    lay = sim.layout
    bx, by = lay.basket
    C = sim.cloth_xyz(cloth)
    here = sim.r.base_pos(sim.d)[:2]
    near = C[np.argsort(np.linalg.norm(C[:, :2] - here, axis=1))[:1]][0]
    sim.caption = f"pick up the {cloth[:-1] if cloth[-1].isdigit() else cloth} for the laundry"
    sim.walk_to(near[0] - 0.3 * np.cos(sim.r.yaw(sim.d)), near[1] - 0.3 * np.sin(sim.r.yaw(sim.d)), tol=0.12)
    got = {}
    for s in ("left", "right"):
        C = sim.cloth_xyz(cloth)
        g = C[np.argmin(np.linalg.norm(C - sim.grasp_point(s), axis=1))] + np.array([0, 0, 0.02])
        sim.reach_over({s: g}, 1.2, waist=True, clear=0.05)
        got[s] = sim.grab(s, cloths=(cloth,), radius=0.35, max_pts=8)
    held = [s for s in got if got[s]]
    if held:
        sim.reach({s: sim.grasp_point(s) + np.array([0, 0, 0.25]) for s in held}, 1.0)
        sim.caption = f"carry the {cloth[:-1] if cloth[-1].isdigit() else cloth} to the laundry basket"
        sim.walk_to(bx - 0.5, by, heading=0.0, tol=0.08)
        sim.reach({s: np.array([bx - 0.05, by + (0.08 if s == "left" else -0.08), 0.55]) for s in held}, 1.5)
    for s in ("left", "right"):
        sim.release(s)
    sim.hold(0.8)
    sim.arms_home()
    result.setdefault("to_basket", {})[cloth] = round(sim.cloth_in_basket(cloth), 3)


def uncase(sim: Sim, k: int, result: dict):
    """Pillow k out of its case: hold the pillow through the case from the side of the bed, side-step toward the foot."""
    lay = sim.layout
    cx, cy = lay.bed_center
    bw = lay.bed_size[0]
    sign = 1 if k == 2 else -1
    x_side = cx + sign * (bw / 2 + P(sim, "case_standoff"))
    hand = "right" if sign > 0 else "left"            # the hand toward the head when facing the bed
    p = sim.body_pos(f"pillow{k}")
    sim.caption = f"pillow {k}: out of its old case"
    sim.walk_to(x_side, p[1] - 0.1, heading=np.pi if sign > 0 else 0.0, tol=0.06)
    import linen as L
    for stroke in range(int(P(sim, "case_strokes"))):
        if linen_inside(sim, "case", k) <= 0.05:
            break
        p = sim.body_pos(f"pillow{k}")
        g = p + np.array([sign * (L.S.pillow_half[0] - 0.05), 0.0, L.S.pillow_half[2]])
        if P(sim, "case_mode") == "two_hand":
            import bags
            other = "left" if hand == "right" else "right"
            E = sim.cloth_xyz(f"case{k}")[bags.opening(L.S.case_count)]
            hc = E[np.argmin(np.linalg.norm(E[:, :2] - np.array([p[0] + sign * 0.1, float(np.median(E[:, 1]))]),
                                             axis=1))] + np.array([0, 0, 0.02])
            sim.reach_over({hand: g, other: hc}, 1.4, waist=True, clear=0.05)
            sim.grab(other, cloths=(f"case{k}",), verts={f"case{k}": bags.opening(L.S.case_count)}, radius=0.25,
                     max_pts=6)
            sim.grip(f"pillow{k}", hand)
            # pull the pillow along the bed toward the foot past the held opening, by arm
            delta = np.array([0.0, -min(0.4, P(sim, "case_stroke")), 0.04])
            if not strokes.pull(sim, [hand], delta, 1.2, waist=True):
                sim.reach({hand: sim.grasp_point(hand) + delta}, 1.2, waist=True)
            sim.grip(f"pillow{k}", hand, on=False)
            sim.release(other)
        else:
            sim.reach_over({hand: g}, 1.2, waist=True, clear=0.05)
            sim.grip(f"pillow{k}", hand)
            delta, sec = [0.0, -P(sim, "case_stroke"), 0.03], max(1.5, P(sim, "case_stroke") / 0.3)
            if not strokes.pull(sim, [hand], delta, sec, step=True, waist=None):
                sim.carry_stroke([hand], delta, sec=sec)
            sim.grip(f"pillow{k}", hand, on=False)
        sim.arms_home(0.6)
        result.setdefault(f"case{k}_after_stroke", []).append(linen_inside(sim, "case", k))
    result[f"case{k}_inside"] = linen_inside(sim, "case", k)


def uncover(sim: Sim, k: int, result: dict):
    """Duvet k out of its cover: from the foot of the bed, one hand holds the cover's opening, the other pulls the
    duvet out over the foot edge, down and back, one stroke at a time."""
    import bags
    import linen as L
    lay = sim.layout
    cx, cy = lay.bed_center
    foot = cy - lay.bed_size[1] / 2
    op = bags.opening(L.S.cover_count)
    D = sim.cloth_xyz(f"duvet{k}")
    dx = float(D[:, 0].mean())
    sim.caption = f"duvet {k}: out of its old cover"
    sim.walk_to(dx, foot - P(sim, "cover_stand"), heading=np.pi / 2, tol=0.06)
    side = 1 if k == 2 else -1
    hold, pull = ("left", "right") if side > 0 else ("right", "left")   # hold on the bed's middle side
    for stroke in range(int(P(sim, "pulls"))):
        if linen_inside(sim, "cover", k) <= 0.05:
            break
        E = sim.cloth_xyz(f"cover{k}")[op]
        D = sim.cloth_xyz(f"duvet{k}")
        ey = float(np.median(E[:, 1]))
        hp = np.array([dx - side * P(sim, "hold_dx"), ey, float(np.median(E[:, 2])) + 0.02])
        pp = D[D[:, 1] < ey + 0.08].mean(axis=0) if (D[:, 1] < ey + 0.08).any() else D[np.argsort(D[:, 1])[:6]].mean(axis=0)
        pp = pp + np.array([side * 0.08, 0, 0.02])
        sim.reach_over({hold: hp, pull: pp}, 1.4, waist=True, clear=0.05)
        sim.grab(hold, cloths=(f"cover{k}",), verts={f"cover{k}": op}, radius=0.35, max_pts=6)
        got = sim.grab(pull, cloths=(f"duvet{k}",), radius=P(sim, "pull_r"), max_pts=10)
        if got:
            delta = np.array([0, -P(sim, "pull_dy"), -P(sim, "pull_dz")])
            if P(sim, "pull_mode") == "walk":
                sec = max(1.2, P(sim, "pull_dy") / 0.3)
                if not strokes.pull(sim, [pull, hold], delta, sec, step=True, waist=None, kind="pull_to_robot"):
                    sim.carry_stroke([pull, hold], delta, sec=sec)
            elif not strokes.pull(sim, [pull], delta, 1.2, waist=True, kind="pull_to_robot"):
                sim.reach({pull: sim.grasp_point(pull) + delta}, 1.2, waist=True)
        sim.release(pull)
        sim.release(hold)
        sim.arms_home(0.6)
        result.setdefault(f"duvet{k}_after_stroke", []).append(linen_inside(sim, "cover", k))
    result[f"duvet{k}_inside"] = linen_inside(sim, "cover", k)


def run(opts: dict, summary: str | None) -> dict:
    import linen as L
    L.CASE_AT = "head"
    sim = Sim(**{"start": opts.get("layout", A.L).start, **opts}, linen=("cover", "case"),
              tools=("pillow1", "pillow2"), prepared=False)
    for c in LINEN:
        sim.tint(c, OLD)                              # the old linen: grey
    cx, cy = sim.layout.bed_center
    foot = cy - sim.layout.bed_size[1] / 2
    result = {"task": "strip_bed", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    try:
        sim.caption = "the bed as found: pillows in their cases, duvets in their covers, the old sheet"
        sim.hold(3.0)
        result["sheet_on_bed_start"] = sim.cloth_on_bed()
        for k in (1, 2):
            result[f"case{k}_start"] = linen_inside(sim, "case", k)
            result[f"duvet{k}_start"] = linen_inside(sim, "cover", k)
        sim.caption = "walk to the bedroom"
        sim.walk_route(sim.layout.route_bed)
        trial = opts.get("trial")
        for k in (2, 1):
            if trial == "uncover_trial" or (trial == "uncase_trial" and k == 1):
                break
            uncase(sim, k, result)
            if result[f"case{k}_inside"] <= 0.3 and not trial:   # (a case with the pillow in it is not laundry)
                to_basket(sim, f"case{k}", result)
        for k in (2, 1):
            if trial == "uncase_trial" or (trial == "uncover_trial" and k == 1):
                break
            uncover(sim, k, result)
            if result[f"duvet{k}_inside"] <= 0.3 and not trial:
                to_basket(sim, f"cover{k}", result)
        if not trial:
            strip(sim, result)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    except RuntimeError as e:
        result["fell"] = False
        result["error"] = str(e)
    result["sheet_on_bed_end"] = sim.cloth_on_bed()
    result["sheet_in_basket"] = sim.cloth_in_basket()
    for k in (1, 2):
        result.setdefault(f"case{k}_inside", linen_inside(sim, "case", k))
        result.setdefault(f"duvet{k}_inside", linen_inside(sim, "cover", k))
        result[f"pillow{k}_on_bed"] = on_bed(sim, f"pillow{k}")
        result[f"duvet{k}_on_bed"] = on_bed(sim, f"duvet{k}")
    # how much of the old linen (by vertices) is inside the laundry basket
    n = {c: len(sim.cloth_xyz(c)) for c in LINEN}
    result["linen_in_basket"] = round(sum(sim.cloth_in_basket(c) * n[c] for c in LINEN) / sum(n.values()), 3)
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "strip_bed")
