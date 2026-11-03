"""The single-pillow scenes of sim/household/pillow_scenes.py, engine-free: sizes, where things lie, the case's mesh
and the browser's scene message. isaac_worker.py builds the same things in Isaac Sim from here.

Sizes are linen.py's (Spec) and pillow_scenes.py's (the small 1.0 x 2.0 m bed), copied rather than imported:
linen.py pulls in MuJoCo scene building that the Isaac venv does not need. Keep them in step.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "household"))
import bags  # noqa: E402

# linen.Spec
PILLOW_HALF = (0.22, 0.35, 0.06)       # x, y (length), z
PILLOW_MASS = 0.6
CASE_SIZE = (0.54, 0.80)
CASE_COUNT = (6, 8)                    # the MuJoCo grid (about 10 cm); Isaac runs it finer (CASE_RES)
CASE_GAP = 0.075
CASE_MASS = 0.12
# apartment.Layout with pillow_scenes.SMALL's bed
BED_CENTER = (1.7, 5.88)
BED_SIZE = (1.0, 2.0)
MATTRESS_TOP = 0.55
DIRTY = (0.55, 0.53, 0.48, 1.0)        # pillow_scenes.DIRTY / CLEAN
CLEAN = (0.45, 0.62, 0.86, 1.0)
GAP = 0.03                             # pillow_on: between the pillow's end and the case's opening

# pillow_scenes.PARAMS where the H2 differs: it is 1.8 m tall with its base pinned, so it crouches (pelvis 0.4 m
# down, knees bent) to reach a pillow on a 0.55 m mattress, and its knees then stick out 0.38 m: it stands further
# back. Standing straight its hands stopped 0.15-0.3 m above the pillow with the waist at its limit (measured, kin.py).
PARAMS = {
    "stand_back": (0.42, (0.3, 0.6)),     # m from the pelvis to the mattress edge (the crouched knees need ~0.42)
    "crouch": (0.4, (0.0, 0.45)),         # m the pinned pelvis is lowered from standing
    "in_x": (0.22, (0.18, 0.4)),
    "take_in": (0.12, (0.0, 0.3)),
    "hold_in": (0.12, (0.05, 0.35)),
    "reach_dy": (0.3, (0.15, 0.45)),
    "pull": (0.25, (0.1, 0.45)),
    "push": (0.2, (0.0, 0.35)),
    "lift": (0.06, (0.0, 0.15)),
    "grip_r": (0.12, (0.04, 0.3)),        # on the finer Isaac mesh (CASE_RES: ~4.5 cm) a 0.12 m grip takes ~10 points
    "max_pts": (10, (2, 30)),
    "hold_dy": (0.0, (-0.2, 0.3)),
    "on_dy": (-0.15, (-0.35, 0.1)),
    "above": (0.07, (0.02, 0.15)),
    "strokes": (5, (2, 10)),
    # pillow_off, off_mode reach_in (the user's method, 2026-11-03): the right hand goes in through the opening
    # along the top of the pillow, takes the pillow deep inside and draws it all the way out toward the foot while
    # the left holds the case near its closed end (and draws it a little toward the head). apart: pillow_scenes'
    # strokes (left draws the case, right holds the pillow near the opening)
    "off_mode": ("reach_in", ["reach_in", "apart"]),
    "pillow_dy": (0.4, (0.0, 0.6)),       # reach_in: m the pillow lies further toward the head than pillow_scenes'
                                          # spot, so it can come 0.8 m out toward the foot and stay on the bed
    "reach_in": (0.55, (0.2, 0.7)),       # m in from the opening where the hand takes the pillow
    "pull_out": (0.7, (0.3, 0.8)),        # m the hand draws the pillow toward the foot per stroke
    "hold_case": (0.1, (0.0, 0.3)),       # m the left hand draws the case toward the head meanwhile
    "arm_in_cloth": (True, [True, False]),  # reach_in: the right hand and forearm collide with the case (they open
                                          # it from inside); every other link passes through
    "case_res": (2, (1, 4)),              # the case's grid: CASE_COUNT refined this many times per edge
    # Isaac's own knobs (isaac_worker.py; docs/isaac-sim.md has what each did)
    "hz": (120, (60, 240)),               # physics steps per second
    "cloth_E": (5e6, (1e5, 5e7)),         # Pa, the case's Young's modulus (1 mm thick, cotton's 0.14 kg/m2)
    "cloth_thickness": (0.001, (0.0005, 0.003)),
    "cloth_iters": (16, (4, 32)),         # the case's solver position iterations
    "self_collision": (True, [True, False]),
    "robot_collide": ("all", ["all", "hands", "none"]),   # which robot links collide (the cloth never: filtered)
    "robot_iters": (None, (4, 64)),       # the articulation's solver position iterations (None: the importer's)
}


def P(params: dict, name: str):
    return params.get(name, PARAMS[name][0])


def layout(params: dict, apart: bool) -> dict:
    """pillow_scenes._layout for the H2: the pillow's centre, the robot's spot and the case's offset."""
    cx, cy = BED_CENTER
    west = cx - BED_SIZE[0] / 2
    hy = PILLOW_HALF[1]
    y0 = cy - 0.3
    if apart:
        pillow = (west + P(params, "in_x"), y0 - GAP / 2 - hy)
        robot_y = y0 + P(params, "on_dy")
        off = (0.0, 2 * hy + GAP)
    else:
        if P(params, "off_mode") == "reach_in":
            y0 += P(params, "pillow_dy")
        pillow, robot_y, off = (west + P(params, "in_x"), y0), y0, (0.0, 0.0)
    return {"pillow": np.array([pillow[0], pillow[1], MATTRESS_TOP + PILLOW_HALF[2] + 0.005]),
            "robot": (west - P(params, "stand_back"), robot_y), "case_off": off}


def case_mesh(params: dict, apart: bool, lay: dict):
    """The case as a bag (bags.bag_points: two layers sharing three seams, open at -y), world points, triangles and
    the vertex ids of the opening's top layer, the closed end and the two layers. Over the pillow (pillow_off) its
    layers sit CASE_GAP above and below the seam at the pillow's mid-height; flat beside it (pillow_on) 1 cm apart."""
    r = int(P(params, "case_res"))
    count = tuple((n - 1) * r + 1 for n in CASE_COUNT)
    gap = 0.01 if apart else CASE_GAP
    pts, tris, top, bot = bags.bag_points(CASE_SIZE, count, gap)
    p = lay["pillow"]
    if apart:
        c = np.array([p[0] + lay["case_off"][0], p[1] + lay["case_off"][1], MATTRESS_TOP + gap + 0.006])
    else:
        c = np.array([p[0], p[1], p[2]])
    nx = count[0]
    layers = [sorted(set(top.ravel().tolist())), sorted(set(bot.ravel().tolist()) - set(top.ravel().tolist()))]
    return {"points": pts + c, "tris": tris, "count": count, "top_edge": [int(top[i, 0]) for i in range(nx)],
            "closed": [int(top[i, -1]) for i in range(nx)], "layers": layers}


def _b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def bed_geoms() -> list[dict]:
    """apartment.build's bed (frame, mattress, headboard) and the made bed's sheet (sim._static_sheet), as static
    browser geoms."""
    cx, cy = BED_CENTER
    bw, bl = BED_SIZE
    top = MATTRESS_TOP
    frame, mattress = [0.35, 0.26, 0.2, 1], [0.93, 0.93, 0.9, 1]
    g = lambda pos, size, rgba: {"type": "box", "body": -1, "pos": [cx + pos[0], cy + pos[1], pos[2]],
                                 "quat": [1, 0, 0, 0], "size": list(size), "rgba": rgba}
    return [{"type": "plane", "body": -1, "pos": [cx, cy, 0], "quat": [1, 0, 0, 0], "size": [3, 3, 0.1],
             "rgba": [0.62, 0.6, 0.56, 1]},
            g((0, 0, 0.15), (bw / 2 + 0.04, bl / 2 + 0.04, 0.15), frame),
            g((0, 0, (top + 0.3) / 2), (bw / 2, bl / 2, (top - 0.3) / 2), mattress),
            g((0, bl / 2 + 0.06, 0.55), (bw / 2 + 0.06, 0.03, 0.55), frame),
            g((0, 0, top + 0.001), (bw / 2 + 0.005, bl / 2 + 0.005, 0.002), [0.97, 0.97, 1.0, 1.0])]


def browser_scene(robot_scene: dict, case: dict, rgba) -> dict:
    """The robot's scene (kin.Kin.scene: stream.py's format) plus the bed, the pillow (one more moving body, last)
    and the case (a cloth, "case1", its simulated vertices in frame["f"])."""
    sc = dict(robot_scene)
    n = len(sc["bodies"])
    sc["bodies"] = sc["bodies"] + ["pillow1"]
    sc["geoms"] = sc["geoms"] + bed_geoms() + [
        {"type": "box", "body": n, "pos": [0, 0, 0], "quat": [1, 0, 0, 0], "size": list(PILLOW_HALF),
         "rgba": [0.97, 0.97, 0.99, 1]}]
    sc["flex"] = [{"name": "case1", "tri": _b64(np.asarray(case["tris"], dtype=np.uint32)), "rgba": list(rgba)}]
    return sc


def frame(t: float, robot_poses: np.ndarray, pillow_pos, pillow_quat_wxyz, case_xyz, caption: str = "") -> dict:
    b = np.concatenate([np.asarray(robot_poses).ravel(), pillow_pos, pillow_quat_wxyz])
    return {"type": "frame", "t": round(t, 3), "b": np.round(b, 4).tolist(),
            "f": {"case1": np.round(np.asarray(case_xyz), 4).ravel().tolist()}, "c": caption}
