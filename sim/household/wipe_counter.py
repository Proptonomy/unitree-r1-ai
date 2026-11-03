"""Task: wipe the kitchen counter. The G1 walks from the bedroom through the door to the counter, picks up the
sponge by the sink, wipes the crumbs along the counter into the sink in three strokes, puts the sponge back.

    .venv/bin/python wipe_counter.py --video out/wipe_counter.mp4 --summary out/wipe_counter.json

Success is counted on the crumbs: how many ended in the sink or off the counter top.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

import apartment as A
from sim import Fell, Sim, cli


def hold_z(sim: Sim) -> float:
    return float(sim.site_pos("sponge_hold")[2])


def crumbs(sim: Sim) -> dict:
    lay = sim.layout
    kx, ky = lay.counter
    out = {"on_counter": 0, "in_sink": 0, "elsewhere": 0}
    for i in range(12):
        p = sim.body_pos(f"crumb{i}")
        if p[2] > lay.counter_top - 0.01:
            out["on_counter"] += 1
        elif abs(p[0] - kx) < 0.3 and abs(p[1] - ky) < lay.counter_size[1] / 2:
            out["in_sink"] += 1
        else:
            out["elsewhere"] += 1
    return out


class Coverage:
    """Which 2 cm cells of the counter top the sponge has passed over while pressed on it."""

    CELL = 0.02

    def __init__(self, sim: Sim):
        lay = sim.layout
        kx, ky = lay.counter
        self.x0 = kx - lay.counter_size[0] / 2           # the left part of the counter, up to the sink
        self.x1 = kx - 0.3
        self.y0, self.y1 = ky - lay.counter_size[1] / 2, ky + lay.counter_size[1] / 2
        self.grid = np.zeros((int(round((self.x1 - self.x0) / self.CELL)), int(round((self.y1 - self.y0) / self.CELL))),
                             bool)
        self.counter = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_GEOM, "counter_l")
        self.body = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "sponge")
        self.geoms = set(np.nonzero(sim.m.geom_bodyid == self.body)[0].tolist())

    def __call__(self, sim: Sim):
        d = sim.d
        touching = any((d.contact[i].geom1 == self.counter and d.contact[i].geom2 in self.geoms) or
                       (d.contact[i].geom2 == self.counter and d.contact[i].geom1 in self.geoms) for i in range(d.ncon))
        if not touching:
            return
        p = sim.site_pos("sponge_hold")
        R = d.xmat[self.body].reshape(3, 3)
        for u in np.linspace(-0.06, 0.06, 7):          # the sponge's 12 x 8 cm face
            for v in np.linspace(-0.04, 0.04, 5):
                q = p + R[:, 0] * u + R[:, 1] * v
                i, j = int((q[0] - self.x0) / self.CELL), int((q[1] - self.y0) / self.CELL)
                if 0 <= i < self.grid.shape[0] and 0 <= j < self.grid.shape[1]:
                    self.grid[i, j] = True

    def share(self) -> float:
        return round(float(self.grid.mean()), 3)


def wipe(sim: Sim, result: dict):
    """The job itself from wherever the robot stands in the kitchen: pick up the sponge, wipe the worktop toward the
    sink in strokes from two stands, put the sponge back (autoclean.py chains it after navigating there)."""
    lay = sim.layout
    kx, ky = lay.counter
    front = ky - lay.counter_size[1] / 2
    top = lay.counter_top
    stand_y = front - 0.2
    right_stand = kx - 0.65                 # the sponge and the sink edge are within reach from here
    sim.walk_to(right_stand, stand_y, heading=np.pi / 2)

    sim.caption = "pick up the sponge"
    rest_h = hold_z(sim) - top              # the sponge's held point above the worktop when it lies there
    edge = top + 0.03                       # elbow and forearm stay over the counter's edge
    sp = sim.site_pos("sponge_hold")
    sim.reach_over({"right": sp + [0, 0, 0.025]}, 2.5, keep_above=edge)
    sim.grip("sponge", "right")
    cover = Coverage(sim)
    sim.on_tick.append(cover)
    # held at its top by a ball joint: the counter lays it flat when the hand presses down
    above = sim.grasp_point("right")[2] - hold_z(sim)
    z_wipe = top + rest_h + above - 0.02    # pressed 2 cm: the arm pushes the sponge onto the counter
    result["hand_above_sponge_m"] = round(float(above), 3)
    sim.reach({"right": sim.grasp_point("right") + [0, 0, 0.06]}, 0.6, keep_above=edge)

    # Strokes go to the right, toward the sink, inside the hand's reach at counter height (measured: up to
    # 0.55 m forward, 0.2 m left to 0.4 m right of the pelvis); the robot side-steps between two stands, as a
    # short person would along a counter.
    sim.caption = "wipe the crumbs toward the sink"
    x_left = kx - lay.counter_size[0] / 2 + 0.06
    stands = [(x_left + 0.12, x_left, x_left + 0.42), (right_stand, x_left + 0.36, kx - 0.24)]
    for px, x0, x1 in stands:
        sim.reach({"right": np.array([sim.grasp_point("right")[0], front + 0.1, z_wipe + 0.07])}, 0.6,
                  keep_above=edge)
        sim.walk_to(px, stand_y, heading=np.pi / 2, tol=0.05)
        for row in (front + 0.10, front + 0.22, front + 0.34):
            sim.reach_over({"right": np.array([x0, row, z_wipe + 0.05])}, 1.0, clear=0.02, keep_above=edge)
            sim.reach({"right": np.array([x0, row, z_wipe])}, 0.3, keep_above=edge)
            for x in np.linspace(x0, x1, 5)[1:]:
                sim.reach({"right": np.array([x, row, z_wipe])}, 0.3, settle=0.05, keep_above=edge)
            sim.reach({"right": np.array([x1 + 0.03, row, z_wipe + 0.07])}, 0.3, keep_above=edge)
            result.setdefault("crumbs_after_stroke", []).append(crumbs(sim))
            result["counter_wiped_share"] = cover.share()

    sim.caption = "put the sponge back"
    back = np.array([kx - 0.42, front + 0.15, top + rest_h + above])
    sim.reach_over({"right": back}, 1.5, clear=0.03, keep_above=edge)
    sim.grip("sponge", "right", on=False)
    sim.hold(0.5)
    sim.arms_home()
    sim.hold(1.0)


def run(opts: dict, summary: str | None) -> dict:
    sim = Sim(**{"start": opts.get("layout", A.L).start, **opts}, cloths=())
    lay = sim.layout
    kx, ky = lay.counter
    front = ky - lay.counter_size[1] / 2
    top = lay.counter_top
    result = {"task": "wipe_counter", "robot": sim.robot, "crumbs_start": None}
    try:
        sim.hold(0.6)
        result["crumbs_start"] = crumbs(sim)
        sim.caption = "walk through the door to the kitchen"
        sim.walk_route(lay.route_kitchen)
        wipe(sim, result)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    result["crumbs_end"] = crumbs(sim)
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "wipe_counter")
