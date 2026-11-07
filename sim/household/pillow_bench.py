"""Pillowcase bench: two free-floating five-finger hands (Unitree Dex5-1), a mattress block, two rigid pillows and their
cases, nothing else: no robot body, no walking policy, no apartment. For learning the hand work of taking a case off
and putting one on quickly, and for replaying tracked human hand motion, before any of it goes onto a robot.

The scene is linen.py's side model for cases (the same block, pillows and case bags the robots' start states are made
in, so start states carry over); each hand hangs from a mocap "wrist" that is placed directly (position + orientation),
its 20 finger joints are PD-driven to a target (dex5.hand_pose: 0 open, 1 pinch). Cloth is held as on the robots
(manip.Pinch: the cloth points near the grasp point follow the hand, sliding past a force limit) and a pillow by a
weld (manip.grip_tool). Measured: how much of each pillow is inside its case, where the pillows are.

    .venv/bin/python pillow_bench.py --speed        # steps per second, real-time factor
    .venv/bin/python pillow_bench.py --demo off     # a scripted two-handed case removal, printed per stroke
"""

from __future__ import annotations

import argparse
import json
import time

import mujoco
import numpy as np

import apartment as A
import bags
import dex5
import g1
import linen as L
import manip

HANDS = ("left", "right")


def _support(lay=A.L, both: bool = False):
    """The mattress block. One pillow and case (pillow 1, case 1: start states are stored by name) unless both: the
    second pair and the bed frame doubled the contacts for nothing (2800 constraint rows for two cases; collision is
    per cloth triangle in MuJoCo 3.17)."""
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    top = lay.mattress_top
    places = [list(p) for p in L.case_places(lay)]
    return {"half": [bw / 2, bl / 2, (top + L.SHEET_T) / 2], "center": [cx, cy],
            "places": places if both else places[:1]}


class Bench:
    def __init__(self, state: str = "started", threads: int = 0, both: bool = False):
        """state: started (each case started over its pillow: linen.prepare, the put-on task) | on (the case fully
        on: the take-off task)."""
        self.lay = A.L
        self.both = both
        s = L._side_model("case", L.S, _support(self.lay, both))
        for side in HANDS:
            s.worldbody.add_body(name=f"{side}_wrist_yaw_link", mocap=True, pos=[0, 0, 2.0])
        dex5.graft(s, "g1")
        for side in HANDS:
            s.body(f"{side}_wrist_yaw_link").add_site(name=f"{side}_grasp", pos=list(dex5.GRASP[side]),
                                                       size=[0.012, 0, 0], rgba=[1, 0.2, 0.2, 0.0])
        self.ks = (1, 2) if both else (1,)
        for k in self.ks:
            c = f"case{k}"
            n = sum(1 for b in s.bodies if b.name.startswith(c + "_") and b.name[len(c) + 1:].isdigit())
            manip.add_pinch_constraints(s, c, n)
            for side in HANDS:
                manip.add_tool_weld(s, f"pillow{k}", side)
        # the hand bodies pass through cloth (as on the robots); they still touch the pillows and the block
        for b in s.bodies:
            if "_hand_" in b.name:
                for g in b.geoms:
                    if g.contype or g.conaffinity:
                        g.contype, g.conaffinity = 8, 9
        self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        if threads:
            mujoco.mju_threadpool(self.d, threads)
        L.helpers_off(self.m, self.d)      # (not the case's own edge constraints)
        if state == "started":
            L.apply(self.m, self.d, L.prepare("case", self.lay, L.S))   # (prepare's default spec is the module-load S)
        mujoco.mj_forward(self.m, self.d)
        self.pinch = manip.Pinch(self.m, [f"case{k}" for k in self.ks])
        self.mocap = {side: self.m.body(f"{side}_wrist_yaw_link").mocapid[0] for side in HANDS}
        self.fingers = {side: [(self.m.jnt_qposadr[j], self.m.jnt_dofadr[j], a)
                               for jn in dex5.JOINTS
                               for j in [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hand_{jn}_joint")]
                               for a in [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_hand_{jn}")]]
                        for side in HANDS}
        self.target = {side: dex5.hand_pose(side, 0.0) for side in HANDS}
        self.t = 0.0
        self.park()

    # ---- the hands ----------------------------------------------------------------------------------------------
    def park(self):
        """Hands out of the way above the bed, palms down, fingers pointing toward the head."""
        cx, cy = self.lay.bed_center
        for side, dx in (("left", -0.3), ("right", 0.3)):
            self.set_wrist(side, [cx + dx, cy - 1.3, 1.0])

    @staticmethod
    def palm_down_quat(side: str, yaw: float = np.pi / 2) -> np.ndarray:
        """Wrist frame: the hand points along +x, the palm faces -y (left) / +y (right). Palm down, fingers toward
        `yaw` (default +y, toward the head of the bed)."""
        roll = np.pi / 2 if side == "left" else -np.pi / 2       # turn the palm to face -z
        q_roll = np.array([np.cos(roll / 2), np.sin(roll / 2), 0, 0])
        q_yaw = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, q_yaw, q_roll)
        return q

    def set_wrist(self, side: str, pos, quat=None):
        self.d.mocap_pos[self.mocap[side]] = pos
        self.d.mocap_quat[self.mocap[side]] = self.palm_down_quat(side) if quat is None else quat

    def grasp_point(self, side: str) -> np.ndarray:
        return self.d.site_xpos[self.pinch.site[side]].copy()

    def wrist_for_grasp(self, side: str, point) -> np.ndarray:
        """The wrist position that puts this hand's grasp point at `point` (current wrist orientation)."""
        i = self.mocap[side]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.d.mocap_quat[i])
        return np.asarray(point) - R.reshape(3, 3) @ dex5.GRASP[side]

    # ---- time -----------------------------------------------------------------------------------------------------
    def step(self, sec: float = 0.004):
        m, d = self.m, self.d
        for _ in range(max(1, int(round(sec / m.opt.timestep)))):
            for side in HANDS:
                for (qa, va, a), tgt in zip(self.fingers[side], self.target[side]):
                    d.ctrl[a] = g1.HAND_KP * (tgt - d.qpos[qa]) - g1.HAND_KD * d.qvel[va]
            mujoco.mj_step(m, d)
            self.pinch.slip(d)
            self.t += m.opt.timestep

    def move(self, goals: dict, sec: float):
        """Grasp points to world points along min-jerk straight lines (goals: side -> point)."""
        start = {s: self.grasp_point(s) for s in goals}
        n = max(1, int(round(sec / 0.02)))
        for k in range(1, n + 1):
            u = k / n
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                self.set_wrist(s, self.wrist_for_grasp(s, start[s] + u * (np.asarray(g) - start[s])),
                               self.d.mocap_quat[self.mocap[s]].copy())
            self.step(0.02)

    def hand(self, side: str, closed: float, sec: float = 0.3):
        self.target[side] = dex5.hand_pose(side, closed)
        self.step(sec)

    def pinch_case(self, side: str, k: int, radius: float = 0.2, max_pts: int = 6, opening: bool = True) -> int:
        self.hand(side, 1.0)
        verts = {f"case{k}": bags.opening(L.S.case_count)} if opening else None
        return self.pinch.close(self.d, side, (f"case{k}",), verts, radius=radius, max_pts=max_pts)

    def hold_pillow(self, side: str, k: int, on: bool = True):
        self.hand(side, 1.0 if on else 0.0, 0.2)
        manip.grip_tool(self.m, self.d, f"pillow{k}", side, on=on)

    def let_go(self, side: str):
        self.pinch.open(self.d, side)
        for k in self.ks:
            manip.grip_tool(self.m, self.d, f"pillow{k}", side, on=False)
        self.hand(side, 0.0, 0.2)

    # ---- measures -------------------------------------------------------------------------------------------------
    def pillow(self, k: int) -> np.ndarray:
        return self.d.xpos[self.m.body(f"pillow{k}").id].copy()

    def case_xyz(self, k: int) -> np.ndarray:
        f = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_FLEX, f"case{k}")
        a = self.m.flex_vertadr[f]
        return self.d.flexvert_xpos[a:a + self.m.flex_vertnum[f]].copy()

    def inside(self, k: int) -> float:
        """Share of the pillow's length the case encloses (bags.enclosed, in the pillow's own frame)."""
        b = self.m.body(f"pillow{k}").id
        return bags.enclosed(self.case_xyz(k), self.d.xpos[b], self.d.xmat[b], L.S.pillow_half)

    def inside_lengthwise(self, k: int) -> float:
        """The old measure (opening and closed end along the bed's y): fooled by a pillow beside the case or a case
        that turns; kept because gpu_cloth/batch_bench.py --vs-bench compares against it."""
        return L.inside(self.m, self.d, f"case{k}", L.S.case_count, self.pillow(k), 0.0, L.S.pillow_half[1])

    def on_bed(self, k: int) -> bool:
        cx, cy = self.lay.bed_center
        bw, bl = self.lay.bed_size
        p = self.pillow(k)
        return bool(abs(p[0] - cx) < bw / 2 + 0.05 and abs(p[1] - cy) < bl / 2 + 0.05 and p[2] > self.lay.mattress_top)


def demo_off(b: Bench, k: int = 1, strokes: int = 4, pull: float = 0.35) -> list:
    """Two hands, as in the hotel videos: one holds the case's closed end down on the bed, the other holds the pillow
    at its bare (opening) end and draws it out toward the foot, a stroke at a time."""
    log = []
    half = L.S.pillow_half
    for s in range(strokes):
        p = b.pillow(k)
        C = b.case_xyz(k)
        closed = C[bags.closed_end(L.S.case_count)].mean(axis=0)
        b.move({"left": closed + [0, -0.05, 0.03], "right": p + [0, -half[1] + 0.08, half[2] + 0.01]}, 0.6)
        b.pinch_case("left", k, radius=0.15, opening=False)
        b.hold_pillow("right", k)
        b.move({"right": b.grasp_point("right") + [0, -pull, 0.03]}, 0.8)
        b.let_go("right")
        b.let_go("left")
        log.append(round(b.inside(k), 3))
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--demo", choices=["off"])
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.speed:
        t0 = time.time()
        b = Bench("started", a.threads)
        t1 = time.time()
        b.step(0.5)
        t2 = time.time()
        b.step(5.0)
        t3 = time.time()
        print(json.dumps({"build_s": round(t1 - t0, 2), "nv": b.m.nv, "neq": b.m.neq, "ncon": b.d.ncon,
                          "sim_s_per_wall_s": round(5.0 / (t3 - t2), 2), "inside": [b.inside(k) for k in b.ks]}))
    if a.demo == "off":
        b = Bench("on", a.threads)
        b.step(1.0)
        t0 = time.time()
        log = demo_off(b)
        print(json.dumps({"case_inside_per_stroke": log, "pillow_on_bed": b.on_bed(1), "sim_s": round(b.t, 1),
                          "wall_s": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
