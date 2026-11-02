"""Arm reaching (inverse kinematics) and the simplified cloth pinch for the household simulation.

IK: damped least squares on one arm's 7 joints (and optionally the waist), moving the hand's grasp point to a target
in the world, with a soft wish for the palm to face down. It runs on a scratch copy of the state, so the robot's
real joints only move through the motors (the policy keeps balancing; the arm targets go over it, the way Unitree's
arm SDK blends arm commands over the walking policy).

Pinch: a closed hand within PINCH_R of cloth attaches the nearest cloth vertices to the hand with MuJoCo `connect`
constraints, anchored where they are (no jump). Opening the hand releases them. Real fingers pinching cloth are not
stable in any real-time simulator; everything else (cloth weight, drag, the pull on the robot) stays physical.
"""

from __future__ import annotations

import mujoco
import numpy as np

from g1 import ARM_L, ARM_R, MOTORS, G1

GRASP_OFFSET = [0.15, 0.0, 0.0]   # in the wrist_yaw_link frame: between the thumb and the two fingers
PINCH_R = 0.10      # about half the cloth grid spacing (apartment.Layout.sheet_count)
PINCH_MAX = 3
WAIST_PITCH_MAX = 0.25


def add_grasp_sites(spec: mujoco.MjSpec, prefix: str = ""):
    for side in ("left", "right"):
        spec.body(prefix + f"{side}_wrist_yaw_link").add_site(name=prefix + f"{side}_grasp", pos=GRASP_OFFSET,
                                                               size=[0.012, 0, 0], rgba=[1, 0.2, 0.2, 0.0])


def add_pinch_constraints(spec: mujoco.MjSpec, cloth: str, nvert: int, prefix: str = ""):
    """One inactive `connect` per (hand, cloth vertex); Pinch turns the nearest ones on."""
    for side in ("left", "right"):
        for k in range(nvert):
            spec.add_equality(name=f"pinch_{side}_{cloth}_{k}", type=mujoco.mjtEq.mjEQ_CONNECT,
                              name1=prefix + f"{side}_wrist_yaw_link", name2=f"{cloth}_{k}",
                              objtype=mujoco.mjtObj.mjOBJ_BODY, active=False,
                              solref=[0.01, 1.0], data=np.zeros(12))


class Pinch:
    def __init__(self, m: mujoco.MjModel, cloths: list[str], prefix: str = ""):
        self.m = m
        self.prefix = prefix
        self.cloths = cloths
        self.held: dict[str, list[int]] = {"left": [], "right": []}
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + f"{s}_grasp") for s in self.held}
        self.wrist = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + f"{s}_wrist_yaw_link")
                      for s in self.held}
        self.verts = {}   # cloth -> (vertex body ids, equality ids per side)
        for c in cloths:
            f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, c)
            n = m.flex_vertnum[f]
            bodies = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{c}_{k}") for k in range(n)])
            eqs = {s: np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"pinch_{s}_{c}_{k}")
                                for k in range(n)]) for s in self.held}
            self.verts[c] = (bodies, eqs)

    def nearest(self, d, side: str):
        p = d.site_xpos[self.site[side]]
        best = []
        for c, (bodies, eqs) in self.verts.items():
            dist = np.linalg.norm(d.xpos[bodies] - p, axis=1)
            for k in np.argsort(dist)[:PINCH_MAX]:
                best.append((float(dist[k]), c, int(k)))
        best.sort()
        return best

    def close(self, d, side: str) -> int:
        """Attach up to PINCH_MAX cloth vertices within PINCH_R of the grasp point. Returns how many."""
        self.open(d, side)
        got = []
        for dist, c, k in self.nearest(d, side)[:PINCH_MAX]:
            if dist > PINCH_R:
                continue
            self.last_dist = dist
            bodies, eqs = self.verts[c]
            e = eqs[side][k]
            w = self.wrist[side]
            # anchor in the wrist frame = the vertex's current position, so nothing jumps
            R = d.xmat[w].reshape(3, 3)
            self.m.eq_data[e, 0:3] = R.T @ (d.xpos[bodies[k]] - d.xpos[w])
            self.m.eq_data[e, 3:6] = 0.0
            d.eq_active[e] = 1
            got.append(e)
        self.held[side] = got
        return len(got)

    def open(self, d, side: str):
        for e in self.held[side]:
            d.eq_active[e] = 0
        self.held[side] = []


class ArmIK:
    """Damped least squares for one or both arms on a scratch MjData."""

    def __init__(self, m: mujoco.MjModel, robot: G1, prefix: str = ""):
        self.m = m
        self.r = robot
        self.scratch = mujoco.MjData(m)
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + f"{s}_grasp") for s in ("left", "right")}
        self.idx = {"left": ARM_L, "right": ARM_R}
        self.lo = np.array([m.jnt_range[m.dof_jntid[robot.vadr[i]]][0] for i in range(29)])
        self.hi = np.array([m.jnt_range[m.dof_jntid[robot.vadr[i]]][1] for i in range(29)])
        # the waist bends only as far as the walking policy keeps its balance: measured in strip_bed (a 0.5 rad
        # forward bend with the arms out tipped the G1 onto the bed)
        self.lo[12:15] = [-0.15, -0.05, -0.05]     # yaw, roll, pitch
        self.hi[12:15] = [0.15, 0.05, WAIST_PITCH_MAX]

    def solve(self, d, goals: dict, q_arm: dict | None = None, iters: int = 40, palm_down: float = 0.3,
              waist: bool = False) -> dict[int, float]:
        """goals: side -> world point. Returns motor index -> joint target (arms, and the waist if waist=True)."""
        s = self.scratch
        s.qpos[:] = d.qpos
        r = self.r
        if q_arm:
            for i, v in q_arm.items():
                s.qpos[r.qadr[i]] = v
        idx = sorted(i for side in goals for i in self.idx[side]) + ([12, 13, 14] if waist else [])
        cols = r.vadr[idx]
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, s)
            mujoco.mj_comPos(self.m, s)
            rows, errs = [], []
            for side, goal in goals.items():
                sid = self.site[side]
                mujoco.mj_jacSite(self.m, s, jacp, jacr, sid)
                rows.append(jacp[:, cols].copy())
                errs.append(np.asarray(goal) - s.site_xpos[sid])
                if palm_down:
                    # the grasp axis (wrist x) should point forward-down; the palm normal (wrist z... ) is left free
                    z = s.site_xmat[sid].reshape(3, 3)[:, 2]
                    want = np.array([0, 0, 1.0]) if side == "left" else np.array([0, 0, 1.0])
                    rows.append(palm_down * jacr[:, cols].copy())
                    errs.append(palm_down * np.cross(z, want))
            J = np.vstack(rows)
            e = np.concatenate(errs)
            if np.linalg.norm(e) < 1e-3:
                break
            lam = 0.05
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), e)
            dq = np.clip(dq, -0.2, 0.2)
            for j, i in enumerate(idx):
                a = r.qadr[i]
                s.qpos[a] = np.clip(s.qpos[a] + dq[j], self.lo[i] + 0.02, self.hi[i] - 0.02)
        mujoco.mj_kinematics(self.m, s)
        self.err = {side: float(np.linalg.norm(np.asarray(g) - s.site_xpos[self.site[side]])) for side, g in goals.items()}
        return {i: float(s.qpos[r.qadr[i]]) for i in idx}


__all__ = ["add_grasp_sites", "add_pinch_constraints", "Pinch", "ArmIK", "MOTORS"]


def add_tool_weld(spec: mujoco.MjSpec, tool: str, side: str, prefix: str = ""):
    """An inactive weld between a hand and a rigid tool (sponge, mop); Tool.grip turns it on where the tool is."""
    spec.add_equality(name=f"grip_{side}_{tool}", type=mujoco.mjtEq.mjEQ_WELD,
                      name1=prefix + f"{side}_wrist_yaw_link", name2=tool, objtype=mujoco.mjtObj.mjOBJ_BODY,
                      active=False, solref=[0.01, 1.0], data=np.zeros(11 + 1))


def grip_tool(m: mujoco.MjModel, d: mujoco.MjData, tool: str, side: str, prefix: str = "", on: bool = True):
    """Weld (or free) a tool to the hand at their current relative pose: no jump."""
    e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grip_{side}_{tool}")
    if not on:
        d.eq_active[e] = 0
        return
    w = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + f"{side}_wrist_yaw_link")
    t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, tool)
    Rw = d.xmat[w].reshape(3, 3)
    # weld data: anchor (in body2), relpose = body2's pose in body1's frame (pos, quat), torquescale
    rel_pos = Rw.T @ (d.xpos[t] - d.xpos[w])
    qw_inv = np.zeros(4)
    mujoco.mju_negQuat(qw_inv, d.xquat[w])
    rel_q = np.zeros(4)
    mujoco.mju_mulQuat(rel_q, qw_inv, d.xquat[t])
    m.eq_data[e, 0:3] = 0.0
    m.eq_data[e, 3:6] = rel_pos
    m.eq_data[e, 6:10] = rel_q
    m.eq_data[e, 10] = 1.0
    d.eq_active[e] = 1
