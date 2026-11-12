"""The R1 AIR with a hand bolted to each forearm: what our own robot could do with third-party hands (docs/hand-sweep.md).

Built on r1.py's R1 EDU (the household sim has no AIR walking policy), changed where the AIR differs for manipulation:

- no wrist: the wrist roll joint is locked, so the hand turns only with the forearm (the AIR's arms are shoulder
  pitch, roll, yaw and elbow: sim/mujoco-web/public/assets/models/r1/r1_air.xml);
- no waist in reach: the IK gets the four arm joints only (the AIR has no waist motors; the EDU's 816 net still
  balances with its waist, which the AIR's own firmware does not have: an approximation);
- the hand is mounted at a fixed angle, `mount_pitch_deg` about the forearm's y axis (and `mount_roll_deg` about its
  length), since nothing on the robot can turn it;
- the hand weighs `hand_kg` (BrainCo Revo 2: 0.383 kg) instead of the G1 Dex3's.

Grips stay the household sim's welds and pinches, so this measures reach and orientation with a hand that cannot
turn, not finger grasps. Use: Sim(robot="r1", params={"r1_air": 1, "mount_pitch_deg": 30, "hand_kg": 0.383}).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

SIDES = ("left", "right")
REVO2_KG = 0.383


def spec(g: mujoco.MjSpec, params: dict) -> None:
    """Lock the wrists and tilt the hand mounts, on r1.r1_spec()'s spec before it is attached and compiled."""
    roll = math.radians(float(params.get("mount_roll_deg", 0.0)))
    pitch = math.radians(float(params.get("mount_pitch_deg", 0.0)))
    for side in SIDES:
        j = g.joint(f"{side}_wrist_roll_joint")
        j.range = [roll - 1e-4, roll + 1e-4]
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        hand = g.body(f"{side}_wrist_yaw_link")
        q_pitch = np.array([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, q_pitch, np.asarray(hand.quat, float))
        hand.quat = q


def hand_bodies(m: mujoco.MjModel, side: str) -> list[int]:
    """The hand: everything below the wrist roll link (the mount body and the fingers), not that link."""
    wrist = m.body(f"{side}_wrist_roll_link").id
    out = []
    for b in range(m.nbody):
        p = int(m.body_parentid[b])
        while p not in (0, wrist):
            p = int(m.body_parentid[p])
        if p == wrist:
            out.append(b)
    return out


def model(m: mujoco.MjModel, params: dict) -> None:
    """Each hand weighs hand_kg; MuJoCo's derived constants recomputed."""
    kg = float(params.get("hand_kg", REVO2_KG))
    for side in SIDES:
        bodies = hand_bodies(m, side)
        k = kg / float(m.body_mass[bodies].sum())
        m.body_mass[bodies] *= k
        m.body_inertia[bodies] *= k
    mujoco.mj_setConst(m, mujoco.MjData(m))


def robot(r) -> None:
    """The IK moves four joints per arm and never the waist."""
    r.arms = {side: list(idx)[:4] for side, idx in r.arms.items()}
    r.waist = []
    r.waist_lo = []
    r.waist_hi = []
