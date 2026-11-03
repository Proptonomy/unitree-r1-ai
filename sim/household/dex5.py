"""Unitree Dex5-1 five-finger hands for the G1 and the R1 (Sim(hands="five")).

Model: Unitree's Dex5-1 URDFs (unitree_ros `robots/dexterous_hand_description/dex5_1`, BSD-3), fetched into the cache by
fetch.sh; nothing from Unitree is committed. 20 joints per hand, as on the real hand: the thumb has 4 (yaw, roll and two
pitch), each finger a sideways roll and three pitch joints. The real hand drives 16 of them and couples each finger's
last joint to the one before it; here all 20 get the PD law (apply_pd), the coupled ones aimed at the coupled angle.
Hand mass from the URDF: about 1.0 kg (Unitree's spec sheet: 1 kg).

graft() replaces the Dex3 hand on a built G1 or R1 spec: the Dex3 palm and fingers go, the Dex5 base is fixed at the
wrist flange (where the Dex3 palm was), and the bodies are named `<side>_hand_<finger>_<k>_link` so ARM_WORDS ("hand")
still lets them pass through cloth. The hand body manip.py uses (`<side>_wrist_yaw_link`) stays.

Frames: in the Dex5 URDF the hand points along +y, the palm faces -z (left) / +z (right) and the thumb sits on +x. In the
G1's wrist_yaw_link frame the hand points along +x, the palm faces -y (left) / +y (right) and the index finger is on +z.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from g1 import CACHE

DEX5_DIR = CACHE / "unitree_ros/robots/dexterous_hand_description/dex5_1"
FINGERS = ["thumb", "index", "middle", "ring", "little"]     # URDF finger 1..5 (index is next to the thumb)
JOINTS = [f"{f}_{k}" for f in FINGERS for k in range(4)]     # hand_target order
EFFORT = 0.93          # N m per joint (URDF limit); PD gains as the Dex3 (g1.HAND_KP / HAND_KD)
ARMATURE, FRICTIONLOSS = 0.01, 0.1
MOUNT_X = 0.0415       # wrist_yaw_link frame: the flange, where the Dex3 palm sits
FLANGE = {"left": np.array([-0.023, -0.0398, 0.0136]), "right": np.array([-0.023, -0.0398, -0.0137])}   # Dex5 frame
# Dex5 frame -> wrist_yaw_link frame: +y (along the hand) -> +x, +z -> +y, +x (thumb side) -> +z
ROT = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
# the wrist link's own mass once the Dex3 palm is gone. G1: Menagerie folds the Dex3 palm into it (0.46 kg); Unitree's
# handless G1 has 0.25 kg there with a rubber hand, so about 0.2 for the wrist alone (an estimate). R1: a bare frame
# (its wrist is the R1's wrist_roll_link)
WRIST_MASS = {"g1": 0.2, "r1": 0.001}
# closed (1.0) pose for the left hand, JOINTS order: index and middle half curled, the thumb's tip on theirs (a grid search
# over the thumb's four joints put it within 2 mm of the midpoint of the two fingertips), ring and little tucked in.
# The right hand flips the thumb's roll (its range is mirrored).
CLOSED_L = np.array([0.32, -1.2, 0.38, 1.37,
                     0.0, 0.9, 0.99, 0.72,
                     0.0, 0.9, 0.99, 0.72,
                     0.0, 1.3, 1.4, 1.1,
                     0.0, 1.3, 1.4, 1.1])
# grasp sites in the wrist_yaw_link frame: where the thumb meets the index and middle fingertips in the closed pose, on
# the palm side (the Dex3's was [0.15, 0, 0], manip.GRASP_OFFSET)
GRASP = {"left": np.array([0.157, -0.082, 0.022]), "right": np.array([0.157, 0.082, 0.022])}


def hand_pose(side: str, closed: float) -> np.ndarray:
    """0 = open, 1 = closed pinch (thumb on the index and middle fingers, ring and little tucked)."""
    p = closed * CLOSED_L
    if side == "right":
        p = p * np.where(np.arange(20) == 1, -1.0, 1.0)
    return p


def _urdf(side: str):
    s = "L" if side == "left" else "R"
    return DEX5_DIR / f"Dex5-URDF-{s}", f"Dex5-URDF-{s}.urdf"


def _base_inertial(path) -> tuple[float, list, list]:
    """(mass, com, full inertia) of the URDF's base link (MuJoCo's URDF import drops the fixed root's inertia)."""
    root = ET.parse(path).getroot()
    inert = root.find("link").find("inertial")
    m = float(inert.find("mass").get("value"))
    com = [float(v) for v in inert.find("origin").get("xyz").split()]
    i = inert.find("inertia").attrib
    full = [float(i[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
    return m, com, full


def _rename(name: str) -> str:
    """URDF link `Link_<finger><k><L|R>` -> `<finger>_<k-1>`"""
    core = name.split("Link_")[-1]
    return f"{FINGERS[int(core[0]) - 1]}_{int(core[1]) - 1}"


def graft(spec: mujoco.MjSpec, robot: str) -> mujoco.MjSpec:
    """Swap the Dex3 hands of a g1.g1_spec() / r1.r1_spec() for Dex5-1 hands (in place; returns the spec)."""
    for k in list(spec.keys):          # Menagerie's keyframes are sized for the Dex3 (and block deleting its bodies)
        spec.delete(k)
    for side in ("left", "right"):
        wrist = spec.body(f"{side}_wrist_yaw_link")
        mount = wrist.parent
        gone = {b.name for b in spec.bodies if b.name.startswith(f"{side}_hand_")}
        for e in list(spec.excludes):
            if e.bodyname1 in gone or e.bodyname2 in gone:
                spec.delete(e)
        for a in list(spec.actuators):
            if a.target.startswith(f"{side}_hand_"):
                spec.delete(a)
        for b in list(wrist.bodies):
            if b.name.startswith(f"{side}_hand_"):
                spec.delete(b)
        for g in list(wrist.geoms):
            if g.meshname.startswith(f"{side}_hand_"):
                spec.delete(g)
        for mesh in list(spec.meshes):
            if mesh.name.startswith(f"{side}_hand_"):
                spec.delete(mesh)
        wrist.mass = WRIST_MASS[robot]
        wrist.ipos = [0.03, 0.0, 0.0]
        wrist.inertia = [1e-4, 1e-4, 1e-4]
        wrist.iquat = [1, 0, 0, 0]
        wrist.explicitinertial = True

        folder, fname = _urdf(side)
        h = mujoco.MjSpec.from_file(str(folder / fname))
        for mesh in h.meshes:
            mesh.file = str(folder / mesh.file)
            mesh.maxhullvert = 32          # collision hull; the visual keeps the full mesh
        base = h.worldbody.first_body()
        mass, com, full = _base_inertial(folder / fname)
        base.mass, base.ipos, base.fullinertia, base.explicitinertial = mass, com, full, True
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, ROT.flatten())
        pos = np.array([MOUNT_X, 0.0, 0.0]) - ROT @ FLANGE[side]
        frame = wrist.add_frame(pos=pos, quat=q)
        palm = frame.attach_body(base, f"{side}_hand_dex5_", "")
        palm.name = f"{side}_hand_palm_link"
        hand = [palm]
        stack = list(palm.bodies)
        while stack:
            b = stack.pop()
            stack.extend(b.bodies)
            b.name = f"{side}_hand_{_rename(b.name)}_link"
            for j in b.joints:
                j.name = b.name.replace("_link", "_joint")
                j.armature, j.frictionloss = ARMATURE, FRICTIONLOSS
            hand.append(b)
        for b in hand:
            for g in b.geoms:
                if g.contype == 0 and g.conaffinity == 0:      # URDF visual
                    g.group, g.density = 2, 0.0
                    g.rgba = [0.75, 0.75, 0.78, 1.0]
                else:                                           # URDF collision
                    g.group = 3
        # the fingers' hulls overlap the palm and each other at rest: no contacts inside a hand, or with the wrist
        names = [b.name for b in hand]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                spec.add_exclude(bodyname1=a, bodyname2=b)
            spec.add_exclude(bodyname1=mount.name, bodyname2=a)
            if a != palm.name:
                spec.add_exclude(bodyname1=wrist.name, bodyname2=a)
        for j in JOINTS:
            spec.add_actuator(name=f"{side}_hand_{j}", target=f"{side}_hand_{j}_joint",
                              trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-EFFORT, EFFORT], ctrllimited=True)
    return spec
