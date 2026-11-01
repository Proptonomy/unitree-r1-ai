"""The R1 AIR model for whole-body control training, built from Unitree's R1_AIR.urdf.

Why the URDF and not R1_C++.xml: the XML is the full R1 (waist roll/yaw, wrist roll, and dummy
waist_pitch/wrist_pitch/wrist_yaw bodies floating at z = 20 m) with other link masses. The AIR has
20 joints (6 per leg, 4 per arm) and a fixed torso (pelvis_link, 9.14 kg), which is what the URDF says.

What this file adds to the URDF:
- a free joint on pelvis_link;
- foot contact: the four 1 cm spheres per sole from R1_C++.xml (only foot-floor contacts exist);
- joint armature, damping and friction loss from R1_C++.xml's defaults (the URDF has none);
- position actuators with our PD gains (see GAINS), force limits = URDF effort limits;
- an IMU site at the URDF's imu_in_pelvis offset, gyro and velocity sensors, sole sites;
- a standing keyframe from a small inverse kinematics solve (the hip pitch axis is canted 25 degrees,
  so hip_pitch alone twists the feet; the solve keeps both soles flat).

Run it once to (re)write assets/r1_air_wbc.xml and assets/r1_air_wbc.json:

    .venv/bin/python r1_model.py

Numpy + mujoco only (no jax), so play.py and a future on-robot runner can import it.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
TRAIN_XML = ASSETS / "r1_air_wbc.xml"
INFO_JSON = ASSETS / "r1_air_wbc.json"


def model_dir() -> Path:
    """Folder with R1_AIR.urdf and meshes/ (Unitree's unitree_mujoco r1 folder + the AIR URDF)."""
    return Path(os.environ.get("R1AI_MODEL_DIR", Path.home() / ".cache" / "r1ai" / "mujoco" / "r1_air"))


# Joint order = order in the URDF = DDS slot order on rt/lowstate (legs 0..11, arms 15..18 and 22..25).
LEG_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
]
ARM_JOINTS = [
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
]
JOINTS = LEG_JOINTS + ARM_JOINTS
# DDS slots (src/r1ai/joints.py IDL_INDEX), for the on-robot runner.
DDS_SLOT = dict(zip(JOINTS, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 22, 23, 24, 25]))

# Joints that exist in R1_C++.xml but not on the AIR (locked/absent here).
NOT_ON_AIR = ["waist_roll", "waist_yaw", "waist_pitch", "left_wrist_roll", "right_wrist_roll",
              "left_wrist_pitch", "left_wrist_yaw", "right_wrist_pitch", "right_wrist_yaw"]

# PD gains (kp N·m/rad, kd N·m·s/rad), run by MuJoCo position actuators at 500 Hz.
# Legs: chosen from the URDF effort limits (hip/knee 60 N·m, ankle 50 N·m) so that
#  - a 0.6-0.75 rad tracking error saturates a hip or knee (stiff enough to hold a deep crouch: the static
#    knee torque there is about 19 N·m, which is 0.19 rad of error at kp 100 that the policy learns to add);
#  - the ankle pitch stiffness beats the robot's inverted-pendulum stiffness m*g*l = 26.7*9.81*0.6
#    = 157 N·m/rad, shared by two ankles (about 80 each). With ankle kp 30 (G1-like) the robot tips over
#    its toes in under a second under PD alone; with 80 it stands for 3 s (check.py measures it);
#    80 still saturates only at 0.6 rad of error;
#  - kd gives roughly critical damping for the reflected link inertia and stays explicit-Euler stable at 2 ms.
#  This is the same shape as Unitree's G1 RL gains (hip 100, knee 150, ankle 40; kd 2/4/2) scaled to the
#  R1's lower torque limits. Unitree's R1 ankle-swing example uses kp 200 / kd 5 for slow position holds,
#  which is stiffer than a learned 50 Hz policy needs.
# Arms: Unitree's arm_sdk gains (src/r1ai/joints.py ARM_SDK_KP/KD), as teleoperation would use.
GAINS = {
    "hip_pitch": (80.0, 2.0),
    "hip_roll": (80.0, 2.0),
    "hip_yaw": (60.0, 2.0),
    "knee": (100.0, 3.0),
    "ankle_pitch": (80.0, 3.0),
    "ankle_roll": (40.0, 2.0),
    "shoulder_pitch": (50.0, 2.0),
    "shoulder_roll": (50.0, 2.0),
    "shoulder_yaw": (40.0, 2.0),
    "elbow": (40.0, 2.0),
}
# Effort limits from R1_AIR.urdf. R1_C++.xml's actuator ctrlrange says 88/139 N·m for hips/knees and
# 25 N·m for arms; we use the URDF's lower leg numbers (conservative) and the URDF's arm numbers.
EFFORT = {
    "hip_pitch": 60.0, "hip_roll": 60.0, "hip_yaw": 60.0, "knee": 60.0, "ankle_pitch": 50.0, "ankle_roll": 50.0,
    "shoulder_pitch": 60.0, "shoulder_roll": 60.0, "shoulder_yaw": 33.0, "elbow": 33.0,
}
# Joint defaults from R1_C++.xml (<joint damping="0.001" armature="0.01" frictionloss="0.1"/>).
ARMATURE = 0.01
DAMPING = 0.001
FRICTIONLOSS = 0.1

# A relaxed arms-down pose (src/r1ai/joints.py NEUTRAL_POSE). Elbow 0 is a 90 degree bend.
ARM_NEUTRAL = {
    "left_shoulder_pitch": 0.0, "left_shoulder_roll": 0.15, "left_shoulder_yaw": 0.0, "left_elbow": 1.2,
    "right_shoulder_pitch": 0.0, "right_shoulder_roll": -0.15, "right_shoulder_yaw": 0.0, "right_elbow": 1.2,
}

# Sole geometry from R1_C++.xml, in the ankle_roll_link frame: spheres r = 1 cm at x in {-0.04, 0.115},
# y = +-0.025, z = -0.045. The sole is at z = -0.055, its centre at x = 0.0375.
FOOT_SPHERES = [(-0.04, 0.025), (-0.04, -0.025), (0.115, 0.025), (0.115, -0.025)]
FOOT_SPHERE_Z = -0.045
FOOT_SPHERE_R = 0.01
SOLE_Z = FOOT_SPHERE_Z - FOOT_SPHERE_R
SOLE_CENTRE_X = 0.0375
IMU_POS = (0.0762025, 0.0000220, -0.0884315)  # imu_in_pelvis_joint origin in R1_AIR.urdf

SOFT_MARGIN = 0.05  # rad inside the hard limits for the IK and for the joint-limit cost


def _joint_kind(name: str) -> str:
    return name.split("_", 1)[1]


def _urdf_text(with_visuals: bool) -> str:
    src = (model_dir() / "R1_AIR.urdf").read_text()
    src = re.sub(r"<collision>.*?</collision>", "", src, flags=re.S)
    if with_visuals:
        # The URDF says meshes/*.stl, the files are *.STL (Linux is case sensitive).
        src = re.sub(r'filename="meshes/([^"]+)\.(stl|STL)"', r'filename="\1.STL"', src)
        src = re.sub(r"<mujoco>.*?</mujoco>", '<mujoco><compiler discardvisual="false"/></mujoco>', src, flags=re.S)
    else:
        src = re.sub(r"<visual>.*?</visual>", "", src, flags=re.S)
    # Floating base: a massless root link with a floating joint becomes a MuJoCo free joint on pelvis_link.
    root = ('<link name="base"/><joint name="floating_base_joint" type="floating">'
            '<parent link="base"/><child link="pelvis_link"/></joint>')
    return src.replace('<link name="pelvis_link">', root + '<link name="pelvis_link">', 1)


def build_spec(with_visuals: bool = False) -> mujoco.MjSpec:
    """The training model as an MjSpec (no keyframe; see write_assets)."""
    spec = mujoco.MjSpec.from_string(_urdf_text(with_visuals))
    if with_visuals:
        spec.meshdir = str(model_dir() / "meshes")
        for g in spec.geoms:  # URDF visuals: no contacts, no mass (the URDF gives inertials)
            g.contype, g.conaffinity, g.group = 0, 0, 1
        # The cached meshes are unitree_mujoco's full R1, whose pelvis_link mesh has no torso; add the
        # torso and head meshes at their R1_C++.xml places (waist joints at zero). Visual only.
        pelvis = spec.body("pelvis_link")
        for mesh, pos in (("waist_roll_link", (0.0325, 0, 0.049)), ("waist_yaw_link", (0.0325, 0, 0.049)),
                          ("head_pitch_link", (0.0265, 0.03155, 0.304)), ("head_yaw_link", (0.0275126, 0, 0.4205))):
            spec.add_mesh(name="vis_" + mesh, file=mesh + ".STL")
            g = pelvis.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="vis_" + mesh, pos=list(pos))
            g.contype, g.conaffinity, g.group, g.mass, g.density = 0, 0, 1, 0, 0
            g.rgba = [0.95, 0.95, 0.95, 1]
    spec.modelname = "r1_air_wbc"
    spec.option.timestep = 0.002
    spec.option.iterations = 3
    spec.option.ls_iterations = 5
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_EULER
    # Elliptic friction cones: with pyramidal cones MuJoCo Warp 3.17 ignored the friction coefficient (a sole at
    # friction 0.02 held like one at 1.0; C MuJoCo and MJX-JAX slid). With elliptic cones all three agree.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    spec.compiler.autolimits = True

    names = {j.name for j in spec.joints}
    for n in JOINTS:
        assert n + "_joint" in names, n
    for j in spec.joints:
        if j.name == "floating_base_joint":
            continue
        j.armature = ARMATURE
        j.damping = [DAMPING, 0.0, 0.0]
        j.frictionloss = FRICTIONLOSS

    world = spec.worldbody
    floor = world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    floor.contype, floor.conaffinity = 1, 1
    floor.friction = [1.0, 0.005, 0.0001]
    floor.condim = 3
    world.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    pelvis = spec.body("pelvis_link")
    pelvis.add_site(name="imu", pos=list(IMU_POS), size=[0.01, 0.01, 0.01])
    for side in ("left", "right"):
        foot = spec.body(f"{side}_ankle_roll_link")
        for k, (x, y) in enumerate(FOOT_SPHERES):
            g = foot.add_geom(name=f"{side}_foot_{k}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                              size=[FOOT_SPHERE_R, 0, 0], pos=[x, y, FOOT_SPHERE_Z])
            # No automatic collisions: each sphere touches the floor through an explicit <pair> (below), whose
            # friction MJX can randomise per env. MuJoCo Warp ignores per-env geom_friction (measured).
            g.contype, g.conaffinity, g.condim = 0, 0, 3
            g.friction = [1.0, 0.005, 0.0001]
            spec.add_pair(name=f"floor_{side}_foot_{k}", geomname1="floor", geomname2=f"{side}_foot_{k}",
                          condim=3, friction=[1.0, 1.0, 0.005, 0.0001, 0.0001])
            g.rgba = [0.9, 0.3, 0.2, 1]
        foot.add_site(name=f"{side}_sole", pos=[SOLE_CENTRE_X, 0, SOLE_Z], size=[0.01, 0.01, 0.01])
        # A visual box for the sole (no collision), so renders without meshes still show feet.
        box = foot.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0775, 0.035, 0.005],
                            pos=[SOLE_CENTRE_X, 0, SOLE_Z + 0.005])
        box.contype, box.conaffinity, box.group, box.mass = 0, 0, 2, 0
    if not with_visuals:
        # Capsules for renders without meshes (no collision, no mass).
        for body, frm, to, r in _skeleton_capsules():
            g = spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[r, 0, 0], fromto=list(frm) + list(to))
            g.contype, g.conaffinity, g.group, g.mass, g.density = 0, 0, 2, 0, 0
            g.rgba = [0.75, 0.78, 0.85, 1]

    for n in JOINTS:
        kind = _joint_kind(n)
        kp, kd = GAINS[kind]
        a = spec.add_actuator(name=n, target=n + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kd)
        a.forcelimited = True
        a.forcerange = [-EFFORT[kind], EFFORT[kind]]
        a.ctrllimited = False

    s = spec.add_sensor(name="gyro", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    s = spec.add_sensor(name="local_linvel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    s = spec.add_sensor(name="global_linvel", type=mujoco.mjtSensor.mjSENS_FRAMELINVEL, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    for side in ("left", "right"):
        spec.add_sensor(name=f"{side}_sole_linvel", type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_sole")
    del s
    return spec


def _skeleton_capsules():
    """Stick-figure capsules (body, from, to, radius) in each body's frame, for mesh-free renders."""
    out = [("pelvis_link", (0.0, 0.0, -0.05), (0.0, 0.0, 0.33), 0.07),
           ("pelvis_link", (0.0, -0.08, -0.06), (0.0, 0.08, -0.06), 0.045)]
    for s in ("left", "right"):
        y = 1.0 if s == "left" else -1.0
        out += [
            (f"{s}_hip_yaw_link", (0, 0, 0), (-0.023, 0.0187 * y, -0.159), 0.04),
            (f"{s}_knee_link", (0, 0, 0), (-0.0168, -0.0206 * y, -0.309), 0.035),
            (f"{s}_shoulder_roll_link", (0, 0, 0), (-0.034, 0.004 * y, -0.108), 0.03),
            (f"{s}_shoulder_yaw_link", (0, 0, 0), (0.016, 0.026 * y, -0.083), 0.028),
            (f"{s}_elbow_link", (0, 0, 0), (0.2, -0.02 * y, -0.01), 0.025),
        ]
    return out


# ----------------------------------------------------------------------------------------------
# Standing pose and the reachable height / lean range (symmetric 6-joint leg IK on MuJoCo kinematics)


class LegIK:
    """Symmetric leg pose for a pelvis height above the floor and a pelvis pitch (forward lean).

    Six equations per leg: sole flat and pointing forward (3), sole at a fixed lateral offset (1),
    pelvis height above the sole (1), whole-body centre of mass over the sole centre in x (1).
    Arms stay in ARM_NEUTRAL. The right leg mirrors the left (roll/yaw joints flip sign).
    """

    MIRROR = np.array([1, -1, -1, 1, 1, -1], dtype=float)

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.joint(n + "_joint").qposadr[0] for n in JOINTS])
        self.lo = np.array([model.joint(n + "_joint").range[0] for n in LEG_JOINTS[:6]]) + SOFT_MARGIN
        self.hi = np.array([model.joint(n + "_joint").range[1] for n in LEG_JOINTS[:6]]) - SOFT_MARGIN
        self.lo[3] = max(self.lo[3], 0.05)  # the knee never straightens past 0.05 rad here
        self.foot = model.body("left_ankle_roll_link").id
        self.sole = model.site("left_sole").id
        self.mass = model.body_subtreemass[0]
        mujoco.mj_forward(model, self.d)
        self.d.qpos[:] = 0
        self.d.qpos[3] = 1
        mujoco.mj_kinematics(model, self.d)
        self.stance_y = float(self.d.site_xpos[self.sole][1])  # sole straight below the hip at q = 0

    def full_q(self, left6: np.ndarray) -> np.ndarray:
        q = np.zeros(len(JOINTS))
        q[:6] = left6
        q[6:12] = left6 * self.MIRROR
        q[12:] = [ARM_NEUTRAL[n] for n in ARM_JOINTS]
        return q

    def _fk(self, left6, pitch):
        d = self.d
        d.qpos[:3] = 0
        d.qpos[3:7] = [math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
        d.qpos[self.qadr] = self.full_q(left6)
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d

    def residual(self, left6, height, pitch, stance_y):
        d = self._fk(left6, pitch)
        r = d.xmat[self.foot].reshape(3, 3)
        sole = d.site_xpos[self.sole]
        com_x = float(d.subtree_com[0][0])
        rot = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        return np.concatenate([rot, [sole[1] - stance_y, -sole[2] - height, com_x - sole[0]]])

    def solve(self, height, pitch=0.0, x0=None, stance_y=None):
        from scipy.optimize import least_squares

        stance_y = self.stance_y if stance_y is None else stance_y
        if x0 is None:
            x0 = np.array([-0.3, 0.0, 0.0, 0.6, -0.3, 0.0])
        x0 = np.clip(x0, self.lo + 1e-6, self.hi - 1e-6)
        res = least_squares(self.residual, x0, args=(height, pitch, stance_y), bounds=(self.lo, self.hi),
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
        err = float(np.max(np.abs(res.fun)))
        return res.x, err


def reachable_range(ik: LegIK, tol: float = 1e-4):
    """Sweep the pelvis height (upright), then the lean at each height. Returns a table."""
    heights = []
    x = None
    h = 0.80
    top = None
    # Find the highest reachable height first (straight legs), then go down in 1 cm steps.
    for hh in np.arange(0.80, 0.30, -0.0025):
        xx, err = ik.solve(hh, 0.0, x)
        if err < tol:
            top, x = hh, xx
            break
    assert top is not None, "no reachable standing height"
    h = top
    table = []
    while h > 0.15:
        x, err = ik.solve(h, 0.0, x)
        if err > tol:
            break
        # Largest lean at this height (0.05 rad steps), warm-started along the lean.
        xl, best = x.copy(), 0.0
        for p in np.arange(0.05, 1.21, 0.05):
            xl2, errl = ik.solve(h, p, xl)
            if errl > tol:
                break
            xl, best = xl2, float(p)
        table.append({"height": round(float(h), 4), "max_pitch": round(best, 3), "left_leg": [round(float(v), 5) for v in x]})
        heights.append(h)
        h -= 0.01
    return table


def write_assets() -> dict:
    ASSETS.mkdir(parents=True, exist_ok=True)
    spec = build_spec(with_visuals=False)
    model = spec.compile()
    ik = LegIK(model)
    table = reachable_range(ik)
    h_max = table[0]["height"]
    h_min = table[-1]["height"]
    # Standing pose: 4 cm below the straight-leg height (knees slightly bent, like the stock controller).
    h_stand = round(h_max - 0.04, 4)
    left, err = ik.solve(h_stand, 0.0)
    assert err < 1e-4, err
    q_stand = ik.full_q(left)
    # Pelvis z so the soles just touch the floor (spheres 0.5 mm into it).
    d = ik._fk(left, 0.0)
    z0 = -float(d.site_xpos[ik.sole][2]) - 0.0005
    key = spec.add_key(name="stand")
    qpos = np.zeros(model.nq)
    qpos[2] = z0
    qpos[3] = 1.0
    qadr = np.array([model.joint(n + "_joint").qposadr[0] for n in JOINTS])
    qpos[qadr] = q_stand
    key.qpos = qpos.tolist()
    key.ctrl = q_stand.tolist()
    xml = spec.to_xml()
    TRAIN_XML.write_text(xml)

    info = {
        "source": "R1_AIR.urdf (unitree_ros r1_air_description) + foot spheres and joint defaults from R1_C++.xml",
        "joints": JOINTS,
        "dds_slot": DDS_SLOT,
        "total_mass_kg": round(float(model.body_subtreemass[0]), 4),
        "stance_y": round(ik.stance_y, 5),
        "stand_height": h_stand,
        "stand_pelvis_z": round(z0, 5),
        "stand_q": [round(float(v), 5) for v in q_stand],
        "height_max": h_max,
        "height_min": h_min,
        "height_table": table,
        "gains": {n: GAINS[_joint_kind(n)] for n in JOINTS},
        "effort": {n: EFFORT[_joint_kind(n)] for n in JOINTS},
    }
    INFO_JSON.write_text(json.dumps(info, indent=1))
    return info


def load_info() -> dict:
    return json.loads(INFO_JSON.read_text())


def load_model(with_visuals: bool = False) -> mujoco.MjModel:
    """The training model (from assets/), or the same model with Unitree's meshes for rendering."""
    if not with_visuals:
        return mujoco.MjModel.from_xml_path(str(TRAIN_XML))
    spec = build_spec(with_visuals=True)
    m = spec.compile()
    base = mujoco.MjModel.from_xml_path(str(TRAIN_XML))
    assert m.nq == base.nq and m.nu == base.nu
    return m


if __name__ == "__main__":
    info = write_assets()
    print(f"wrote {TRAIN_XML.relative_to(HERE)} and {INFO_JSON.relative_to(HERE)}")
    print(f"mass {info['total_mass_kg']} kg, stance_y {info['stance_y']} m")
    print(f"pelvis height range {info['height_min']:.3f} .. {info['height_max']:.3f} m, stand {info['stand_height']:.3f} m")
    print("height  max_lean(rad)  left leg (hp hr hy knee ap ar)")
    for row in info["height_table"][::3]:
        print(f"{row['height']:.3f}  {row['max_pitch']:.2f}  {np.round(row['left_leg'], 3)}")
