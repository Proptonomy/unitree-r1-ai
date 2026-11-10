"""Robot World's AgiBot X1 and Berkeley Humanoid Lite: their models, robot.json and the numpy runs the Swift is held to. robots.py's spec() and export() hand these two ids here.

    AgiBot X1 (agibot_x1_infer, Mulan PSL v2): the model and rl_walk_leg.onnx, the legs-only walking policy AgiBot deploy on the robot. 100 Hz, a 66-frame history read by a
        1-D convolution, a velocity estimator and an MLP (agibot_x1_train's ActorCriticDH). The waist is welded, as it is in training (the train repo's model has no waist or arm joints).
    Berkeley Humanoid Lite (HybridRobotics, MIT code and policy; its model and meshes CC-BY-SA-4.0): policy_humanoid_legs.onnx at 25 Hz, an Isaac Lab velocity MLP.

Both run on the app's 2 ms physics and at their own policy rate: robot.json's locomotion.policy_dt, which Humanoid steps on the substep clock.
Sources, in ~/.cache/r1ai/household: agibot_x1/agibot_x1_infer/src/module/{sim_module/model,control_module/policy}, berkeley_humanoid_lite/{Berkeley-Humanoid-Lite,Berkeley-Humanoid-Lite-Assets}.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import mujoco
import numpy as np

CACHE = Path.home() / ".cache/r1ai/household"
X1_ROOT = CACHE / "agibot_x1/agibot_x1_infer/src/module"
X1_XML = X1_ROOT / "sim_module/model/mjcf/robot/xyber_x1/xyber_x1_serial.xml"
X1_POLICY = X1_ROOT / "control_module/policy/rl_walk_leg.onnx"
BHL_ROOT = CACHE / "berkeley_humanoid_lite"
BHL_XML = BHL_ROOT / "Berkeley-Humanoid-Lite-Assets/main/data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/berkeley_humanoid_lite.xml"
BHL_POLICY = BHL_ROOT / "Berkeley-Humanoid-Lite/main/checkpoints/policy_humanoid_legs.onnx"

SIDES = ("left", "right")
# the stand the policy was trained around, and AgiBot's own gains for it (control_module/cfg/rl_x1.yaml: rl_walk_leg, pd_zero, pd_stand)
X1_LEG_NAMES = ["hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll"]
X1_LEGS = [f"{s}_{n}" for s in SIDES for n in X1_LEG_NAMES]
X1_LEG_DEFAULT = [0.4, 0.05, -0.31, 0.49, -0.21, 0.0, -0.4, -0.05, 0.31, 0.49, -0.21, 0.0]
X1_LEG_KP = [30.0, 40.0, 35.0, 100.0, 35.0, 35.0] * 2
X1_LEG_KD = [3.0, 3.0, 4.0, 10.0, 0.5, 0.5] * 2
X1_ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_roll"]
X1_ARM_KP = [300.0, 300.0, 30.0, 300.0, 30.0, 30.0, 30.0]
X1_ARM_KD = [0.6, 0.6, 0.1, 0.6, 0.1, 0.1, 0.1]
X1_ARM_REST = [0.15, -0.1, 0.0, 0.3, 0.0, 0.0, 0.0]          # pd_stand's arms, both sides the same numbers (the model mirrors the axes)

BHL_LEG_NAMES = ["hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll"]
BHL_LEGS = [f"{s}_{n}" for s in SIDES for n in BHL_LEG_NAMES]
BHL_ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll"]
BHL_LEG_DEFAULT = [0.0, 0.0, -0.2, 0.4, -0.3, 0.0] * 2
BHL_PELVIS_Z = 0.68     # the model's base frame is on the floor; ours is at the IMU, so a fall and a crouch are measured from there

# bodies whose meshes are thin CAD shells that fold through themselves at the renderer's usual budget (export_assets.render_assets' fine)
FINE = {"x1": {"torso_link", "pelvis", "lumbar_yaw_link", "lumbar_roll_link"}, "bhl": True}
X1_SHELL, X1_DARK = [0.86, 0.86, 0.87, 1], [0.13, 0.13, 0.14, 1]
X1_SHELL_BODIES = ("pelvis", "torso_link", "lumbar", "shoulder_roll", "shoulder_yaw", "elbow_yaw", "hip_yaw", "knee_pitch")

LEGS_SEQ = [((0, 0, 0), 4.0), ((0.4, 0, 0), 4.0), ((0, 0.25, 0), 2.0), ((0, 0, 0.6), 2.0), ((0.3, 0, 0.3), 3.0), ((0, 0, 0), 3.0)]


def _hand_body(s: mujoco.MjSpec, parent: str, side: str, tip_back: float):
    """`<side>_wrist_yaw_link`, where a pinch closes: the far end of the hand's own mesh, `tip_back` metres back towards the elbow. Measured on a copy, at the zero pose."""
    probe = s.copy()
    m = probe.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = m.body(parent).id
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            pts.append((d.geom_xmat[g].reshape(3, 3) @ v.T).T + d.geom_xpos[g])
    pts = np.concatenate(pts)
    elbow = d.xpos[m.body(f"{side}_elbow_link").id]
    far = pts[np.argmax(np.linalg.norm(pts - elbow, axis=1))]
    tip = far - tip_back * (far - elbow) / np.linalg.norm(far - elbow)
    Rp = d.xmat[b].reshape(3, 3)
    local = Rp.T @ (tip - d.xpos[b])
    # Its frame as the G1's wrist_yaw_link has it, which the arm IK and WorldSim.putArmsDown assume: x along the forearm, away from the elbow; z up, or forward if the
    # forearm hangs straight down (it does on the Lite at zero); y to the left of that.
    x = (far - elbow) / np.linalg.norm(far - elbow)
    pref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.7 else np.array([1.0, 0.0, 0.0])
    z = pref - np.dot(pref, x) * x
    z /= np.linalg.norm(z)
    R = np.stack([x, np.cross(z, x), z], 1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (Rp.T @ R).reshape(-1))
    s.body(parent).add_body(name=f"{side}_wrist_yaw_link", pos=local.tolist(), quat=quat.tolist(), mass=0.001, inertia=[1e-6, 1e-6, 1e-6])


def _torque_motors(s: mujoco.MjSpec, motors: list[str], limit: dict[str, float]):
    for a in list(s.actuators):
        s.delete(a)
    for n in motors:
        s.add_actuator(name=n, target=n + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=[-limit[n], limit[n]], ctrllimited=True)


def x1_motors() -> list[str]:
    return X1_LEGS + [f"{s}_{n}" for s in SIDES for n in X1_ARM_NAMES]


def x1_spec() -> mujoco.MjSpec:
    """AgiBot's own X1 model (the one their inference stack simulates), named as the rest are named: waist welded, torque motors at the model's own limits, a hull on each hand
    so it meets the world (AgiBot's model collides only its trunk and four points under each foot), and the feet's red marker balls gone."""
    s = mujoco.MjSpec.from_file(str(X1_XML))
    s.meshdir = str(X1_ROOT / "sim_module/model/meshes")
    for x in list(s.sensors) + list(s.keys):
        s.delete(x)
    # AgiBot's main default makes every geom contactless, and a geom added later (a floor, a world) would inherit that: each geom keeps what it has, the default goes back to MuJoCo's
    s.default.geom.contype, s.default.geom.conaffinity = 1, 1
    limit = {a.target.replace("_joint", ""): float(a.ctrlrange[1]) for a in s.actuators}
    for j in list(s.joints):
        if j.name.startswith("lumbar"):
            s.delete(j)
    for b in s.bodies:
        if b.name == "x1-body":
            b.name = "pelvis"
        elif b.name == "link_lumbar_pitch":
            b.name = "torso_link"
        elif b.name.startswith("link_"):
            n = b.name[5:].replace("lleft", "left")
            n = n.replace("elbow_pitch", "elbow") if "elbow_pitch" in n else n
            b.name = n + "_link"
    for j in s.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            j.name = "floating_base_joint"
    for b in s.bodies:
        for g in list(b.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and g.size[0] > 0.01:      # the feet's markers
                s.delete(g)
    # a hull on each hand, so it meets what it reaches for. Not on the rest of the arm: AgiBot's model collides only its trunk and feet, and with hulls on every arm
    # link it stood into furniture at 8 of the worlds' 37 task spawns (fell at 6); with the hands' alone, 2
    for side in SIDES:
        for n in ("wrist_roll",):
            body = s.body(f"{side}_{n.replace('elbow_pitch', 'elbow')}_link")
            mesh = next(g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.meshname, pos=mesh.pos, quat=mesh.quat, contype=1, conaffinity=0, group=3)
    # AgiBot's model comes in debugging colours, a different one per joint. A white shell and dark joints is a judgement from photographs of the X1, nothing more: only colours.
    for b in s.bodies:
        for g in b.geoms:
            g.material = ""
            g.rgba = X1_SHELL if any(k in b.name for k in X1_SHELL_BODIES) else X1_DARK
    # Rotor inertia on the arm joints, which AgiBot's model leaves at zero: with none, the 9 g wrist link under the app's arm gains (80 N m/rad, 2 N m s/rad) rang
    # at 2 ms and threw the robot over within seconds of any arm moving (numpy and g1sim-check swing). 0.01 kg m^2 is our number, not AgiBot's. The legs keep the model's.
    for j in s.joints:
        if any(k in j.name for k in X1_ARM_NAMES):
            j.armature = 0.01
    _torque_motors(s, x1_motors(), limit)
    s.option.timestep = 0.002
    for side in SIDES:
        _hand_body(s, f"{side}_wrist_roll_link", side, 0.05)
    return s


def bhl_mesh(name: str) -> tuple[np.ndarray, np.ndarray]:
    """One of the Berkeley Humanoid Lite's visual meshes, welded at 0.5 mm, in its file's frame, for the renderer to decimate (stream.fine_mesh). Visual only: its physics is boxes
    and cylinders, and its masses are the file's own. Onshape's export leaves each part's faces unshared, and a decimator can't take half of those away: 420 000 triangles
    otherwise, three times another robot's. Cached next to the meshes."""
    src = BHL_XML.parent.parent / "meshes" / name
    cached = BHL_ROOT / "welded" / (name + ".npz")
    if cached.exists() and cached.stat().st_mtime > src.stat().st_mtime:
        z = np.load(cached)
        return z["v"], z["f"]
    raw = src.read_bytes()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].reshape(-1, 3).astype(np.float64)
    u, first, inv = np.unique(np.round(tri / 5e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    v = tri[first]
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cached, v=np.asarray(v, np.float64), f=np.asarray(f, np.int32))
    return np.asarray(v, np.float64), np.asarray(f, np.int32)


def bhl_motors() -> list[str]:
    return BHL_LEGS + [f"{s}_{n}" for s in SIDES for n in BHL_ARM_NAMES]


def bhl_spec() -> mujoco.MjSpec:
    """The Berkeley Humanoid Lite as its own MJCF has it (onshape-to-robot), named as the rest are named, its base frame lifted from the floor to the IMU, torque motors at its
    configs' effort limits (6 N m legs, 4 N m arms). Its hands are fixed: the pinch closes in the fist."""
    s = mujoco.MjSpec.from_file(str(BHL_XML))
    for mesh in s.meshes:
        v, f = bhl_mesh(Path(mesh.file).name)
        mesh.file = ""
        mesh.uservert = v.reshape(-1).tolist()
        mesh.userface = f.reshape(-1).tolist()
    for x in list(s.sensors) + list(s.keys):
        s.delete(x)
    for mat in s.materials:         # onshape-to-robot's colours come with alpha 0.65 to 0.8: printed parts aren't see-through
        mat.rgba = [*list(mat.rgba)[:3], 1.0]
    base = s.body("base")
    lift = np.array([0, 0, BHL_PELVIS_Z])
    base.ipos = (np.array(base.ipos) - lift).tolist()
    for g in base.geoms:
        g.pos = (np.array(g.pos) - lift).tolist()
    for child in base.bodies:
        child.pos = (np.array(child.pos) - lift).tolist()
    base.name = "pelvis"
    for b in s.bodies:
        n = b.name
        if n.startswith(("arm_", "leg_")):
            n = n.split("_", 1)[1]
            n = "left_wrist_roll_link" if n == "left_hand_link" else "right_wrist_roll_link" if n == "right_hand_link" else n.replace("elbow_pitch", "elbow") + "_link"
            b.name = n
    for j in s.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            j.name = "floating_base_joint"
        elif j.name.startswith(("arm_", "leg_")):
            j.name = j.name.split("_", 1)[1]
    _torque_motors(s, bhl_motors(), {n: (6.0 if n in BHL_LEGS else 4.0) for n in bhl_motors()})
    s.option.timestep = 0.002
    for side in SIDES:
        _hand_body(s, f"{side}_wrist_roll_link", side, 0.03)
    return s


def mirror_signs(m: mujoco.MjModel, names: list[str]) -> list[float]:
    """For each arm joint, +1 if the right arm's joint turns as the mirror image of the left's for the same angle, else -1: compared on the axes at the zero pose."""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    out = []
    for n in names:
        al = d.xaxis[m.joint(f"left_{n}_joint").id]
        ar = d.xaxis[m.joint(f"right_{n}_joint").id]
        mirrored = np.array([-al[0], al[1], -al[2]])     # an axis is a pseudo-vector: a reflection in the x-z plane takes (x, y, z) to (-x, y, -z)
        out.append(1.0 if np.dot(mirrored, ar) > 0 else -1.0)
    return out


def _arm_lengths(m: mujoco.MjModel) -> tuple[float, float]:
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    return float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link"))), float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))


def x1_definition(m: mujoco.MjModel) -> dict:
    upper, fore = _arm_lengths(m)
    motors = x1_motors()
    nl, na = len(X1_LEGS), len(X1_ARM_NAMES)
    return {
        "id": "x1", "name": "AgiBot X1", "height_m": 1.3, "balance": "simulated",
        "note": ("Physics, with AgiBot's own X1 walking policy (rl_walk_leg, Mulan PSL v2) at its own 100 Hz, behind AgiBot's own command limiter. It was trained with a rigid "
                 "upper body: its waist is held still, and moving its arms much throws it over. Ours, not AgiBot's: it finishes a stride before it stands, its speeds are kept "
                 "well inside training's, and its arm joints have rotor inertia."),
        "motors": motors, "kp": X1_LEG_KP + X1_ARM_KP * 2, "kd": X1_LEG_KD + X1_ARM_KD * 2, "default_q": X1_LEG_DEFAULT + X1_ARM_REST * 2,
        "arm_motors": [list(range(nl, nl + na)), list(range(nl + na, nl + 2 * na))], "arm_joint_names": X1_ARM_NAMES,
        "arm_rest_left": X1_ARM_REST, "arm_mirror": mirror_signs(m, X1_ARM_NAMES),
        "override_kp": 80.0, "override_kd": 2.0,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},
        "place_z": 0.7, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 0.6, "back": 0.4, "side": 0.3, "turn": 0.5},
        "locomotion": {"type": "x1_dh", "policy": "policy.bin", "policy_dt": 0.01, "legs": nl, "first_leg": 0, "history": 66, "frame": 47, "cycle_time": 0.7, "stand_below": 0.05,
                       "action_scale": 0.5,
                       # inside training's ranges (x -0.4..1.2, y +-0.4, yaw +-0.6) and narrower: a person's walker asks for all three at once and changes its mind every
                       # few steps, and at training's edges that threw it over (g1sim-check walk: the 60 s wander, 6 s in, replayed in numpy and fell there too)
                       "cmd_lo": [-0.4, -0.3, -0.5], "cmd_hi": [0.6, 0.3, 0.5],
                       "acc": [0.5, 0.3, 0.5]},       # joy_stick_module's JoyVelLimiter (joy_x1.yaml): the command never changes faster than this, per second
        "ankle_pairs": [],
    }


def bhl_definition(m: mujoco.MjModel) -> dict:
    upper, fore = _arm_lengths(m)
    motors = bhl_motors()
    nl, na = len(BHL_LEGS), len(BHL_ARM_NAMES)
    return {
        "id": "bhl", "name": "Berkeley Humanoid Lite", "height_m": 0.8, "balance": "simulated",
        "note": "Physics, with the Berkeley Humanoid Lite project's own walking policy (MIT) at its own 25 Hz. A small robot, 0.8 m: high shelves are out of its reach.",
        "motors": motors, "kp": [20.0] * nl + [10.0] * (2 * na), "kd": [2.0] * (nl + 2 * na), "default_q": BHL_LEG_DEFAULT + [0.0] * (2 * na),
        "arm_motors": [list(range(nl, nl + na)), list(range(nl + na, nl + 2 * na))], "arm_joint_names": BHL_ARM_NAMES,
        "arm_rest_left": [0.0] * na, "arm_mirror": mirror_signs(m, BHL_ARM_NAMES),
        "override_kp": 10.0, "override_kd": 0.5,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},
        "place_z": BHL_PELVIS_Z, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "foot_timeconst": 0.005,        # g1sim-check walk: slid 6% of the way instead of 16%, no falls either way
        "walk": {"forward": 0.5, "back": 0.4, "side": 0.25, "turn": 1.0},
        "locomotion": {"type": "mlp_velocity", "policy": "policy.bin", "policy_dt": 0.04, "layers": [[256, 45], [128, 256], [128, 128], [12, 128]], "legs": nl, "first_leg": 0,
                       "action_scale": 0.25,
                       # training's are x +-1.0, y +-0.5, yaw +-1.5; the app's walker asks for 1 m/s on a route, and at that the 0.8 m robot went over a second in
                       # (g1sim-check worlds, 5 of 14 routes). The app reads no other limit than these: robot.json's "walk" isn't used by the walker
                       "cmd_lo": [-0.4, -0.25, -1.0], "cmd_hi": [0.5, 0.25, 1.0]},
        "ankle_pairs": [],
    }


# ---- the networks, as Swift runs them ------------------------------------------------------------------------------------------------------

def elu(y):
    return np.where(y > 0, y, np.exp(np.minimum(y, 0)) - 1).astype(np.float32)


X1_ORDER = ([f"state_estimator.{i}.{k}" for i in (0, 2, 4, 6) for k in ("weight", "bias")] + [f"long_history.{i}.{k}" for i in (0, 2, 5, 7) for k in ("weight", "bias")]
            + [f"actor.{i}.{k}" for i in (0, 2, 4, 6) for k in ("weight", "bias")])


class X1Net:
    """ActorCriticDH.act_inference as AgiBot's ONNX has it: the newest 5 frames, a velocity estimate from them, the whole 66-frame history through two convolutions (the frames as
    channels, the 47 features as length), then the actor."""

    def __init__(self, t: dict):
        self.t = {k: v.astype(np.float32) for k, v in t.items()}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        t = self.t
        x = x.astype(np.float32)
        short = x[-235:]
        y = short
        for i, k in enumerate((0, 2, 4, 6)):
            y = t[f"state_estimator.{k}.weight"] @ y + t[f"state_estimator.{k}.bias"]
            y = elu(y) if i < 3 else y
        est = y
        h = x.reshape(66, 47)
        for k, stride in ((0, 3), (2, 2)):
            w, b = t[f"long_history.{k}.weight"], t[f"long_history.{k}.bias"]
            o, c, kk = w.shape
            n = (h.shape[1] - kk) // stride + 1
            cols = np.stack([h[:, p * stride:p * stride + kk].reshape(-1) for p in range(n)], 1)       # (c*kk, n)
            h = np.maximum(w.reshape(o, -1) @ cols + b[:, None], 0).astype(np.float32)
        y = h.reshape(-1)
        y = elu(t["long_history.5.weight"] @ y + t["long_history.5.bias"])
        lh = t["long_history.7.weight"] @ y + t["long_history.7.bias"]
        y = np.concatenate([short, est, lh]).astype(np.float32)
        for i, k in enumerate((0, 2, 4, 6)):
            y = t[f"actor.{k}.weight"] @ y + t[f"actor.{k}.bias"]
            y = elu(y) if i < 3 else y
        return y.astype(np.float32)


def onnx_tensors(path: Path) -> dict:
    import onnx_lite
    g = onnx_lite.load(path)
    return {k: v.astype(np.float32) for k, v in g.init.items()}


def check_against_onnx(path: Path, net, inputs: int, name: str):
    """The numpy network against onnxruntime on random and on plausible inputs: if this is off, nothing downstream is worth checking."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path))
    key = sess.get_inputs()[0].name
    rng = np.random.default_rng(0)
    worst = 0.0
    for scale in (0.1, 1.0, 3.0):
        for _ in range(20):
            x = (rng.standard_normal(inputs) * scale).astype(np.float32)
            want = sess.run(None, {key: x[None]})[0][0]
            worst = max(worst, float((np.abs(want - net(x)) / (1 + np.abs(want))).max()))
    print(f"{name}: numpy against onnxruntime, max diff {worst:.2e} (relative to 1 + |output|)")
    if worst > 1e-4:
        raise SystemExit(f"{name}: numpy network doesn't match the ONNX")


def mlp_net(t: dict):
    keys = [0, 2, 4, 6]

    def net(x):
        y = x.astype(np.float32)
        for i, k in enumerate(keys):
            y = t[f"actor.{k}.weight"] @ y + t[f"actor.{k}.bias"]
            if i < 3:
                y = elu(y)
        return y.astype(np.float32)
    return net


# ---- the reference runs: Humanoid's order (the policy on the substep clock, PD every substep), in numpy -------------------------------------

def euler_xyz(q):
    w, x, y, z = q
    return np.array([np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)), np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])


def projected_gravity(q):
    """Berkeley's quat_rotate_inverse(q, (0, 0, -1))."""
    w, v = q[0], np.asarray(q[1:4])
    g = np.array([0.0, 0.0, -1.0])
    return g * (2 * w * w - 1) - np.cross(v, g) * w * 2 + v * np.dot(v, g) * 2


class Reference:
    def __init__(self, physics: mujoco.MjModel, definition: dict):
        self.m, self.df = physics, definition
        m, motors = physics, definition["motors"]
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")      # noqa: E731
        self.qa = np.array([m.jnt_qposadr[jid(n)] for n in motors])
        self.va = np.array([m.jnt_dofadr[jid(n)] for n in motors])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in motors])
        fb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
        self.rq, self.rv = m.jnt_qposadr[fb], m.jnt_dofadr[fb]
        self.default, self.kp, self.kd = (np.array(definition[k]) for k in ("default_q", "kp", "kd"))
        L = definition["locomotion"]
        self.every = int(round(L["policy_dt"] / m.opt.timestep))
        if definition.get("foot_timeconst"):        # as WorldSim.setFootContact does it, on a copy
            self.m = m = copy.deepcopy(m)
            for name in ("left_ankle_roll_link", "right_ankle_roll_link"):
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] == m.body(name).id:
                        m.geom_solref[g, 0] = definition["foot_timeconst"]
                        m.geom_solmix[g] = 1000
        self.d = mujoco.MjData(m)

    def run(self, policy, out: Path, fell_below: float, yaw: float = 0.0) -> dict:
        m, d, df = self.m, self.d, self.df
        d.qpos[self.rq:self.rq + 3] = [0, 0, df["place_z"]]
        d.qpos[self.rq + 3:self.rq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[self.qa] = self.default
        mujoco.mj_forward(m, d)
        self.target = self.default.copy()
        rows, settled, clock = [], None, 0
        sub = int(round(0.02 / m.opt.timestep))
        for cmd, seconds in LEGS_SEQ:
            for _ in range(int(seconds / 0.02)):
                for _ in range(sub):
                    if clock % self.every == 0:
                        policy(self, np.array(cmd, float))
                    clock += 1
                    d.ctrl[self.act] = self.kp * (self.target - d.qpos[self.qa]) - self.kd * d.qvel[self.va]
                    mujoco.mj_step(m, d)
                rows.append(np.concatenate([d.qpos[self.rq:self.rq + 7], d.qpos[self.qa]]))
            if settled is None:
                xp = lambda n: d.xpos[m.body(n).id]      # noqa: E731
                settled = {"pelvis_z": float(d.qpos[self.rq + 2]), "shoulder_z": float((xp("left_shoulder_pitch_link")[2] + xp("right_shoulder_pitch_link")[2]) / 2),
                           "shoulder_x": float((xp("left_shoulder_pitch_link")[0] + xp("right_shoulder_pitch_link")[0]) / 2 - d.qpos[self.rq])}
        out.mkdir(parents=True, exist_ok=True)
        np.array(rows, "<f8").tofile(out / "trace.bin")
        fell = float(d.qpos[self.rq + 2]) < fell_below
        return {"ticks": len(rows), "row": len(rows[0]), "legs": [[list(c), s] for c, s in LEGS_SEQ], "place_z": df["place_z"], "settled": settled, "fell": fell,
                "end": d.qpos[self.rq:self.rq + 3].round(3).tolist()}


def x1_policy(t: dict, definition: dict):
    """sim2sim.py's observation, step by step (agibot_x1_train/humanoid/scripts/sim2sim.py and the deployed rl_controller.cc): phase from the time walked since the command last
    fell under 0.05 (zero and cos 1 while standing), command x 2, y 2, yaw 1, legs' q - default and dq x 0.05, the last action, gyro, Euler roll pitch yaw; 66 frames, oldest first."""
    net = X1Net(t)
    L = definition["locomotion"]
    n, first, dt = L["legs"], L["first_leg"], L["policy_dt"]
    lo, hi = np.array(L["cmd_lo"]), np.array(L["cmd_hi"])
    acc = np.array(L["acc"]) * dt
    state = {"hist": np.zeros((L["history"], L["frame"]), np.float32), "action": np.zeros(n, np.float32), "phase_t": 0.0, "cmd": np.zeros(3), "cases": []}

    def step(r: Reference, cmd):
        d = r.d
        state["cmd"] = state["cmd"] + np.clip(np.clip(cmd, lo, hi) - state["cmd"], -acc, acc)
        c = state["cmd"]
        standing = np.linalg.norm(c) <= L["stand_below"]
        if standing and state["phase_t"] > 0:
            # the stride it's in, taken to its end before it stands: AgiBot's controller freezes the phase wherever it is, and a stop mid-stride threw it
            # over 11 times in 80 short walks (numpy, bare floor); finishing the half cycle first, 3 in 80
            half = L["cycle_time"] / 2
            standing = np.floor((state["phase_t"] + dt) / half) != np.floor(state["phase_t"] / half)
        state["phase_t"] = 0.0 if standing else state["phase_t"] + dt
        ph = 2 * np.pi * state["phase_t"] / L["cycle_time"]
        o = np.zeros(L["frame"], np.float32)
        o[0], o[1] = np.sin(ph), np.cos(ph)
        o[2], o[3], o[4] = c[0] * 2, c[1] * 2, c[2]
        legs = slice(first, first + n)
        o[5:5 + n] = d.qpos[r.qa[legs]] - r.default[legs]
        o[5 + n:5 + 2 * n] = d.qvel[r.va[legs]] * 0.05
        o[5 + 2 * n:5 + 3 * n] = state["action"]
        o[5 + 3 * n:8 + 3 * n] = d.qvel[r.rv + 3:r.rv + 6]
        o[8 + 3 * n:11 + 3 * n] = euler_xyz(d.qpos[r.rq + 3:r.rq + 7])
        h = state["hist"]
        h[:-1] = h[1:]
        h[-1] = np.clip(o, -100, 100)
        x = h.reshape(-1).copy()
        a = np.clip(net(x), -100, 100).astype(np.float32)
        state["cases"].append(np.concatenate([x, a]))
        state["action"] = a
        r.target = r.default.copy()
        r.target[legs] = r.default[legs] + a.astype(np.float64) * L["action_scale"]
    return step, state


def bhl_policy(t: dict, definition: dict):
    """Berkeley's rl_controller.py: command, gyro, projected gravity, legs' q - default, dq, the last action; no history. Target default + 0.25 x action."""
    net = mlp_net(t)
    L = definition["locomotion"]
    n, first = L["legs"], L["first_leg"]
    lo, hi = np.array(L["cmd_lo"]), np.array(L["cmd_hi"])
    state = {"action": np.zeros(n, np.float32), "cases": []}

    def step(r: Reference, cmd):
        d = r.d
        legs = slice(first, first + n)
        o = np.concatenate([np.clip(cmd, lo, hi), d.qvel[r.rv + 3:r.rv + 6], projected_gravity(d.qpos[r.rq + 3:r.rq + 7]),
                            d.qpos[r.qa[legs]] - r.default[legs], d.qvel[r.va[legs]], state["action"]]).astype(np.float32)
        a = net(o)
        state["cases"].append(np.concatenate([o, a]))
        state["action"] = a
        r.target = r.default.copy()
        r.target[legs] = r.default[legs] + a.astype(np.float64) * L["action_scale"]
    return step, state


def export_more(robot: str, physics: mujoco.MjModel, full: mujoco.MjModel, out: Path, parity: Path) -> dict:
    """robot.json, policy.bin and the reference run for one of these robots. Returns the definition, geometry filled in."""
    if robot == "x1":
        definition = x1_definition(full)
        t = onnx_tensors(X1_POLICY)
        check_against_onnx(X1_POLICY, X1Net(t), 66 * 47, "x1")
        (out / "policy.bin").write_bytes(b"".join(t[k].astype("<f4").tobytes() for k in X1_ORDER))
        step, state = x1_policy(t, definition)
        inputs = 66 * 47
    else:
        definition = bhl_definition(full)
        t = onnx_tensors(BHL_POLICY)
        check_against_onnx(BHL_POLICY, mlp_net(t), 45, "bhl")
        (out / "policy.bin").write_bytes(b"".join(t[f"actor.{i}.{k}"].astype("<f4").tobytes() for i in (0, 2, 4, 6) for k in ("weight", "bias")))
        step, state = bhl_policy(t, definition)
        inputs = 45
    # where it stands: dropped from a little above, settled for 2 s on its own policy, then placed there
    ref = Reference(physics, definition)
    meta = ref.run(step, parity / f"robot_{robot}", fell_below=0.5 * definition["place_z"])
    cases = state["cases"][::10] if robot == "x1" else state["cases"]       # the X1's: 3102 inputs each, 1800 steps
    np.array(cases, "<f4").tofile(parity / f"robot_{robot}" / "policy.bin")
    meta.update(inputs=inputs, outputs=12, cases=len(cases))
    (parity / f"robot_{robot}" / "meta.json").write_text(json.dumps(meta))
    s = meta["settled"]
    print(f"{robot} on numpy: {meta['ticks']} ticks, {len(cases)} policy steps, fell {meta['fell']}, ended at {meta['end']}, pelvis {s['pelvis_z']:.3f}, shoulders {s['shoulder_z']:.3f}")
    if meta["fell"]:
        raise SystemExit(f"{robot} fell on the reference run")
    definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
    definition.update(fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"])
    return definition
