"""Robot World's robots. A robot is a model, a policy and a joint map: this writes all three for the app, which has no compiler and no Python.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/robots.py [g1 r1 ...]

avp/native/G1Assets/robots/<id>/ (gitignored: nothing from Unitree or NVIDIA goes in git)
    robot.json      what the app needs to drive it (Core/RobotDefinition.swift reads this)
    policy*.bin     little-endian float32: each layer's weights, rows first, then its bias
    bare.mjb        the robot on an empty floor: "Your room"
    render.bin/json the visual meshes for RealityKit

~/.cache/r1ai/avp_native/parity/robot_<id>/ what the Swift has to match: policy inputs and outputs, and a run tick by tick.

`spec(id)` is also what build_world_physics.py attaches a world to.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import dex5  # noqa: E402
import export_assets as EA  # noqa: E402
import g1 as G1M  # noqa: E402
import onnx_lite  # noqa: E402
import r1 as R1M  # noqa: E402

OUT = ROOT / "avp/native/G1Assets/robots"
PARITY = Path.home() / ".cache/r1ai/avp_native/parity"
GROOT_ORDER = EA.policy_order()
ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
R1_ARM_NAMES = ARM_NAMES[:5]


def add_floor(spec: mujoco.MjSpec):
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, 0.1], rgba=[0.32, 0.34, 0.36, 1], condim=3, friction=[1.0, 0.005, 0.0001])


def add_grasp_sites(spec: mujoco.MjSpec, robot: str = "g1"):
    """Where a pinch closes, in the wrist_yaw_link frame: between the thumb and the first two fingers (dex5.GRASP), or in the R1's fist."""
    for side in ("left", "right"):
        pos = dex5.GRASP[side].tolist() if robot != "r1" else [0.07, 0, 0]
        spec.body(f"{side}_wrist_yaw_link").add_site(name=f"{side}_grasp", pos=pos, size=[0.01, 0.01, 0.01], group=5)


SELF_CONTACT = os.environ.get("ROBOT_SELF_CONTACT", "") == "all"


def exclude_arm_binding(s: mujoco.MjSpec):
    """No contact inside an arm, or between a shoulder and the torso. These are the convex hulls of concave CAD parts, not surfaces that really meet: a scripted person's reach had right_shoulder_roll_link + torso_link
    pressing at the IK's 80 N m / rad, and that pushed a standing robot over (tilt 2 to 16 deg in 0.4 s with a zero command). A hand or elbow on the body still collides."""
    if SELF_CONTACT:
        return
    names = {b.name for b in s.bodies}
    for side in ("left", "right"):
        chain = [f"{side}_{n}_link" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        chain = [n for n in chain if n in names]
        for i, a in enumerate(chain):
            for b in chain[i + 1:]:
                s.add_exclude(bodyname1=a, bodyname2=b)
        for a in chain[:3]:
            if "torso_link" in names:
                s.add_exclude(bodyname1=a, bodyname2="torso_link")


def spec(robot: str) -> mujoco.MjSpec:
    """The robot, torque motors, five-finger hands, grasp sites, no floor."""
    if robot == "g1":
        s = G1M.g1_spec()
        dex5.graft(s, "g1")
    elif robot == "r1":
        # The R1's own arm ends in a fist, and a grafted hand floats past it: it's shown as it is, and a pinch closes on the fist.
        s = R1M.r1_spec(hands=False)
        s.option.timestep = 0.002
        for side in ("left", "right"):
            s.body(f"{side}_wrist_roll_link").add_body(name=f"{side}_wrist_yaw_link", pos=[R1M.HAND_MOUNT_X, 0, 0], mass=0.001, inertia=[1e-6, 1e-6, 1e-6])
    else:
        raise SystemExit(f"no robot {robot!r} here")
    add_grasp_sites(s, robot)
    exclude_arm_binding(s)
    return s


def cut_to_hulls(make) -> mujoco.MjModel:
    """Compile without visuals and with each collision mesh only its hull, from a function that makes a fresh spec. See export_assets.physics_scene."""
    first = make()
    first.compiler.discardvisual = True
    m0 = first.compile()
    s = make()
    s.compiler.discardvisual = True
    for mesh in s.meshes:
        i = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_MESH, mesh.name)
        if i < 0 or m0.mesh_graphadr[i] < 0:
            continue
        mesh.uservert = EA.hull_vertices(m0, i).flatten().tolist()
        mesh.file = ""
        mesh.scale = [1, 1, 1]
        mesh.maxhullvert = -1
    return s.compile()


def layers_of(graph, order) -> tuple[bytes, list]:
    blob = b"".join(graph.init[k].astype("<f4").tobytes() for k in order)
    return blob, [list(graph.init[k].shape) for k in order if k.endswith("weight")]


def groot_definition() -> dict:
    motors = list(G1M.MOTORS)
    kp, kd, default = G1M.GROOT_KP.tolist(), G1M.GROOT_KD.tolist(), G1M.GROOT_DEFAULT.tolist()
    return {
        "id": "g1", "name": "Unitree G1", "height_m": 1.32,
        "balance": "simulated", "note": "Physics, with NVIDIA's GR00T balance and walking policies.",
        "motors": motors, "kp": kp, "kd": kd, "default_q": default,
        "arm_motors": [G1M.ARM_L, G1M.ARM_R], "arm_joint_names": ARM_NAMES,
        "arm_rest_left": [-0.4, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0], "arm_mirror": [1, -1, -1, 1, -1, 1, -1],
        "override_kp": G1M.OVERRIDE_KP, "override_kd": G1M.OVERRIDE_KD,
        "hand_joints": dex5.JOINTS, "hand_kp": G1M.HAND_KP, "hand_kd": G1M.HAND_KD, "hand_closed_left": dex5.CLOSED_L.tolist(), "hand_mirror_index": 1,
        "geometry": {"shoulder_z": 1.085, "shoulder_x": 0.0, "arm_m": 0.39, "forearm_m": 0.184, "pelvis_z": 0.793},
        "place_z": 0.79, "fell_z": 0.45, "stand_height": 0.74, "max_crouch": 0.16,
        "walk": {"forward": 1.0, "back": 0.4, "side": 0.3, "turn": 1.0},
        "locomotion": {"type": "groot", "balance": "policy_balance.bin", "walk": "policy_walk.bin", "cmd_lo": [-0.5, -0.3, -1.0], "cmd_hi": [1.0, 0.3, 1.0]},
        "ankle_pairs": [],
    }


def r1_definition(graph, cfg) -> dict:
    r = cfg["r1"]
    aidx = np.array(r["action_idx"], int)
    def_i, scale_i = np.array(r["default_joint_pos"], float), np.array(r["action_scale"], float)
    m = spec("r1").compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    pos = lambda n: d.xpos[m.body(n).id].copy()     # noqa: E731
    upper = float(np.linalg.norm(pos("left_elbow_link") - pos("left_shoulder_pitch_link")))
    fore = float(np.linalg.norm(pos("left_wrist_yaw_link") - pos("left_elbow_link")))
    pairs = []
    for (a, b), mm in R1M.ANKLE_PAIRS:
        pairs.append({"a": a, "b": b, "m": list(mm)})
    return {
        "id": "r1", "name": "Unitree R1", "height_m": 1.21,
        "balance": "simulated", "note": "Physics, with Unitree's own R1 arm-SDK walking policy (firmware 1.0.2.223).",
        "motors": list(R1M.MOTORS), "kp": (np.array(r["stiffness"], float)[aidx]).tolist(), "kd": (np.array(r["damping"], float)[aidx]).tolist(), "default_q": def_i[aidx].tolist(),
        "arm_motors": [R1M.ARM_L, R1M.ARM_R], "arm_joint_names": R1_ARM_NAMES,
        "arm_rest_left": def_i[aidx][R1M.ARM_L].tolist(), "arm_mirror": [1, -1, -1, 1, -1],
        "override_kp": R1M.OVERRIDE_KP, "override_kd": R1M.OVERRIDE_KD,
        "hand_joints": [], "hand_kp": 0, "hand_kd": 0, "hand_closed_left": [], "hand_mirror_index": 0,
        "geometry": {"shoulder_z": 0.0, "shoulder_x": 0.0, "arm_m": upper + fore, "forearm_m": fore, "pelvis_z": 0.0},      # filled in once it has stood
        "place_z": 0.0, "fell_z": 0.0, "stand_height": 0.0, "max_crouch": 0.0,
        "walk": {"forward": 0.5, "back": 0.4, "side": 0.4, "turn": 0.8},
        "locomotion": {"type": "mlp_816", "policy": "policy.bin", "layers": [list(graph.init[f"actor.{i}.weight"].shape) for i in (0, 2, 4, 6)], "memory": int(r["memory"]),
                       "action_idx": aidx.tolist(), "default_isaac": def_i.tolist(), "scale_isaac": scale_i.tolist(),
                       "control_dof": r["control"]["dof"], "control_act": r["control"]["act"], "cmd_scale": r["control"]["cmd_scale"]},
        "ankle_pairs": pairs,
    }


class Recording:
    """An ONNX session that remembers what it was asked."""

    def __init__(self, sess, every: int = 10):
        self.sess, self.every, self.n, self.cases = sess, every, 0, []

    def get_inputs(self):
        return self.sess.get_inputs()

    def run(self, names, feed):
        out = self.sess.run(names, feed)
        if self.n % self.every == 0:
            self.cases.append(np.concatenate([next(iter(feed.values())).astype("<f4").ravel(), out[0].astype("<f4").ravel()]))
        self.n += 1
        return out


def run_r1_reference(physics: mujoco.MjModel, out: Path) -> dict:
    """Standing, then walking, on Python's R1: the numbers the Swift has to reach, and the heights the mapping needs."""
    r = R1M.R1(physics, policy="816")
    r.net = Recording(r.net)
    d = mujoco.MjData(physics)
    r.place(d, 0, 0, 0)
    place_z = float(d.qpos[r.root_q + 2])
    mujoco.mj_forward(physics, d)
    dec = int(round(r.step_dt / physics.opt.timestep))
    rows = []
    legs = [((0, 0, 0), 4.0), ((0.4, 0, 0), 4.0), ((0, 0.25, 0), 2.0), ((0, 0, 0.6), 2.0), ((0.3, 0, 0.3), 3.0), ((0, 0, 0), 3.0)]
    settled = None
    for cmd, seconds in legs:
        r.cmd = np.array(cmd, float)
        for _ in range(int(seconds / r.step_dt)):
            r.policy_step(d)
            for _ in range(dec):
                r.apply_pd(d)
                mujoco.mj_step(physics, d)
            rows.append(np.concatenate([d.qpos[:r.root_q + 7], r.q(d)]))
        if settled is None:
            settled = {"pelvis_z": float(d.qpos[r.root_q + 2]),
                       "shoulder_z": float((d.xpos[physics.body("left_shoulder_pitch_link").id][2] + d.xpos[physics.body("right_shoulder_pitch_link").id][2]) / 2),
                       "shoulder_x": float((d.xpos[physics.body("left_shoulder_pitch_link").id][0] + d.xpos[physics.body("right_shoulder_pitch_link").id][0]) / 2 - d.qpos[r.root_q])}
    out.mkdir(parents=True, exist_ok=True)
    np.array(rows, "<f8").tofile(out / "trace.bin")
    np.array(r.net.cases, "<f4").tofile(out / "policy.bin")
    fell = float(d.qpos[r.root_q + 2]) < 0.3
    meta = {"ticks": len(rows), "row": len(rows[0]), "legs": [[list(c), s] for c, s in legs], "place_z": place_z, "settled": settled, "fell": fell,
            "inputs": 710, "outputs": 14, "cases": len(r.net.cases), "end": d.qpos[:3].round(3).tolist()}
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"R1 on Python: {meta['ticks']} ticks, fell {fell}, ended at {meta['end']}, stands with pelvis {settled['pelvis_z']:.3f}, shoulders {settled['shoulder_z']:.3f}")
    if fell:
        raise SystemExit("the R1 fell on Python's own run: not a reference worth matching")
    return meta


def export(robot: str):
    out = OUT / robot
    out.mkdir(parents=True, exist_ok=True)

    def make() -> mujoco.MjSpec:
        s = spec(robot)
        add_floor(s)
        return s

    full, physics = make().compile(), cut_to_hulls(make)
    EA.check_same_physics(full, physics)
    mujoco.mj_saveModel(physics, str(out / "bare.mjb"))
    print(f"{robot}: bare.mjb {(out / 'bare.mjb').stat().st_size / 1e6:.1f} MB, nq {physics.nq}, {physics.ngeom} geoms, mass {physics.body_mass.sum():.1f} kg, dt {physics.opt.timestep}")
    if robot == "g1":
        definition = groot_definition()
        for name, file in (("policy_balance.bin", G1M.GROOT_FILES[0]), ("policy_walk.bin", G1M.GROOT_FILES[1])):
            g = onnx_lite.load(G1M.CACHE / "groot_wbc" / file)
            (out / name).write_bytes(b"".join(g.init[k].astype("<f4").tobytes() for k in GROOT_ORDER))
    elif robot == "r1":
        cfg, main, _ = R1M.load_pack("816")
        tmp = out / ".816.onnx"
        tmp.write_bytes(main)
        g = onnx_lite.load(tmp)
        tmp.unlink()
        blob = b"".join(g.init[f"actor.{i}.{k}"].astype("<f4").tobytes() for i in (0, 2, 4, 6) for k in ("weight", "bias"))
        (out / "policy.bin").write_bytes(blob)
        definition = r1_definition(g, cfg)
        ref = run_r1_reference(physics, PARITY / "robot_r1")
        s = ref["settled"]
        definition["geometry"].update(shoulder_z=s["shoulder_z"], shoulder_x=s["shoulder_x"], pelvis_z=s["pelvis_z"])
        definition.update(place_z=ref["place_z"], fell_z=round(0.57 * s["pelvis_z"], 3), stand_height=s["pelvis_z"], max_crouch=0.0)
    blob, manifest = EA.render_assets(full)
    (out / "render.bin").write_bytes(blob)
    (out / "render.json").write_text(json.dumps(manifest))
    (out / "robot.json").write_text(json.dumps(definition, indent=1))
    print(f"{robot}: render {len(blob) / 1e6:.1f} MB, {manifest['triangles']} triangles; {sum(p.stat().st_size for p in out.iterdir()) / 1e6:.1f} MB in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robots", nargs="*", default=["g1", "r1"])
    args = ap.parse_args()
    for r in args.robots:
        export(r)


if __name__ == "__main__":
    main()
