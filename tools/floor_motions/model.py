"""R1 AIR model for floor work: the web sim's model with real contact shapes where the robot touches the floor.

`r1_air.xml` stands in for the trunk with two boxes and has no contact on the pelvis or thighs. That is fine for
walking and wrong for lying: the metal handle across the upper back sticks out 2.5 cm behind the shell, and the camera
housing on the face sticks out 1.6 cm further than the chest. Here the boxes are replaced by convex pieces cut from
the robot's own mesh, plus capsules for the handle.
"""
from pathlib import Path
import mujoco, numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "sim/mujoco-web/public/assets/models/r1/air_scene.xml"
# pieces of pelvis_link along the body (z, metres): name, from, to
PIECES = [("pelvis", -0.14, 0.0), ("belly", 0.04, 0.15), ("chest", 0.14, 0.26), ("shoulders", 0.27, 0.315),
          ("jaw", 0.32, 0.375), ("skull", 0.36, 0.49)]
HANDLE = dict(x=-0.057, y=0.052, z=0.265, r=0.004, root_x=-0.028)      # bar 11 cm wide, 8 mm thick


def _thin(v, n=160):
    """A few hundred points spanning the hull are plenty for contact, and keep the step fast."""
    a = np.random.default_rng(0).normal(size=(n, 3))
    return v[np.unique((v @ a.T).argmax(0))]


def build(friction=1.0, mass=1.0, handle=True, soft_floor=False, timestep=0.002, extra=None):
    spec = mujoco.MjSpec.from_file(str(SCENE))
    plain = spec.copy().compile()
    root = plain.body(plain.jnt_bodyid[plain.joint("floating_base_joint").id]).name

    def verts(body):
        b = plain.body(body).id
        g = next(g for g in range(plain.ngeom) if plain.geom_bodyid[g] == b and plain.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
        k = plain.geom_dataid[g]; a, n = plain.mesh_vertadr[k], plain.mesh_vertnum[k]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, plain.geom_quat[g])
        return plain.mesh_vert[a:a + n] @ R.reshape(3, 3).T + plain.geom_pos[g]

    def hull(body, name, v):
        spec.add_mesh(name=name, uservert=_thin(v).astype(np.float64).ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
        g = spec.body(body).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, density=0, group=3)
        g.rgba = [.9, .5, .2, .4]

    for n in ("torso_box", "head_box"): spec.delete(spec.geom(n))
    v = verts(root)
    is_handle = (v[:, 0] < -0.038) & (v[:, 2] > 0.25) & (v[:, 2] < 0.28)
    for name, z0, z1 in PIECES: hull(root, name, v[(v[:, 2] >= z0) & (v[:, 2] <= z1) & ~is_handle])
    for s in ("left", "right"): hull(f"{s}_hip_yaw_link", f"{s}_thigh", verts(f"{s}_hip_yaw_link"))
    if handle:
        h = HANDLE
        for name, a, b in (("handle_bar", (h["x"], -h["y"], h["z"]), (h["x"], h["y"], h["z"])),
                           ("handle_l", (h["x"], h["y"], h["z"]), (h["root_x"], h["y"], h["z"] + .005)),
                           ("handle_r", (h["x"], -h["y"], h["z"]), (h["root_x"], -h["y"], h["z"] + .005))):
            spec.body(root).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[h["r"], 0, 0], density=0, group=3, rgba=[.9, .1, .1, 1])
    # neighbours that overlap by design
    for s in ("left", "right"):
        spec.add_exclude(bodyname1=root, bodyname2=f"{s}_hip_yaw_link"); spec.add_exclude(bodyname1=root, bodyname2=f"{s}_hip_roll_link")
        spec.add_exclude(bodyname1=f"{s}_hip_pitch_link", bodyname2=f"{s}_hip_yaw_link"); spec.add_exclude(bodyname1=root, bodyname2=f"{s}_shoulder_roll_link")
    if extra: extra(spec)                                                  # e.g. something the robot carries (tools/carry)
    m = spec.compile()
    m.opt.timestep = timestep; m.vis.global_.offwidth = 960; m.vis.global_.offheight = 540
    f = m.geom("floor").id; m.geom_friction[f, 0] = friction; m.geom_priority[f] = 1
    if isinstance(soft_floor, tuple): m.geom_priority[f] = 1; m.geom_solref[f] = [soft_floor[0], 1.0]; m.geom_solimp[f, :3] = soft_floor[1], .95, soft_floor[2]      # a soft layer of that many metres on a hard floor
    elif soft_floor: m.geom_solref[f] = [0.04 if soft_floor is True else soft_floor, 1.0]
    m.body_mass *= mass; m.body_inertia *= mass
    return m
