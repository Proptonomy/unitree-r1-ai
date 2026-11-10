"""Everything the app carries that may not live in git, from the Mac's asset cache into avp/native/G1Assets (gitignored).

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/export_assets.py

g1.mjb           the model avp/mac/g1_live.py simulates (build_scene(five=True)) with the visual geoms discarded and each collision mesh
                 cut down to its convex hull. Checked to have the same bodies, joints, masses and inertias as the full one.
trivial.mjb      a pendulum, the first proof that the library runs at all.
policy_*.bin     GR00T's Balance and Walk networks, as little-endian float32 in policy_order(): the app runs them itself (Policy.swift).
g1_render.bin    the visual meshes for RealityKit, by the same code that fixed the holes in the WebXR scene (stream.fine_mesh).
g1_render.json   which body each mesh hangs on, where, in what colour.

Licences. Menagerie's G1 and Unitree's Dex5 are BSD-3, which requires keeping their notice in a binary distribution, so
LICENSES-assets.txt goes in the bundle. The GR00T weights' Hugging Face repo states no licence: they are in the app for our own
device and must not go in git or on a store until that's settled.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import dex5  # noqa: E402
import g1 as G1M  # noqa: E402
import g1_live  # noqa: E402
import onnx_lite  # noqa: E402
import stream  # noqa: E402

OUT = ROOT / "avp/native/G1Assets"
TRIVIAL = """<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="1 1 .1"/>
<body pos="0 0 1"><joint axis="1 0 0"/><geom type="capsule" fromto="0 0 0 0 0 -.5" size=".02"/></body></worldbody></mujoco>"""


def policy_order() -> list[str]:
    """Each layer's weight then bias, rows first. Policy.swift reads them in this order."""
    return [f"{net}.{i}.{kind}" for net, layers in (("estimator", (0, 2, 4)), ("actor", (0, 2, 4, 6))) for i in layers for kind in ("weight", "bias")]


def scene_spec() -> mujoco.MjSpec:
    """g1_live.build_scene's model, as a spec."""
    spec = g1_live.g1_with_hands(True)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1440
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1], rgba=[0.32, 0.34, 0.36, 1], condim=3, friction=[1.0, 0.005, 0.0001])
    return spec


def hull_vertices(m: mujoco.MjModel, mesh: int) -> np.ndarray:
    """A compiled mesh's convex hull vertices, in the frame of its source file. MuJoCo collides meshes as their hulls, and its graph holds them:
    numvert, numface, vert_edgeadr[numvert], vert_globalid[numvert], ... (mjModel.mesh_graph)."""
    at = m.mesh_graphadr[mesh]
    if at < 0:
        raise SystemExit(f"mesh {m.mesh(mesh).name} has no hull")
    n = m.mesh_graph[at]
    ids = m.mesh_graph[at + 2 + n:at + 2 + 2 * n]
    v = m.mesh_vert[m.mesh_vertadr[mesh] + ids]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.mesh_quat[mesh])
    return (R.reshape(3, 3) @ v.T).T + m.mesh_pos[mesh]


def physics_scene() -> mujoco.MjModel:
    """No visual geoms, and each collision mesh only its hull. The CAD-resolution meshes they were made of took 95 MB, half of it a
    BVH the convex collision code doesn't use. check_same_physics and tools/reference.py --compare hold this to the full model."""
    spec = scene_spec()
    spec.compiler.discardvisual = True
    m = spec.compile()
    spec = scene_spec()
    spec.compiler.discardvisual = True
    for mesh in spec.meshes:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, mesh.name)
        if i < 0:       # a visual mesh that was discarded
            continue
        mesh.uservert = hull_vertices(m, i).flatten().tolist()
        mesh.file = ""
        mesh.scale = [1, 1, 1]
        mesh.maxhullvert = -1
    return spec.compile()


def check_same_physics(a: mujoco.MjModel, b: mujoco.MjModel):
    for attr in ("nq", "nv", "nu", "nbody", "njnt"):
        if getattr(a, attr) != getattr(b, attr):
            raise SystemExit(f"{attr}: {getattr(a, attr)} became {getattr(b, attr)}")
    for attr in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "jnt_range", "dof_armature", "dof_frictionloss", "dof_damping", "actuator_ctrlrange"):
        worst = float(np.abs(getattr(a, attr) - getattr(b, attr)).max())
        if worst > 1e-9:
            raise SystemExit(f"{attr} differs by {worst}: discarding the visuals changed the physics")
    for i in range(a.nbody):
        if a.body(i).name != b.body(i).name:
            raise SystemExit(f"body {i}: {a.body(i).name} became {b.body(i).name}")


def render_assets(m: mujoco.MjModel, fine: bool | set[str] = False):
    """Same choice of geoms as the WebXR scene (stream._visible), the robot only. fine: every mesh at the layered budget, or only those of the bodies named."""
    blob = bytearray()
    meshes, geoms, memo = [], [], {}
    shown = [g for g in stream._visible(m) if m.geom_bodyid[g] != 0]
    parts = {}
    for g in shown:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            parts[int(m.geom_bodyid[g])] = parts.get(int(m.geom_bodyid[g]), 0) + 1
    tris = 0
    for g in shown:
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            raise SystemExit(f"geom {g} on {m.body(int(m.geom_bodyid[g])).name} isn't a mesh: this exporter only knows meshes")
        mid, b = int(m.geom_dataid[g]), int(m.geom_bodyid[g])
        if mid not in memo:
            va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
            # fine: thin CAD shells (the R1 AIR's torso) fold through themselves at the usual budget
            f = stream.fine_mesh(m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn], layered=fine is True or isinstance(fine, set) and m.body(b).name in fine or parts[b] > 1)
            q = np.array(f["q"])
            pts = np.frombuffer(base64.b64decode(f["v"]), np.uint16).reshape(-1, 3).astype(np.float64) * q[3] + q[:3]
            normals = np.frombuffer(base64.b64decode(f["n"]), np.int8).reshape(-1, 3).astype(np.float32) / 127.0
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
            faces = np.frombuffer(base64.b64decode(f["f"]), np.uint16).reshape(-1, 3).astype(np.uint32)
            at = len(blob)
            blob += pts.astype(np.float32).tobytes() + normals.tobytes() + faces.tobytes()
            memo[mid] = len(meshes)
            meshes.append({"offset": at, "vertices": len(pts), "triangles": len(faces)})
            tris += len(faces)
        geoms.append({"body": b, "mesh": memo[mid], "pos": m.geom_pos[g].tolist(), "quat": m.geom_quat[g].tolist(), "rgba": (m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]).tolist()})
    return bytes(blob), {"meshes": meshes, "geoms": geoms, "triangles": tris, "bodies": [m.body(i).name for i in range(m.nbody)]}


def licences() -> str:
    menagerie = (G1M.CACHE / "mujoco_menagerie/unitree_g1/LICENSE").read_text()
    return ("The G1 model and meshes: MuJoCo Menagerie unitree_g1.\n\n" + menagerie
            + "\n\nThe Dex5-1 hand model and meshes: Unitree unitree_ros, BSD-3 (same notice as above).\n\nMuJoCo: Apache-2.0, Google DeepMind. libccd: BSD-3, Daniel Fiser.\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    full, physics = g1_live.build_scene(True), physics_scene()
    check_same_physics(full, physics)
    mujoco.mj_saveModel(physics, str(OUT / "g1.mjb"))
    mujoco.mj_saveModel(mujoco.MjModel.from_xml_string(TRIVIAL), str(OUT / "trivial.mjb"))
    print(f"g1.mjb {(OUT / 'g1.mjb').stat().st_size / 1e6:.1f} MB: {physics.ngeom} geoms, {physics.nmesh} meshes (full: {full.ngeom}, {full.nmesh}), "
          f"timestep {physics.opt.timestep}, mass {physics.body_mass.sum():.2f} kg")
    for name, file in (("balance", G1M.GROOT_FILES[0]), ("walk", G1M.GROOT_FILES[1])):
        g = onnx_lite.load(G1M.CACHE / "groot_wbc" / file)
        (OUT / f"policy_{name}.bin").write_bytes(b"".join(g.init[k].astype("<f4").tobytes() for k in policy_order()))
    blob, manifest = render_assets(full)
    (OUT / "g1_render.bin").write_bytes(blob)
    (OUT / "g1_render.json").write_text(json.dumps(manifest))
    (OUT / "LICENSES-assets.txt").write_text(licences())
    print(f"g1_render.bin {len(blob) / 1e6:.1f} MB: {len(manifest['meshes'])} meshes, {len(manifest['geoms'])} geoms, {manifest['triangles']} triangles")
    print("total", round(sum(p.stat().st_size for p in OUT.iterdir()) / 1e6, 1), "MB in", OUT)


if __name__ == "__main__":
    main()
