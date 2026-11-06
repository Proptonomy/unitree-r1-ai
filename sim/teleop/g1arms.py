"""The G1's real arms and torso in the pillow scene: meshes posed by inverse kinematics on the G1's own joints.

A kinematics-only copy of the G1 (DeepMind Menagerie `unitree_g1/g1.xml`, via sim/household/g1.py) stands where the
scene's robot stands (CaseScene.stance, its torso leaning CaseScene.lean about the waist pitch joint). Each tick, damped
least squares on each arm's 7 joints (shoulder pitch / roll / yaw, elbow, wrist roll / pitch / yaw) puts the arm's
`wrist_yaw_link` at the scene's wrist pose (position and orientation, the same frame: the hand points along +x) and pulls
the elbow toward the scene's elbow (CaseScene._elbow: the same arm the self-collision check uses), within the joints'
limits, warm-started from the last solution. The scene copies the solved link poses onto mocap bodies carrying the G1's
visual meshes and collision hulls (add_bodies), so the cloth and the pillow meet the real arm shape.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "household"))
import g1  # noqa: E402

SIDES = ("left", "right")
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
TORSO = ["torso_link"]
G1_XML = Path(str(g1.G1_XML)).with_name("g1.xml")      # the G1 without the Dex3 hands (the scene has Dex5 on its wrists)
ELBOW_W = 0.4                                            # the elbow target's weight against the wrist pose's


def links() -> list[str]:
    return TORSO + [f"{s}_{j}_link" for s in SIDES for j in ARM]


class G1Arms:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(G1_XML))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        jid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qa = {s: np.array([self.m.jnt_qposadr[jid(f"{s}_{j}_joint")] for j in ARM]) for s in SIDES}
        self.va = {s: np.array([self.m.jnt_dofadr[jid(f"{s}_{j}_joint")] for j in ARM]) for s in SIDES}
        self.lo = {s: self.m.jnt_range[[jid(f"{s}_{j}_joint") for j in ARM], 0] for s in SIDES}
        self.hi = {s: self.m.jnt_range[[jid(f"{s}_{j}_joint") for j in ARM], 1] for s in SIDES}
        for s in SIDES:                                  # the elbow bends one way only (never past straight)
            self.lo[s][3] = max(self.lo[s][3], 0.0)
        self.waist = self.m.jnt_qposadr[jid("waist_pitch_joint")]
        self.wrist = {s: self.m.body(f"{s}_wrist_yaw_link").id for s in SIDES}
        self.elbow = {s: self.m.body(f"{s}_elbow_link").id for s in SIDES}
        self.pelvis_z = float(self.d.xpos[self.m.body("pelvis").id][2])
        self.ids = {n: self.m.body(n).id for n in links()}
        self.err = {s: 0.0 for s in SIDES}

    def solve(self, stance, lean_deg: float, wrists: dict, elbows: dict | None = None, iters: int = 12):
        """wrists: side -> (pos, quat wxyz); elbows: side -> position (optional). Leaves the solved pose in self.d."""
        m, d = self.m, self.d
        d.qpos[0:3] = stance
        d.qpos[3:7] = (1, 0, 0, 0)
        d.qpos[self.waist] = np.radians(lean_deg)
        jp, jr, je = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for s in SIDES:
                p, q = (np.asarray(v, float) for v in wrists[s])
                b = self.wrist[s]
                e_pos = p - d.xpos[b]
                qc = np.zeros(4)
                mujoco.mju_negQuat(qc, d.xquat[b])
                qe = np.zeros(4)
                mujoco.mju_mulQuat(qe, q, qc)
                e_rot = np.zeros(3)
                mujoco.mju_quat2Vel(e_rot, qe, 1.0)
                mujoco.mj_jacBody(m, d, jp, jr, b)
                J = np.vstack([jp[:, self.va[s]], 0.3 * jr[:, self.va[s]]])
                e = np.concatenate([e_pos, 0.3 * e_rot])
                if elbows is not None and elbows.get(s) is not None:
                    mujoco.mj_jacBody(m, d, je, None, self.elbow[s])
                    J = np.vstack([J, ELBOW_W * je[:, self.va[s]]])
                    e = np.concatenate([e, ELBOW_W * (np.asarray(elbows[s]) - d.xpos[self.elbow[s]])])
                lam = 0.05
                dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(len(e)), e)
                d.qpos[self.qa[s]] = np.clip(d.qpos[self.qa[s]] + dq, self.lo[s], self.hi[s])
                self.err[s] = float(np.linalg.norm(e_pos))
        mujoco.mj_kinematics(m, d)

    def wrist_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Where the solved arm's wrist_yaw_link actually is (after solve())."""
        b = self.wrist[side]
        return self.d.xpos[b].copy(), self.d.xquat[b].copy()

    def poses(self) -> dict:
        """link name -> (pos, quat) after solve()."""
        return {n: (self.d.xpos[i].copy(), self.d.xquat[i].copy()) for n, i in self.ids.items()}


def add_bodies(spec: mujoco.MjSpec) -> None:
    """Mocap bodies `g1_<link>` in the scene's spec with the G1's meshes for links(): the visual meshes (group 2, no
    contacts) and the collision hulls (group 3) touching the cloth and the pillow like the arm capsules did (contype 1,
    conaffinity 0: they push, nothing pushes them). Geom properties from the compiled G1 (its default classes
    applied), mesh files from its spec."""
    src = mujoco.MjSpec.from_file(str(G1_XML))
    meshdir = G1_XML.parent / (src.meshdir or "")
    files = {mm.name: (str(meshdir / mm.file), list(mm.scale)) for mm in src.meshes}
    gm = mujoco.MjModel.from_xml_path(str(G1_XML))
    used = set()
    for n in links():
        b = gm.body(n).id
        mb = spec.worldbody.add_body(name=f"g1_{n}", mocap=True, pos=[0, 0, -5])
        for g in range(gm.ngeom):
            if gm.geom_bodyid[g] != b:
                continue
            visual = gm.geom_contype[g] == 0 and gm.geom_conaffinity[g] == 0
            kw = dict(type=mujoco.mjtGeom(int(gm.geom_type[g])), pos=gm.geom_pos[g].tolist(),
                      quat=gm.geom_quat[g].tolist(), size=gm.geom_size[g].tolist(),
                      group=2 if visual else 3, contype=0 if visual else 1, conaffinity=0,
                      rgba=[0.72, 0.73, 0.76, 1.0] if visual else [0, 0, 0, 0])
            if gm.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                src_name = gm.mesh(gm.geom_dataid[g]).name
                mname = f"g1_{src_name}"
                if mname not in used:
                    f, sc = files[src_name]
                    spec.add_mesh(name=mname, file=f, scale=sc)
                    used.add(mname)
                kw["meshname"] = mname
            mb.add_geom(**kw)
