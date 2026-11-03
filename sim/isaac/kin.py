"""The H2 + SharpaWave's kinematics, done in MuJoCo on the same URDF that Isaac Sim simulates (h2_sharpa.py).

Isaac Sim does the physics; this model only does what needs no physics, on identical frames by construction:
  - arm IK (damped least squares over the waist and both arms, position of each hand's grasp point plus a soft
    palm-down term), so the stroke logic can ask for world points as pillow_scenes.py does;
  - the browser's scene message (stream.scene on this model: the same geoms, meshes and format as the MuJoCo runs)
    and each frame's body poses, from the joint positions Isaac reports (forward kinematics);
  - the hands' open and closed (pinch) poses.

Needs mujoco and numpy (both in the Isaac venv too) and sim/household/stream.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "household"))
import stream  # noqa: E402

SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
# the pinch: the thumb's tip on the midpoint of the index and middle tips (a grid search over the thumb's CMC_FE,
# CMC_AA, MCP_FE and IP with index and middle half curled: 7 mm apart; the same angles on both hands), ring and
# pinky tucked in. Grasp point: the mean of the three tips in that pose, in the wrist_yaw_link frame.
CLOSED = {"thumb_CMC_FE": 1.658, "thumb_CMC_AA": 0.349, "thumb_MCP_FE": -0.284, "thumb_IP": 0.218,
          "index_MCP_FE": 0.6, "index_PIP": 0.7, "index_DIP": 0.5, "middle_MCP_FE": 0.6, "middle_PIP": 0.7,
          "middle_DIP": 0.5, "ring_MCP_FE": 1.3, "ring_PIP": 1.4, "ring_DIP": 1.0, "pinky_MCP_FE": 1.3,
          "pinky_PIP": 1.4, "pinky_DIP": 1.0}
GRASP = {"left": np.array([0.2237, -0.0819, 0.0202]), "right": np.array([0.2242, 0.0819, 0.0202])}
WAIST_W = 0.02          # IK weight that keeps the waist yaw and roll near 0
PALM = {"left": np.array([0.0, -1.0, 0.0]), "right": np.array([0.0, 1.0, 0.0])}   # palm normal, wrist frame
# arms bent, hands in front of the hips, out of the bed's way: the start pose and where arms_home goes
HOME = {"left_shoulder_pitch_joint": 0.3, "left_shoulder_roll_joint": 0.15, "left_elbow_joint": 0.3,
        "right_shoulder_pitch_joint": 0.3, "right_shoulder_roll_joint": -0.15, "right_elbow_joint": 0.3}


def quat_yaw(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class Kin:
    def __init__(self, urdf: Path, base_xy=(0.0, 0.0), yaw: float = 0.0):
        s = mujoco.MjSpec.from_file(str(urdf))
        s.body("pelvis").add_freejoint()       # the pinned base, placed at base_xy (a moving body for the browser)
        for side in SIDES:
            s.body(f"{side}_wrist_yaw_link").add_site(name=f"{side}_grasp", pos=GRASP[side].tolist())
        self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.joints = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
        self.adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in self.joints}
        self.dof = {n: int(m.jnt_dofadr[m.joint(n).id]) for n in self.joints}
        self.lo = {n: float(m.jnt_range[m.joint(n).id][0]) for n in self.joints}
        self.hi = {n: float(m.jnt_range[m.joint(n).id][1]) for n in self.joints}
        self.site = {side: m.site(f"{side}_grasp").id for side in SIDES}
        self.wrist = {side: m.body(f"{side}_wrist_yaw_link").id for side in SIDES}
        self.yaw = yaw
        self.d.qpos[3:7] = quat_yaw(yaw)
        self.d.qpos[0:2] = base_xy
        self.d.qpos[2] = 0.0
        mujoco.mj_kinematics(m, self.d)
        self.d.qpos[2] = -self._lowest_foot() + 0.002    # pelvis height: the soles on the floor, legs straight
        mujoco.mj_kinematics(m, self.d)

    def crouch(self, drop: float) -> dict:
        """Lower the pinned pelvis by `drop` with the feet where they stand, flat: the leg joints for it (IK on each
        ankle_roll link's pose). Standing straight, the H2's hands reach down to about 0.95 m with the waist bent to
        its 0.52 rad limit, 0.3 m short of a pillow on a 0.55 m mattress (measured with ik())."""
        m, d = self.m, self.d
        feet = {side: m.body(f"{side}_ankle_pitch_link").id for side in SIDES}   # the foot (pitch after roll)
        want = {side: (d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for side, b in feet.items()}
        d.qpos[2] -= drop
        names = [f"{side}_{j}_joint" for side in SIDES for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee",
                                                                    "ankle_pitch", "ankle_roll")]
        for n in names:                                  # start bent, on the knee's branch
            d.qpos[self.adr[n]] = {"hip_pitch": -0.4, "knee": 0.8, "ankle_pitch": -0.4}.get(n.split("_", 1)[1][:-6], 0.0)
        cols = [self.dof[n] for n in names]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(100):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, errs = [], []
            for side, b in feet.items():
                mujoco.mj_jacBody(m, d, jp, jr, b)
                p, R = want[side]
                Rn = d.xmat[b].reshape(3, 3)
                rows += [jp[:, cols].copy(), jr[:, cols].copy()]
                errs += [p - d.xpos[b], 0.5 * sum(np.cross(Rn[:, i], R[:, i]) for i in range(3))]
            J, e = np.vstack(rows), np.concatenate(errs)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
            for n, v in zip(names, np.clip(dq, -0.2, 0.2)):
                d.qpos[self.adr[n]] = np.clip(d.qpos[self.adr[n]] + v, self.lo[n], self.hi[n])
        mujoco.mj_kinematics(m, d)
        self.foot_err = max(float(np.linalg.norm(d.xpos[b] - want[s][0])) for s, b in feet.items())
        return {n: float(d.qpos[self.adr[n]]) for n in names}

    @property
    def base(self) -> tuple[np.ndarray, np.ndarray]:
        return self.d.qpos[0:3].copy(), self.d.qpos[3:7].copy()

    def _lowest_foot(self) -> float:
        m, d = self.m, self.d
        z = 0.0
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or "ankle" not in m.body(m.geom_bodyid[g]).name:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            z = min(z, float(w[:, 2].min()))
        return z

    def set(self, q: dict):
        for n, v in q.items():
            if n in self.adr:
                self.d.qpos[self.adr[n]] = v
        mujoco.mj_kinematics(self.m, self.d)

    def q(self) -> dict:
        return {n: float(self.d.qpos[a]) for n, a in self.adr.items()}

    def grasp(self, side: str) -> np.ndarray:
        return self.d.site_xpos[self.site[side]].copy()

    def hand(self, side: str, closed: float) -> dict:
        """Hand joint targets: 0 open (flat), 1 the pinch."""
        return {f"{side}_{k}": closed * v for k, v in CLOSED.items()}

    def ik(self, goals: dict, waist: bool = True, iters: int = 40, palm_w: float = 0.15) -> dict:
        """Joint positions that put each hand's grasp point on its goal (world), palms down as a soft second goal.
        Starts from the current pose (set()), so it stays on the branch it is on. Returns the arm (+ waist) joints."""
        m, d = self.m, self.d
        names = [n for side in goals for n in (f"{side}_{a}_joint" for a in ARM)] + (list(WAIST) if waist else [])
        cols = [self.dof[n] for n in names]
        q0 = d.qpos.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, errs = [], []
            for side, g in goals.items():
                mujoco.mj_jacSite(m, d, jp, jr, self.site[side])
                rows.append(jp[:, cols].copy())
                errs.append(np.asarray(g) - d.site_xpos[self.site[side]])
                n = d.xmat[self.wrist[side]].reshape(3, 3) @ PALM[side]
                rows.append(palm_w * jr[:, cols])          # turning by n x down brings the palm normal down
                errs.append(palm_w * np.cross(n, np.array([0.0, 0.0, -1.0])))
            if waist:
                # the waist's yaw and roll held near straight, softly: free, one hand's reach twisted the waist to its
                # 1.75 rad limit for a point 0.3 m to the side (measured)
                for w in WAIST[:2]:
                    rows.append(WAIST_W * (np.arange(len(names)) == names.index(w))[None, :].astype(float))
                    errs.append(np.array([-WAIST_W * d.qpos[self.adr[w]]]))
            J, e = np.vstack(rows), np.concatenate(errs)
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(len(e)), e)
            dq = np.clip(dq, -0.2, 0.2)
            for n, v in zip(names, dq):
                a = self.adr[n]
                d.qpos[a] = np.clip(d.qpos[a] + v, self.lo[n], self.hi[n])
        mujoco.mj_kinematics(m, d)
        out = {n: float(d.qpos[self.adr[n]]) for n in names}
        d.qpos[:] = q0
        mujoco.mj_kinematics(m, d)
        return out

    # ---- the browser ----------------------------------------------------------------------------------------------
    def scene(self, title: str) -> dict:
        sc = stream.scene(self.m, self.d, title)
        self.moving = sc.pop("_moving")
        return sc

    def poses(self) -> np.ndarray:
        """x, y, z, qw, qx, qy, qz per moving body, in the scene's order (call scene() first)."""
        return np.concatenate([self.d.xpos[self.moving], self.d.xquat[self.moving]], axis=1)
