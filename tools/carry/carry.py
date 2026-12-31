"""Walking with a can on a hook: Unitree's leg network keeps the balance while we hold the arm. Simulator only.

    python carry.py --net PACK_FOLDER [--load 0.55] [--video FILE]

The network is `r1air_armsdk_loco23000` (on our robot: `r1air_armsdk_loco_old`): 12 leg joints, the arms are free. Its input and
gains come from the pack's config.yaml, the way the decoded controller builds them (sim/mujoco-web/src/core/drivers/r1_fw.ts, R1GaitDriver).
"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "floor_motions"))
import sim
from fw import Robot
from model import build
from sim import WORLDS, video
from slot import J, FPS

j = J.index
CAN = dict(r=.033, h=.168, drop=.11)                                         # half-litre can; its middle hangs `drop` + h/2 below the hook
ARM_KP, ARM_KD = np.array([50, 50, 40, 40.]), np.array([2, 2, 2, 2.])       # what the robot's arm service uses
JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
POSES = {"at the side": None, "forearm level": (0.0, -.12, 0.0, 0.0), "forearm raised": (0.1, -.15, 0.0, -.45), "arm forward": (-.6, -.12, 0.0, .3), "held out to you": (-1.1, -.1, 0.0, .75)}


def fist(m, side="right"):
    """The far end of the forearm in the elbow link's frame."""
    b = m.body(side + "_elbow_link").id; best = None
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]; R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + m.geom_pos[g]
            far = np.linalg.norm(v, axis=1); c = v[far > far.max() - .04].mean(0)
            if best is None or np.linalg.norm(c) > np.linalg.norm(best): best = c
    return best


def hold_still(m):
    """MuJoCo's soft friction lets standing feet creep apart by 1 cm/s whatever the floor; over half a minute that becomes the splits."""
    m.opt.noslip_iterations = 5; return m


@lru_cache(None)
def world(load, friction=1.0, mass=1.0, handle=True, soft_floor=False):
    def hang(spec):
        if not load: return
        b = spec.body("right_elbow_link").add_body(name="can", pos=fist(build())); b.add_joint(name="hook", type=mujoco.mjtJoint.mjJNT_BALL, damping=.002)
        b.add_geom(name="strap", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, -CAN["drop"]], size=[.004, 0, 0], mass=.03, contype=0, conaffinity=0, rgba=[.2, .2, .2, 1])
        b.add_geom(name="can", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, -CAN["drop"] - CAN["h"] / 2], size=[CAN["r"], CAN["h"] / 2, 0], mass=load, rgba=[.85, .65, .1, 1])
    m = hold_still(build(friction, mass, handle, soft_floor, extra=hang))
    real = sim.build; sim.build = lambda *a, **k: m
    try: return sim._model.__wrapped__(friction, mass, handle, soft_floor, 1.0)       # the same motors and limits as the floor motions
    finally: sim.build = real


class Walker(Robot):
    def __init__(self, net, cfg, load=0.0, friction=1.0, mass=1.0, handle=True, soft_floor=False, kp=1.0, delay=0, noise=0.0, seed=0):
        self.m, self.ids = world(load, friction, mass, handle, soft_floor); self.d = mujoco.MjData(self.m); self.k, self.delay, self.noise = kp, delay, noise
        self.rng = np.random.default_rng(seed); self.base = self.m.jnt_bodyid[0]; self.frames = None; self.f6 = np.zeros(6); self.lift = np.zeros(self.m.ngeom); self.kind = [""] * self.m.ngeom; self.reset_stats()
        c = cfg["r1"]; self.net, self.c = net, c; self.pj = np.array([j(n.replace("_joint", "")) for n in c["joint_names"]]); self.perm = np.array(c.get("obs_joint_idx", c["action_joint_idx"])); self.act = np.array(c["action_joint_idx"])
        self.de = np.array(c["default_dof_pos"]); self.kps, self.kds = np.zeros(20), np.zeros(20); self.kps[self.pj] = c["kp"]; self.kds[self.pj] = c["kd"]
        for s in ("left_", "right_"): self.kds[j(s + "ankle_pitch")] *= 1.7; self.kds[j(s + "ankle_roll")] *= .7       # the robot damps its ankles at the motors
        self.free = "arms" in c or len(self.act) == 12; self.deaf = bool(c.get("zero_cmd"));       # deaf: this network balances but ignores the walk command
        self.arms = np.array([[j(s + n) for n in JOINTS] for s in ("left_", "right_")])
        q = np.zeros(20); q[self.pj] = self.de; self.place([1, 0, 0, 0], .8, q); self.lower_to_floor(); self.last = np.zeros(len(self.act)); self.cmd = np.zeros(3); self.goal = q[self.arms].copy(); self.arm = self.goal.copy(); self.trim = np.zeros((2, 4)); self.now = 0; self.prev = q; self.hist = [self.frame()] * 10

    def frame(self):
        q, dq = self.q[self.pj], self.dq[self.pj]
        if self.noise: q = q + self.rng.normal(0, self.noise, 20); dq = dq + self.rng.normal(0, 20 * self.noise, 20)
        return np.concatenate([self.d.qvel[3:6], self.g, self.cmd, (q - self.de)[self.perm], dq[self.perm], self.last]).astype(np.float32)

    def step(self, vx=0.0, vy=0.0, wz=0.0):
        want = np.array([vx, vy, wz]) * (not self.deaf); self.cmd = self.cmd + np.clip(want - self.cmd, -.03, .03); self.hist = self.hist[1:] + [self.frame()]
        self.last = self.net(np.concatenate(self.hist)[None]); t = self.de.copy(); t[self.act] += .25 * self.last; q = np.zeros(20); q[self.pj] = t; kp, kd = self.kps.copy(), self.kds.copy()
        if self.free: self.arm += np.clip(self.goal - self.arm, -.02, .02); self.trim = np.clip(self.trim + .04 * (self.arm - self.q[self.arms]), -.25, .25); q[self.arms] = self.arm + self.trim; kp[self.arms] = ARM_KP; kd[self.arms] = ARM_KD      # arms at most 1 rad/s; the trim takes out the sag from their own weight
        self.tick(self.prev if self.delay else q, kp * self.k, kd); self.prev = q; self.now += 1

    def hold(self, pose): self.goal[1] = pose
    @property
    def yaw(self): R = self.d.xmat[self.base].reshape(3, 3); return np.arctan2(R[1, 0], R[0, 0])
    @property
    def swing(self): b = mujoco.mj_name2id(self.m, 1, "can"); return np.degrees(np.arccos(np.clip(self.d.xmat[b].reshape(3, 3)[2, 2], -1, 1))) if b >= 0 else 0.0
    @property
    def hook(self): b = mujoco.mj_name2id(self.m, 1, "can"); return self.d.xpos[b].copy() if b >= 0 else self.d.xpos[self.m.body("right_elbow_link").id] + self.d.xmat[self.m.body("right_elbow_link").id].reshape(3, 3) @ fist(self.m)


_n = {}
def load_net(folder):
    if folder not in _n:
        import onnxruntime as ort, yaml
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; f = Path(folder); s = ort.InferenceSession(str(next(f.glob("*.onnx"))), o, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
        _n[folder] = (lambda x: s.run(None, {n: x})[0][0], yaml.safe_load((f / "config.yaml").read_text()))
    return _n[folder]


def trip(folder, pose="forearm level", load=.55, speed=.4, frames=None, world_name="normal", seed=0, push=0.0):
    """Stand 2 s, walk 5 s, turn 3 s, walk 3 s, stop 3 s."""
    r = Walker(*load_net(folder), load=load, seed=seed, **WORLDS[world_name]); r.frames = frames; rng = np.random.default_rng(seed)
    if POSES[pose] is not None: r.hold(POSES[pose])
    L = []
    for i in range(int(16 * FPS)):
        t = i / FPS; r.step(*((0, 0, 0) if t < 2 else (speed, 0, 0) if t < 7 else (0, 0, .8) if t < 10 else (speed, 0, 0) if t < 13 else (0, 0, 0)))
        if push and i % 150 == 75: a = rng.uniform(0, 2 * np.pi); r.d.qvel[:2] += push * np.array([np.cos(a), np.sin(a)])
        L.append([t, *r.d.qpos[:3], r.yaw, r.swing, r.hook[2], -r.g[2]])
        if r.height < .5: break
    L = np.array(L); at = lambda t: L[min(int(t * FPS), len(L) - 1)]; ok = len(L) == int(16 * FPS); y = np.unwrap(L[:, 4])
    return dict(ok=ok, fell=None if ok else L[-1, 0], speed=np.linalg.norm(at(7)[1:3] - at(3)[1:3]) / 4, veer=np.degrees(y[min(int(7 * FPS), len(L) - 1)] - y[min(100, len(L) - 1)]), turn=np.degrees(y[min(int(10 * FPS), len(L) - 1)] - y[min(int(7 * FPS), len(L) - 1)]),
                swing=L[100:, 5].max(), swing_end=L[-50:, 5].max(), hook=(L[100:, 6].min(), L[100:, 6].max()), drift=np.linalg.norm(at(16)[1:3] - at(14)[1:3]), tau=r.stat["tau"])
