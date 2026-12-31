"""Unitree's own floor motions (and ours) played closed loop on the floor model, from any position on the floor or standing.

A clip is a trajectory CSV + policy ONNX + gains, run the way the controller does it: 50 Hz, input = reference joints and
speeds, gravity, gyro, joints, joint speeds, last action; blend-in 0.5 s; damping when the tilt check trips.
"""
from pathlib import Path
import mujoco, numpy as np
from sim import _model, STANCE, FACE, HANDLE
from slot import DEF, SCALE, KP, KD, ARM, LIMIT, FPS, TILT_LIMIT, gravity, tilt

GETUP = dict(scale=np.where(ARM, SCALE, np.where(SCALE == np.float32(.1875), .15, SCALE)).astype(np.float32), kp=np.where(KP == 80, 100, KP), kd=np.where(KP == 80, 2.0, KD))


class Clip:
    def __init__(self, csv, onnx, start, end, scale=SCALE, kp=KP, kd=KD):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; f = ort.InferenceSession(str(onnx), o, providers=["CPUExecutionProvider"]); out = f.get_outputs()[0].name
        self.net = lambda x: f.run([out], {"obs": x})[0][0]
        C = np.loadtxt(csv, delimiter=","); self.q, self.g, self.z, self.start, self.end = C[:, 7:27], gravity(C[:, 3:7]), C[:, 2], start, end
        self.scale, self.kp, self.kd = scale, kp, kd

    def at(self, t):
        x = t * FPS; i = min(int(x + 1e-9), len(self.q) - 3); a = x - i; A, B, C = self.q[i:i + 3]
        g = (1 - a) * self.g[i] + a * self.g[i + 1]; return (1 - a) * A + a * B, ((1 - a) * (B - A) + a * (C - B)) * FPS, g / np.linalg.norm(g)


class Robot:
    """One robot on the floor model. World options as in sim.WORLDS."""
    def __init__(self, friction=1.0, mass=1.0, handle=True, soft_floor=False, kp=1.0, delay=0, noise=0.0, seed=0):
        self.m, self.ids = _model(friction, mass, handle, soft_floor, 1.0); self.d = mujoco.MjData(self.m); self.k, self.delay, self.noise = kp, delay, noise
        self.rng = np.random.default_rng(seed); self.base = self.m.jnt_bodyid[0]; self.frames = None; self.cg = ()      # cg: furniture
        self.f6 = np.zeros(6); self.lift = np.zeros(self.m.ngeom); self.kind = [self._kind(g) for g in range(self.m.ngeom)]; self.reset_stats()

    def _kind(self, g):
        n, b = self.m.geom(g).name, self.m.body(self.m.geom_bodyid[g]).name
        return "arm_v" if any(k in b for k in ("shoulder", "elbow", "wrist", "hand")) else "hip_v" if n in ("pelvis", "belly") or "thigh" in n else "back_v" if n in ("chest", "shoulders", "jaw", "skull") or "handle" in n else ""

    def reset_stats(self):
        self.stat = dict(face=0.0, handle=0.0, floor=0.0, tau=0.0, speed=0.0, spin=0.0, selfc=0.0, gap=9.0, fall=0.0, arm_v=0.0, hip_v=0.0, back_v=0.0); self.down, self.z = set(), None
    @property
    def q(self): return self.d.qpos[self.ids["qa"]].copy()
    @property
    def dq(self): return self.d.qvel[self.ids["va"]].copy()
    @property
    def g(self): return gravity(self.d.qpos[[4, 5, 6, 3]])                  # from qpos: xmat is one physics step old after mj_step
    @property
    def turn(self): g = self.g; return np.degrees(np.arctan2(g[1], -g[0]))      # 0 back, 90 left side, 180 stomach
    @property
    def height(self): return self.d.qpos[2]

    def place(self, quat, z, q): self.d.qpos[:3] = [0, 0, z]; self.d.qpos[3:7] = quat; self.d.qpos[self.ids["qa"]] = q; self.d.qvel[:] = 0; mujoco.mj_forward(self.m, self.d)

    def lower_to_floor(self):
        """Put the lowest contact shape 3 mm above the floor."""
        m, d = self.m, self.d; mujoco.mj_forward(m, d); lo = 1e9
        for g in range(m.ngeom):
            if g == self.ids["floor"] or g in self.cg or not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
            R = d.geom_xmat[g].reshape(3, 3); p = d.geom_xpos[g]; t = m.geom_type[g]; s = m.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_MESH: k = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]; h = (v @ R[2]).min() + p[2]
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE: h = p[2] - s[0]
            elif t == mujoco.mjtGeom.mjGEOM_CAPSULE: h = p[2] - abs(R[2, 2]) * s[1] - s[0]
            elif t == mujoco.mjtGeom.mjGEOM_BOX: h = p[2] - np.abs(R[2]) @ s
            else: h = p[2] - m.geom_rbound[g]
            lo = min(lo, h)
        d.qpos[2] += 0.003 - lo; mujoco.mj_forward(m, d)

    def tick(self, target, kp, kd):
        """20 ms with these motor targets."""
        m, d, a = self.m, self.d, self.ids["act"]; m.actuator_gainprm[a, 0] = kp; m.actuator_biasprm[a, 1] = -np.asarray(kp); m.actuator_biasprm[a, 2] = -np.asarray(kd); d.ctrl[a] = target
        fl, part, s = self.ids["floor"], self.ids["part"], self.stat
        for _ in range(2):
            mujoco.mj_step(m, d, 5); fa = ha = tot = 0.0; z = d.geom_xpos[:, 2].copy(); now = set()
            for i in range(d.ncon):
                c = d.contact[i]
                if fl in (c.geom1, c.geom2):
                    mujoco.mj_contactForce(m, d, i, self.f6); g = c.geom2 if c.geom1 == fl else c.geom1; tot += self.f6[0]; now.add(g)
                    if part[g] == 1: fa += self.f6[0]
                    elif part[g] == 2: ha += self.f6[0]
                elif c.dist < -0.001 and c.geom1 not in self.cg and c.geom2 not in self.cg: s["selfc"] += min(-c.dist, .02)
            if self.z is not None:                      # how fast each part comes down on the floor
                for g in now - self.down:
                    k = self.kind[g]; v = (self.z[g] - z[g]) / .01
                    if k: s[k] = max(s[k], v)
            self.z = z; self.down = now if self.d.time < 0 else (self.down | now) - {g for g in self.down - now if z[g] > self.lift[g] + .03}
            for g in now: self.lift[g] = z[g]
            s["face"] = max(s["face"], fa); s["handle"] = max(s["handle"], ha); s["floor"] = max(s["floor"], tot)
        s["tau"] = max(s["tau"], (np.abs(d.actuator_force[a]) / LIMIT).max()); s["speed"] = max(s["speed"], np.abs(d.qvel[self.ids["va"]]).max()); s["spin"] = max(s["spin"], np.linalg.norm(d.qvel[3:6]))
        lo, hi = self.ids["lim"]; q = d.qpos[self.ids["qa"]]; s["gap"] = min(s["gap"], (q - lo).min(), (hi - q).min()); s["fall"] = max(s["fall"], -d.qvel[2])
        self.n = getattr(self, 'n', -1) + 1
        if self.frames is not None and self.n % getattr(self, 'every', 1) == 0:      # every: draw only every n-th step
            if not hasattr(self, "ren"): self.ren = mujoco.Renderer(m, 540, 960); self.cam = mujoco.MjvCamera(); self.cam.distance = 2.6; self.cam.azimuth, self.cam.elevation = 120, -20
            self.cam.lookat[:] = [d.qpos[0], d.qpos[1], .3]; self.ren.update_scene(d, self.cam); self.frames.append(self.ren.render())

    def limp(self, s, kd=1.0): [self.tick(self.q, 0.0, np.full(20, kd)) for _ in range(int(s * FPS))]

    def stance(self, hold=1.0, move=0.5, goal=STANCE):
        """L2 + Up: the joints go to the stance pose and hold it."""
        q0 = self.q; n = int(move * FPS)
        for i in range(n + int(hold * FPS)): self.tick(q0 + (goal - q0) * min(1, (i + 1) / n), np.where(ARM, 100., 200.), np.where(ARM, 2., 3.))

    def play(self, clip, until=None, safety=True, trace=None):
        """Plays a clip; returns False when the tilt check stopped it."""
        t, last, prev = clip.start, np.zeros(20, np.float32), self.q
        while t < (clip.end if until is None else until) - 1e-9:
            rq, rv, rg = clip.at(t); q, dq, g = self.q, self.dq, self.g; n = self.noise
            if n: q = q + self.rng.normal(0, n, 20); dq = dq + self.rng.normal(0, 20 * n, 20)
            if trace is not None: trace.append((t, self.turn, self.height, float(tilt(g, rg))))
            if safety and t - clip.start > .04 and tilt(g, rg) > TILT_LIMIT: return False
            last = np.clip(clip.net(np.concatenate([rq, rv, g, self.d.qvel[3:6], q - DEF, dq, last]).astype(np.float32)[None]), -100, 100)
            b = min((t - clip.start) / .5, 1.0); goal = (1 - b) * q + b * (last * clip.scale + DEF)
            self.tick(prev if self.delay else goal, clip.kp * self.k, clip.kd); prev = goal; t += .02
        return True


def unitree(folder):
    f = Path(folder); q = f / "robot-originals-qishen"; t = next(p for p in f.glob("robot-originals-2*"))
    return dict(liedown=Clip(t / "r1_air_tangxia_qili.csv", t / "r1_tangxia_qili.onnx", 3.5, 9.7),
                facedown=Clip(q / "r1_air_tangqi_facedown.csv", q / "r1_air_tangqi_facedown.onnx", 0, 7.0), faceup=Clip(q / "r1_air_tangqi_faceup.csv", q / "r1_air_tangqi_faceup.onnx", 0, 3.5, **GETUP))


def get_up(r, C, trace=None):
    """Unitree's Qishen (FSM 701): face-down clip first when gravity points out of the chest. True = standing at the end."""
    if r.g[0] >= 0 and not r.play(C["facedown"], until=4.1, trace=trace): return False
    return r.play(C["faceup"], trace=trace) and r.height > .55 and r.g[2] < -.8
