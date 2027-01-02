"""Plays 311 reference poses on the floor model the way the slot does, and reports what the body went through."""
import shutil, subprocess
from functools import lru_cache
import mujoco, numpy as np
from model import build
from slot import J, DEF, SCALE, KP, KD, ARM, LIMIT, FPS, N, TILT_LIMIT, tilt

# read live on our robot 31.12.2026: stance (FSM 4) on its back, motors holding
_L = dict(shoulder_pitch=13.40, shoulder_roll=11.16, shoulder_yaw=0.04, elbow=46.38, hip_pitch=-19.9, hip_roll=1.4, hip_yaw=-7.8, knee=20.8, ankle_pitch=-8.0, ankle_roll=-3.5)
_R = dict(shoulder_pitch=13.14, shoulder_roll=-11.67, shoulder_yaw=0.13, elbow=46.34, hip_pitch=-19.8, hip_roll=-1.2, hip_yaw=7.7, knee=20.6, ankle_pitch=-7.4, ankle_roll=3.0)
STANCE = np.radians([(_L if n.startswith("left") else _R)[n.split("_", 1)[1]] for n in J])
WORLDS = {"normal": {}, "slippery": dict(friction=0.5), "grippy": dict(friction=1.5), "weak motors": dict(kp=0.8), "strong motors": dict(kp=1.2),
          "heavier": dict(mass=1.12), "lighter": dict(mass=0.92), "20 ms late": dict(delay=1), "sensor noise": dict(noise=0.01),
          "soft floor": dict(soft_floor=True), "blanket": dict(soft_floor=(.01, .1, .012)), "thin blanket": dict(soft_floor=(.02, .1, .006)), "thick blanket": dict(soft_floor=(.02, .3, .016)), "no handle": dict(handle=False)}
FACE, HANDLE = ("jaw", "skull"), ("handle_bar", "handle_l", "handle_r")


@lru_cache(None)
def _model(friction, mass, handle, soft_floor, kp):
    m = build(friction, mass, handle, soft_floor); ids = {}
    ids["qa"] = np.array([m.joint(n + "_joint").qposadr[0] for n in J]); ids["va"] = np.array([m.joint(n + "_joint").dofadr[0] for n in J])
    ids["act"] = np.array([m.actuator(n).id for n in J]); ids["lim"] = np.array([m.joint(n + "_joint").range for n in J]).T
    ids["floor"] = m.geom("floor").id
    ids["part"] = np.array([1 if m.geom(g).name in FACE else 2 if m.geom(g).name in HANDLE else 0 for g in range(m.ngeom)])
    m.actuator_gaintype[ids["act"]] = mujoco.mjtGain.mjGAIN_FIXED; m.actuator_biastype[ids["act"]] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_ctrllimited[ids["act"]] = 0; m.actuator_forcelimited[ids["act"]] = 1
    m.actuator_forcerange[ids["act"]] = np.stack([-LIMIT, LIMIT], 1)
    return m, ids


def _gains(m, ids, kp, kd):
    m.actuator_gainprm[ids["act"], 0] = kp; m.actuator_biasprm[ids["act"], 1] = -kp; m.actuator_biasprm[ids["act"], 2] = -kd


def run(Q, friction=1.0, mass=1.0, handle=True, soft_floor=False, kp=1.0, delay=0, noise=0.0, seed=0, start=None, lean=0.0,
        net=None, G_ref=None, after=1.5, frames=None, sub=5, view=(120, -28)):
    m, ids = _model(friction, mass, handle, soft_floor, kp); d = mujoco.MjData(m); rng = np.random.default_rng(seed)
    qa, va, act, (lo, hi), floor, part = ids["qa"], ids["va"], ids["act"], ids["lim"], ids["floor"], ids["part"]
    s = np.sqrt(0.5); q = np.zeros(4); mujoco.mju_mulQuat(q, np.array([np.cos(lean / 2), np.sin(lean / 2), 0, 0]), np.array([s, 0, -s, 0]))
    d.qpos[:7] = [0, 0, 0.12, *q]; d.qpos[qa] = STANCE if start is None else start; q0 = d.qpos[qa].copy(); base = m.jnt_bodyid[0]
    ren = mujoco.Renderer(m, 540, 960) if frames is not None else None
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.0, 0.1, 0.1]; cam.distance = 2.3; cam.azimuth, cam.elevation = view; f6 = np.zeros(6)
    G, P, face, hand, press, selfc, tau, spd, spin = [], [], [], [], [], 0.0, 0.0, 0.0, 0.0
    def tick(target, watch):
        nonlocal selfc, tau, spd, spin
        d.ctrl[act] = target; fc = ha = tot = 0.0
        for k in range(10 // sub):
            mujoco.mj_step(m, d, sub)
            if not watch: continue
            a = b = c_ = 0.0
            for i in range(d.ncon):
                c = d.contact[i]
                if floor in (c.geom1, c.geom2):
                    mujoco.mj_contactForce(m, d, i, f6); g = c.geom2 if c.geom1 == floor else c.geom1; c_ += f6[0]
                    if part[g] == 1: a += f6[0]
                    elif part[g] == 2: b += f6[0]
                elif c.dist < -0.001: selfc += min(-c.dist, 0.02)
            fc, ha, tot = max(fc, a), max(ha, b), max(tot, c_)
            tau = max(tau, (np.abs(d.actuator_force[act]) / LIMIT).max()); spd = max(spd, np.abs(d.qvel[va]).max()); spin = max(spin, np.linalg.norm(d.qvel[3:6]))
        if watch: face.append(fc); hand.append(ha); press.append(tot)
        if ren is not None: ren.update_scene(d, cam); frames.append(ren.render())
    _gains(m, ids, np.where(ARM, 100.0, 200.0), np.where(ARM, 2.0, 3.0))
    for _ in range(50): tick(q0, False)
    if ren is not None: del frames[:-25]
    _gains(m, ids, KP * kp, KD); R = d.xmat[base].reshape(3, 3); last = np.zeros(20, np.float32); prev = d.qpos[qa].copy(); damped = None
    for i in range(N):
        qm = d.qpos[qa] + (rng.normal(0, noise, 20) if noise else 0)
        if net is None: goal = Q[i]
        else:
            dm = d.qvel[va] + (rng.normal(0, noise * 20, 20) if noise else 0)
            obs = np.concatenate([Q[i], (Q[min(i + 1, N - 1)] - Q[i]) * FPS, R.T @ [0, 0, -1], d.qvel[3:6], qm - DEF, dm, last])
            last = np.clip(net(obs.astype(np.float32)[None]), -100, 100); goal = last * SCALE + DEF
        b = min(i / FPS / 0.5, 1.0); tgt = (1 - b) * qm + b * goal
        tick(prev if delay else tgt, True); prev = tgt
        G.append(R.T @ [0, 0, -1]); P.append(d.qpos[qa].copy())
        if G_ref is not None and i > 2 and tilt(G[-1], G_ref[i]) > TILT_LIMIT: damped = i / FPS; break      # the slot's own check
    end = np.abs(d.qvel[va]).max(), np.linalg.norm(d.qvel[3:6])
    n_slot = len(face); _gains(m, ids, KP * 0, np.where(ARM, 4.0, 4.0))                             # slot ends in damping
    for _ in range(int(after * FPS)): tick(d.qpos[qa].copy(), True)
    G, P = np.array(G), np.array(P)
    return dict(g=G, q=P, final=R.T @ [0, 0, -1], face=np.array(face), hand=np.array(hand), press=np.array(press), n=n_slot, selfc=selfc, tau=tau,
                speed=spd, spin=spin, gap=float(np.minimum(P - lo, hi - P).min()), end=end, damped=damped, qend=d.qpos[qa].copy())


def video(path, frames, fps=50):
    p = subprocess.Popen([shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x540",
                          "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
