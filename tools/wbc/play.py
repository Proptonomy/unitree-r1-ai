"""Roll a trained policy out in plain MuJoCo (C, not MJX), render it, and export it to ONNX.

    .venv/bin/python play.py runs/smoke                       # scripted demo, prints tracking numbers
    .venv/bin/python play.py runs/smoke --video demo.gif      # also render (meshes if the cache has them)
    .venv/bin/python play.py runs/smoke --onnx policy.onnx    # export, check against Brax and numpy
    .venv/bin/python play.py runs/smoke --onnx policy.onnx --use-onnx   # roll out with onnxruntime

The loop here is what the on-robot 500 Hz runner will do: read joint state and IMU, every 10th tick build
the observation (wbc_common.policy_obs), run the policy, set new PD targets. Physics runs at 500 Hz.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import r1_model  # noqa: E402
import wbc_common as C  # noqa: E402
from policy_io import NumpyPolicy, brax_inference_fn, export_onnx, load_run  # noqa: E402

SUBSTEPS = int(round(C.CTRL_DT / C.SIM_DT))

# Scripted demo: (start s, vx, vy, wz, height, lean, arm pose name).
ARM_POSES = {
    "neutral": C.ARM_NEUTRAL,
    "reach_low": np.array([-1.0, 0.2, 0.0, 1.6, -1.0, -0.2, 0.0, 1.6], np.float32),
    "up": np.array([-2.5, 0.3, 0.0, 1.5, -2.5, -0.3, 0.0, 1.5], np.float32),
    "side": np.array([0.0, 1.5, 0.0, 1.2, 0.0, -1.5, 0.0, 1.2], np.float32),
}
DEMO = [
    (0.0, 0.0, 0.0, 0.0, C.STAND_HEIGHT, 0.0, "neutral"),
    (2.0, 0.3, 0.0, 0.0, 0.70, 0.0, "neutral"),
    (6.0, 0.0, 0.0, 0.8, 0.70, 0.0, "side"),
    (9.0, 0.0, 0.0, 0.0, 0.52, 0.0, "neutral"),
    (13.0, 0.0, 0.0, 0.0, 0.52, 0.4, "reach_low"),
    (17.0, 0.0, 0.0, 0.0, 0.73, 0.0, "up"),
    (20.0, None, None, None, None, None, None),
]


class Controller:
    """Policy + observation bookkeeping, the same as the env's step (without noise and latency)."""

    def __init__(self, act_fn, gait_freq: float = 1.5):
        self.act_fn = act_fn
        self.last_action = np.zeros(C.N_LEG, np.float32)
        self.phase = C.gait_phase_init()
        self.phase_dt = 2 * math.pi * C.CTRL_DT * gait_freq
        self.was_standing = True

    def step(self, gyro, imu_quat, q, dq, command):
        standing = bool(C.is_standing(np, command))
        if standing:
            self.phase = np.array([math.pi, math.pi], np.float32)
        elif self.was_standing:
            self.phase = C.gait_phase_init()
        self.was_standing = standing
        obs = C.policy_obs(np, gyro.astype(np.float32), C.projected_gravity(np, imu_quat).astype(np.float32),
                           q.astype(np.float32), dq.astype(np.float32), self.last_action,
                           np.asarray(command, np.float32), self.phase, standing).astype(np.float32)
        action = np.asarray(self.act_fn(obs[None]), np.float32)[0]
        self.last_action = action
        if not standing:
            self.phase = (np.fmod(self.phase + self.phase_dt + math.pi, 2 * math.pi) - math.pi).astype(np.float32)
        return C.leg_targets(np, action), obs


def sensors(m, d):
    """What rt/lowstate's IMU gives: angular velocity and orientation of the pelvis (the IMU has no rotation)."""
    del m
    return d.qvel[3:6].copy(), d.qpos[3:7].copy()


def rollout(act_fn, script=DEMO, arms: str = "script", seed: int = 0, video: str | None = None,
            width: int = 480, height: int = 360, fps: int = 25, push: float = 0.0):
    """Run the script in C MuJoCo. Returns per-segment tracking numbers and whether it fell."""
    rng = np.random.default_rng(seed)
    m = r1_model.load_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    mujoco.mj_forward(m, d)
    ctrl = Controller(act_fn)
    vel_s = m.sensor_adr[m.sensor("local_linvel").id]
    pelvis = m.body("pelvis_link").id

    renderer = vis_model = vis_data = None
    frames = []
    if video:
        try:
            vis_model = r1_model.load_model(with_visuals=True)
        except Exception as e:  # no meshes: stick figure
            print(f"(no meshes: {e}; rendering capsules)")
            vis_model = m
        vis_data = mujoco.MjData(vis_model)
        renderer = mujoco.Renderer(vis_model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 2.2, 135.0, -15.0
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 1

    t_end = script[-1][0]
    n_ctrl = int(round(t_end / C.CTRL_DT))
    arm_cmd = C.ARM_NEUTRAL.copy()
    arm_goal = C.ARM_NEUTRAL.copy()
    arm_timer = 0
    seg_stats = {}
    fell_at = None
    targets = np.concatenate([C.STAND_Q[: C.N_LEG], arm_cmd])
    for k in range(n_ctrl):
        t = k * C.CTRL_DT
        seg = max(i for i, s in enumerate(script[:-1]) if s[0] <= t)
        _, vx, vy, wz, h, lean, arm_name = script[seg]
        command = np.array([vx, vy, wz, h, lean], np.float32)
        if arms == "script":
            arm_goal = ARM_POSES[arm_name]
        elif arms == "random":
            arm_timer -= 1
            if arm_timer <= 0:
                u = rng.uniform(C.ARM_LO, C.ARM_HI)
                arm_goal = C.ARM_NEUTRAL + rng.uniform() * (u - C.ARM_NEUTRAL)
                arm_timer = int(rng.uniform(0.5, 3.0) / C.CTRL_DT)
        arm_cmd = arm_cmd + np.clip(arm_goal - arm_cmd, -2.0 * C.CTRL_DT, 2.0 * C.CTRL_DT)

        gyro, imu_quat = sensors(m, d)
        leg, _ = ctrl.step(gyro, imu_quat, d.qpos[7:], d.qvel[6:], command)
        targets = np.concatenate([leg, arm_cmd])
        if push and abs(t - 4.0) < 1e-6:
            d.qvel[1] += push
        for _ in range(SUBSTEPS):
            d.ctrl[:] = targets
            mujoco.mj_step(m, d)

        g = C.projected_gravity(np, d.qpos[3:7])
        pitch, roll = C.pitch_roll_from_gravity(np, g)
        lv = d.sensordata[vel_s:vel_s + 3]
        vfwd = lv[0] * math.cos(pitch) + lv[2] * math.sin(pitch)
        st = seg_stats.setdefault(seg, {"h": [], "p": [], "vx": [], "vy": [], "wz": []})
        if t - script[seg][0] > 1.0 and fell_at is None:  # skip each segment's first second (transition)
            st["h"].append(d.qpos[2] - h)
            st["p"].append(pitch - lean)
            st["vx"].append(vfwd - vx)
            st["vy"].append(lv[1] - vy)
            st["wz"].append(gyro[2] - wz)
        if fell_at is None and (abs(roll) > 0.6 or pitch > lean + 0.6 or pitch < -0.5 or d.qpos[2] < 0.3):
            fell_at = t
        if fell_at is not None and t > fell_at + 1.0:
            break  # only the feet collide with the floor, so a fallen robot sinks through it

        if renderer is not None and k % max(1, int(round(1 / (fps * C.CTRL_DT)))) == 0:
            vis_data.qpos[:] = d.qpos
            mujoco.mj_forward(vis_model, vis_data)
            cam.lookat[:] = [d.xpos[pelvis][0], d.xpos[pelvis][1], 0.45]
            renderer.update_scene(vis_data, camera=cam, scene_option=opt)
            frames.append(renderer.render().copy())

    if renderer is not None:
        import imageio.v2 as imageio

        if video.endswith(".gif"):
            imageio.mimsave(video, frames, duration=1000 / fps, loop=0)
        else:
            imageio.mimsave(video, frames, fps=fps)
        renderer.close()

    rows = []
    for i, s in enumerate(script[:-1]):
        st = seg_stats.get(i)
        if not st or not st["h"]:
            continue
        rms = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in st.items()}
        rows.append({"t": s[0], "cmd": s[1:6], "arms": s[6], **{f"rms_{k}": round(v, 3) for k, v in rms.items()}})
    return {"fell_at": fell_at, "segments": rows, "frames": len(frames)}


def check_onnx(cfg, params, onnx_path: Path, n: int = 256):
    """Max |action| difference between Brax, numpy and onnxruntime on random observations."""
    import onnxruntime as ort

    pol = NumpyPolicy(params)
    rng = np.random.default_rng(0)
    obs = (pol.mean + pol.std * rng.standard_normal((n, pol.mean.shape[0])) * 2).astype(np.float32)
    a_np = pol(obs)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    a_onnx = sess.run(["action"], {"obs": obs})[0]
    a_brax = brax_inference_fn(cfg, params)(obs, cfg["obs_size"]["privileged_state"][0])
    return {"numpy_vs_brax": float(np.abs(a_np - a_brax).max()), "onnx_vs_brax": float(np.abs(a_onnx - a_brax).max()),
            "action_abs_max": float(np.abs(a_brax).max())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder (runs/<name>) or a params_*.pkl")
    ap.add_argument("--video", default=None, help="write a .gif or .mp4 (offscreen, no viewer)")
    ap.add_argument("--onnx", default=None, help="export the policy to this .onnx file and check it")
    ap.add_argument("--use-onnx", action="store_true", help="roll out with onnxruntime instead of numpy")
    ap.add_argument("--arms", default="script", choices=["script", "random", "neutral"])
    ap.add_argument("--push", type=float, default=0.0, help="sideways velocity kick (m/s) at t = 4 s")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zero", action="store_true", help="ignore the policy: zero action (PD on the standing pose)")
    args = ap.parse_args(argv)

    cfg, params, path = load_run(args.run)
    print(f"policy {path}" + ("  (not used: --zero)" if args.zero else ""))
    pol = NumpyPolicy(params)
    act_fn = (lambda o: np.zeros((1, C.N_LEG), np.float32)) if args.zero else pol
    if args.onnx:
        out = export_onnx(pol, args.onnx)
        print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
        print("check:", check_onnx(cfg, params, out))
        if args.use_onnx:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            act_fn = lambda o: sess.run(["action"], {"obs": o})[0]  # noqa: E731
    script = DEMO
    if args.arms == "neutral":
        script = [s[:6] + ("neutral",) if s[1] is not None else s for s in DEMO]
    res = rollout(act_fn, script=script, arms="script" if args.arms == "neutral" else args.arms, seed=args.seed,
                  video=args.video, push=args.push)
    print(f"fell at {res['fell_at']:.2f} s" if res["fell_at"] is not None else "did not fall")
    print("  t   command (vx vy wz h lean)    arms       rms: height  lean   vx    vy    wz")
    for r in res["segments"]:
        c = r["cmd"]
        print(f"{r['t']:4.0f}  {c[0]:4.1f} {c[1]:4.1f} {c[2]:4.1f} {c[3]:.2f} {c[4]:.2f}   {r['arms']:9s}  "
              f"{r['rms_h']:.3f}  {r['rms_p']:.3f}  {r['rms_vx']:.2f}  {r['rms_vy']:.2f}  {r['rms_wz']:.2f}")
    if args.video:
        print(f"wrote {args.video} ({res['frames']} frames)")


if __name__ == "__main__":
    main()
