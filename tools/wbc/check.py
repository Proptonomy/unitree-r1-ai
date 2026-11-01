"""Checks for the whole-body-control setup. Run from tools/wbc:

    .venv/bin/python check.py              # everything, including a short smoke training run (a few minutes)
    .venv/bin/python check.py --no-train   # model, joint map, standing, env step, obs parity (about a minute)

1. the model loads (20 joints, 26.68 kg) and its legs match Unitree's R1_C++.xml kinematics;
2. the joint map matches the AIR: R1_AIR.urdf's 20 revolute joints in URDF order with its limits and effort
   limits, none of the full R1's waist/wrist joints, DDS slots as in src/r1ai/joints.py;
3. from the standing keyframe the robot stays up for 1 s (and 3 s) under PD only, in C MuJoCo and in MJX;
4. an env step runs, and the MJX policy observation equals the one play.py builds in C MuJoCo;
   per-env friction and motor strength change the physics under MuJoCo Warp;
5. the smoke training runs end to end and its policy exports to ONNX with the same actions as Brax.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import r1_model  # noqa: E402
import wbc_common as C  # noqa: E402

RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def check_model():
    m = r1_model.load_model()
    hinge = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    mass = float(m.body_subtreemass[0])
    report("model loads", m.nq == 27 and m.nv == 26 and m.nu == 20 and len(hinge) == 20 and abs(mass - 26.676) < 0.01,
           f"nq {m.nq} nu {m.nu} hinges {len(hinge)} mass {mass:.3f} kg")

    # Leg kinematics against Unitree's full-R1 MuJoCo XML (waist joints at 0 there).
    xml = r1_model.model_dir() / "R1_C++.xml"
    if not xml.exists():
        report("legs match R1_C++.xml", False, f"{xml} missing")
        return
    full = mujoco.MjModel.from_xml_path(str(xml))
    a, b = mujoco.MjData(m), mujoco.MjData(full)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        q = rng.uniform(C.SOFT_LO, C.SOFT_HI)
        for dd, mm in ((a, m), (b, full)):
            dd.qpos[:] = 0
            dd.qpos[3] = 1
            for n, v in zip(C.JOINTS, q):
                dd.qpos[mm.joint(n + "_joint").qposadr[0]] = v
            mujoco.mj_kinematics(mm, dd)
        for body in ("left_ankle_roll_link", "right_ankle_roll_link", "left_elbow_link", "right_elbow_link"):
            worst = max(worst, float(np.abs(a.xpos[m.body(body).id] - b.xpos[full.body(body).id]).max()))
    report("legs and arms match R1_C++.xml kinematics", worst < 1e-4, f"max foot/elbow position difference {worst * 1000:.3f} mm")


def check_joint_map():
    m = r1_model.load_model()
    path = r1_model.model_dir() / "R1_AIR.urdf"
    if not path.exists():
        report("joint map matches the AIR", False, f"{path} missing (copy R1_AIR.urdf there or set R1AI_MODEL_DIR)")
        return
    urdf = path.read_text()
    joints = re.findall(r'<joint name="([^"]+)" type="revolute">(.*?)</joint>', urdf, flags=re.S)
    names = [n[: -len("_joint")] for n, _ in joints]
    ok_order = names == C.JOINTS
    bad = []
    for n, body in joints:
        lim = re.search(r'lower="([^"]+)" upper="([^"]+)" effort="([^"]+)"', body)
        lo, hi, eff = map(float, lim.groups())
        j = m.joint(n)
        a = m.actuator(n[: -len("_joint")])
        # The saved MJCF keeps 6 significant digits, so allow 1e-5 rad.
        if abs(j.range[0] - lo) > 1e-5 or abs(j.range[1] - hi) > 1e-5 or abs(a.forcerange[1] - eff) > 1e-6:
            bad.append(n)
    absent = [n for n in r1_model.NOT_ON_AIR if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint") >= 0]
    sys.path.insert(0, str(REPO / "src"))
    from r1ai.joints import IDL_INDEX  # committed repo code: the DDS slot map

    slots_ok = all(IDL_INDEX[n] == r1_model.DDS_SLOT[n] for n in C.JOINTS)
    act_ok = [m.actuator(i).name for i in range(m.nu)] == C.JOINTS
    report("joint map matches the AIR", ok_order and not bad and not absent and slots_ok and act_ok,
           f"20 URDF joints in order: {ok_order}; limit/effort mismatches: {bad or 'none'}; "
           f"full-R1-only joints present: {absent or 'none'}; DDS slots match r1ai.joints: {slots_ok}")


def stand_pd_only(seconds):
    m = r1_model.load_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    mujoco.mj_forward(m, d)
    z0 = d.qpos[2]
    sole = [m.site("left_sole").id, m.site("right_sole").id]
    s0 = d.site_xpos[sole].copy()
    max_tilt = 0.0
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)  # ctrl = keyframe targets: PD on the standing pose, nothing else
        g = C.projected_gravity(np, d.qpos[3:7])
        max_tilt = max(max_tilt, math.degrees(math.acos(min(1.0, -g[2]))))
    slip = float(np.abs(d.site_xpos[sole][:, :2] - s0[:, :2]).max())
    return max_tilt, float(z0 - d.qpos[2]), slip


def check_standing():
    for secs, lim in ((1.0, 5.0), (3.0, 10.0)):
        tilt, drop, slip = stand_pd_only(secs)
        report(f"PD-only stand, C MuJoCo, {secs:.0f} s", tilt < lim and drop < 0.03 and slip < 0.01,
               f"max tilt {tilt:.2f} deg, pelvis drop {drop * 100:.1f} cm, sole slip {slip * 1000:.1f} mm")


def make_env(**overrides):
    import env as E

    base = {"impl": "warp", "naconmax": 16 * 64, "njmax": 96}
    base.update(overrides)
    return E.R1Wbc(config_overrides=base)


def check_env():
    import jax
    import jax.numpy as jp

    # Zero action, no push, arms held at neutral: the env's own standing (MJX, 10 substeps per step, latency).
    e = make_env(**{"push_config.enable": False, "arm_config.neutral_prob": 1.0})
    t0 = time.time()
    reset, step = jax.jit(jax.vmap(e.reset)), jax.jit(jax.vmap(e.step))
    n = 8
    s = reset(jax.random.split(jax.random.PRNGKey(1), n))
    a = jp.zeros((n, C.N_LEG))
    done = np.zeros(n, bool)
    z = []
    for _ in range(50):
        s = step(s, a)
        done |= np.asarray(s.done) > 0
        z.append(np.asarray(s.data.qpos[:, 2]))
    ok = bool(np.isfinite(np.asarray(s.reward)).all()) and s.obs["state"].shape == (n, C.OBS_SIZE)
    report("env reset + step (MJX)", ok, f"obs {s.obs['state'].shape[1]} / privileged {s.obs['privileged_state'].shape[1]}, "
           f"reward finite, compile + 50 steps {time.time() - t0:.0f} s")
    report("PD-only stand, MJX env, 1 s (zero action, 8 envs)", not done.any(),
           f"terminated: {int(done.sum())}/8, pelvis z after 1 s {np.min(z[-1]):.3f}..{np.max(z[-1]):.3f} m "
           f"(command height varies; zero action holds the standing pose)")

    # Observation parity: the MJX env's policy observation against play.py's C MuJoCo version.
    e = make_env(**{"noise_config.level": 0.0, "noise_config.joint_pos_bias": 0.0})
    reset, step = jax.jit(e.reset), jax.jit(e.step)
    s = reset(jax.random.PRNGKey(3))
    key = jax.random.PRNGKey(4)
    for _ in range(25):
        key, k = jax.random.split(key)
        s = step(s, 0.3 * jax.random.normal(k, (C.N_LEG,)))
    m = r1_model.load_model()
    d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(s.data.qpos)
    d.qvel[:] = np.asarray(s.data.qvel)
    mujoco.mj_forward(m, d)
    import play

    gyro, imu_quat = play.sensors(m, d)
    cmd = np.asarray(s.info["command"])
    standing = bool(C.is_standing(np, cmd))
    obs_c = C.policy_obs(np, gyro, C.projected_gravity(np, imu_quat), d.qpos[7:], d.qvel[6:],
                         np.asarray(s.info["last_act"]), cmd, np.asarray(s.info["phase"]), standing)
    obs_mjx = np.asarray(s.obs["state"])
    diff = float(np.abs(obs_c - obs_mjx).max())
    report("policy observation: MJX env == C MuJoCo (play.py)", diff < 2e-3, f"max difference {diff:.2e}")


def check_randomisation():
    """Per-env model fields really change the physics under MuJoCo Warp (it can silently broadcast them)."""
    import jax
    import jax.numpy as jp
    from mujoco import mjx

    import env as E

    m = r1_model.load_model()
    mx = mjx.put_model(m, impl="warp")
    o = mx.opt
    mx = mx.replace(opt=o.replace(_impl=o._impl.replace(warn_overflow=0)))
    # env 0: as built; env 1: sole friction 0.02; env 2: 5 % leg motor strength.
    w = jp.array([1.0, 1.0, 0.05])[:, None]
    fields = {
        "pair_friction": jp.stack([mx.pair_friction] * 3).at[1, :, 0:2].set(0.02),
        "actuator_gainprm": jp.stack([mx.actuator_gainprm] * 3).at[:, :12, 0].multiply(w),
        "actuator_biasprm": jp.stack([mx.actuator_biasprm] * 3).at[:, :12, 1].multiply(w).at[:, :12, 2].multiply(w),
    }
    mxb = mx.tree_replace(fields)
    axes = jax.tree_util.tree_map(lambda x: None, mx).tree_replace({k: 0 for k in fields})

    def init(_):
        d = mjx.make_data(m, impl="warp", naconmax=64, njmax=96)
        return d.replace(qpos=jp.array(m.key_qpos[0]), ctrl=jp.array(m.key_ctrl[0]))

    sid = m.site("left_sole").id
    fwd = jax.jit(jax.vmap(mjx.forward, in_axes=(axes, 0)))
    run = jax.jit(jax.vmap(lambda mm, dd: jax.lax.scan(lambda x, _: (mjx.step(mm, x), None), dd, None, 100)[0],
                           in_axes=(axes, 0)))
    d = fwd(mxb, jax.vmap(init)(jp.arange(3)))
    p0 = np.asarray(d.site_xpos[:, sid, :2])
    d = run(mxb, d.replace(qvel=d.qvel.at[:, 0].set(0.8)))  # forward kick of 0.8 m/s, 0.2 s
    slide = np.linalg.norm(np.asarray(d.site_xpos[:, sid, :2]) - p0, axis=1)
    z = np.asarray(d.qpos[:, 2])
    ok = slide[1] > 3 * slide[0] and z[2] < z[0] - 0.05
    report("randomisation reaches the physics (MuJoCo Warp, per env)", ok,
           f"sole slide after a kick: friction 1.0 {slide[0] * 1000:.0f} mm, 0.02 {slide[1] * 1000:.0f} mm; "
           f"pelvis z after 0.2 s: full motors {z[0]:.3f} m, 5 % motors {z[2]:.3f} m")
    del E


def check_training():
    import train
    from policy_io import NumpyPolicy, export_onnx, load_run

    t0 = time.time()
    out = train.main(["--smoke", "--run", "check_smoke"])
    wall = time.time() - t0
    rows = [l for l in (out / "progress.jsonl").read_text().splitlines() if "episode_reward" in l]
    report("smoke training runs end to end", (out / "params_final.pkl").exists() and len(rows) >= 2,
           f"{wall:.0f} s, {len(rows)} evaluations")
    import play

    cfg, params, _ = load_run(out)
    onnx_path = export_onnx(NumpyPolicy(params), out / "policy.onnx")
    chk = play.check_onnx(cfg, params, onnx_path)
    report("ONNX export matches Brax", chk["onnx_vs_brax"] < 1e-4 and chk["numpy_vs_brax"] < 1e-4,
           f"max |action| difference: onnx {chk['onnx_vs_brax']:.1e}, numpy {chk['numpy_vs_brax']:.1e}")
    res = play.rollout(NumpyPolicy(params), script=play.DEMO[:2] + [(4.0, None, None, None, None, None, None)])
    report("plain MuJoCo rollout of the smoke policy runs", True,
           f"(an untrained policy falls: fell at {res['fell_at']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-train", action="store_true")
    args = ap.parse_args()
    check_model()
    check_joint_map()
    check_standing()
    check_env()
    check_randomisation()
    if not args.no_train:
        check_training()
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
