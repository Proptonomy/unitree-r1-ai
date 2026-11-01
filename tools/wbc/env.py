"""R1 AIR lower-body whole-body-control task (HOMIE-style) on MuJoCo Playground / MJX.

The policy drives the 12 leg joints to walk (vx, vy, yaw rate) and to hold a commanded pelvis height and
forward lean, while the 8 arm joints follow random teleoperation-like targets through their own PD and
act as a disturbance. See wbc_common.py for the observation and action layout.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math
import numpy as np

from mujoco_playground._src import gait
from mujoco_playground._src import mjx_env

import r1_model
import wbc_common as C


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=C.CTRL_DT,
        sim_dt=C.SIM_DT,
        episode_length=1000,  # 20 s
        impl="jax",  # "warp" on an NVIDIA GPU is worth trying (Playground's G1 default)
        naconmax=None,
        njmax=None,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(gyro=0.2, gravity=0.05, joint_pos=0.02, joint_vel=1.5),
            joint_pos_bias=0.02,  # per-episode calibration offset (rad)
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=1.5,
                tracking_ang_vel=1.0,
                tracking_height=1.5,
                tracking_pitch=1.0,
                roll=-5.0,
                ang_vel_xy=-0.1,
                lin_vel_z=-0.1,
                torques=-2e-5,
                action_rate=-0.01,
                dof_acc=-1e-7,
                dof_pos_limits=-2.0,
                knee_straight=-5.0,
                hip_posture=-0.2,
                feet_slip=-0.25,
                feet_air_time=1.0,
                feet_phase=1.0,
                feet_distance=-2.0,
                stand_still=-0.5,
                termination=-100.0,
            ),
            lin_vel_sigma=0.1,
            ang_vel_sigma=0.25,
            height_sigma=0.0025,  # 5 cm error -> exp(-1)
            pitch_sigma=0.04,  # 0.2 rad error -> exp(-1)
            swing_height=0.07,
            min_feet_distance=0.12,
            min_knee=0.1,
        ),
        command_config=config_dict.create(
            resample_s=[4.0, 8.0],
            stand_prob=0.35,
            zero_pitch_prob=0.4,
        ),
        arm_config=config_dict.create(
            hold_s=[0.5, 3.0],
            speed=[0.5, 4.0],  # rad/s, like a person's arm in teleoperation
            neutral_prob=0.2,
        ),
        push_config=config_dict.create(enable=True, interval_s=[4.0, 8.0], magnitude=[0.1, 0.8]),
        max_delay_substeps=10,  # actuation latency 0..20 ms (up to one policy step)
        gait_freq=[1.3, 1.8],
        termination=config_dict.create(max_roll=0.6, lean_margin=0.6, min_back_lean=-0.5, min_pelvis_z=0.3),
    )


class R1Wbc(mjx_env.MjxEnv):
    """Walk + height + lean tracking for the R1 AIR with teleoperated arms."""

    def __init__(self, config: config_dict.ConfigDict = default_config(),
                 config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None):
        super().__init__(config, config_overrides)
        self._mj_model = r1_model.load_model()
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        if self._config.impl == "warp":
            # The solver sometimes needs more than its 3 iterations for a step (C MuJoCo: mean 1.1, max 7
            # while standing); MuJoCo Warp prints a line each time. Same settings as Playground's G1.
            opt = self._mjx_model.opt
            self._mjx_model = self._mjx_model.replace(opt=opt.replace(_impl=opt._impl.replace(warn_overflow=0)))
        self._xml_path = str(r1_model.TRAIN_XML)
        m = self._mj_model

        names = [m.actuator(i).name for i in range(m.nu)]
        assert names == C.JOINTS, names
        qadr = np.array([m.joint(n + "_joint").qposadr[0] for n in C.JOINTS])
        assert np.all(qadr == np.arange(7, 27)), qadr
        self._init_q = jp.array(m.keyframe("stand").qpos)
        self._stand_q = jp.array(C.STAND_Q)
        self._soft_lo = jp.array(C.SOFT_LO)
        self._soft_hi = jp.array(C.SOFT_HI)
        self._imu_site = m.site("imu").id
        self._sole_site = np.array([m.site("left_sole").id, m.site("right_sole").id])
        self._foot_body = np.array([m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id])
        self._foot_geoms = np.array([[m.geom(f"{s}_foot_{k}").id for k in range(4)] for s in ("left", "right")])
        self._floor_geom = m.geom("floor").id
        self._pelvis_body = m.body("pelvis_link").id
        self._elbow_bodies = np.array([m.body("left_elbow_link").id, m.body("right_elbow_link").id])
        self._knee_idx = np.array([3, 9])
        self._hip_roll_idx = np.array([1, 7])
        self._hip_yaw_idx = np.array([2, 8])

        def sensor_slice(name):
            sid = m.sensor(name).id
            a = m.sensor_adr[sid]
            return slice(int(a), int(a + m.sensor_dim[sid]))

        self._s_gyro = sensor_slice("gyro")
        self._s_local_linvel = sensor_slice("local_linvel")
        self._s_global_linvel = sensor_slice("global_linvel")
        self._s_sole_vel = [sensor_slice("left_sole_linvel"), sensor_slice("right_sole_linvel")]

    # --- properties

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return C.N_LEG

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # --- sampling

    def _sample_command(self, rng):
        cfg = self._config.command_config
        k = jax.random.split(rng, 8)
        vx = jax.random.uniform(k[0], minval=C.VX[0], maxval=C.VX[1])
        vy = jax.random.uniform(k[1], minval=C.VY[0], maxval=C.VY[1])
        wz = jax.random.uniform(k[2], minval=C.WZ[0], maxval=C.WZ[1])
        stand = jax.random.bernoulli(k[3], cfg.stand_prob)
        # Small velocity commands are rounded to standing; the deadband matches is_standing().
        vel = jp.where(stand, jp.zeros(3), jp.stack([vx, vy, wz]))
        h_lo = jp.where(stand, C.HEIGHT[0], C.WALK_HEIGHT_MIN)
        h = jax.random.uniform(k[4], minval=h_lo, maxval=C.HEIGHT[1])
        # Half the standing commands sit at the standing height, so plain standing is common.
        h = jp.where(stand & jax.random.bernoulli(k[5], 0.25), C.STAND_HEIGHT, h)
        p_hi = jp.where(stand, C.PITCH[1], C.WALK_PITCH_MAX)
        p = jax.random.uniform(k[6], minval=0.0, maxval=p_hi)
        p = jp.where(jax.random.bernoulli(k[7], cfg.zero_pitch_prob), 0.0, p)
        return jp.concatenate([vel, jp.stack([h, p])])

    def _sample_arm_goal(self, rng):
        k = jax.random.split(rng, 3)
        u = jax.random.uniform(k[0], (C.N_ARM,), minval=C.ARM_LO, maxval=C.ARM_HI)
        scale = jax.random.uniform(k[1])
        scale = jp.where(jax.random.bernoulli(k[2], self._config.arm_config.neutral_prob), 0.0, scale)
        return jp.array(C.ARM_NEUTRAL) + scale * (u - jp.array(C.ARM_NEUTRAL))

    def _steps(self, rng, rng_s):
        return jp.round(jax.random.uniform(rng, minval=rng_s[0], maxval=rng_s[1]) / self.dt).astype(jp.int32)

    # --- reset / step

    def reset(self, rng: jax.Array) -> mjx_env.State:
        k = jax.random.split(rng, 16)
        qpos = self._init_q
        qpos = qpos.at[0:2].add(jax.random.uniform(k[0], (2,), minval=-0.5, maxval=0.5))
        yaw = jax.random.uniform(k[1], (1,), minval=-jp.pi, maxval=jp.pi)
        qpos = qpos.at[3:7].set(mjx_math.quat_mul(qpos[3:7], mjx_math.axis_angle_to_quat(jp.array([0.0, 0.0, 1.0]), yaw)))
        qpos = qpos.at[7:19].add(jax.random.uniform(k[2], (12,), minval=-0.03, maxval=0.03))
        qpos = qpos.at[2].add(0.003)
        arm_goal = self._sample_arm_goal(k[3])
        arm_start = jp.array(C.ARM_NEUTRAL) + 0.3 * (arm_goal - jp.array(C.ARM_NEUTRAL))
        qpos = qpos.at[19:27].set(arm_start)
        qvel = jp.zeros(self.mjx_model.nv)
        qvel = qvel.at[0:6].set(jax.random.uniform(k[4], (6,), minval=-0.1, maxval=0.1))
        ctrl = jp.concatenate([qpos[7:19], arm_start])

        data = mjx_env.make_data(self.mj_model, qpos=qpos, qvel=qvel, ctrl=ctrl, impl=self.mjx_model.impl.value,
                                 naconmax=self._config.naconmax, njmax=self._config.njmax)
        data = mjx.forward(self.mjx_model, data)

        command = self._sample_command(k[5])
        freq = jax.random.uniform(k[6], minval=self._config.gait_freq[0], maxval=self._config.gait_freq[1])
        standing = C.is_standing(jp, command)
        info = {
            "rng": k[7],
            "step": 0,
            "command": command,
            "cmd_timer": self._steps(k[8], self._config.command_config.resample_s),
            "last_act": jp.zeros(C.N_LEG),
            "last_last_act": jp.zeros(C.N_LEG),
            "prev_ctrl": ctrl,
            "arm_goal": arm_goal,
            "arm_cmd": arm_start,
            "arm_speed": jax.random.uniform(k[9], minval=self._config.arm_config.speed[0], maxval=self._config.arm_config.speed[1]),
            "arm_timer": self._steps(k[10], self._config.arm_config.hold_s),
            "phase": jp.where(standing, jp.array([jp.pi, jp.pi]), jp.array(C.gait_phase_init())),
            "phase_dt": 2 * jp.pi * self.dt * freq,
            "feet_air_time": jp.zeros(2),
            "last_contact": jp.ones(2, dtype=bool),
            "swing_peak": jp.zeros(2),
            "push": jp.zeros(2),
            "push_timer": self._steps(k[11], self._config.push_config.interval_s),
            "delay": jax.random.randint(k[12], (), 0, self._config.max_delay_substeps + 1),
            "q_bias": jax.random.uniform(k[13], (20,), minval=-1.0, maxval=1.0) * self._config.noise_config.joint_pos_bias,
        }
        metrics = {f"reward/{n}": jp.zeros(()) for n in self._config.reward_config.scales.keys()}
        metrics["height_error"] = jp.zeros(())
        metrics["pitch_error"] = jp.zeros(())
        metrics["vel_error"] = jp.zeros(())
        contact = self._contact(data)
        obs = self._get_obs(data, info, contact)
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def _contact(self, data):
        z = data.geom_xpos[self._foot_geoms][..., 2]  # (2, 4) sphere centres
        return jp.min(z, axis=-1) < r1_model.FOOT_SPHERE_R + 0.005

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = state.info
        cfg = self._config
        rng, k_push_dir, k_push_mag, k_push_t, k_cmd, k_cmdt, k_arm, k_armt, k_arms = jax.random.split(info["rng"], 9)
        info["rng"] = rng

        # Push: a horizontal velocity kick on the base every 4-8 s.
        push_now = (info["push_timer"] <= 0) & cfg.push_config.enable
        theta = jax.random.uniform(k_push_dir, maxval=2 * jp.pi)
        mag = jax.random.uniform(k_push_mag, minval=cfg.push_config.magnitude[0], maxval=cfg.push_config.magnitude[1])
        push = jp.array([jp.cos(theta), jp.sin(theta)]) * mag * push_now
        data = state.data.replace(qvel=state.data.qvel.at[:2].add(push))
        info["push_timer"] = jp.where(push_now, self._steps(k_push_t, cfg.push_config.interval_s), info["push_timer"] - 1)

        # Arms: move the teleop target toward its goal at a capped speed.
        step_max = info["arm_speed"] * self.dt
        arm_cmd = info["arm_cmd"] + jp.clip(info["arm_goal"] - info["arm_cmd"], -step_max, step_max)
        info["arm_cmd"] = arm_cmd

        leg_target = C.leg_targets(jp, action)
        ctrl = jp.concatenate([leg_target, arm_cmd])

        # Physics at 500 Hz. The first `delay` substeps still use the previous targets (actuation latency).
        prev_ctrl = info["prev_ctrl"]
        delay = info["delay"]

        def substep(d, i):
            d = d.replace(ctrl=jp.where(i < delay, prev_ctrl, ctrl))
            return mjx.step(self.mjx_model, d), None

        data = jax.lax.scan(substep, data, jp.arange(self.n_substeps))[0]
        info["prev_ctrl"] = ctrl

        contact = self._contact(data)
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0.0) * contact_filt
        info["feet_air_time"] = info["feet_air_time"] + self.dt
        sole_z = data.site_xpos[self._sole_site][:, 2]
        info["swing_peak"] = jp.maximum(info["swing_peak"], sole_z)

        done = self._termination(data, info["command"])
        rewards = self._rewards(data, action, info, done, first_contact, contact)
        rewards = {n: v * cfg.reward_config.scales[n] for n, v in rewards.items()}
        reward = sum(rewards.values()) * self.dt
        for n, v in rewards.items():
            state.metrics[f"reward/{n}"] = v
        cmd = info["command"]
        pitch, _ = C.pitch_roll_from_gravity(jp, C.projected_gravity(jp, data.qpos[3:7]))
        state.metrics["height_error"] = jp.abs(data.qpos[2] - cmd[3])
        state.metrics["pitch_error"] = jp.abs(pitch - cmd[4])
        state.metrics["vel_error"] = jp.linalg.norm(data.sensordata[self._s_local_linvel][:2] - cmd[:2])

        # Bookkeeping for the next step.
        info["push"] = push
        info["step"] += 1
        info["last_last_act"] = info["last_act"]
        info["last_act"] = action
        info["feet_air_time"] = info["feet_air_time"] * ~contact
        info["swing_peak"] = info["swing_peak"] * ~contact
        info["last_contact"] = contact

        was_standing = C.is_standing(jp, info["command"])
        info["cmd_timer"] -= 1
        new_cmd = info["cmd_timer"] <= 0
        info["command"] = jp.where(new_cmd, self._sample_command(k_cmd), info["command"])
        info["cmd_timer"] = jp.where(new_cmd, self._steps(k_cmdt, cfg.command_config.resample_s), info["cmd_timer"])
        standing = C.is_standing(jp, info["command"])
        phase = jp.fmod(info["phase"] + info["phase_dt"] + jp.pi, 2 * jp.pi) - jp.pi
        phase = jp.where(was_standing & ~standing, jp.array(C.gait_phase_init()), phase)
        info["phase"] = jp.where(standing, jp.array([jp.pi, jp.pi]), phase)

        info["arm_timer"] -= 1
        new_arm = info["arm_timer"] <= 0
        info["arm_goal"] = jp.where(new_arm, self._sample_arm_goal(k_arm), info["arm_goal"])
        info["arm_timer"] = jp.where(new_arm, self._steps(k_armt, cfg.arm_config.hold_s), info["arm_timer"])
        info["arm_speed"] = jp.where(
            new_arm, jax.random.uniform(k_arms, minval=cfg.arm_config.speed[0], maxval=cfg.arm_config.speed[1]), info["arm_speed"])

        obs = self._get_obs(data, info, contact)

        done = done.astype(reward.dtype)
        return state.replace(data=data, obs=obs, reward=reward, done=done)

    # --- observation

    def _get_obs(self, data, info, contact):
        cfg = self._config.noise_config
        rng, k1, k2, k3, k4 = jax.random.split(info["rng"], 5)
        info["rng"] = rng
        # Current-state IMU: MJX sensors and site frames come from before the last substep's integration.
        gyro = data.qvel[3:6]
        gravity = C.projected_gravity(jp, data.qpos[3:7])
        q = data.qpos[7:]
        dq = data.qvel[6:]

        def noise(k, shape, s):
            return (2 * jax.random.uniform(k, shape) - 1) * cfg.level * s

        n_gyro = gyro + noise(k1, (3,), cfg.scales.gyro)
        n_grav = gravity + noise(k2, (3,), cfg.scales.gravity)
        n_q = q + info["q_bias"] + noise(k3, (20,), cfg.scales.joint_pos)
        n_dq = dq + noise(k4, (20,), cfg.scales.joint_vel)
        standing = C.is_standing(jp, info["command"])
        state = C.policy_obs(jp, n_gyro, n_grav, n_q, n_dq, info["last_act"], info["command"], info["phase"], standing)

        clean = C.policy_obs(jp, gyro, gravity, q, dq, info["last_act"], info["command"], info["phase"], standing)
        sole_vel = jp.concatenate([data.sensordata[s] for s in self._s_sole_vel])
        privileged = jp.concatenate([
            clean,
            data.sensordata[self._s_local_linvel],  # 3
            data.qpos[2:3],  # 1
            contact.astype(jp.float32),  # 2
            sole_vel,  # 6
            info["feet_air_time"],  # 2
            data.actuator_force[: C.N_LEG],  # 12
            info["push"],  # 2
            jp.reshape(info["delay"] / self._config.max_delay_substeps, (1,)),  # 1
            info["arm_goal"] - jp.array(C.ARM_NEUTRAL),  # 8
        ])
        return {"state": state, "privileged_state": privileged}

    # --- termination and rewards

    def _termination(self, data, command):
        t = self._config.termination
        g = C.projected_gravity(jp, data.qpos[3:7])
        pitch, roll = C.pitch_roll_from_gravity(jp, g)
        fall = (jp.abs(roll) > t.max_roll) | (pitch > command[4] + t.lean_margin) | (pitch < t.min_back_lean)
        fall |= data.qpos[2] < t.min_pelvis_z
        fall |= g[2] > 0.0
        return fall | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()

    def _rewards(self, data, action, info, done, first_contact, contact):
        rc = self._config.reward_config
        cmd = info["command"]
        standing = C.is_standing(jp, cmd)
        walking = ~standing
        q = data.qpos[7:]
        leg_q = q[: C.N_LEG]
        g = C.projected_gravity(jp, data.qpos[3:7])
        pitch, roll = C.pitch_roll_from_gravity(jp, g)
        local_v = data.sensordata[self._s_local_linvel]
        gyro = data.qvel[3:6]
        global_v = data.sensordata[self._s_global_linvel]
        sole_vel = jp.stack([data.sensordata[s] for s in self._s_sole_vel])  # (2, 3)
        tau = data.actuator_force[: C.N_LEG]

        r = {}
        # The lean changes the IMU frame; track velocity in the pelvis heading frame.
        heading_v = local_v.at[0].set(local_v[0] * jp.cos(pitch) + local_v[2] * jp.sin(pitch))
        r["tracking_lin_vel"] = jp.exp(-jp.sum(jp.square(cmd[:2] - heading_v[:2])) / rc.lin_vel_sigma)
        r["tracking_ang_vel"] = jp.exp(-jp.square(cmd[2] - gyro[2]) / rc.ang_vel_sigma)
        r["tracking_height"] = jp.exp(-jp.square(data.qpos[2] - cmd[3]) / rc.height_sigma)
        r["tracking_pitch"] = jp.exp(-jp.square(pitch - cmd[4]) / rc.pitch_sigma)
        r["roll"] = jp.square(roll)
        r["ang_vel_xy"] = jp.sum(jp.square(gyro[:2]))
        r["lin_vel_z"] = jp.square(global_v[2])
        r["torques"] = jp.sum(jp.square(tau))
        r["action_rate"] = jp.sum(jp.square(action - info["last_act"]))
        r["dof_acc"] = jp.sum(jp.square(data.qacc[6 : 6 + C.N_LEG]))
        out = -jp.clip(q - self._soft_lo, None, 0.0) + jp.clip(q - self._soft_hi, 0.0, None)
        r["dof_pos_limits"] = jp.sum(out[: C.N_LEG])
        r["knee_straight"] = jp.sum(jp.clip(rc.min_knee - leg_q[self._knee_idx], 0.0, None))
        ref = C.ref_leg_pose(jp, cmd[3])
        w_roll = jp.where(jp.abs(cmd[1]) > 0.1, 0.0, 1.0)
        w_yaw = jp.where(jp.abs(cmd[2]) > 0.1, 0.0, 1.0)
        r["hip_posture"] = (w_roll * jp.sum(jp.abs(leg_q[self._hip_roll_idx] - ref[self._hip_roll_idx]))
                            + w_yaw * jp.sum(jp.abs(leg_q[self._hip_yaw_idx] - ref[self._hip_yaw_idx])))
        r["feet_slip"] = jp.sum(jp.linalg.norm(sole_vel[:, :2], axis=-1) * contact)
        air = jp.clip(info["feet_air_time"] - 0.2, max=0.3) * first_contact
        r["feet_air_time"] = jp.sum(air) * walking
        sole_z = data.site_xpos[self._sole_site][:, 2]
        rz = gait.get_rz(info["phase"], swing_height=rc.swing_height)
        r["feet_phase"] = jp.exp(-jp.sum(jp.square(sole_z - rz)) / 0.01) * walking
        # Lateral distance between the soles in the pelvis heading frame.
        yaw_rot = data.xmat[self._pelvis_body].reshape(3, 3)
        lateral = yaw_rot[:, 1]
        soles = data.site_xpos[self._sole_site]
        dist = jp.abs(jp.dot(soles[0] - soles[1], lateral))
        r["feet_distance"] = jp.clip(rc.min_feet_distance - dist, 0.0, None)
        r["stand_still"] = (jp.sum(jp.linalg.norm(sole_vel, axis=-1)) + jp.sum(~contact)) * standing
        r["termination"] = done
        return r


def domain_randomize(model: mjx.Model, rng: jax.Array):
    """Per-env physics randomisation: friction, masses, centre of mass, motor strength, joint friction.

    Each field here is batched per env by both MJX backends (checked: check.py "randomisation reaches the physics").
    """
    mj = r1_model.load_model()
    pelvis = mj.body("pelvis_link").id
    elbows = np.array([mj.body("left_elbow_link").id, mj.body("right_elbow_link").id])
    nleg = C.N_LEG

    @jax.vmap
    def rand(rng):
        k = jax.random.split(rng, 10)
        # Floor/sole friction U(0.4, 1.25), on the 8 explicit floor-sphere pairs (both tangent directions).
        f = jax.random.uniform(k[0], minval=0.4, maxval=1.25)
        pair_friction = model.pair_friction.at[:, 0:2].set(f)
        # Link masses *U(0.9, 1.1); pelvis/torso +U(-0.5, 2.0) kg (battery, covers); hands +U(0, 1) kg payload.
        body_mass = model.body_mass * jax.random.uniform(k[1], (model.nbody,), minval=0.9, maxval=1.1)
        body_mass = body_mass.at[pelvis].add(jax.random.uniform(k[2], minval=-0.5, maxval=2.0))
        body_mass = body_mass.at[elbows].add(jax.random.uniform(k[3], (2,), minval=0.0, maxval=1.0))
        # Torso centre of mass +-2 cm.
        body_ipos = model.body_ipos.at[pelvis].add(jax.random.uniform(k[4], (3,), minval=-0.02, maxval=0.02))
        # Motor strength *U(0.85, 1.15) per leg motor: scales kp, kd and the torque limit together.
        s = jax.random.uniform(k[5], (nleg,), minval=0.85, maxval=1.15)
        gain = model.actuator_gainprm.at[:nleg, 0].multiply(s)
        bias = model.actuator_biasprm.at[:nleg, 1].multiply(s).at[:nleg, 2].multiply(s)
        frange = model.actuator_forcerange.at[:nleg].multiply(s[:, None])
        # Joint friction *U(0.5, 2), armature *U(1.0, 1.5) (the 0.01 kg m^2 default is a guess).
        fl = model.dof_frictionloss.at[6:].multiply(jax.random.uniform(k[6], (model.nv - 6,), minval=0.5, maxval=2.0))
        arm = model.dof_armature.at[6:].multiply(jax.random.uniform(k[7], (model.nv - 6,), minval=1.0, maxval=1.5))
        return pair_friction, body_mass, body_ipos, gain, bias, frange, fl, arm

    pair_friction, body_mass, body_ipos, gain, bias, frange, fl, arm = rand(rng)
    fields = {
        "pair_friction": pair_friction,
        "body_mass": body_mass,
        "body_ipos": body_ipos,
        "actuator_gainprm": gain,
        "actuator_biasprm": bias,
        "actuator_forcerange": frange,
        "dof_frictionloss": fl,
        "dof_armature": arm,
    }
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({n: 0 for n in fields})
    model = model.tree_replace(fields)
    return model, in_axes
