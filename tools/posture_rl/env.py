"""Training world: Unitree's network + calculated poses + a small trained correction, on the robot without meshes (MuJoCo Playground, warp).

base="unitree_walk": arms moved by somebody else in half of the episodes. base="arms831": Unitree's arm-mode network, arms always moved.
Moved arms work as in FSM 833: the network sees the real arm joints, its own raw arm answers stay in the last-action part.
"""
import jax, jax.numpy as jp, mujoco, numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
import common as C
XML = C.HERE / "assets/r1_posture.xml"; J = C.J
AN = [s + n for s in ("left_", "right_") for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]; AI = np.array([J.index(n) for n in AN])
ALO = np.float32([-2.6, -.15, -1.2, -.6, -2.6, -1.8, -1.2, -.6]); AHI = np.float32([.8, 1.8, 1.2, 2., .8, .15, 1.2, 2.])
H0, UP, DROP = .729, .15, .21
W = dict(alive=1., height=1.5, lean=1., com=1.5, foot=2., foot_lin=1., swing_touch=-1., off_floor=-2., slip=-1.5, flat=-.5, roll=-3., spin=-.1, yaw=-.2, torque=-.04, torque_peak=-1., rate=-5., pose=-2., res=-.03, speed=-.002, limits=-5., feet_close=-10., fall=-200.)


def config(impl="warp", n=8192, base="unitree_walk", episode=1000, one=.48):
    return config_dict.create(ctrl_dt=.02, sim_dt=.004, episode_length=episode, impl=impl, naconmax=12 * n if impl == "warp" else None, njmax=80 if impl == "warp" else None, base=base, one=one)


class Posture(mjx_env.MjxEnv):
    def __init__(self, cfg, config_overrides=None):
        super().__init__(cfg, config_overrides); m = self._m = mujoco.MjModel.from_xml_path(str(XML)); m.opt.timestep = self.sim_dt; self._mjx_model = mjx.put_model(m, impl=cfg.impl)
        if cfg.impl == "warp": o = self._mjx_model.opt; self._mjx_model = self._mjx_model.replace(opt=o.replace(_impl=o._impl.replace(warn_overflow=0)))
        self.qa = np.array([m.joint(n + "_joint").qposadr[0] for n in J]); self.va = np.array([m.joint(n + "_joint").dofadr[0] for n in J]); assert [m.actuator(i).name for i in range(20)] == J
        self.site = np.array([m.site(s + "_sole").id for s in ("left", "right")]); self.balls = np.array([[m.geom("%s_foot_%d" % (s, k)).id for k in range(4)] for s in ("left", "right")]); self.root = m.jnt_bodyid[0]
        self.hide = cfg.base == "unitree_walk"; self.uni = C.unitree(jp, [jp.array(w) for w in C.weights(C.HERE / ("private/%s.onnx" % cfg.base))], jax.nn.elu)
    xml_path = property(lambda s: str(XML)); action_size = property(lambda s: 20); mj_model = property(lambda s: s._m); mjx_model = property(lambda s: s._mjx_model)

    def _want(self, rng):
        """What is asked next: (lean, sway, turn axis), how fast it is eased in, for how long, and whether the sender dies now."""
        k = jax.random.split(rng, 10); u = jax.random.uniform(k[0], (4,)); sg = jp.where(jax.random.bernoulli(k[1]), 1., -1.); full = jax.random.bernoulli(k[2]); some = jax.random.bernoulli(k[3], .2)
        one = jp.stack([some * .5 * u[0], sg * jp.where(full, 1., .6 + .4 * u[1]), -jp.where(full, 1., .3 + .7 * u[2])])
        sway = jp.stack([some * u[0], sg * jp.where(full, 1., u[1]), jp.where(full, .6, u[2])]); deep = jp.stack([jp.where(full, 1., u[0]), 0., jp.where(full, 1., u[2])]); single = jp.array([1., 0, 0]) * (u[3] < .5) + jp.array([0, 0, 1.]) * (u[3] >= .5)
        r = jax.random.choice(k[4], 5, p=jp.array([self._config.one] + [(1 - self._config.one) * x for x in (.38, .23, .1, .29)])); want = jp.stack([one, sway, deep, single, jp.zeros(3)])[r]
        dead = jax.random.bernoulli(k[5], .12); want = jp.where(dead, 0., want); return want, 1 / (50 * jax.random.uniform(k[6], minval=.5, maxval=3.)), jax.random.randint(k[7], (), 125, 350), dead

    def _arm(self, rng):
        k = jax.random.split(rng, 4); g = C.REST[AI] + jax.random.uniform(k[0]) * (jax.random.uniform(k[1], (8,), minval=ALO, maxval=AHI) - C.REST[AI]); return g, jax.random.uniform(k[2], minval=.4, maxval=4.), jax.random.randint(k[3], (), 15, 150)

    def _frame(self, data, k, last, rng, level, bias):
        q, dq = data.qpos[self.qa], data.qvel[self.va]; w, x, y, z = data.qpos[3:7]; g = -jp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]); n = 2 * jax.random.uniform(rng, (46,)) - 1; n = n * level
        clean = jp.concatenate([data.qvel[3:6], g, k * C.FULL, q - C.REST, dq, last])
        return clean.at[0:3].add(.1 * n[:3]).at[3:6].set(g + jp.cross(jp.array([bias[20], bias[21], 0.]), g) + .02 * n[3:6]).at[9:29].add(.015 * n[6:26] + bias[:20]).at[29:49].add(.4 * n[26:46]), clean

    def _see(self, data, info, clean):
        au, ot, gate, obs, K = C.front(jp, info["H"], self.uni, self.hide); info.update(au=au, ot=ot, gate=gate, K=K); s = data.site_xpos[self.site]; z = data.geom_xpos[self.balls][..., 2] - .01; com = data.subtree_com[self.root]
        w, x, y, zz = data.qpos[3:7]; yaw = jp.arctan2(2 * (w * zz + x * y), 1 - 2 * (y * y + zz * zz)); c, sn = jp.cos(yaw), jp.sin(yaw); R = jp.array([[c, sn], [-sn, c]])
        priv = jp.concatenate([clean[:6], clean[9:], K, info["want"], info["k"], data.qpos[2:3], R @ data.qvel[:2], data.qvel[2:3], (R @ (s[:, :2] - com[:2]).T).ravel(), z.ravel() * 10, (z < .003).ravel().astype(jp.float32), ((s - info["sole"]) * 50).ravel(),
                               data.actuator_force / C.LIMIT, info["push"], info["delay"][None] / 5., info["armgoal"] - C.REST[AI], info["armq"] - C.REST[AI], info["moved"][None], au, gate[None], info["res"]])
        return {"state": obs, "privileged_state": priv}

    def reset(self, rng):
        k = jax.random.split(rng, 14); q = jp.zeros(27); yaw = jax.random.uniform(k[0], minval=-jp.pi, maxval=jp.pi); q = q.at[:7].set(jp.array([0, 0, .735, 1, 0, 0, 0])).at[3].set(jp.cos(yaw / 2)).at[6].set(jp.sin(yaw / 2))
        q = q.at[self.qa].set(C.REST + .03 * (2 * jax.random.uniform(k[1], (20,)) - 1)); v = .05 * (2 * jax.random.uniform(k[2], (26,)) - 1)
        data = mjx_env.make_data(self._m, qpos=q, qvel=v, ctrl=q[self.qa], impl=self._mjx_model.impl.value, naconmax=self._config.naconmax, njmax=self._config.njmax); data = mjx.forward(self._mjx_model, data)
        goal, sp, t = self._arm(k[3]); moved = (jax.random.bernoulli(k[4], .5) | (not self.hide)).astype(jp.float32); want, rate, _, _ = self._want(k[5])
        info = dict(rng=k[6], want=want * 0, k=jp.zeros(3), rate=rate, timer=jax.random.randint(k[7], (), 15, 60), armgoal=goal, armspeed=sp, armtimer=t, armq=q[self.qa][AI], moved=moved, delay=jax.random.randint(k[8], (), 0, 6).astype(jp.float32), level=jax.random.uniform(k[9]),
                    bias=jp.array([.01] * 20 + [.035] * 2) * (2 * jax.random.uniform(k[10], (22,)) - 1), pushtimer=jax.random.randint(k[11], (), 100, 400), push=jp.zeros(2), last=jp.zeros(20), target=q[self.qa], res=jp.zeros(20), sole=data.site_xpos[self.site])
        f, clean = self._frame(data, info["k"], info["last"], k[12], info["level"], info["bias"]); info["H"] = jp.tile(f, (10, 1)); obs = self._see(data, info, clean)
        metrics = {"reward/" + n: jp.zeros(()) for n in W}; metrics.update({n: jp.zeros(()) for n in ("lift_cm", "lift_on", "height_err", "stray_steps")}); return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state, action):
        I = dict(state.info); rng, *k = jax.random.split(I["rng"], 9); I["rng"] = rng
        push = (I["pushtimer"] <= 0); th = jax.random.uniform(k[0], maxval=2 * jp.pi); mag = jax.random.uniform(k[1], minval=.05, maxval=.35); I["push"] = push * mag * jp.stack([jp.cos(th), jp.sin(th)]); data = state.data.replace(qvel=state.data.qvel.at[:2].add(I["push"])); I["pushtimer"] = jp.where(push, jax.random.randint(k[2], (), 200, 400), I["pushtimer"] - 1)
        res = jp.tanh(action); raw = jp.clip(I["au"] + I["ot"] + I["gate"] * C.RES * res / .25, -100, 100); own = C.REST + .25 * raw
        I["armq"] = I["armq"] + jp.clip(I["armgoal"] - I["armq"], -I["armspeed"] * .02, I["armspeed"] * .02); target = jp.where(I["moved"] > 0, own.at[AI].set(I["armq"]), own); before = I["target"]
        def sub(d, i): return mjx.step(self._mjx_model, d.replace(ctrl=jp.where(i < I["delay"], before, target))), None
        data = jax.lax.scan(sub, data, jp.arange(self.n_substeps))[0]; sole = data.site_xpos[self.site]; vel = (sole - I["sole"]) / .02; z = data.geom_xpos[self.balls][..., 2] - .01; low = z.min(-1); touch = low < .006; K = I["K"]
        w, x, y, zz = data.qpos[3:7]; gx, gy, gz = -2 * (x * zz - w * y), -2 * (y * zz + w * x), -(1 - 2 * (x * x + y * y)); pitch = jp.arctan2(gx, -gz); h = data.qpos[2]; up = K[3:5]; lifted = up > .05; ground = 1. - (up > .02); any_up = lifted.any().astype(jp.float32)
        mid = sole[:, :2].mean(0); side = jp.where(K[2] > 0, sole[0, :2], sole[1, :2]); aim = mid + jp.abs(K[2]) * (side - mid); com = data.subtree_com[self.root][:2]; tau = jp.abs(data.actuator_force) / C.LIMIT; q = data.qpos[self.qa]; leg = ~C.ARM; own_arm = jp.where(I["moved"] > 0, leg, True)
        fall = (gz > -.6) | (h < .35) | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any(); d = sole[0, :2] - sole[1, :2]
        bent = (q - C.REST - C.basis(jp, K) @ C.CQ) * leg * I["gate"]                                          # how far the legs are from the calculated pose
        r = dict(pose=jp.sum(jp.square(bent)), alive=1., height=jp.exp(-jp.square((h - (H0 - DROP * K[1] - .025 * K[2] ** 2)) / (.03 + .02 * any_up))), lean=jp.exp(-jp.square((pitch - .3 * K[0]) / .1)), com=jp.exp(-jp.sum(jp.square(com - aim)) / .0016),
                 foot=jp.sum(lifted * jp.exp(-jp.square((low - UP * up) / .04))), foot_lin=jp.sum(lifted * jp.clip(low / (UP * up + 1e-3), 0, 1)), swing_touch=jp.sum(lifted * touch), off_floor=jp.sum(ground * ~touch), slip=jp.sum(ground * jp.clip(jp.linalg.norm(vel, axis=-1), 0, 2)), flat=jp.sum(ground * (z > .006).mean(-1)),
                 roll=jp.square(gy), spin=jp.sum(jp.square(data.qvel[3:5])), yaw=jp.square(data.qvel[5]), torque=jp.sum(jp.square(tau) * leg), torque_peak=jp.sum(jp.clip(tau - .6, 0, None) * leg), rate=jp.sum(jp.square(own - I["own"]) * own_arm) if "own" in I else jp.sum(jp.square(target - before) * own_arm), res=jp.sum(jp.square(res)),
                 speed=jp.sum(jp.square(data.qvel[self.va]) * leg), limits=jp.sum((jp.clip(C.LO + .02 - q, 0, None) + jp.clip(q - C.HI + .02, 0, None)) * leg), feet_close=jp.clip(.15 - jp.sqrt(jp.sum(d * d) + 1e-6), 0, None), fall=fall.astype(jp.float32))
        r = {n: jp.nan_to_num(v * W[n]) for n, v in r.items()}; reward = jp.clip(sum(r.values()) * .02, -5, 5); M = dict(state.metrics); M.update({"reward/" + n: v for n, v in r.items()}); M.update(lift_cm=jp.nan_to_num(jp.sum(lifted * low) * 100), lift_on=any_up, height_err=jp.nan_to_num(jp.abs(h - (H0 - DROP * K[1]))), stray_steps=jp.sum(ground * ~touch).astype(jp.float32))
        new = I["timer"] <= 0; want, rate, t, dead = self._want(k[3]); I["want"] = jp.where(new, want, I["want"]); I["rate"] = jp.where(new, rate, I["rate"]); I["timer"] = jp.where(new, t, I["timer"] - 1); kk = I["k"] * (1 - new * dead); I["k"] = kk + jp.clip(I["want"] - kk, -I["rate"], I["rate"])
        arm = I["armtimer"] <= 0; goal, sp, t = self._arm(k[4]); I["armgoal"] = jp.where(arm, goal, I["armgoal"]); I["armspeed"] = jp.where(arm, sp, I["armspeed"]); I["armtimer"] = jp.where(arm, t, I["armtimer"] - 1)
        I["target"], I["last"], I["res"] = target, raw, res; f, clean = self._frame(data, I["k"], raw, k[5], I["level"], I["bias"]); I["H"] = jp.vstack([I["H"][1:], f]); obs = self._see(data, I, clean); I["sole"] = sole
        obs = jax.tree_util.tree_map(lambda v: jp.clip(jp.nan_to_num(v), -100, 100), obs); return state.replace(data=data, obs=obs, reward=reward, done=fall.astype(reward.dtype), metrics=M, info=I)


def randomize(model, rng):
    """Friction .5 to 1.3, mass +-12 %, motor strength .8 to 1.2, centre of mass of the whole robot +-1.5 cm lengthwise, 2 cm sideways, 1 cm up and down, joint friction.
    Floor: a quarter hard and flat, a fifth springy, the rest a soft layer of 5 to 16 mm on a hard floor: 12 mm made the simulated foot roll over as his did on the blanket (22 and 23 degrees).
    Half of the soft ones have up to 4 mm more under single corners of a foot."""
    m = mujoco.MjModel.from_xml_path(str(XML)); root = m.jnt_bodyid[0]; shift = jp.array([.015, .02, .01]) * m.body_subtreemass[root] / m.body_mass[root]      # the trunk is a third of him, so it moves three times as far
    @jax.vmap
    def one(rng):
        k = jax.random.split(rng, 16); kind = jax.random.choice(k[8], 3, p=jp.array([.25, .2, .55])); tc = jp.select([kind == 1, kind == 2], [jp.exp(jax.random.uniform(k[9], minval=jp.log(.02), maxval=jp.log(.06))), jax.random.uniform(k[9], minval=.01, maxval=.02)], model.pair_solref[0, 0])
        d0 = jp.where(kind == 2, jax.random.uniform(k[12], minval=.03, maxval=.35), model.pair_solimp[0, 0]); wide = jp.where(kind == 2, jax.random.uniform(k[13], minval=.005, maxval=.016), model.pair_solimp[0, 2]); bump = (kind > 0) * jax.random.bernoulli(k[10], .5) * jax.random.uniform(k[11], model.pair_margin.shape, maxval=.004); f = model.pair_friction.at[:, 0:2].set(jax.random.uniform(k[0], minval=.5, maxval=1.3)); s = jax.random.uniform(k[1], minval=.88, maxval=1.12); each = jax.random.uniform(k[2], (model.nbody,), minval=.95, maxval=1.05)
        p = jax.random.uniform(k[3], minval=.8, maxval=1.2) * jax.random.uniform(k[4], (20,), minval=.95, maxval=1.05); d = jax.random.uniform(k[5], (20,), minval=.9, maxval=1.1)
        return f, model.body_mass * s * each, model.body_inertia * s, model.body_ipos.at[root].add((2 * jax.random.uniform(k[6], (3,)) - 1) * shift), model.actuator_gainprm.at[:, 0].multiply(p), model.actuator_biasprm.at[:, 1].multiply(p).at[:, 2].multiply(d), model.dof_frictionloss.at[6:].multiply(jax.random.uniform(k[7], (20,), minval=.5, maxval=3.)), model.pair_solref.at[:, 0].set(tc), model.pair_solimp.at[:, 0].set(d0).at[:, 2].set(wide), model.pair_margin + bump
    v = dict(zip(("pair_friction", "body_mass", "body_inertia", "body_ipos", "actuator_gainprm", "actuator_biasprm", "dof_frictionloss", "pair_solref", "pair_solimp", "pair_margin"), one(rng))); ax = jax.tree_util.tree_map(lambda x: None, model).tree_replace({n: 0 for n in v}); return model.tree_replace(v), ax
