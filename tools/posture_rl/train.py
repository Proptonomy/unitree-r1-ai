"""PPO (brax) for the correction network.   python train.py --run NAME [--base arms831] [--steps 300000000] [--restore runs/X/params_final.pkl] [--smoke]"""
import argparse, functools, json, os, pickle, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="smoke"); ap.add_argument("--base", default="unitree_walk"); ap.add_argument("--steps", type=int, default=300_000_000); ap.add_argument("--envs", type=int, default=8192); ap.add_argument("--evals", type=int, default=16)
ap.add_argument("--restore"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--impl", default="warp"); ap.add_argument("--std", type=float, default=.25); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--one", type=float, default=.48); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
import jax
from brax.training.agents.ppo import networks as N, train as ppo
from mujoco_playground._src import wrapper
import env as E
if a.smoke: a.envs, a.steps, a.evals = 32, 6000, 2
out = HERE / "runs" / a.run; out.mkdir(parents=True, exist_ok=True); cfg = E.config(a.impl, max(a.envs, 128), a.base, 200 if a.smoke else 1000, a.one); env, ev = E.Posture(cfg), E.Posture(cfg); print(jax.devices(), env.observation_size, flush=True); t0 = time.time(); log = open(out / "progress.jsonl", "w")


def progress(step, m):
    n = max(float(m.get("eval/avg_episode_length", 1)), 1); on = max(float(m.get("eval/episode_lift_on", 0)), 1e-6); r = dict(step=int(step), s=round(time.time() - t0), reward=round(float(m.get("eval/episode_reward", 0)), 2), length=round(n, 1), foot_cm=round(float(m.get("eval/episode_lift_cm", 0)) / on, 2), height_err_cm=round(100 * float(m.get("eval/episode_height_err", 0)) / n, 2), stray=round(float(m.get("eval/episode_stray_steps", 0)) / n, 3), sps=round(float(m.get("training/sps", 0))))
    r["parts"] = {k.split("/")[-1]: round(float(v) / n, 3) for k, v in m.items() if k.startswith("eval/episode_reward/") and "std" not in k}; log.write(json.dumps(r) + "\n"); log.flush(); print(r, flush=True)


def save(step, _, p): pickle.dump(jax.device_get(p), open(out / ("params_%09d.pkl" % step), "wb")); (out / "latest.txt").write_text("params_%09d.pkl" % step)


small = lambda **_: jax.nn.initializers.variance_scaling(.01, "fan_in", "uniform")
net = functools.partial(N.make_ppo_networks, policy_hidden_layer_sizes=(512, 256, 128), value_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state", value_obs_key="privileged_state", distribution_type="normal", init_noise_std=a.std, mean_kernel_init_fn=small)
_, params, _ = ppo.train(environment=env, eval_env=ev, num_timesteps=a.steps, num_evals=a.evals, episode_length=cfg.episode_length, num_envs=a.envs, batch_size=a.envs // 32 if not a.smoke else 8, num_minibatches=32 if not a.smoke else 4, unroll_length=20, num_updates_per_batch=4, discounting=.98, learning_rate=a.lr, entropy_cost=.002, clipping_epsilon=.2, max_grad_norm=1., num_eval_envs=128 if not a.smoke else 8,
                         normalize_observations=True, reward_scaling=1., seed=a.seed, network_factory=net, wrap_env_fn=functools.partial(wrapper.wrap_for_brax_training, full_reset=True), randomization_fn=E.randomize, progress_fn=progress, policy_params_fn=save, restore_params=pickle.load(open(a.restore, "rb")) if a.restore else None)
pickle.dump(jax.device_get(params), open(out / "params_final.pkl", "wb")); print("done", round(time.time() - t0), "s", flush=True)
