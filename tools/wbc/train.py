"""Train the R1 AIR lower-body policy with Brax PPO on MuJoCo Playground (MJX).

GPU (one NVIDIA card, CUDA jax):
    .venv/bin/python train.py --run r1wbc_v1

CPU smoke test (a tiny run that proves the pipeline end to end, a few minutes on a laptop):
    .venv/bin/python train.py --smoke

Writes runs/<name>/: config.json, params_<step>.pkl (normaliser, policy, value), progress.jsonl.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# GPU defaults, close to Playground's tuned G1 joystick PPO settings (G1JoystickFlatTerrain).
GPU = dict(
    num_timesteps=400_000_000,
    num_evals=20,
    episode_length=1000,
    num_envs=8192,
    batch_size=256,
    num_minibatches=32,
    unroll_length=20,
    num_updates_per_batch=4,
    discounting=0.97,
    learning_rate=3e-4,
    entropy_cost=0.005,
    clipping_epsilon=0.2,
    max_grad_norm=1.0,
    num_eval_envs=128,
    policy_hidden=(512, 256, 128),
    value_hidden=(512, 256, 128),
    init_noise_std=1.0,
)
# Tiny CPU run: same code path, few envs and steps.
SMOKE = dict(
    GPU,
    num_timesteps=40_000,
    num_evals=4,
    episode_length=200,
    num_envs=32,
    batch_size=32,
    num_minibatches=4,
    unroll_length=10,
    num_updates_per_batch=2,
    num_eval_envs=16,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU configuration")
    ap.add_argument("--run", default=None, help="run name (folder under runs/)")
    ap.add_argument("--impl", default="warp", choices=["warp", "jax"],
                    help="MJX implementation: warp (default, also runs on CPU) or jax")
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--num-evals", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restore", default=None, help="params_*.pkl to start from (fine-tuning)")
    ap.add_argument("--no-randomize", action="store_true", help="turn domain randomisation off")
    args = ap.parse_args(argv)

    import jax
    from brax.io import model as brax_model
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo
    from mujoco_playground._src import wrapper

    import env as E

    cfg = dict(SMOKE if args.smoke else GPU)
    if args.timesteps:
        cfg["num_timesteps"] = args.timesteps
    if args.num_envs:
        cfg["num_envs"] = args.num_envs
    if args.num_evals:
        cfg["num_evals"] = args.num_evals
    name = args.run or ("smoke" if args.smoke else time.strftime("r1wbc_%Y%m%d_%H%M%S"))
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    env_cfg = E.default_config()
    # MuJoCo Warp allocates contacts for all worlds at once: 8 foot spheres per robot, with headroom.
    n_worlds = max(cfg["num_envs"], cfg["num_eval_envs"])
    overrides = {"impl": args.impl, "episode_length": cfg["episode_length"]}
    if args.impl == "warp":
        overrides.update({"naconmax": 16 * n_worlds, "njmax": 96})
    env = E.R1Wbc(config_overrides=overrides)
    eval_env = E.R1Wbc(config_overrides=overrides)

    meta = {
        "train": {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
        "env": env._config.to_dict(),
        "impl": args.impl,
        "randomize": not args.no_randomize,
        "obs_size": env.observation_size,
        "action_size": env.action_size,
        "jax_devices": [str(d) for d in jax.devices()],
        "network": {"distribution_type": "normal", "activation": "swish"},
    }
    (out / "config.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"run {out}  devices {jax.devices()}  obs {env.observation_size}  actions {env.action_size}", flush=True)

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=cfg["policy_hidden"],
        value_hidden_layer_sizes=cfg["value_hidden"],
        policy_obs_key="state",
        value_obs_key="privileged_state",
        distribution_type="normal",  # unbounded actions (legged_gym / HOMIE style), see wbc_common.ACTION_SCALE
        init_noise_std=cfg["init_noise_std"],
    )

    t0 = time.time()
    times = [t0]
    log = open(out / "progress.jsonl", "w")

    def progress(step, metrics):
        times.append(time.time())
        row = {"step": int(step), "wall_s": round(times[-1] - t0, 1)}
        for k in ("eval/episode_reward", "eval/avg_episode_length", "training/policy_loss", "training/entropy_loss"):
            if k in metrics:
                row[k] = round(float(metrics[k]), 4)
        for k in ("sum_reward", "length", "sps", "height_error", "pitch_error", "vel_error"):
            if f"episode/{k}" in metrics:  # training episodes (log_training_metrics)
                row[f"train/{k}"] = round(float(metrics[f"episode/{k}"]), 4)
        # Eval metrics are sums over the episode; per-step means are easier to read.
        n = float(metrics.get("eval/avg_episode_length", 0.0))
        if n > 0:
            for k in ("height_error", "pitch_error", "vel_error"):
                if f"eval/episode_{k}" in metrics:
                    row[f"eval/mean_{k}"] = round(float(metrics[f"eval/episode_{k}"]) / n, 4)
        log.write(json.dumps(row) + "\n")
        log.flush()
        msg = "  ".join(f"{k.split('/')[-1] if k != 'step' else k}={v}" for k, v in row.items())
        print(msg, flush=True)

    def save_params(step, make_policy, params):
        del make_policy
        path = out / f"params_{int(step):012d}.pkl"
        brax_model.save_params(str(path), params)
        (out / "latest.txt").write_text(path.name)

    restore = None
    if args.restore:
        restore = brax_model.load_params(args.restore)

    train_fn = functools.partial(
        ppo.train,
        num_timesteps=cfg["num_timesteps"],
        num_evals=cfg["num_evals"],
        episode_length=cfg["episode_length"],
        num_envs=cfg["num_envs"],
        batch_size=cfg["batch_size"],
        num_minibatches=cfg["num_minibatches"],
        unroll_length=cfg["unroll_length"],
        num_updates_per_batch=cfg["num_updates_per_batch"],
        discounting=cfg["discounting"],
        learning_rate=cfg["learning_rate"],
        entropy_cost=cfg["entropy_cost"],
        clipping_epsilon=cfg["clipping_epsilon"],
        max_grad_norm=cfg["max_grad_norm"],
        num_eval_envs=cfg["num_eval_envs"],
        normalize_observations=True,
        reward_scaling=1.0,
        action_repeat=1,
        num_resets_per_eval=0,
        log_training_metrics=True,
        seed=args.seed,
        network_factory=network_factory,
        wrap_env_fn=functools.partial(wrapper.wrap_for_brax_training, full_reset=True),
        randomization_fn=None if args.no_randomize else E.domain_randomize,
        progress_fn=progress,
        policy_params_fn=save_params,
        restore_params=restore,
    )
    make_inference_fn, params, metrics = train_fn(environment=env, eval_env=eval_env)
    del make_inference_fn
    total = time.time() - t0
    brax_model.save_params(str(out / "params_final.pkl"), params)
    (out / "latest.txt").write_text("params_final.pkl")
    summary = {"wall_s": round(total, 1), "num_timesteps": cfg["num_timesteps"],
               "env_steps_per_s": round(cfg["num_timesteps"] / max(total, 1e-9), 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"done in {total:.0f} s ({summary['env_steps_per_s']} env steps/s incl. compile and evals). "
          f"params: {out / 'params_final.pkl'}", flush=True)
    return out


if __name__ == "__main__":
    main()
