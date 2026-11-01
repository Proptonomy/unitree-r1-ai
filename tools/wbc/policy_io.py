"""Load a trained policy, run it in numpy, export it to ONNX.

The saved params are Brax PPO's (normaliser, policy, value) tuple. The policy is: normalise the 68-value
observation with the running mean/std, then an MLP with swish activations, then a Dense layer whose output
is the action mean. The deployed action is the mean (deterministic), unclipped.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np


def load_run(path: str | Path):
    """(config dict, params tuple) for a run folder or a params_*.pkl file."""
    p = Path(path)
    if p.is_dir():
        name = (p / "latest.txt").read_text().strip() if (p / "latest.txt").exists() else "params_final.pkl"
        p = p / name
    cfg = json.loads((p.parent / "config.json").read_text())
    with open(p, "rb") as f:
        params = pickle.load(f)
    return cfg, params, p


def _np(x):
    return np.asarray(x, dtype=np.float32)


class NumpyPolicy:
    """The deterministic policy in plain numpy (what the robot-side runner would do without ONNX)."""

    def __init__(self, params, obs_key: str = "state"):
        normalizer, policy = params[0], params[1]
        mean, std = normalizer.mean, normalizer.std
        if isinstance(mean, dict):
            mean, std = mean[obs_key], std[obs_key]
        self.mean, self.std = _np(mean), _np(std)
        p = policy["params"]
        mlp = p["MLP_0"]
        self.hidden = [(_np(mlp[f"hidden_{i}"]["kernel"]), _np(mlp[f"hidden_{i}"]["bias"])) for i in range(len(mlp))]
        self.out = (_np(p["Dense_0"]["kernel"]), _np(p["Dense_0"]["bias"]))
        self.action_size = self.out[0].shape[1]
        if any("LayerNorm" in k for k in mlp):
            raise NotImplementedError("layer norm is not exported")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (_np(obs) - self.mean) / self.std
        for w, b in self.hidden:
            x = x @ w + b
            x = x / (1.0 + np.exp(-x))  # swish
        w, b = self.out
        return x @ w + b


def export_onnx(policy: NumpyPolicy, path: str | Path, opset: int = 17) -> Path:
    """Write an ONNX graph: obs [N, 68] float32 -> action [N, 12] float32 (normaliser included)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inits = [numpy_helper.from_array(policy.mean, "obs_mean"), numpy_helper.from_array(policy.std, "obs_std")]
    nodes = [helper.make_node("Sub", ["obs", "obs_mean"], ["x0a"]), helper.make_node("Div", ["x0a", "obs_std"], ["x0"])]
    x = "x0"
    for i, (w, b) in enumerate(policy.hidden):
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        nodes += [
            helper.make_node("Gemm", [x, f"w{i}", f"b{i}"], [f"h{i}"]),
            helper.make_node("Sigmoid", [f"h{i}"], [f"s{i}"]),
            helper.make_node("Mul", [f"h{i}", f"s{i}"], [f"a{i}"]),
        ]
        x = f"a{i}"
    w, b = policy.out
    inits += [numpy_helper.from_array(w, "w_out"), numpy_helper.from_array(b, "b_out")]
    nodes.append(helper.make_node("Gemm", [x, "w_out", "b_out"], ["action"]))
    n_obs = policy.mean.shape[0]
    graph = helper.make_graph(
        nodes, "r1_air_wbc_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", n_obs])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", policy.action_size])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], producer_name="r1ai-wbc")
    model.ir_version = 8  # readable by older onnxruntime builds (e.g. on the robot)
    onnx.checker.check_model(model)
    path = Path(path)
    onnx.save(model, str(path))
    return path


def brax_inference_fn(cfg: dict, params):
    """Brax's own deterministic inference function, to check the numpy/ONNX versions against."""
    import jax
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    t = cfg["train"]
    obs_size = {k: tuple(v) for k, v in cfg["obs_size"].items()}
    nets = ppo_networks.make_ppo_networks(
        obs_size, cfg["action_size"],
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(t["policy_hidden"]),
        value_hidden_layer_sizes=tuple(t["value_hidden"]),
        policy_obs_key="state", value_obs_key="privileged_state",
        distribution_type=cfg["network"]["distribution_type"],
    )
    make = ppo_networks.make_inference_fn(nets)
    fn = jax.jit(make(params[:2], deterministic=True))

    def run(obs_state: np.ndarray, priv_size: int):
        obs = {"state": obs_state, "privileged_state": np.zeros((obs_state.shape[0], priv_size), np.float32)}
        a, _ = fn(obs, jax.random.PRNGKey(0))
        return np.asarray(a)

    return run
