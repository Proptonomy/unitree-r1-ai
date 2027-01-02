"""Is the ONNX file the same function as the one that was trained? Random weights in the brax network, random histories.   .venv/bin/python check_export.py"""
import pickle
import jax, jax.numpy as jp, numpy as np, onnxruntime as ort
from flax import struct
from brax.training.agents.ppo import networks as N
import common as C, export


@struct.dataclass
class NS:
    mean: dict
    std: dict
    summed_variance: dict
    count: float = 1.


nets = N.make_ppo_networks({"state": (C.NOBS,), "privileged_state": (10,)}, 20, policy_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state", value_obs_key="privileged_state", distribution_type="normal")
pp = nets.policy_network.init(jax.random.PRNGKey(0)); rng = np.random.default_rng(0); norm = NS(mean={"state": rng.normal(0, .1, C.NOBS).astype(np.float32)}, std={"state": rng.uniform(.2, 2, C.NOBS).astype(np.float32)}, summed_variance={"state": np.ones(C.NOBS, np.float32)})
pickle.dump((norm, jax.device_get(pp)), open("runs/rand.pkl", "wb"))
for base, hide in (("unitree_walk", True), ("arms831", False)):
    export.build("runs/rand.pkl", "runs/t.onnx", C.HERE / ("private/%s.onnx" % base), hide); s = ort.InferenceSession("runs/t.onnx", providers=["CPUExecutionProvider"]); uni = C.unitree(jp, [jp.array(w) for w in C.weights(C.HERE / ("private/%s.onnx" % base))], jax.nn.elu)
    @jax.jit
    def trained(H):
        au, ot, g, obs, K, (use, ours, off) = C.front(jp, H, uni, hide); out = nets.policy_network.apply(norm, pp, {"state": (obs - norm.mean["state"]) / norm.std["state"]}); a = out[0] if isinstance(out, tuple) else out[..., :20]; return (1 - ours) * (au + g * C.RES * jp.tanh(a) / .25) + ot + ours * off / .25, jp.abs(jp.tanh(a)).max() * g
    worst = big = 0
    for t in range(300):
        H = rng.normal(0, .3, (10, 69)).astype(np.float32); H[:, 5] -= 1; H[:, 6:9] = np.clip(np.cumsum(rng.normal(0, .05, (10, 3)), 0) + rng.uniform(-1, 1, 3), -1.2, 1.2) * .02
        if t % 5 == 0: H[5:, 6] = .3
        if t % 3 == 1: H[:, 6] = [.02 * C.pack((t + r) % 6, rng.uniform(-1, 1)) for r in range(10)]; H[:, 7], H[:, 8] = .02 * rng.choice([-1, 1]), -.02 * min(1, .4 + t / 300)      # a lifted leg that we move
        a, g = trained(H); b = s.run(None, {"obs": H.reshape(1, 690)})[0][0]; worst = max(worst, float(np.abs(a - b).max())); big = max(big, float(g))
    print("%-13s ONNX against training code: largest difference %.1e (correction up to %.2f of its range)" % (base, worst, big))
import onnx; m = onnx.load("runs/t.onnx"); print("ir", m.ir_version, "opset", m.opset_import[0].version, [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in list(m.graph.input) + list(m.graph.output)])
