"""Rockchip-simulator output (sim_<name>.npz) vs onnxruntime on the same input: correlation and relative error."""
import sys, numpy as np, onnxruntime as ort
name = sys.argv[1]
s = ort.InferenceSession(f"{name}.onnx", providers=["CPUExecutionProvider"])
feeds = [np.load(f"{name}_input.npy")]
try:
    feeds.append(np.load(f"{name}_rays.npy"))
except FileNotFoundError:
    pass
ref = s.run(None, {i.name: v for i, v in zip(s.get_inputs(), feeds)})[0]
sim = np.load(f"sim_{name}.npz")["arr_0"].reshape(ref.shape)
rel = np.abs(sim - ref) / np.maximum(np.abs(ref), 1e-3)
print(name, "corr", round(float(np.corrcoef(sim.ravel(), ref.ravel())[0, 1]), 5), "median rel err", round(float(np.median(rel)), 5),
      "p99 rel err", round(float(np.percentile(rel, 99)), 4))
