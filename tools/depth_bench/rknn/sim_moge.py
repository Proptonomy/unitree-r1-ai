"""Build in the simulator and run the 11 calibration frames; saves raw network outputs for host post-processing."""
import sys, numpy as np
from PIL import Image
from rknn.api import RKNN
mode = sys.argv[1]
r = RKNN(verbose=False)
r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588", optimization_level=3)
assert r.load_onnx(model="moge2_vits_600.onnx") == 0
assert r.build(do_quantization=(mode == "i8"), dataset="dataset280.txt" if mode == "i8" else None) == 0
assert r.init_runtime() == 0
files = open("dataset280.txt").read().split()
outs = {}
for f in files:
    x = np.asarray(Image.open(f).convert("RGB"))[None]
    o = r.inference(inputs=[x], data_format="nhwc")
    if not outs: print("outputs", [a.shape for a in o], flush=True)
    outs[f.split("/")[-1]] = o
np.savez(f"sim_{mode}.npz", **{k + "|" + n: v for k, t in outs.items() for n, v in zip("0123", t)})
print("sim done", mode, len(outs))
