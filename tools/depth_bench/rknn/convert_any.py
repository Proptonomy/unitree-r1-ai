"""Build any ONNX for the RK3588 (FP16) and run it once in Rockchip's simulator on the saved real-frame input(s).

usage (in the rknn-toolkit2:2.3.2 container): [DISABLE_RULES=a,b] python convert_any.py <name> [output node names to cut at ...]
reads <name>.onnx and <name>_input.npy (+ <name>_rays.npy for UniK3D), writes <name>_fp16.rknn and sim_<name>.npz.
Grep the log for REGTASK (find_regtask.py): those register-width warnings broke MoGe's last resize on the real chip."""
import os, sys, numpy as np
from rknn.api import RKNN
name, cut = sys.argv[1], sys.argv[2:] or None
x = [np.load(f"{name}_input.npy")]
try:
    x.append(np.load(f"{name}_rays.npy"))
except FileNotFoundError:
    pass
r = RKNN(verbose=True)
# inputs are already normalised float NCHW: no mean/std folded in for this check
# DISABLE_RULES=gather_to_conv works around a compiler crash on DA3 (IndexError in that graph rule)
rules = [x for x in os.environ.get("DISABLE_RULES", "").split(",") if x]
r.config(target_platform="rk3588", optimization_level=3, **({"disable_rules": rules} if rules else {}))
assert r.load_onnx(model=f"{name}.onnx", outputs=cut) == 0, "load_onnx failed"
assert r.build(do_quantization=False) == 0, "build failed"
assert r.export_rknn(f"{name}_fp16.rknn") == 0
assert r.init_runtime() == 0
o = r.inference(inputs=x, data_format=["nchw"] * len(x))
np.savez(f"sim_{name}.npz", *o)
print("sim outputs", [a.shape for a in o], flush=True)
