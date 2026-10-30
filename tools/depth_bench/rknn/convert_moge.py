"""MoGe-2 ONNX -> RKNN (rk3588). Input uint8 RGB NHWC 280x420; /255 folded in."""
import sys
from rknn.api import RKNN
onnx_path, out_path, mode = sys.argv[1], sys.argv[2], sys.argv[3]
r = RKNN(verbose=False)
r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588", optimization_level=3)
assert r.load_onnx(model=onnx_path) == 0
assert r.build(do_quantization=(mode == "i8"), dataset="dataset280.txt" if mode == "i8" else None) == 0
assert r.export_rknn(out_path) == 0
print("built", out_path)
