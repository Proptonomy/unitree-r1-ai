"""ONNX -> RKNN for the RK3588 NPU. Input becomes uint8 RGB NHWC 336x518; mean/std are folded into the model."""
import sys
from rknn.api import RKNN
onnx_path, out_path, mode = sys.argv[1], sys.argv[2], sys.argv[3]  # mode: fp16 | i8
r = RKNN(verbose=False)
r.config(mean_values=[[123.675, 116.28, 103.53]], std_values=[[58.395, 57.12, 57.375]], target_platform="rk3588",
         quantized_algorithm="normal", optimization_level=3)
assert r.load_onnx(model=onnx_path) == 0
assert r.build(do_quantization=(mode == "i8"), dataset="dataset.txt" if mode == "i8" else None) == 0
assert r.export_rknn(out_path) == 0
print("built", out_path)
