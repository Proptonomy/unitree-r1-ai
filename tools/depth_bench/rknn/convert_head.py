"""MoGe-2 cut at the points-head output (before the final resize/remap, which the RK3588 mis-executes)."""
import sys
from rknn.api import RKNN
mode = sys.argv[1]
r = RKNN(verbose=False)
r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588", optimization_level=3)
assert r.load_onnx(model="moge2_vits_600_nchw.onnx", outputs=["/m/points_head/output_blocks.4/Conv_output_0", "metric_scale"]) == 0
assert r.build(do_quantization=(mode == "i8"), dataset="dataset280.txt" if mode == "i8" else None) == 0
assert r.export_rknn(f"moge2_vits_600_head_{mode}.rknn") == 0
print("built", mode)
