from rknn.api import RKNN
taps = open("taps.txt").read().split()
r = RKNN(verbose=False)
r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588", optimization_level=3)
assert r.load_onnx(model="moge_taps.onnx", outputs=["points", "metric_scale"] + taps) == 0
assert r.build(do_quantization=False) == 0
assert r.export_rknn("moge_taps_fp16.rknn") == 0
print("built")
