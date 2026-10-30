import sys
from rknn.api import RKNN
r = RKNN(verbose=True)
r.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform="rk3588", optimization_level=3)
assert r.load_onnx(model=sys.argv[1]) == 0
assert r.build(do_quantization=False) == 0
