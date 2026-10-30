"""Export MoGe-2 ViT-S with a fixed 1x3xHxW input (RGB in 0..1) and a fixed token count. Outputs: affine point
map (1,336,518,3), mask logits->prob (1,336,518), metric scale (1,). Focal/shift recovery happens on the host."""
import sys, torch
import torch.nn.functional as F
_interp = F.interpolate
def _no_aa(*a, **k):
    k["antialias"] = False
    return _interp(*a, **k)
F.interpolate = _no_aa  # the encoder resize is a no-op at the exported size (host resizes with antialiasing)
from moge.model.v2 import MoGeModel
nt, out = int(sys.argv[1]), sys.argv[2]
m = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").eval()
if hasattr(m, "normal_head"):
    del m.normal_head
class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        o = s.m(x, nt)
        return o["points"].permute(0, 3, 1, 2), o["mask"], o["metric_scale"]  # NCHW: the RK3588 runtime mangles a channel-last 4D output
H, W = int(sys.argv[3]), int(sys.argv[4])
x = torch.rand(1, 3, H, W)
with torch.no_grad():
    ref = Wrap(m)(x)
torch.onnx.export(Wrap(m), (x,), out, input_names=["image"], output_names=["points", "mask", "metric_scale"], opset_version=17, dynamo=False)
import onnxruntime as ort, numpy as np
o = ort.InferenceSession(out).run(None, {"image": x.numpy()})
print("ok", out, "max abs diff points", float(np.abs(o[0] - ref[0].numpy()).max()), "scale", float(o[2][0]), float(ref[2][0]))
