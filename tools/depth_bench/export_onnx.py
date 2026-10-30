"""Export Depth Anything V2 Small (HF) to ONNX with a fixed 1x3x336x518 input (pixels already normalised)."""
import sys, torch
from transformers import AutoModelForDepthEstimation
name, out = sys.argv[1], sys.argv[2]
m = AutoModelForDepthEstimation.from_pretrained(name).eval()
class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(pixel_values=x).predicted_depth[:, None]
x = torch.randn(1, 3, 336, 518)
torch.onnx.export(Wrap(m), (x,), out, input_names=["image"], output_names=["depth"], opset_version=17, dynamo=False)
print("ok", out)
