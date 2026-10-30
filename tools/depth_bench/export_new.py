"""ONNX exports of the 2026-10-31 candidates at a fixed live input, for an RK3588 build check (rknn/convert_any.py).

- yolo26n_512: YOLO26n-depth, 1x3x512x512 (Ultralytics' own exporter)
- unik3d_s:    UniK3D ViT-S encoder + decoder at its lowest trained size for our 518x336 frame (364x560),
               inputs: normalised image + camera rays (as unik3d/models/export.py's UniK3DONNXcam); output: points
- da3s:        Depth Anything 3 Small, one view at 322x504 (process_res 504); output: depth
Each export is checked against PyTorch on the robot frame with onnxruntime (CPU).

usage: export_new.py <name> -> rknn/<name>.onnx and rknn/<name>_input.npy (one real frame, NCHW float32)
"""
import os, sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).parent
RK = ROOT / "rknn"
rgb = np.asarray(Image.open(ROOT / "lidar/real_rect.jpg").convert("RGB"))


def resized(h, w):
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    return torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


def check(path, inputs, ref):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = s.run(None, {i.name: v.numpy() for i, v in zip(s.get_inputs(), inputs)})[0]
    if tuple(ref.shape) != out.shape:  # an exported head may upsample to the input size (YOLO's does)
        ref = torch.nn.functional.interpolate(ref.float(), size=out.shape[-2:], mode="bilinear", align_corners=True)
    ref = ref.detach().numpy()
    print(path.name, "onnx vs torch: max abs", float(np.abs(out - ref).max()), "corr", float(np.corrcoef(out.ravel(), ref.ravel())[0, 1]),
          "ops", sorted({n.op_type for n in __import__("onnx").load(str(path)).graph.node}))


def to_float32(path):
    """UniK3D's camera module computes in float64 (fine in PyTorch, refused by onnxruntime and the NPU): make every
    double cast, constant and weight float32."""
    import onnx
    from onnx import TensorProto, numpy_helper
    m = onnx.load(str(path))
    for n in m.graph.node:
        for a in n.attribute:
            if n.op_type == "Cast" and a.name == "to" and a.i == TensorProto.DOUBLE:
                a.i = TensorProto.FLOAT
            if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == TensorProto.DOUBLE:
                a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name))
    for i, t in enumerate(m.graph.initializer):
        if t.data_type == TensorProto.DOUBLE:
            m.graph.initializer[i].CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float32), t.name))
    for v in [*m.graph.value_info, *m.graph.output, *m.graph.input]:
        if v.type.tensor_type.elem_type == TensorProto.DOUBLE:
            v.type.tensor_type.elem_type = TensorProto.FLOAT
    onnx.save(m, str(path))


def yolo():
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "yolo26n-depth.pt"))
    p = Path(m.export(format="onnx", imgsz=512, opset=17, simplify=True, dynamic=False))
    dst = RK / "yolo26n_512.onnx"
    p.replace(dst)
    x = resized(512, 512)
    np.save(RK / "yolo26n_512_input.npy", x.numpy())
    with torch.no_grad():
        ref = m.model.float().eval()(x)
    ref = ref[0] if isinstance(ref, (tuple, list)) else ref
    check(dst, [x], ref)


def unik3d():
    from unik3d.models import UniK3D
    from unik3d.utils.camera import Pinhole
    m = UniK3D.from_pretrained("lpiccinelli/unik3d-vits").eval()
    H, W = 364, 560
    f = (518 / 2) / np.tan(np.radians(55)) * W / 518
    cam = Pinhole(params=torch.tensor([f, f, W / 2, H / 2], dtype=torch.float32))
    rays = cam.get_rays(shapes=(1, H, W), noisy=False).reshape(1, 3, H, W)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (resized(H, W) - mean) / std

    class Net(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, img, rays):
            _, out = self.m.encode_decode({"image": img, "rays": rays}, image_metas=[])
            return out["points"]

    net = Net(m).eval()
    with torch.no_grad():
        ref = net(x, rays)
    dst = RK / "unik3d_s.onnx"
    torch.onnx.export(net, (x, rays), str(dst), opset_version=17, input_names=["image", "rays"], output_names=["points"], dynamo=False)
    to_float32(dst)
    np.save(RK / "unik3d_s_input.npy", x.numpy()); np.save(RK / "unik3d_s_rays.npy", rays.numpy())
    check(dst, [x, rays], ref)


def da3():
    from depth_anything_3.api import DepthAnything3
    # its 2D RoPE builds the grid with torch.cartesian_prod, which has no ONNX export: same grid via meshgrid
    torch.cartesian_prod = lambda a, b: torch.stack(torch.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)
    m = DepthAnything3.from_pretrained("depth-anything/DA3-SMALL").eval()
    H, W = 322, 504
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = ((resized(H, W) - mean) / std)

    class Net(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, img):
            out = self.net(img[:, None], None, None, [], False, False, "first")
            return out["depth"]

    net = Net(m.model).eval()
    with torch.no_grad():
        ref = net(x)
    dst = RK / "da3s.onnx"
    torch.onnx.export(net, (x,), str(dst), opset_version=17, input_names=["image"], output_names=["depth"], dynamo=False)
    np.save(RK / "da3s_input.npy", x.numpy())
    check(dst, [x], ref)


if __name__ == "__main__":
    {"yolo26n_512": yolo, "unik3d_s": unik3d, "da3s": da3}[sys.argv[1]]()
