"""MoGe-2 ViT-S as it would run on the robot: fixed-size network (ONNX/RKNN) + NumPy post-processing.

network: rgb 280x420 in 0..1 -> affine point map (z up to an unknown shift), mask prob, metric scale
host:    known focal -> shift by linear least squares (x = (z+s) * (u-cx)/fx, same for y) -> depth = (z+s) * scale
"""
import numpy as np
from PIL import Image

NET_H, NET_W = 280, 420


class MogeHost:
    def __init__(self, run, f_px, src_w, src_h):
        """run(x: float32 1x3xHxW) -> (points 1xHxWx3, mask 1xHxW, scale 1); f_px is the focal at src_w x src_h."""
        self.run = run
        self.fx = f_px * NET_W / src_w
        self.fy = f_px * NET_H / src_h
        v, u = np.mgrid[0:NET_H, 0:NET_W]
        self.a = ((u + 0.5) - NET_W / 2) / self.fx
        self.b = ((v + 0.5) - NET_H / 2) / self.fy
        self.src = (src_w, src_h)

    def __call__(self, rgb):
        x = np.asarray(Image.fromarray(rgb).resize((NET_W, NET_H), Image.BILINEAR, reducing_gap=None), np.float32) / 255
        out = self.run(x.transpose(2, 0, 1)[None])
        if len(out) == 2:  # head-cut network: raw (1,3,320,480) head output + scale; remap and solve on its own grid
            return self.from_head(out[0][0], out[1])
        pts, mask, scale = out
        P, m = pts[0], mask[0] > 0.5
        a, b, z = self.a[m], self.b[m], P[..., 2][m]
        num = (a * (P[..., 0][m] - a * z)).sum() + (b * (P[..., 1][m] - b * z)).sum()
        s = num / ((a * a).sum() + (b * b).sum())
        depth = (P[..., 2] + s) * float(np.ravel(scale)[0])
        depth[~m | (depth <= 0)] = np.nan
        up = Image.fromarray(depth.astype(np.float32)).resize(self.src, Image.NEAREST)
        return np.asarray(up, np.float32)


def head_depth(h, scale, f_px, src_w, src_h):
    """MoGe-2 head output (3,H,W) before its final resize -> metric z-depth on the HxW grid.
    The head grid spans the same image as the network input, so intrinsics scale to it."""
    _, H, W = h.shape
    z = np.exp(h[2])
    x, y = h[0] * z, h[1] * z
    fx, fy = f_px * W / src_w, f_px * H / src_h
    v, u = np.mgrid[0:H, 0:W]
    a, b = ((u + 0.5) - W / 2) / fx, ((v + 0.5) - H / 2) / fy
    s = ((a * (x - a * z)).sum() + (b * (y - b * z)).sum()) / ((a * a).sum() + (b * b).sum())
    d = (z + s) * float(np.ravel(scale)[0])
    d[d <= 0] = np.nan
    return d


MogeHost.from_head = lambda self, h, scale: np.asarray(Image.fromarray(
    head_depth(h, scale, self.fx * self.src[0] / NET_W, *self.src).astype(np.float32)).resize(self.src, Image.NEAREST), np.float32)


def onnx_runner(path):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return lambda x: sess.run(None, {"image": x})
