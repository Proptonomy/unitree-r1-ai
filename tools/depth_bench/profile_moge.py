"""Where MoGe-2 ViT-S (300 tokens, FOV 110 given, as the live layer runs it) spends its time on the Mac GPU, and what
dropping the unused normal and mask heads or half-precision weights buys.

1. per-module times (forward hooks with an MPS sync around each top-level module), the rest being MoGe's own pre- and
   post-processing inside infer();
2. all heads vs. without normal_head and mask_head (MoGe skips a head that isn't there), alternated 3 times because the
   laptop is usually busy; depth must come out identical;
3. float32 vs. half-precision weights (use_fp16 only autocasts on CUDA, so the model itself is cast).

usage: profile_moge.py [frame.jpg]   (default lidar/real_rect.jpg, the rectified 518x336 robot frame)
"""
import os, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import torch
from PIL import Image
from moge.model.v2 import MoGeModel

frame = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "lidar/real_rect.jpg")
rgb = np.asarray(Image.open(frame).convert("RGB"))
m = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").to("mps").eval()
x = torch.from_numpy(rgb).to("mps").permute(2, 0, 1).float() / 255


def run(inp):
    torch.mps.synchronize()
    t = time.perf_counter()
    with torch.no_grad():
        d = m.infer(inp, num_tokens=300, fov_x=110.0, use_fp16=False)["depth"]
    torch.mps.synchronize()
    return time.perf_counter() - t, d.float().cpu().numpy()


def median_ms(inp, n=20, warm=3):
    for _ in range(warm):
        run(inp)
    ts, d = [], None
    for _ in range(n):
        t, d = run(inp)
        ts.append(t)
    return 1000 * float(np.median(ts)), d


# 1. per module
acc = {}
hooks = []


def pre(name):
    def f(mod, inp):  # must return None, or PyTorch takes the value as new inputs
        torch.mps.synchronize()
        acc.setdefault(name, []).append(-time.perf_counter())
    return f


def post(name):
    def f(mod, inp, out):
        torch.mps.synchronize()
        acc[name][-1] += time.perf_counter()
    return f


for name, c in m.named_children():
    hooks.append(c.register_forward_pre_hook(pre(name)))
    hooks.append(c.register_forward_hook(post(name)))
total, ref = median_ms(x)
parts = {k: round(1000 * float(np.median(v[-20:])), 1) for k, v in acc.items()}
print(f"total {total:.1f} ms; per module {parts}; MoGe's own pre/post-processing {total - sum(parts.values()):.1f} ms", flush=True)
for h in hooks:
    h.remove()

# 2. without the unused heads
for r in range(3):
    a, da = median_ms(x)
    nh, mh = m.normal_head, m.mask_head
    del m.normal_head, m.mask_head
    b, db = median_ms(x)
    m.normal_head, m.mask_head = nh, mh
    print(f"all heads {a:.1f} ms, without normal + mask heads {b:.1f} ms, depth max rel diff {np.nanmax(np.abs(db - da) / da):.1e}", flush=True)

# 3. half-precision weights
m.half()
h, dh = median_ms(x.half())
print(f"half weights {h:.1f} ms, median rel depth diff vs float32 {float(np.nanmedian(np.abs(dh - ref) / ref)):.1e}", flush=True)
print("load", [round(v) for v in os.getloadavg()])
