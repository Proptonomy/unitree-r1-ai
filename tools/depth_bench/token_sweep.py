"""MoGe-2 ViT-S: speed vs accuracy against token count. Lobby walk (shape vs MapAnything) + robot frame (vs LiDAR,
floor + walls from lidar/real/regions.png). Mac GPU (MPS), median over frames after warm-up."""
import json, sys, time
import numpy as np, torch
from PIL import Image
sys.argv = ["x"]
import bench  # noqa: E402
from moge.model.v2 import MoGeModel
frames, pin = bench.load_frames()
m = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").to("mps").eval()
rgb_real = np.asarray(Image.open("lidar/real_rect.jpg").convert("RGB"))
lid = np.load("lidar/real/lidar_depth.npy")
reg = np.asarray(Image.open("lidar/real/regions.png").convert("RGB")).astype(int)
static = ((np.abs(reg - [80, 130, 220]).sum(-1) < 30) | (np.abs(reg - [90, 190, 110]).sum(-1) < 30)) & np.isfinite(lid)
def run(x, nt):
    t = torch.from_numpy(x).to("mps").permute(2, 0, 1).float() / 255
    with torch.no_grad():
        d = m.infer(t, num_tokens=nt, fov_x=pin.hfov_deg, use_fp16=False)["depth"].float().cpu().numpy()
    torch.mps.synchronize(); d[~np.isfinite(d)] = np.nan
    return d
out = {}
for nt in (150, 200, 300, 400, 600):
    run(frames[0]["rgb"], nt)
    ts, sh = [], []
    for f in frames:
        t0 = time.perf_counter(); d = run(f["rgb"], nt); ts.append(time.perf_counter() - t0)
        sh.append(bench.shape_err(d, f)[1])
    d = run(rgb_real, nt)
    mm = static & np.isfinite(d)
    ratio = np.median(d[mm] / lid[mm]); q = d[mm] / ratio
    lid_err = float(np.mean(np.abs(q - lid[mm]) / lid[mm]))
    base_h, base_w = round((nt / (518 / 336)) ** 0.5), round((nt * 518 / 336) ** 0.5)
    out[nt] = {"ms": round(1000 * float(np.median(ts)), 1), "lobby_absrel": round(float(np.median(sh)), 4), "lidar_static_absrel": round(lid_err, 4),
               "lidar_scale": round(float(ratio), 3), "net_input": [base_h * 14, base_w * 14]}
    print(nt, out[nt], flush=True)
json.dump(out, open("out/token_sweep.json", "w"), indent=1)
