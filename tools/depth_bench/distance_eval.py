"""Distance error in real metres after the live layer's own floor-anchored scaling (recon.live.floor_scale), against
the LiDAR, on the robot frame. Camera height 1.29 m (the hanging robot, from the LiDAR pose). Reports AbsRel and the
median absolute error in cm by range, over everything the LiDAR saw within 5 m (static or not) and over obstacles
(non-floor pixels) within 3 m: what a robot needs to not walk into things."""
import json, sys, time
import numpy as np, torch
from PIL import Image
sys.argv = ["x"]
import bench  # noqa: E402
from r1ai.recon.geometry import make_pinhole, r1_fisheye
from r1ai.recon.live import floor_scale
from moge.model.v2 import MoGeModel
pin = make_pinhole(518, 336, 110.0, r1_fisheye(1280, 720)); pin.height_m = 1.29
rgb = np.asarray(Image.open("lidar/real_rect.jpg").convert("RGB")); valid = rgb.sum(-1) > 0
lid = np.load("lidar/real/lidar_depth.npy")
reg = np.asarray(Image.open("lidar/real/regions.png").convert("RGB")).astype(int)
floor = np.abs(reg - [80, 130, 220]).sum(-1) < 30
seen = np.isfinite(lid) & (lid > 0.3) & (lid < 5) & valid
m = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").to("mps").eval()
def moge(nt):
    t = torch.from_numpy(rgb).to("mps").permute(2, 0, 1).float() / 255
    with torch.no_grad():
        d = m.infer(t, num_tokens=nt, fov_x=110.0, use_fp16=False)["depth"].float().cpu().numpy()
    d[~np.isfinite(d)] = np.nan; return d
cands = {f"moge_s_{nt}": ("moge", lambda nt=nt: moge(nt)) for nt in (200, 300, 600)}
cands["da2_metric"] = ("metric", lambda: np.load("lidar/real_da2_metric_raw.npy").astype(np.float32))
res = {}
for name, (kind, get) in cands.items():
    pred = get()
    d, info = floor_scale(pred, valid & np.isfinite(pred), pin, kind)
    if d is None:
        res[name] = {"floor_scale": "failed"}; continue
    out = {"floor_scale": info.get("scale"), "floor_inliers": info.get("floor_inliers")}
    for lab, mask in (("all_5m", seen), ("obstacles_3m", seen & ~floor & (lid < 3))):
        mm = mask & np.isfinite(d)
        e = np.abs(d[mm] - lid[mm])
        out[lab] = {"absrel": round(float(np.mean(e / lid[mm])), 4), "median_cm": round(100 * float(np.median(e)), 1),
                    "p90_cm": round(100 * float(np.percentile(e, 90)), 1), "bias_pct": round(100 * float(np.median(d[mm] / lid[mm]) - 1), 1)}
    for lo, hi in ((0.3, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0)):
        mm = seen & np.isfinite(d) & (lid >= lo) & (lid < hi)
        if mm.sum() > 200:
            out[f"{lo}-{hi} m median_cm"] = round(100 * float(np.median(np.abs(d[mm] - lid[mm]))), 1)
    res[name] = out
    print(name, json.dumps(out), flush=True)
json.dump(res, open("out/distance_eval.json", "w"), indent=1)
