import sys, time, json, numpy as np, torch
sys.argv = ["x"]
import bench
from moge.model.v2 import MoGeModel
frames, pin = bench.load_frames()
m = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").to("mps").eval()
rng = np.random.default_rng(0)
for nt in (600, 900, 1200, 1800, 2400, 3600):
    times, fl, sh = [], [], []
    for f in frames:
        x = torch.from_numpy(f["rgb"]).to("mps").permute(2, 0, 1).float() / 255
        t = time.time()
        with torch.no_grad():
            d = m.infer(x, num_tokens=nt, fov_x=pin.hfov_deg, use_fp16=False)["depth"].float().cpu().numpy()
        torch.mps.synchronize(); times.append(time.time() - t)
        d[~np.isfinite(d)] = np.nan
        fl.append(bench.floor_fit(d, f["valid"], pin, rng)); sh.append(bench.shape_err(d, f))
    print(nt, json.dumps(bench.summarize(fl, sh, times[1:], 0)), flush=True)
