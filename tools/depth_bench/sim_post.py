"""RKNN-simulator outputs (rknn/sim_<mode>.npz) -> depth via moge_host -> out/<name>_<frame>.npy + bench metrics."""
import sys, json, numpy as np
sys.argv, modes = ["x"], sys.argv[1:]
import bench
from moge_host import MogeHost
frames, pin = bench.load_frames()
rng = np.random.default_rng(0)
for mode in modes:
    z = np.load(f"rknn/sim_{mode}.npz")
    name = f"moge2_vits600_npu_{mode}_sim"
    floors, shapes = [], []
    for f in frames:
        key = f["name"].replace(".jpg", ".png")
        p, s = z[key + "|0"], z[key + "|1"]
        run = lambda x, p=p, s=s: (p, np.ones(p.shape[:3], np.float32), s)  # mask head is constant (no mask in this checkpoint)
        d = MogeHost(run, pin.f, 518, 336)(f["rgb"])
        np.save(bench.OUT / f"{name}_{f['name']}.npy", d.astype(np.float16))
        floors.append(bench.floor_fit(d, f["valid"], pin, rng)); shapes.append(bench.shape_err(d, f))
    r = bench.summarize(floors, shapes, [], None)
    bench.save({name: r}); print(name, json.dumps(r), flush=True)
