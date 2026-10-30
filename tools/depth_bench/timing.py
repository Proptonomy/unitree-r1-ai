"""Per-stage processing time on this Mac, labelled by where each stage would run on the robot.

CPU stages run single-threaded (VECLIB/OMP = 1), the closest a Mac gets to one busy RK3588 core; they are lower bounds
for the robot. Network times are Mac GPU (MPS) or Mac CPU (onnxruntime) and say nothing about the NPU.
"""
import os
os.environ["VECLIB_MAXIMUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import json, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.argv = ["x"]
import bench  # noqa: E402
import fuse  # noqa: E402
from moge_host import MogeHost, NET_W, NET_H  # noqa: E402
from r1ai.recon.geometry import Rectifier, r1_fisheye  # noqa: E402

ROOT = Path(__file__).parent
N = int(os.environ.get("N", "8"))


def timed(fn, n=N, warm=1):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    return round(1000 * float(np.median(t)), 1)


def mps(fn):
    def g():
        fn(); torch.mps.synchronize()
    return g


def main():
    sess = bench.SESSION
    jpg = (sess / "frames" / "000006.jpg").read_bytes()
    import io
    rgb800 = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB"))
    rect = Rectifier(r1_fisheye(800, 450), 518, 336)
    rect(rgb800)  # build maps once (cached per size, as on the robot)
    r518, ok = rect(rgb800)
    pin = rect.pinhole
    load = os.getloadavg()[0]
    out = {"machine": "Apple M1 Max, macOS", "load_avg_1m": round(load, 1), "frame": "800x450 JPEG from the lobby walk",
           "cpu": {}, "net": {}}

    # ---- CPU stages (robot: CPU)
    out["cpu"]["decode_jpeg"] = timed(lambda: np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")))
    out["cpu"]["rectify"] = timed(lambda: rect(rgb800))
    out["cpu"]["resize_net"] = timed(lambda: np.asarray(Image.fromarray(r518).resize((NET_W, NET_H), Image.BILINEAR, reducing_gap=None)))
    # MoGe host post-processing on a real network output
    from moge_host import onnx_runner
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    s1 = ort.InferenceSession(str(ROOT / "rknn/moge2_vits_600.onnx"), so, providers=["CPUExecutionProvider"])
    x = (np.asarray(Image.fromarray(r518).resize((NET_W, NET_H), Image.BILINEAR, reducing_gap=None), np.float32) / 255).transpose(2, 0, 1)[None]
    p, m, sc = s1.run(None, {"image": x})
    host = MogeHost(lambda _x: (p, m, sc), pin.f, 518, 336)
    out["cpu"]["moge_post"] = timed(lambda: host(r518))
    d = host(r518)
    # fusion: points + log-odds update for one frame (stride 3, as fuse.py)
    cams, raw, scale, _ = fuse.load()
    fz = fusion_time(d, ok, pin, np.array(cams[5]["c2w"]))
    out["fusion_parts"] = fz
    out["cpu"]["fusion"] = round(sum(v for k, v in fz.items() if k not in ("free_samples", "rays")), 1)
    out["cpu"]["fusion_old_dict_loop"] = 1044.8  # measured 2026-10-30 15:44 with the per-voxel Python loop
    # ---- networks
    out["net"]["moge_s600_onnx_cpu_1thread"] = timed(lambda: s1.run(None, {"image": x}), n=4)
    so4 = ort.SessionOptions(); so4.intra_op_num_threads = 4
    s4 = ort.InferenceSession(str(ROOT / "rknn/moge2_vits_600.onnx"), so4, providers=["CPUExecutionProvider"])
    out["net"]["moge_s600_onnx_cpu_4threads"] = timed(lambda: s4.run(None, {"image": x}), n=4)
    print(json.dumps(out), flush=True)
    if os.environ.get("CPU_ONLY"):
        prev = json.loads((bench.OUT / "timing.json").read_text())
        prev.update({k: out[k] for k in ("cpu", "fusion_parts", "load_avg_1m")})
        (bench.OUT / "timing.json").write_text(json.dumps(prev, indent=1))
        return

    from moge.model.v2 import MoGeModel
    t = torch.from_numpy(r518).to("mps").permute(2, 0, 1).float() / 255
    for key, repo, nt in (("moge_s600_mps", "Ruicheng/moge-2-vits-normal", 600), ("moge_s_full_mps", "Ruicheng/moge-2-vits-normal", None),
                          ("moge_b_full_mps", "Ruicheng/moge-2-vitb-normal", None), ("moge_l_full_mps", "Ruicheng/moge-2-vitl-normal", None)):
        mm = MoGeModel.from_pretrained(repo).to("mps").eval()
        f = mps(lambda: mm.infer(t, num_tokens=nt, fov_x=pin.hfov_deg, use_fp16=False))
        with torch.no_grad():
            out["net"][key] = timed(f)
        out["net"][key + "_params_m"] = round(sum(q.numel() for q in mm.parameters()) / 1e6, 1)
        del mm; torch.mps.empty_cache(); print(key, out["net"][key], flush=True)
    da = bench.DA2("metric")
    with torch.no_grad():
        out["net"]["da2_s_mps"] = timed(mps(lambda: da(r518, pin)))
    out["net"]["da2_s_mps_params_m"] = round(sum(q.numel() for q in da.m.model.parameters()) / 1e6, 1)
    del da
    dp = bench.DepthPro()
    out["net"]["depthpro_mps"] = timed(mps(lambda: dp(r518, pin)), n=3)
    out["net"]["depthpro_mps_params_m"] = round(sum(q.numel() for q in dp.m.parameters()) / 1e6, 1)
    out["load_avg_1m_end"] = round(os.getloadavg()[0], 1)
    (bench.OUT / "timing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


def fusion_time(d, ok, pin, T, stride=3):
    """Per-frame map update, split into its parts; returns {part: ms}. Dense NumPy grid as in fuse.DenseGrid."""
    grid = fuse.DenseGrid()
    v, u = np.mgrid[0:pin.height:stride, 0:pin.width:stride]
    rays = np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones_like(u, float)], -1)
    dd, oo = d[::stride, ::stride], ok[::stride, ::stride] & np.isfinite(d[::stride, ::stride]) & (d[::stride, ::stride] < 5)
    st = {}

    def rays_and_free():
        Pc = rays[oo] * dd[oo][:, None]
        dist = np.linalg.norm(Pc, axis=1)
        t = np.arange(int(np.ceil(dist.max() / fuse.VOX)))[None, :] * fuse.VOX
        mask = t < (dist[:, None] - 1.5 * fuse.VOX)
        st["Pc"], st["Fc"] = Pc, ((Pc / dist[:, None])[:, None, :] * t[..., None])[mask]

    def floor():
        st["plane"] = fuse.fit_floor(dd, oo, pin, stride)

    def to_map():
        nrm, h = st["plane"]
        f = lambda X: np.floor(np.c_[(X @ T[:3, :3].T + T[:3, 3])[:, :2], h - X @ nrm] / fuse.VOX).astype(np.int64)
        st["hits"], st["free"] = f(st["Pc"]), f(st["Fc"])

    def update():
        grid.update(st["free"], fuse.L_FREE)
        grid.update(st["hits"], fuse.L_OCC)

    r = {"rays_free_space": timed(rays_and_free, n=5), "floor_fit": timed(floor, n=5), "to_map": timed(to_map, n=5), "grid_update": timed(update, n=5)}
    r["free_samples"] = int(len(st["Fc"]))
    r["rays"] = int(len(st["Pc"]))
    return r


if __name__ == "__main__":
    main()
