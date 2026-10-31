"""LingBot-Map (streaming 3D reconstruction, Robbyant, Apache-2.0) on the robot's data, scored like the depth models.

LingBot-Map takes frames one by one (after a few "scale frames" processed together) and returns per-frame depth, world
points and camera poses, keeping a KV cache of earlier frames. Here:
- lobby walk (11 rectified keyframes, 518x336): depth shape and floor vs MapAnything (bench.py), keyframe consistency
  after the live floor scaling (new_models.warp_err), and LingBot's own camera poses against MapAnything's (similarity
  alignment, then position and heading error);
- the LiDAR frame on its own (the robot hung still, so one view): the same LiDAR and distance scores as new_models.py;
- speed on the Mac: the scale-frame step and every streamed frame timed separately (MPS sync around each forward).

Setup (its own venv; FlashInfer is CUDA-only, so --use_sdpa's PyTorch attention is used):
  git clone https://github.com/Robbyant/lingbot-map && uv venv .venv-lingbot && uv pip install torch torchvision pillow
  huggingface_hub einops safetensors opencv-python-headless tqdm scipy "numpy<2.3" && uv pip install --no-deps -e lingbot-map
  checkpoint: robbyant/lingbot-map, lingbot-map.pt (4.6 GB)

usage: lingbot_eval.py <checkpoint> [scale frames ...] (default 8 and 2) [--dtype fp32|fp16] [--device mps|cpu]
"""
import argparse, json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("scale", nargs="*", type=int, default=[8, 2])
ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
ap.add_argument("--device", default="mps")
ap.add_argument("--frames", default=None, help="extra session folder to time streaming on (e.g. a longer sim walk)")
ap.add_argument("--max_frames", type=int, default=64)
ap.add_argument("--skip_lobby", action="store_true", help="only the streaming-speed run")
A = ap.parse_args()
sys.argv = ["x"]
import bench  # noqa: E402
import new_models as NM  # noqa: E402
from r1ai.recon.geometry import Rectifier, make_pinhole, r1_fisheye  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "out" / "new"
DEV = A.device
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[A.dtype]


def sync():
    if DEV == "mps":
        torch.mps.synchronize()


def load():
    from lingbot_map.models.gct_stream import GCTStream
    m = GCTStream(img_size=518, patch_size=14, enable_3d_rope=True, max_frame_num=1024, kv_cache_sliding_window=64,
                  kv_cache_scale_frames=8, kv_cache_cross_frame_special=True, kv_cache_include_scale_frames=True,
                  use_sdpa=True, camera_num_iterations=4)
    ck = torch.load(A.ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = m.load_state_dict(ck.get("model", ck), strict=False)
    print("checkpoint loaded; missing", len(missing), "unexpected", len(unexpected), flush=True)
    if DEV == "mps":  # its 3D RoPE table is complex128 (built in float64), which MPS can't hold: complex64 (built in float64)
        for mod in m.modules():
            f = getattr(mod, "freqs", None)
            if isinstance(f, torch.Tensor) and f.dtype == torch.complex128:
                mod.freqs = f.to(torch.complex64)
    m = m.to(DEV).eval()
    if DT != torch.float32:
        m.aggregator = m.aggregator.to(DT)  # as demo.py: the transformer in half precision, heads in fp32
    times = []
    fwd = m.forward

    def timed(*a, **k):
        sync()
        t0 = time.perf_counter()
        with torch.autocast(DEV, dtype=DT, enabled=DT != torch.float32):
            o = fwd(*a, **k)
        sync()
        times.append(time.perf_counter() - t0)
        return o
    m.forward = timed
    return m, times


def run(m, times, rgbs, scale):
    """rgbs: list of HxWx3 uint8 (H, W multiples of 14). Returns depth (S,H,W), c2w (S,4,4), intrinsics, timing."""
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
    x = torch.from_numpy(np.stack(rgbs)).permute(0, 3, 1, 2).float() / 255
    times.clear()
    with torch.no_grad():
        p = m.inference_streaming(x, num_scale_frames=scale, keyframe_interval=1, output_device=torch.device("cpu"))
    ext, intr = pose_encoding_to_extri_intri(p["pose_enc"].float(), x.shape[-2:])
    E = np.zeros((ext.shape[1], 4, 4)); E[:, :3, :4] = ext[0].numpy(); E[:, 3, 3] = 1
    # pose_enc decodes to camera-to-world here (demo.py inverts it to world-to-camera for its viewer)
    depth = p["depth"][0, ..., 0].float().numpy()
    conf = p["depth_conf"][0].float().numpy()
    t = {"scale_step_ms": round(1000 * times[0], 1), "scale_frames": min(scale, len(rgbs)),
         "stream_ms": [round(1000 * v, 1) for v in times[1:]]}
    return depth, E, intr[0].numpy(), conf, t


def umeyama(src, dst):
    """Similarity transform (s, R, t) minimising |s R src + t - dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    C = np.eye(3); C[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ C @ Vt
    s = (sig * np.diag(C)).sum() / (S ** 2).sum() * len(src)
    return s, R, mu_d - s * R @ mu_s


def rot_angle(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def pose_err(E, ref_c2w, metric):
    """Against MapAnything's cameras: centres after a similarity alignment (metres via MapAnything's x metric), and
    rotations as each frame's rotation relative to the first one (independent of how the two worlds are aligned, which
    a near-straight walk leaves loose about its own line)."""
    cs, cd = E[:, :3, 3], ref_c2w[:, :3, 3]
    s, R, t = umeyama(cs, cd)
    al = (s * (R @ cs.T)).T + t
    pos = np.linalg.norm(al - cd, axis=1) * metric
    rel = [rot_angle((E[0, :3, :3].T @ E[i, :3, :3]).T @ (ref_c2w[0, :3, :3].T @ ref_c2w[i, :3, :3])) for i in range(1, len(E))]
    turn = [rot_angle(ref_c2w[0, :3, :3].T @ ref_c2w[i, :3, :3]) for i in range(1, len(E))]
    path = float(np.sum(np.linalg.norm(np.diff(cd, axis=0), axis=1)) * metric)
    return {"ate_rmse_m": round(float(np.sqrt(np.mean(pos ** 2))), 3), "ate_max_m": round(float(pos.max()), 3),
            "rel_rot_err_med_deg": round(float(np.median(rel)), 2), "rel_rot_err_max_deg": round(float(max(rel)), 2),
            "ref_turn_max_deg": round(float(max(turn)), 1), "path_m": round(path, 2)}


def save(res):
    """Results so far (a long streaming run may not finish on a laptop that's short of memory)."""
    p = OUT / f"lingbot_{A.dtype}_{DEV}.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(res)
    p.write_text(json.dumps(old, indent=1))


def main():
    m, times = load()
    frames, pin = bench.load_frames()
    raw = np.load(bench.SESSION / "recon/raw/raw.npz")
    metric = json.loads((bench.SESSION / "recon/meta.json").read_text())["alignment"]["scale"]
    K, T = raw["K"].astype(np.float64), raw["cams2world"].astype(np.float64)
    res = {"dtype": A.dtype, "device": DEV}
    rng = np.random.default_rng(0)
    for sc in ([] if A.skip_lobby else A.scale):
        key = f"lingbot_s{sc}"
        depth, E, intr, conf, t = run(m, times, [f["rgb"] for f in frames], sc)
        (OUT / key).mkdir(parents=True, exist_ok=True)
        for f, d in zip(frames, depth):
            np.save(OUT / key / f"{f['name']}.npy", d.astype(np.float32))
        np.savez(OUT / key / "poses.npz", c2w=E, intrinsics=intr)
        fl = [bench.floor_fit(d, f["valid"], pin, rng) for d, f in zip(depth, frames)]
        sh = [bench.shape_err(d, f) for d, f in zip(depth, frames)]
        r = {"lobby": bench.summarize(fl, sh, [], 0), "timing": t, "focal_px_med": round(float(np.median(intr[:, 0, 0])), 1),
             "pose_vs_mapanything": pose_err(E, T, metric)}
        # keyframe consistency after the live floor scaling, as new_models.consistency()
        pairs = [(i, i + 1) for i in range(len(frames) - 1)] + [(i, i + 2) for i in range(len(frames) - 2)]
        dpin = make_pinhole(518, 336, 110.0, r1_fisheye(800, 450))
        Df = []
        for d, f in zip(depth, frames):
            ds, _ = floor_scale(d.astype(np.float64), f["valid"] & np.isfinite(d), dpin, "moge")
            Df.append(ds if ds is not None else np.full_like(d, np.nan, dtype=np.float64))
        sf = np.array([bench.shape_err(d, f)[3] for d, f in zip(Df, frames)])
        Dg = [d * float(np.nanmedian(sf)) for d in Df]
        valid = [f["valid"] for f in frames]
        errs = [NM.warp_err(Dg[i], Dg[j], K[i], K[j], T[i], T[j], valid[i], valid[j]) for i, j in pairs]
        errs += [NM.warp_err(Dg[j], Dg[i], K[j], K[i], T[j], T[i], valid[j], valid[i]) for i, j in pairs]
        s_raw = np.array([x[3] for x in sh])
        r["consistency"] = {"floor_scaled_warp_median_rel": round(float(np.median([e[0] for e in errs])), 4),
                            "raw_scale_cv": round(float(s_raw.std() / s_raw.mean()), 4)}
        res[key] = r
        save(res)
        print(key, json.dumps(r), flush=True)

    # the LiDAR frame on its own
    lv = NM.lidar_view() if not A.skip_lobby else None
    if lv is None:
        return stream(m, times, res)
    depth, E, intr, conf, t = run(m, times, [lv["rect"]], 1)
    d = depth[0].astype(np.float64)
    (OUT / "lingbot_single").mkdir(parents=True, exist_ok=True)
    np.save(OUT / "lingbot_single" / "lidar.npy", d.astype(np.float32))
    lid = np.load(ROOT / "lidar/real/lidar_depth.npy").astype(np.float64)
    reg = np.asarray(Image.open(ROOT / "lidar/real/regions.png").convert("RGB")).astype(int)
    floor = np.abs(reg - [80, 130, 220]).sum(-1) < 30
    wall = np.abs(reg - [90, 190, 110]).sum(-1) < 30
    ok = np.isfinite(lid) & (lid > 0.2) & (lid < 8) & np.isfinite(d) & (d > 0)
    r = {k: NM.lidar_score(d, lid, mm & ok) for k, mm in (("floor+walls", floor | wall), ("floor", floor), ("walls", wall))}
    dpin = make_pinhole(518, 336, 110.0, r1_fisheye(1280, 720)); dpin.height_m = 1.29
    ds, info = floor_scale(d, lv["valid"] & np.isfinite(d), dpin, "moge")
    seen = np.isfinite(lid) & (lid > 0.3) & (lid < 5) & lv["valid"]
    if ds is not None:
        mm = seen & ~floor & (lid < 3) & np.isfinite(ds)
        e = np.abs(ds[mm] - lid[mm])
        r["distance"] = {"floor_inliers": info.get("floor_inliers"), "obstacles_3m_median_cm": round(100 * float(np.median(e)), 1),
                         "bias_pct": round(100 * float(np.median(ds[mm] / lid[mm]) - 1), 1)}
        for lo, hi in ((0.3, 1.0), (1.0, 2.0), (2.0, 3.0)):
            mm = seen & np.isfinite(ds) & (lid >= lo) & (lid < hi)
            r["distance"][f"{lo}-{hi} m median_cm"] = round(100 * float(np.median(np.abs(ds[mm] - lid[mm]))), 1)
    r["timing"] = t
    res["lidar_single_view"] = r
    save(res)
    print("lidar_single_view", json.dumps(r), flush=True)

    stream(m, times, res)


def stream(m, times, res):
    """Streaming speed on a longer walk."""
    if A.frames:
        fs = sorted(Path(A.frames).glob("*.jpg"))[: A.max_frames]
        rect = None
        rgbs = []
        for p in fs:
            img = np.asarray(Image.open(p).convert("RGB"))
            rect = rect or Rectifier(r1_fisheye(img.shape[1], img.shape[0]), 518, 336)
            rgbs.append(rect(img)[0])
        _, _, _, _, t = run(m, times, rgbs, 8)
        st = np.array(t["stream_ms"])
        res["stream_long"] = {"frames": len(rgbs), "scale_step_ms": t["scale_step_ms"], "stream_ms_median": round(float(np.median(st)), 1),
                              "stream_ms_first10": round(float(np.median(st[:10])), 1), "stream_ms_last10": round(float(np.median(st[-10:])), 1)}
        print("stream_long", json.dumps(res["stream_long"]), flush=True)
        save(res)
    res["peak_rss_gb"] = round(__import__("resource").getrusage(0).ru_maxrss / 2 ** 30, 2)
    res["load"] = [round(v) for v in os.getloadavg()]
    save(res)
    print(json.dumps({k: res[k] for k in ("peak_rss_gb", "load")}))


if __name__ == "__main__":
    main()
