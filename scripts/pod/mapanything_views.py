#!/usr/bin/env python3
"""MapAnything on already-rectified pinhole keyframes with known intrinsics (runs on the pod).

From the team's recon_mapanything.py (Sandviksbodene / Mexico pod-scripts), cut down for robot keyframes: every
image in --frames goes in (the laptop already picked them), intrinsics come from --intrinsics (the rectified
camera), the confidence is rank-normalised in float32 (the team's float16 trap), and the output is
    raw.npz     cams2world (N,4,4, OpenCV cam-to-world), K (N,3,3), files, proc_w/proc_h, metric scale
    points.ply  coloured cloud, the kept fraction of confident pixels, at most --max-points
    meta.json   timings, model, a check that depth_z through K and the pose lands on pts3d (frame convention)

Usage: mapanything_views.py --frames DIR --intrinsics FILE --out DIR [--model facebook/map-anything-apache]
"""
import argparse, glob, json, math, os, time
os.environ.setdefault("HF_HOME", "/workspace/hf")
import numpy as np
import torch

if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 12 and os.environ.get("CUDNN_FORCE_ON") != "1":
    torch.backends.cudnn.enabled = False  # RunPod's cu128 cuDNN can't initialise on sm_120 (team runpod skill)
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True)
ap.add_argument("--intrinsics", required=True, help="json {width, height, f, cx, cy} of the rectified frames")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="facebook/map-anything-apache")
ap.add_argument("--keep", type=float, default=0.6, help="fraction of valid pixels kept, most confident first")
ap.add_argument("--max-points", type=int, default=1_500_000)
ap.add_argument("--minibatch", type=int, default=None)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
t_start = time.time()
files = sorted(glob.glob(os.path.join(args.frames, "*.jpg")))
intr = json.load(open(args.intrinsics))

from mapanything.models import MapAnything
from mapanything.utils.image import load_images

model = MapAnything.from_pretrained(args.model).to("cuda").eval()
t_model = time.time() - t_start
views = load_images(files)
H, W = views[0]["img"].shape[-2:]
sx, sy = W / intr["width"], H / intr["height"]
if abs(sx - sy) > 0.01:
    raise SystemExit("MapAnything resized %dx%d to %dx%d with a different aspect; send frames in one of its buckets" % (intr["width"], intr["height"], W, H))
K = torch.tensor([[intr["f"] * sx, 0, intr["cx"] * sx], [0, intr["f"] * sy, intr["cy"] * sy], [0, 0, 1]], dtype=torch.float32)
for v in views:
    v["intrinsics"] = K.clone()[None]  # needs the batch dim (team note)
print("views %d at %dx%d, f %.1f px" % (len(views), W, H, float(K[0, 0])), flush=True)

t0 = time.time()
with torch.no_grad():
    preds = model.infer(views, memory_efficient_inference=True, minibatch_size=args.minibatch, use_amp=True,
                        amp_dtype="bf16", apply_mask=True, mask_edges=True)
torch.cuda.synchronize()
t_inf = time.time() - t0
print("inference %.1fs for %d views, peak VRAM %.1f GB" % (t_inf, len(views), torch.cuda.max_memory_allocated() / 1e9), flush=True)


def npf(x):
    x = x[0] if (torch.is_tensor(x) and x.ndim >= 1 and x.shape[0] == 1) else x
    return x.detach().float().cpu().numpy()


pts, conf, poses, Ks, depth = [], [], [], [], []
for p in preds:
    pts.append(npf(p["pts3d"]).reshape(H, W, 3))
    c = npf(p["conf"]).reshape(H, W)
    m = npf(p["mask"]).reshape(H, W) if "mask" in p else np.ones((H, W), np.float32)
    conf.append(np.where(m > 0.5, c, 0.0).astype(np.float32))
    poses.append(npf(p["camera_poses"]).reshape(4, 4))
    Ks.append(npf(p["intrinsics"]).reshape(3, 3))
    depth.append(npf(p["depth_z"]).reshape(H, W))
P, C, T, KK, D = np.stack(pts), np.stack(conf), np.stack(poses), np.stack(Ks), np.stack(depth)
scale = [float(npf(p["metric_scaling_factor"]).reshape(-1)[0]) for p in preds if "metric_scaling_factor" in p]

# frame convention check: depth_z * K^-1 [u v 1] through camera_poses should land on pts3d
u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
errs = []
for i in range(len(P)):
    rays = np.stack([(u - KK[i, 0, 2]) / KK[i, 0, 0], (v - KK[i, 1, 2]) / KK[i, 1, 1], np.ones_like(u)], -1)
    pc = rays * D[i][..., None]
    pw = pc @ T[i, :3, :3].T + T[i, :3, 3]
    ok = C[i] > 0
    if ok.any():
        errs.append(float(np.median(np.linalg.norm(pw[ok] - P[i][ok], axis=1) / np.maximum(D[i][ok], 1e-3))))
conv_err = float(np.median(errs)) if errs else None
print("convention check (OpenCV cam-to-world, relative error): %s" % conv_err, flush=True)

# keep the most confident fraction of valid pixels (rank in float32, mid-rank ties)
valid = C > 0
keep = np.zeros_like(valid)
if valid.any():
    vals = C[valid]
    order = np.sort(vals)
    lo = np.searchsorted(order, C, side="left").astype(np.float64)
    hi = np.searchsorted(order, C, side="right").astype(np.float64)
    rank = (lo + hi) / (2.0 * len(order))
    keep = valid & (rank >= 1.0 - args.keep)
cols_all, pts_all = [], []
for i, f in enumerate(files):
    im = np.asarray(Image.open(f).convert("RGB").resize((W, H)))
    k = keep[i] & (im.sum(-1) > 15)  # the black rim outside the fisheye's field of view
    pts_all.append(P[i][k]); cols_all.append(im[k])
pts_all = np.concatenate(pts_all).astype(np.float32); cols_all = np.concatenate(cols_all).astype(np.uint8)
if len(pts_all) > args.max_points:
    sel = np.random.RandomState(0).choice(len(pts_all), args.max_points, replace=False)
    pts_all, cols_all = pts_all[sel], cols_all[sel]
rec = np.empty(len(pts_all), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
rec["x"], rec["y"], rec["z"] = pts_all.T
rec["red"], rec["green"], rec["blue"] = cols_all.T
with open(os.path.join(args.out, "points.ply"), "wb") as fh:
    fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(pts_all)).encode())
    fh.write(rec.tobytes())
np.savez_compressed(os.path.join(args.out, "raw.npz"), cams2world=T.astype(np.float32), K=KK.astype(np.float32),
                    files=np.array([os.path.basename(f) for f in files]), proc_w=W, proc_h=H,
                    depth=D.astype(np.float16), conf_keep=keep)
span = T[:, :3, 3].max(0) - T[:, :3, 3].min(0)
meta = {"model": args.model, "views": len(files), "proc_wh": [int(W), int(H)], "focal_px": round(float(np.median(KK[:, 0, 0])), 2),
        "metric_scale_factor": round(float(np.median(scale)), 4) if scale else None, "camera_span_m": [round(float(s), 3) for s in span],
        "convention_rel_err": conv_err, "points": int(len(pts_all)), "seconds_model_load": round(t_model, 1),
        "seconds_inference": round(t_inf, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(0)}
json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
print(json.dumps(meta), flush=True)
print("RECON_DONE", flush=True)
