"""Assets for the depth comparison page: per-frame RGB + depth images, fused point clouds per model, costmaps, metrics."""
import json, shutil, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.argv = ["x"]
import bench  # noqa: E402
import fuse  # noqa: E402
from r1ai.recon.geometry import backproject  # noqa: E402
from r1ai.recon.live import edge_mask  # noqa: E402

ROOT = Path(__file__).parent
VIZ = ROOT / "viz"
MODELS = [  # (key, label, source npy prefix or "mapanything")
    ("mapanything", "MapAnything (multi-view reference)", "mapanything"),
    ("moge_s", "MoGe-2 ViT-S, Mac", "moge2_vits_fov"),
    ("npu_fp16", "MoGe-2 ViT-S, NPU FP16 (simulated)", "moge2_vits600_npu_fp16_sim"),
    ("npu_i8", "MoGe-2 ViT-S, NPU INT8 (simulated)", "moge2_vits600_npu_i8_sim"),
    ("depthpro", "Depth Pro", "depthpro"),
    ("da2", "Depth Anything V2 Small (in use today)", "da2_metric_raw"),
]


def turbo(x):
    """Google's Turbo colormap (polynomial fit), x in 0..1 -> uint8 RGB."""
    x = np.clip(x, 0, 1)[..., None]
    c = np.array([[0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
                  [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
                  [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973]])
    p = np.stack([x ** i for i in range(6)], -1)[..., 0, :]
    return (np.clip(p @ c.T, 0, 1) * 255).astype(np.uint8)


def main():
    if VIZ.exists():
        shutil.rmtree(VIZ)
    (VIZ / "img").mkdir(parents=True)
    frames, pin = bench.load_frames()
    cams, raw, scale, _ = fuse.load()
    files = [str(f) for f in raw["files"]]
    c2w = {Path(c["file"]).name: np.array(c["c2w"]) for c in cams}
    avail = [m for m in MODELS if m[2] == "mapanything" or (bench.OUT / f"{m[2]}_{files[0]}.npy").exists()]
    meta = {"frames": [], "models": [], "cameras": []}
    for f in frames:
        Image.fromarray(f["rgb"]).save(VIZ / "img" / f"{f['name'][:-4]}_rgb.jpg", quality=85)
        meta["frames"].append(f["name"][:-4])
        T = c2w.get(f["name"])
        if T is not None:
            meta["cameras"].append([round(float(v), 3) for v in T[:3, 3]] + [round(float(v), 3) for v in T[:3, 2]])
    results = json.loads((bench.OUT / "results.json").read_text())
    occ = json.loads((bench.OUT / "occupancy.json").read_text()) if (bench.OUT / "occupancy.json").exists() else {}
    for key, label, src in avail:
        gs = scale if src == "mapanything" else fuse.global_scale(src, raw, scale)
        pts, cols = [], []
        for i, f in enumerate(frames):
            if src == "mapanything":
                d = raw["depth"][i].astype(np.float32) * scale
                ok = raw["conf_keep"][i] & (d > 0)
            else:
                d = np.load(bench.OUT / f"{src}_{f['name']}.npy").astype(np.float32) * gs
                ok = np.isfinite(d) & (d > 0)
            ok &= f["valid"]
            dd = np.where(ok, d, np.nan)
            img = turbo((1 / np.clip(dd, 0.4, 8) - 1 / 8) / (1 / 0.4 - 1 / 8))
            img[~ok] = (40, 40, 46)
            Image.fromarray(img).save(VIZ / "img" / f"{f['name'][:-4]}_{key}.png", optimize=True)
            keep = ok & (d < 6) & edge_mask(np.where(ok, d, np.inf))
            sub = np.zeros_like(keep)
            sub[::2, ::2] = True
            keep &= sub
            T = c2w[f["name"]]
            P = backproject(np.where(keep, d, 0), pin)[keep] @ T[:3, :3].T + T[:3, 3]
            pts.append(P); cols.append(f["rgb"][keep])
        P, C = np.concatenate(pts), np.concatenate(cols)
        z = P[:, 2] < 2.6
        P, C = P[z], C[z]
        k = np.floor(P / 0.02).astype(np.int64)
        _, idx = np.unique(k, axis=0, return_index=True)
        if len(idx) > 150000:
            idx = np.random.default_rng(0).choice(idx, 150000, replace=False)
        P, C = P[idx], C[idx]
        buf = np.round(P * 100).astype(np.int16).tobytes() + C.astype(np.uint8).tobytes()
        import base64
        (VIZ / f"pc_{key}.txt").write_text(base64.b64encode(buf).decode())
        cm = bench.OUT / ("costmap_mapanything.png" if src == "mapanything" else f"costmap_{src}_gs.png")
        if cm.exists():
            shutil.copy(cm, VIZ / "img" / f"costmap_{key}.png")
        r = results.get("mapanything_ref" if src == "mapanything" else src, {})
        o = occ.get("mapanything" if src == "mapanything" else f"{src}+gs", {})
        meta["models"].append({"key": key, "label": label, "points": int(len(P)), "global_scale": round(gs, 3),
                               "metrics": r, "occupancy": o, "costmap": cm.exists()})
        print(key, len(P), "points", flush=True)
    (VIZ / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
