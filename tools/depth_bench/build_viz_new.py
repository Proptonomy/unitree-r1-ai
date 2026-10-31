"""Data for the R1 Depth Lab page (index.html) from new_models.py's outputs: the YOLO26-depth sizes, MoGe-2 300 (live
layer, unused heads dropped), UniK3D ViT-S and Depth Anything 3 Small, next to the models build_viz.py already drew.

Writes into <viz dir> (default viz/):
- lidar/<key>.png, lidar/<key>_err.png: depth on the LiDAR frame (scaled once to the LiDAR) and its error, as real_eval.py
- img/<frame>_<key>.png: per-frame lobby depth, one global scale to MapAnything's metric reference, as build_viz.py
- speed_accuracy.json, live_choice.json: the page's existing files with rows added (read from <current dir>, the
  published copies)
- yolo_sizes.json: every YOLO26 size and input with speed, accuracy, consistency and memory
- frame_models.json: time per frame for every model in "Depth per frame", and the extra tiles
- lingbot.json: LingBot-Map (lingbot_eval.py) next to MoGe-2 300, YOLO26n 512 and DA3 Small, when its results exist

usage: build_viz_new.py <current dir> [viz dir] [extra scores.json ...]
  (the extra scores.json are new_models.py runs whose model folders are linked into out/new, e.g. UniK3D and DA3)
"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.argv, ARGS = ["x"], sys.argv[1:]
import bench  # noqa: E402

ROOT = Path(__file__).parent
NEW = ROOT / "out" / "new"
CUR = Path(ARGS[0])
VIZ = Path(ARGS[1]) if len(ARGS) > 1 else ROOT / "viz"
EXTRA_SCORES = [Path(p) for p in ARGS[2:]]
SIZES = [f"yolo26{z}_{i}" for z in "nsmlx" for i in (512, 768)]
PARAMS = {"n": 6.4, "s": 13.2, "m": 23.3, "l": 27.7, "x": 57.0}
FRAME_EXTRA = [("moge300", "MoGe-2 ViT-S, 300 tokens (live until 31 Oct)"),
               *[(f"yolo26{z}_512", f"YOLO26{z}-depth 512" + (" (live since 31 Oct)" if z == "n" else "")) for z in "nsmlx"],
               ("unik3d_s_rect", "UniK3D ViT-S"), ("da3s_504", "Depth Anything 3 Small")]
LIDAR_ROWS = ["moge300", *[f"yolo26{z}_512" for z in "nsmlx"]]
LINGBOT = NEW / "lingbot_fp16_mps.json"  # lingbot_eval.py --dtype fp16 (same accuracy as fp32, faster)
if LINGBOT.exists():
    FRAME_EXTRA.append(("lingbot_s2", "LingBot-Map, streaming"))
    LIDAR_ROWS.append("lingbot_single")


def turbo(x):
    x = np.clip(x, 0, 1)[..., None]
    c = np.array([[0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
                  [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
                  [0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973]])
    p = np.stack([x ** i for i in range(6)], -1)[..., 0, :]
    return (np.clip(p @ c.T, 0, 1) * 255).astype(np.uint8)


def depth_rgb(d, ok):
    img = turbo((1 / np.clip(d, 0.4, 8) - 1 / 8) / (1 / 0.4 - 1 / 8))
    img[~(ok & np.isfinite(d))] = (40, 40, 46)
    return img


def lidar_images():
    """real_eval.py's drawing: one median ratio over every valid pixel, error white 0 % to red 30 %."""
    (VIZ / "lidar").mkdir(parents=True, exist_ok=True)
    lid = np.load(ROOT / "lidar/real/lidar_depth.npy").astype(np.float64)
    rect_ok = np.asarray(Image.open(ROOT / "lidar/real_rect.jpg").convert("L")) > 0
    valid = rect_ok & np.isfinite(lid) & (lid > 0.2) & (lid < 8)
    out = {}
    for k in LIDAR_ROWS:
        d = np.load(NEW / k / "lidar.npy").astype(np.float64)
        m = valid & np.isfinite(d) & (d > 0)
        ratio = float(np.median(d[m] / lid[m]))
        e = np.full(d.shape, np.nan)
        e[m] = np.abs(d[m] / ratio - lid[m]) / lid[m]
        Image.fromarray(depth_rgb(d / ratio, valid | np.isfinite(d))).save(VIZ / "lidar" / f"{k}.png", optimize=True)
        x = np.clip(np.nan_to_num(e, nan=0) / 0.30, 0, 1)
        img = np.stack([255 - x * 30, 255 - x * 190, 255 - x * 230], -1).astype(np.uint8)
        img[~m] = (60, 60, 66)
        Image.fromarray(img).save(VIZ / "lidar" / f"{k}_err.png", optimize=True)
        out[k] = round(float(np.nanmean(e[m])), 4)
    return out


def frame_images():
    """build_viz.py's drawing: one global scale per model to MapAnything's depth x its alignment scale."""
    (VIZ / "img").mkdir(parents=True, exist_ok=True)
    frames, _ = bench.load_frames()
    raw = np.load(bench.SESSION / "recon/raw/raw.npz")
    scale = json.loads((bench.SESSION / "recon/meta.json").read_text())["alignment"]["scale"]
    for k, _ in FRAME_EXTRA:
        D = [np.load(NEW / k / f"{f['name']}.npy").astype(np.float32) for f in frames]
        r = []
        for i, d in enumerate(D):
            ref = raw["depth"][i].astype(np.float32) * scale
            m = raw["conf_keep"][i] & np.isfinite(d) & (d > 0) & (ref > 0.3) & (ref < 6)
            r.append(ref[m] / d[m])
        gs = float(np.median(np.concatenate(r)))
        for f, d in zip(frames, D):
            ok = np.isfinite(d) & (d > 0) & f["valid"]
            Image.fromarray(depth_rgb(np.where(ok, d * gs, np.nan), ok)).save(VIZ / "img" / f"{f['name'][:-4]}_{k}.png", optimize=True)


def main():
    scores = {}
    for p in [NEW / "scores.json", *EXTRA_SCORES]:
        scores.update(json.loads(p.read_text()))
    cons = json.loads((NEW / "consistency.json").read_text())
    mem = json.loads((NEW / "memory.json").read_text())
    tg = json.loads((NEW / "timing_mps_sizes.json").read_text())
    tc = json.loads((NEW / "timing_cpu_sizes.json").read_text())
    all_px = lidar_images()
    frame_images()

    # every YOLO26 size and input
    rows = []
    for k in [*SIZES, "moge300"]:
        s = scores[k]
        z, i = (k[6], int(k.split("_")[1])) if k.startswith("yolo") else (None, None)
        rows.append({"key": k, "label": f"YOLO26{z}-depth {i}" if z else "MoGe-2 ViT-S 300 (unused heads dropped)",
                     "params_m": PARAMS[z] if z else 35.1, "input": f"{i}×{i} (stretched)" if z else "196×308",
                     "mac_gpu_ms": tg[k]["ms_median"], "mac_gpu_x_moge": tg[k]["ratio_to_moge300"],
                     "mac_cpu_ms": tc[k]["ms_median"], "mac_cpu_x_moge": tc[k]["ratio_to_moge300"],
                     "lidar": s["lidar"]["floor+walls"]["absrel_shape"], "lidar_floor": s["lidar"]["floor"]["absrel_shape"],
                     "lidar_walls": s["lidar"]["walls"]["absrel_shape"], "obstacles_cm": s["distance"]["obstacles_3m"]["median_cm"],
                     "bias_pct": s["distance"]["obstacles_3m"]["bias_pct"], "floor_inliers": s["distance"]["floor_inliers"],
                     "lobby": s["lobby"]["absrel_scaled"], "cam_height": s["lobby"]["cam_height_med"],
                     "disagree": cons[k]["floor_scaled"]["warp_median_rel"], "scale_spread": cons[k]["scale_cv"],
                     "rss_mb": mem.get(k, {}).get("peak_rss_mb")})
    load = {"mps": [round(x) for x in tg["_load"]], "cpu": [round(x) for x in tc["_load"]]}
    (VIZ / "yolo_sizes.json").write_text(json.dumps({"rows": rows, "load": load}, indent=1))

    # the speed / accuracy chart and table: MoGe 300 and the five sizes at 512 (the live input)
    sa = json.loads((CUR / "speed_accuracy.json").read_text())
    sa["rows"] = [r for r in sa["rows"] if r["id"] not in LIDAR_ROWS]
    lb = json.loads(LINGBOT.read_text()) if LINGBOT.exists() else None
    for k in LIDAR_ROWS:
        if k == "lingbot_single":
            s = lb["lidar_single_view"]
            sa["rows"].append({"id": k, "label": "LingBot-Map, one view", "short": "LingBot-Map", "platform": "mac",
                               "where": "Mac GPU (fp16, one frame)", "ms": s["timing"]["scale_step_ms"], "img": k,
                               "absrel": s["floor+walls"]["absrel_shape"], "delta1": s["floor+walls"]["delta1"],
                               "scale": s["floor+walls"]["scale_ratio"], "floor": s["floor"]["absrel_shape"],
                               "walls": s["walls"]["absrel_shape"], "all": all_px[k]})
            continue
        s = scores[k]["lidar"]
        sa["rows"].append({"id": k, "label": "MoGe-2 ViT-S, 300 tokens" if k == "moge300" else f"YOLO26{k[6]}-depth 512",
                           "short": "MoGe-2 ViT-S 300" if k == "moge300" else f"YOLO26{k[6]}", "platform": "mac",
                           "where": "Mac GPU (31 Oct, interleaved run)", "ms": tg[k]["ms_median"], "img": k,
                           "absrel": s["floor+walls"]["absrel_shape"], "delta1": s["floor+walls"]["delta1"],
                           "scale": s["floor+walls"]["scale_ratio"], "floor": s["floor"]["absrel_shape"],
                           "walls": s["walls"]["absrel_shape"], "all": all_px[k]})
    for r in sa["rows"]:  # the models nothing beats on both time and error
        r["pareto"] = not any(o is not r and o["ms"] <= r["ms"] and o["absrel"] <= r["absrel"] and (o["ms"], o["absrel"]) != (r["ms"], r["absrel"])
                              for o in sa["rows"])
    (VIZ / "speed_accuracy.json").write_text(json.dumps(sa, indent=1))

    # distance after floor scaling: the live default joins the table
    lc = json.loads((CUR / "live_choice.json").read_text())
    for k in ("yolo26n_512",):
        lc["distance"][k] = scores[k]["distance"]
    (VIZ / "live_choice.json").write_text(json.dumps(lc, indent=1))

    # time per frame for every tile in "Depth per frame"
    speed = {"mapanything": {"ms": 3400 / 11, "where": "A40 GPU, all 11 views at once"},
             "moge_s": {"ms": 346.0, "where": "Mac GPU, full resolution"},
             "npu_fp16": {"ms": 288.5, "where": "robot NPU (600-token build, measured)"},
             "npu_i8": {"ms": 208.9, "where": "robot NPU (measured)"},
             "depthpro": {"ms": 6268.9, "where": "Mac GPU"}, "da2": {"ms": 36.2, "where": "Mac GPU"},
             "unik3d_s_rect": {"ms": 78.0, "where": "Mac GPU, alone"}, "da3s_504": {"ms": 66.0, "where": "Mac GPU, alone"}}
    for k in ["moge300", *[f"yolo26{z}_512" for z in "nsmlx"]]:
        speed[k] = {"ms": tg[k]["ms_median"], "where": "Mac GPU, interleaved"}
    if lb:
        speed["lingbot_s2"] = {"ms": float(np.median(lb["lingbot_s2"]["timing"]["stream_ms"])), "where": "Mac GPU fp16, per streamed frame"}
        # LingBot-Map next to the models it would replace or join
        cons_old = {}
        for p in EXTRA_SCORES:
            c = p.parent / "consistency.json"
            if c.exists():
                cons_old.update(json.loads(c.read_text()))
        cmp = []
        for k, label in (("moge300", "MoGe-2 ViT-S 300"), ("yolo26n_512", "YOLO26n-depth 512"), ("da3s_504", "Depth Anything 3 Small, one view")):
            c = cons.get(k) or cons_old.get(k, {})
            cmp.append({"key": k, "label": label, "lobby": scores[k]["lobby"]["absrel_scaled"],
                        "disagree": c.get("floor_scaled", {}).get("warp_median_rel"), "scale_spread": c.get("scale_cv"),
                        "lidar": scores[k]["lidar"]["floor+walls"]["absrel_shape"], "obstacles_cm": scores[k]["distance"]["obstacles_3m"]["median_cm"],
                        "ms": speed.get(k, {}).get("ms"), "poses": None})
        l2, ls = lb["lingbot_s2"], lb["lidar_single_view"]
        cmp.append({"key": "lingbot", "label": "LingBot-Map, streaming", "lobby": l2["lobby"]["absrel_scaled"],
                    "disagree": l2["consistency"]["floor_scaled_warp_median_rel"], "scale_spread": l2["consistency"]["raw_scale_cv"],
                    "lidar": ls["floor+walls"]["absrel_shape"], "obstacles_cm": ls["distance"]["obstacles_3m_median_cm"],
                    "ms": speed["lingbot_s2"]["ms"], "poses": l2["pose_vs_mapanything"], "focal_px": l2["focal_px_med"],
                    "stream_long": lb.get("stream_long"), "single_ms": ls["timing"]["scale_step_ms"], "peak_rss_gb": lb.get("peak_rss_gb")})
        (VIZ / "lingbot.json").write_text(json.dumps({"rows": cmp}, indent=1))
    (VIZ / "frame_models.json").write_text(json.dumps({"speed": speed, "extra": [{"key": k, "label": l} for k, l in FRAME_EXTRA]}, indent=1))
    print("wrote", VIZ)


if __name__ == "__main__":
    main()
