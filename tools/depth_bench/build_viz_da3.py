"""Data for the R1 Depth Lab page's Depth Anything 3 section (index.html, "Depth Anything 3: every size"): every DA3
checkpoint next to MoGe-2 300 and YOLO26n 512, from new_models.py's score / consistency / timing outputs and
close_range.py's button test. Writes <viz dir>/da3.json (default viz/). With the published speed_accuracy.json, also
adds the DA3 models to the speed / accuracy chart (<viz dir>/speed_accuracy.json) and draws their LiDAR depth and error
images (<viz dir>/lidar/<key>.png, _err.png) like build_viz_new.py. Their times go on the chart as their ratio to MoGe-2
300 in the same rounds times MoGe-2 300's time on the chart, so all the 31 Oct points share one scale.

usage: build_viz_da3.py [viz dir] [published speed_accuracy.json]
"""
import json, struct, sys
from pathlib import Path

ROOT = Path(__file__).parent
NEW = ROOT / "out" / "new"
VIZ = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "viz"
CUR_SA = Path(sys.argv[2]) if len(sys.argv) > 2 else None
CHART = [("da3s_504", "Depth Anything 3 Small", "DA3 Small"), ("da3b_504", "Depth Anything 3 Base", "DA3 Base"),
         ("da3l_504", "Depth Anything 3 Large 1.1", "DA3 Large"), ("da3mono_l_504", "Depth Anything 3 Mono Large", "DA3 Mono L"),
         ("da3metric_l_504", "Depth Anything 3 Metric Large", "DA3 Metric L")]
HF = Path.home() / ".cache/huggingface/hub"
ROWS = [("moge300", "MoGe-2 ViT-S 300 tokens", None), ("yolo26n_512", "YOLO26n-depth 512 (live)", None),
        ("da3s_504", "DA3 Small", "DA3-SMALL"), ("da3b_504", "DA3 Base", "DA3-BASE"), ("da3l_504", "DA3 Large 1.1", "DA3-LARGE-1.1"),
        ("da3mono_l_504", "DA3 Mono Large", "DA3MONO-LARGE"), ("da3metric_l_504", "DA3 Metric Large", "DA3METRIC-LARGE"),
        ("da3metric_l_336", "DA3 Metric Large, 336 px", "DA3METRIC-LARGE")]
PARAMS_M = {"moge300": 35.0, "yolo26n_512": 6.4}  # docs/depth-models.md
CLOSE = [("moge", "MoGe-2 ViT-S 300 tokens"), ("yolo", "YOLO26n-depth 512 (live)"), ("da3s_504", "DA3 Small"), ("da3b_504", "DA3 Base"),
         ("da3l_504", "DA3 Large 1.1"), ("da3mono_l_504", "DA3 Mono Large"), ("da3metric_l_504", "DA3 Metric Large, floor-scaled"),
         ("da3metric_l_504_own", "DA3 Metric Large, its own metres")]


def params_m(repo):
    """Parameter count from the safetensors header (no torch needed)."""
    f = next((HF / f"models--depth-anything--{repo}" / "snapshots").glob("*/model.safetensors"))
    with open(f, "rb") as fh:
        head = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    n = 0
    for k, v in head.items():
        if k != "__metadata__":
            p = 1
            for d in v["shape"]:
                p *= d
            n += p
    return round(n / 1e6, 1)


def main():
    scores = json.loads((NEW / "scores.json").read_text())
    cons = json.loads((NEW / "consistency.json").read_text())
    timing = json.loads((NEW / "timing_mps.json").read_text())
    close = json.loads((ROOT / "out" / "close_range.json").read_text())
    prev = {"yolo26n_512": 13.8}  # retest 2026-10-31 01:00, alone (not in this timing round)
    rows = []
    for key, label, repo in ROWS:
        s, c = scores.get(key), cons.get(key, {})
        if s is None:
            continue
        L, D, lb = s["lidar"]["floor+walls"], s["distance"], s["lobby"]
        t = timing.get(key, {})
        rows.append({"key": key, "label": label, "params_m": params_m(repo) if repo else PARAMS_M[key],
                     "mac_gpu_ms": t.get("ms_median", prev.get(key)), "x_moge": t.get("ratio_to_moge300"),
                     "lidar": L["absrel_shape"], "metric": key.startswith(("moge", "yolo", "da3metric")),  # the rest are up to scale
                     "raw_scale": L["scale_ratio"],
                     "obstacles_cm": D["obstacles_3m"]["median_cm"], "near_cm": D.get("0.3-1.0 m median_cm"),
                     "lobby": lb["absrel_scaled"], "cam_height": lb["cam_height_med"], "tilt_deg": lb["tilt_err_deg_med"],
                     "disagree": c.get("floor_scaled", {}).get("warp_median_rel")})
    dists = [r["dist"] for r in close["moge"]]
    cl = [{"key": k, "label": lab, "err_cm": [r.get("err_3d_cm") for r in close[k]]} for k, lab in CLOSE if k in close]
    out = {"rows": rows, "close": {"dists": dists, "rows": cl}, "timing_load": timing.get("_load")}
    VIZ.mkdir(parents=True, exist_ok=True)
    (VIZ / "da3.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if CUR_SA:
        chart(scores, timing)


def chart(scores, timing):
    sys.argv = ["x", str(CUR_SA.parent), str(VIZ)]
    import build_viz_new as bv  # noqa: E402  (its LiDAR drawing; it reads its paths from argv on import)
    bv.LIDAR_ROWS = [k for k, _, _ in CHART]
    all_px = bv.lidar_images()
    sa = json.loads(CUR_SA.read_text())
    moge_ms = next(r["ms"] for r in sa["rows"] if r["id"] == "moge300")
    sa["rows"] = [r for r in sa["rows"] if r["id"] not in all_px]
    for k, label, short in CHART:
        L, x = scores[k]["lidar"], timing[k]["ratio_to_moge300"]
        sa["rows"].append({"id": k, "label": label, "short": short, "platform": "mac",
                           "where": f"Mac GPU (31 Oct, {x:.1f}× MoGe-2 300 in the same rounds)", "ms": round(moge_ms * x, 1), "img": k,
                           "absrel": L["floor+walls"]["absrel_shape"], "delta1": L["floor+walls"]["delta1"],
                           "scale": L["floor+walls"]["scale_ratio"], "relative": "metric" not in k,
                           "floor": L["floor"]["absrel_shape"], "walls": L["walls"]["absrel_shape"], "all": all_px[k]})
    for r in sa["rows"]:  # the models nothing beats on both time and error
        r["pareto"] = not any(o is not r and o["ms"] <= r["ms"] and o["absrel"] <= r["absrel"] and (o["ms"], o["absrel"]) != (r["ms"], r["absrel"])
                              for o in sa["rows"])
    (VIZ / "speed_accuracy.json").write_text(json.dumps(sa, indent=1))
    print("chart:", [(r["id"], r["ms"], r["absrel"], r["pareto"]) for r in sa["rows"] if r["id"] in all_px])


if __name__ == "__main__":
    main()
