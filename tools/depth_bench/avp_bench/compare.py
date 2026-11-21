"""The Vision Pro's Depth Pro 2 output against the Mac's Core ML output on the same robot frame (the 2.00 m wall capture),
and both against the tape truth, after `build.sh fetch` put the headset's Documents in out/avp/.

usage (from tools/depth_bench): .venv/bin/python avp_bench/compare.py
"""
import json, os, sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.argv = ["x"]
import coremltools as ct  # noqa: E402
import numpy as np  # noqa: E402
import gt_wall_eval as gw  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

AVP = HERE.parent / "out" / "avp"
H, W, HP, WP = 336, 518, 352, 544


def depth(inv, f):
    inv = inv.reshape(HP, WP)[:H, :W].astype(np.float32)
    with np.errstate(divide="ignore"):
        d = f / (W * inv)
    d[~np.isfinite(d) | (inv <= 0)] = np.nan
    return d


def main():
    c = [c for c in gw.captures() if "2.00" in c["name"]][0]
    v = gw.view(c)
    gt, wall, floor = gw.truth(c, v)
    x = np.fromfile(HERE / "Resources" / "frame_352x544.f16", np.float16).reshape(1, 3, HP, WP)
    rows = json.loads((AVP / "results.json").read_text())
    out = {"timing": rows, "outputs": {}}
    for f in sorted(AVP.glob("out_*.f16")):
        name, units = f.stem[4:].rsplit("_", 1)
        dev = depth(np.fromfile(f, np.float16), v["f"])
        mac = None
        if name.endswith("_w1"):  # stateless: the Mac's own prediction on the same input
            m = ct.models.MLModel(str(HERE.parent / "out" / "coreml" / f"{name}.mlpackage"), compute_units=ct.ComputeUnit.CPU_AND_GPU)
            mac = depth(np.asarray(m.predict({"frame": x})["inverse_depth"]), v["f"])
        r = {}
        if mac is not None:
            ok = np.isfinite(dev) & np.isfinite(mac)
            r["vs_mac_median_rel"] = round(float(np.median(np.abs(dev[ok] / mac[ok] - 1))), 4)
        d, _ = floor_scale(dev, v["ok"] & np.isfinite(dev), v["pin"], "metric", power=False)
        r["wall_live"] = gw.stats(d, gt, wall) if d is not None else None
        out["outputs"][f"{name} {units}"] = r
        print(name, units, r)
    (AVP / "compare.json").write_text(json.dumps(out, indent=1))
    print("\n%-26s %5s %10s %10s" % ("model", "units", "ms median", "p90"))
    for r in rows:
        print("%-26s %5s %10.1f %10.1f %s" % (r["model"], r["units"], r["ms_median"], r["ms_p90"], r.get("error") or ""))


if __name__ == "__main__":
    main()
