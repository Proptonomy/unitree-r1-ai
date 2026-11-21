"""Is Depth Pro 2's streamed depth as accurate as one frame at a time? (2026-11-21)

video_bench's flicker only says the depth is steady, not that it is right. Here, per tape-measured wall capture
(gt_wall_eval's data, 12 frames each, robot standing still): a fresh unbuffered stream steps through the capture's
frames in order, and the last frame is scored exactly as gt_wall_eval does (wall error after the live floor scaling,
shape). The same last frame through single-frame inference is the comparison.

Any new_models name works (2026-11-21, Core ML): each model sees the capture's frames in order (reset() first if it
streams) and the last one is scored, so single-frame models are scored on the same frame.

usage: dp2_stream_walls.py [sizes...]   (default: s b)  -> out/dp2/stream_walls.json + a table
       dp2_stream_walls.py --models name...             -> out/dp2/stream_walls_models.json
"""
import json, os, sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
NAMES = sys.argv[2:] if sys.argv[1:2] == ["--models"] else None
SIZES = [] if NAMES else (sys.argv[1:] or ["s", "b"])
sys.argv = ["x"]
import gt_wall_eval as gw  # noqa: E402
import numpy as np  # noqa: E402
import new_models as nm  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

OUT = Path(__file__).parent / "out" / "dp2"
OUT.mkdir(parents=True, exist_ok=True)


def score(pred, c, v, gt, wall, floor):
    d, _ = floor_scale(pred, v["ok"] & np.isfinite(pred), v["pin"], "metric", power=False)
    row = {"live_wall": gw.stats(d, gt, wall) if d is not None else None}
    both = (wall | floor) & np.isfinite(pred) & (pred > 0)
    s = float(np.nanmedian(gt[both] / pred[both]))
    row["shape"] = gw.stats(pred * s, gt, wall | floor)
    return row


def main():
    res = {}
    caps = [c for c in gw.captures() if "0.50" not in c["name"]]  # no floor in view at 0.50 m: scaling fails for all
    for z in SIZES:
        single, stream = nm.DP2(gw.DEV, z), nm.DP2(gw.DEV, z, stream=True)
        for c in caps:
            frames = sorted(Path(c["frame"]).parent.glob("frame_*.jpg"))
            stream.reset()
            for f in frames:
                v = gw.view({**c, "frame": f})
                ds = stream(v)
            gt, wall, floor = gw.truth(c, v)
            res.setdefault(f"dp2_{z}", {})[c["name"]] = score(np.asarray(single(v), np.float32), c, v, gt, wall, floor)
            res.setdefault(f"dp2_{z}_stream", {})[c["name"]] = score(np.asarray(ds, np.float32), c, v, gt, wall, floor)
            print(z, c["name"], res[f"dp2_{z}"][c["name"]], res[f"dp2_{z}_stream"][c["name"]], flush=True)
    for n in NAMES or []:
        m = nm.make(n, gw.DEV)
        for c in caps:
            if hasattr(m, "reset"):
                m.reset()
            for f in sorted(Path(c["frame"]).parent.glob("frame_*.jpg")):
                v = gw.view({**c, "frame": f})
                d = m(v)
            gt, wall, floor = gw.truth(c, v)
            res.setdefault(n, {})[c["name"]] = score(np.asarray(d, np.float32), c, v, gt, wall, floor)
        print(n, "done", flush=True)
        del m
    (OUT / ("stream_walls_models.json" if NAMES else "stream_walls.json")).write_text(json.dumps(res, indent=1))
    print("\n%-14s %10s %8s %8s" % ("model", "wall err", "bias", "shape"))
    for n, per in res.items():
        w = [r["live_wall"]["err_pct"] for r in per.values() if r["live_wall"]]
        b = [r["live_wall"]["bias_pct"] for r in per.values() if r["live_wall"]]
        s = [r["shape"]["err_pct"] for r in per.values()]
        print("%-14s %9.1f%% %+7.1f%% %7.1f%%" % (n, np.mean(w), np.mean(b), np.mean(s)))


if __name__ == "__main__":
    main()
