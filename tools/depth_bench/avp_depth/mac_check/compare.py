"""check.sh's comparison: the Swift port's depth against Python's for the same robot frame and model."""
import json, os, sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
C = Path(__file__).parent.parent / "check"
sys.path.insert(0, str(C.parent.parent))
sys.argv = ["x"]
import numpy as np  # noqa: E402
import gt_wall_eval as gw  # noqa: E402

H, W = 336, 518
c = [c for c in gw.captures() if "2.00" in c["name"]][0]
v = gw.view(c)
gt, wall, floor = gw.truth(c, v)
rgb_sw = np.fromfile(C / "swift_rgba.u8", np.uint8).reshape(H, W, 4)[..., :3].astype(int)
print("rectified image, Swift vs Python: max |diff| %d, mean %.3f grey levels" % (np.abs(rgb_sw - v["rect"]).max(), np.abs(rgb_sw - v["rect"]).mean()))
out = {}
for k in ("raw", "scaled"):
    py, sw = (np.fromfile(C / f"{s}_{k}.f32", np.float32).reshape(H, W) for s in ("py", "swift"))
    ok = np.isfinite(py) & np.isfinite(sw)
    rel = np.abs(sw[ok] / py[ok] - 1)
    out[k] = {"median_rel": float(np.median(rel)), "p99_rel": float(np.percentile(rel, 99)),
              "nan_mismatch": int((np.isfinite(py) != np.isfinite(sw)).sum())}
    if k == "scaled":
        out[k]["wall_swift"], out[k]["wall_python"] = gw.stats(sw, gt, wall), gw.stats(py, gt, wall)
print(json.dumps(out, indent=1), "\npython floor fit:", (C / "py_info.json").read_text())
