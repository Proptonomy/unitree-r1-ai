"""Files the R1 Depth app bundles, none of them in git (README.md):

  Resources/rect_map.f32   per pixel of the 518 x 336 rectified view, where to sample the robot's raw 1280 x 720 fisheye
                           (u, v as float32 pairs, top-left pixel origin; -1 where the view sees past the lens), the same
                           maps r1ai.recon.geometry.Rectifier uses
  Resources/camera.json    the rectified camera: f, pitch, height above the floor (the bench's live floor scaling numbers)
  Resources/office_walk.mp4  90 s of the robot walking through the office (session 20261103-140555, 45-135 s, raw fisheye)
  Models/                  Depth Pro 2 S and B with the 4-frame stateful window, and S single-frame (out/coreml, Apple research licence)
  check/                   a robot frame and Python's depth for it, for check.sh (the Swift core against new_models.DP2CoreML)

usage (from tools/depth_bench): .venv/bin/python avp_depth/prepare.py
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.argv = ["x"]
import numpy as np  # noqa: E402
import gt_wall_eval as gw  # noqa: E402
import new_models as nm  # noqa: E402
from r1ai.recon.geometry import R1_CAM_HEIGHT_M, Rectifier, r1_fisheye, rectify_maps  # noqa: E402
from r1ai.recon.live import floor_scale  # noqa: E402

W, H, SW, SH = 518, 336, 1280, 720
VIDEO = Path.home() / ".r1ai/sessions/20261103-140555/feed-140615.mp4"


def main():
    res, models, check = HERE / "Resources", HERE / "Models", HERE / "check"
    for d in (res, models, check):
        d.mkdir(exist_ok=True)
    src = r1_fisheye(SW, SH)
    pin = Rectifier(src, W, H, 110.0).pinhole
    u, v, ok = rectify_maps(src, pin)
    m = np.stack([u, v], -1).astype(np.float32)
    m[~ok] = -1
    m.tofile(res / "rect_map.f32")
    cam = {"width": W, "height": H, "f": pin.f, "pitch_deg": pin.pitch_deg, "height_m": R1_CAM_HEIGHT_M,
           "src_width": SW, "src_height": SH, "pad_width": 544, "pad_height": 352}
    (res / "camera.json").write_text(json.dumps(cam, indent=1))
    if not (res / "office_walk.mp4").exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "45", "-t", "90", "-i", str(VIDEO), "-r", "15", "-an",
                        "-c:v", "hevc_videotoolbox", "-b:v", "2500k", "-tag:v", "hvc1", str(res / "office_walk.mp4")], check=True)
    for name in ("depthpro2-s_352x544_w4.mlpackage", "depthpro2-b_352x544_w4.mlpackage", "depthpro2-s_352x544_w1.mlpackage"):
        if not (models / name).exists():
            shutil.copytree(HERE.parent / "out" / "coreml" / name, models / name)

    # the reference: the 2.00 m wall capture's frame through Python's Core ML path (S, single frame), before and after
    # the live floor scaling, with the camera numbers the app uses (upright, taped height), so only the code differs
    c = [c for c in gw.captures() if "2.00" in c["name"]][0]
    shutil.copy(c["frame"], check / "frame.jpg")
    vw = gw.view(c)
    vw["pin"] = pin
    raw = np.asarray(nm.DP2CoreML("cpu", "s", 1, "gpu")(vw), np.float32)
    d, info = floor_scale(raw, vw["ok"] & np.isfinite(raw), pin, "metric", power=False)
    raw.tofile(check / "py_raw.f32")
    d.astype(np.float32).tofile(check / "py_scaled.f32")
    (check / "py_info.json").write_text(json.dumps(info))
    shutil.copytree(HERE.parent / "out" / "coreml" / "depthpro2-s_352x544_w1.mlpackage", check / "s_w1.mlpackage", dirs_exist_ok=True)
    print("ok", cam, info)


if __name__ == "__main__":
    main()
