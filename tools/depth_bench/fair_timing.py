"""Fair Mac timing of the practical depth models: the network's forward pass only, the same rectified robot frame,
every model loaded at once and timed in interleaved rounds (so they share the machine's load and heat), fp32 and fp16
on MPS. gt_wall_eval's "ms" timed each model through its own wrapper (DA3's inference() resizes on the CPU and converts
its output; YOLO went through Ultralytics' predict; MoGe through the live wrapper with two heads stripped), which is not
like for like. The live YOLO path (CoreML via ONNX, Depth("yolo")) is timed whole, for reference.

usage: fair_timing.py [rounds]   -> out/fair_timing.json + a table
"""
import json, os, statistics, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
sys.argv = ["x"]
import new_models as nm  # noqa: E402,F401  (src/ on sys.path)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from r1ai.recon.geometry import Rectifier, r1_fisheye  # noqa: E402

DEV = "mps"
FRAME = sorted((Path.home() / ".r1ai/robot-checks/depth-gt-20261103/04_wall_2.00m").glob("frame_*.jpg"))[5]
raw = np.asarray(Image.open(FRAME).convert("RGB"))
RGB, _ = Rectifier(r1_fisheye(1280, 720), 518, 336, 110.0)(raw)


def sync():
    torch.mps.synchronize()


def build():
    """name -> (callable with no arguments running one forward pass, input description)"""
    out = {}
    from ultralytics import YOLO
    y = YOLO(str(Path(__file__).parent / "yolo26n-depth.pt")).model.to(DEV).eval()
    x_y = torch.rand(1, 3, 512, 512, device=DEV)
    y16 = YOLO(str(Path(__file__).parent / "yolo26n-depth.pt")).model.to(DEV).eval().half()
    out["yolo26n_512 fp32"] = (lambda: y(x_y), "512 x 512 px")
    out["yolo26n_512 fp16"] = (lambda: y16(x_y.half()), "512 x 512 px")

    from moge.model.v2 import MoGeModel
    mg = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal").to(DEV).eval()
    for h in ("normal_head", "mask_head"):
        if hasattr(mg, h):
            delattr(mg, h)
    x_m = torch.from_numpy(RGB).to(DEV).permute(2, 0, 1).float()[None] / 255
    out["moge2_s_300 fp32"] = (lambda: mg.forward(x_m, num_tokens=300), "300 tokens")
    out["moge2_s_300 fp16"] = (lambda: _autocast(lambda: mg.forward(x_m, num_tokens=300)), "300 tokens")

    from transformers import AutoModelForDepthEstimation
    da2 = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf").to(DEV).eval()
    x_d = torch.rand(1, 3, 336, 518, device=DEV)
    out["da2_metric fp32"] = (lambda: da2(pixel_values=x_d), "336 x 518 px (888 tokens)")
    out["da2_metric fp16"] = (lambda: _autocast(lambda: da2(pixel_values=x_d)), "336 x 518 px (888 tokens)")

    from depth_anything_3.api import DepthAnything3
    da3 = DepthAnything3.from_pretrained("depth-anything/DA3-SMALL").to(DEV).eval()
    for res in (504, 336):
        imgs_cpu, ex, ix = da3._preprocess_inputs([RGB], None, None, res, "upper_bound_resize")
        imgs, ex_t, in_t = da3._prepare_model_inputs(imgs_cpu, ex, ix)
        shape = "x".join(str(s) for s in imgs.shape[-2:])
        f = (lambda imgs=imgs: da3.forward(imgs, None, None, [], False, False, "saddle_balanced"))
        out[f"da3s_{res} fp32"] = (f, f"{shape} px")
        out[f"da3s_{res} fp16"] = ((lambda f=f: _autocast(f)), f"{shape} px")

    # Depth Pro 2 (2026-11-21): network only (predict_inverse_depth; f given, so no FOV estimator), its default bf16
    # autocast, at the live view and at 2x (re-rectified from the raw frame, as new_models.DP2 scale=2)
    from depth_pro_2 import create_model_and_transforms
    rgb2, _ = Rectifier(r1_fisheye(1280, 720), 1036, 672, 110.0)(raw)
    for z in "sblh":
        m, tf = create_model_and_transforms(f"depthpro2-{z}", device=DEV)
        for tag, img in (("", RGB), ("_2x", rgb2)):
            x = tf(img)[None]
            out[f"dp2_{z}{tag} bf16"] = ((lambda m=m, x=x: m.predict_inverse_depth(x)), "x".join(map(str, img.shape[:2])) + " px")

    from r1ai.recon.live import Depth
    live = Depth("yolo", device=DEV)
    out["yolo26n_512 live CoreML (whole call)"] = (lambda: live(RGB), "512 x 512, ONNX -> CoreML, incl. resize")
    return out


def _autocast(f):
    with torch.autocast("mps", dtype=torch.float16):
        return f()


def main():
    models = build()
    times = {k: [] for k in models}
    with torch.no_grad():
        for k, (f, _) in models.items():  # warm-up (and fail early on any that can't run)
            try:
                for _ in range(5):
                    f()
                sync()
            except Exception as e:
                print(k, "failed:", type(e).__name__, str(e)[:120])
                times.pop(k)
        for _ in range(ROUNDS):
            for k in list(times):
                f = models[k][0]
                sync()
                t0 = time.perf_counter()
                f()
                sync()
                times[k].append(1000 * (time.perf_counter() - t0))
    res = {k: {"median_ms": round(statistics.median(v), 1), "p90_ms": round(float(np.percentile(v, 90)), 1),
               "input": models[k][1]} for k, v in times.items()}
    (Path(__file__).parent / "out" / "fair_timing.json").write_text(json.dumps(res, indent=1))
    print("%-40s %8s %8s  %s" % ("model", "median", "p90", "input"))
    for k, r in res.items():
        print("%-40s %8.1f %8.1f  %s" % (k, r["median_ms"], r["p90_ms"], r["input"]))


if __name__ == "__main__":
    main()
