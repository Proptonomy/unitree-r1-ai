"""Depth Pro 2 through Core ML on this Mac: GPU vs Neural Engine, interleaved, idle and with the GPU busy (2026-11-21).

On a Vision Pro the GPU renders the scene all the time, so what matters there is whether the model keeps its speed
with the GPU loaded, and the Neural Engine is the unit that rendering doesn't use. "busy" runs a second process
doing large fp16 matmuls on the GPU (MPS) non-stop while the same rounds are timed again.

Every package in out/coreml (see new_models.DP2CoreML), each on CPU_AND_GPU and CPU_AND_NE, the robot frame padded
to 352 x 544, 40 interleaved rounds after a warm-up; stateful (w4) packages keep one state. PyTorch MPS Depth Pro 2 S
(the 18 ms of fair_timing.py) and the live DA3 Small 336 for reference.

usage: coreml_timing.py [rounds]   -> out/coreml/timing.json + a table
"""
import json, os, statistics, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
sys.argv = ["x"]
import coremltools as ct  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import gt_wall_eval as gw  # noqa: E402
import new_models as nm  # noqa: E402

ROOT = Path(__file__).parent
LOAD = """
import torch, time
a = torch.randn(4096, 4096, device="mps", dtype=torch.float16)
while True:
    for _ in range(20):
        a = (a @ a).clamp_(-1, 1)
    torch.mps.synchronize()
"""


def build():
    c = [c for c in gw.captures() if "2.00" in c["name"]][0]
    v = gw.view(c)
    img = np.pad(v["rect"], ((0, 16), (0, 26), (0, 0)), mode="edge")
    x = (img.transpose(2, 0, 1)[None].astype(np.float32) / 255).astype(np.float16)
    calls = {}
    for pkg in sorted((ROOT / "out" / "coreml").glob("depthpro2-*_352x544_w*.mlpackage")):
        for un, cu in (("gpu", ct.ComputeUnit.CPU_AND_GPU), ("ane", ct.ComputeUnit.CPU_AND_NE)):
            m = ct.models.MLModel(str(pkg), compute_units=cu)
            if pkg.stem.endswith("_w1"):
                f = (lambda m=m: m.predict({"frame": x}))
            else:
                st = m.make_state()
                f = (lambda m=m, st=st: m.predict({"frame": x}, state=st))
            calls[f"{pkg.stem.replace('depthpro2-', 'dp2 ').replace('_352x544', '')} {un}"] = f
    t = nm.DP2("mps", "s")
    calls["dp2 s pytorch mps"] = (lambda: (t(v), torch.mps.synchronize()))
    d = nm.make("da3s_336", "mps")
    calls["da3s_336 pytorch mps (wrapper)"] = (lambda: (d(v), torch.mps.synchronize()))
    return calls


def rounds(calls, n):
    for f in calls.values():
        for _ in range(6):
            f()
    times = {k: [] for k in calls}
    for _ in range(n):
        for k, f in calls.items():
            t0 = time.perf_counter()
            f()
            times[k].append(1000 * (time.perf_counter() - t0))
    return {k: {"median_ms": round(statistics.median(v), 1), "p90_ms": round(float(np.percentile(v, 90)), 1)} for k, v in times.items()}


def main():
    calls = build()
    res = {"idle": rounds(calls, ROUNDS), "_load_idle": os.getloadavg()}
    p = subprocess.Popen([sys.executable, "-c", LOAD])
    try:
        time.sleep(5)
        res["gpu_busy"] = rounds(calls, ROUNDS)
    finally:
        p.kill()
    (ROOT / "out" / "coreml" / "timing.json").write_text(json.dumps(res, indent=1))
    print("%-34s %10s %10s" % ("model", "idle ms", "GPU busy"))
    for k in res["idle"]:
        print("%-34s %10.1f %10.1f" % (k, res["idle"][k]["median_ms"], res["gpu_busy"][k]["median_ms"]))


if __name__ == "__main__":
    main()
