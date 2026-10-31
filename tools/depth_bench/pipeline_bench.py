"""One keyframe from camera to map, stage by stage, with the live worker's own code (r1ai.recon.live), single-threaded.

Runs the same on the Mac and on the robot (python3.8 + numpy + PIL; OpenCV and torch optional), so the page's robot
figures can't drift from what ships again: robot_bench.py used to re-implement the map update and kept an np.unique, a
RANSAC floor fit and an old rectify long after live.py had dropped them.

    # Mac: CPU stages from cached YOLO26n depth (the network is timed on its own: --depth torch:yolo)
    OMP_NUM_THREADS=1 .venv/bin/python tools/depth_bench/pipeline_bench.py ~/.r1ai/bench/fp/truth/<session> --out out/pipeline_mac.json
    # robot: a copy of src/r1ai under /root/r1exp/py, the session's frames, and the YOLO26n FP16 NPU build
    OPENBLAS_NUM_THREADS=1 PYTHONPATH=/root/r1exp/py nice -n 10 python3 pipeline_bench.py <session> --depth rknn:yolo26n_512_fp16.rknn

Follow mode is what is timed: keyframes arrive every 0.5 s while walking and each is the newest when it is processed, so
it gets its depth thumbnail; the fused map and top-down are rewritten every OUT_EVERY_S, so their cost is spread over the
frames in between. Each variant runs on the same frames:
- before: the 30 Oct live worker (full-size decode, free space carved along every ray from the camera, the Turbo
  polynomial and default PNG compression, the fused map and top-down rewritten for every newest frame, point chunks);
- now: the current defaults;
- numpy: the current defaults without the Rust kernel (r1ai.native) and without the writer thread;
- now: the current defaults: Rust carving, map files and depth thumbnail on the writer thread (writer_ms: that thread's
  share per frame, on another core);
- robot: now without the point chunks (--no-chunks: only /map3d shows them).
--no-cv2 times the NumPy rectify fallback, as on a robot without OpenCV.
"""
import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--start", type=int, default=50)
    ap.add_argument("--depth", default="cache", help="cache (YOLO26n depth cached on the Mac), torch:<kind>, rknn:<file>")
    ap.add_argument("--no-cv2", action="store_true", help="force the NumPy rectify fallback")
    ap.add_argument("--keyframe-s", type=float, default=0.5, help="seconds between keyframes while walking")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.no_cv2:
        sys.modules["cv2"] = None  # import cv2 then raises ImportError: the Rectifier takes its NumPy path
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from PIL import Image
    from r1ai.recon import live as L
    from r1ai.recon.geometry import Rectifier, camera_to_map
    from r1ai.recon.session import Session

    ses = Session(args.session.expanduser())
    ks = [k for k in ses.keyframes() if k.get("moving", True)][args.start:args.start + args.frames]
    jpgs = [(ses.path / k["file"]).read_bytes() for k in ks]
    cam = ses.camera(ses.path / ks[0]["file"])

    # -- depth: per frame, from the rectified full-size decode (the network's own time is reported apart)
    net_ms = None
    rect_full = Rectifier(cam, L.W, L.H)
    rgbs = [rect_full(np.asarray(Image.open(io.BytesIO(j)).convert("RGB"))) for j in jpgs]
    kind, _, arg = args.depth.partition(":")
    cache = HERE / "out" / f"pipeline_depth_{ses.path.name}_{args.start}_{args.frames}.npy"
    if kind == "cache" and cache.exists():
        preds = list(np.load(cache))
    else:
        if kind in ("cache", "torch"):
            d = L.Depth(arg or "yolo")
            run_net = lambda rgb: d(rgb)  # noqa: E731
        elif kind == "rknn":
            run_net = rknn_runner(arg, L.W, L.H)
        else:
            raise SystemExit(f"unknown --depth {args.depth}")
        preds, ts = [], []
        for rgb, _ in rgbs:
            t = time.perf_counter()
            preds.append(run_net(rgb))
            ts.append((time.perf_counter() - t) * 1e3)
        net_ms = {"depth": args.depth, "median": round(float(np.median(ts[2:] or ts)), 1), "p90": round(float(np.percentile(ts[2:] or ts, 90)), 1)}
        if kind == "cache":
            cache.parent.mkdir(exist_ok=True)
            np.save(cache, np.stack(preds).astype(np.float32))

    variants = {
        "before": dict(half=False, thin_near=False, chunks=True, lut=False, out_every=0.0, native=False, writer=False),
        "numpy": dict(half=True, thin_near=True, chunks=True, lut=True, out_every=L.OUT_EVERY_S, native=False, writer=False),
        "now": dict(half=True, thin_near=True, chunks=True, lut=True, out_every=L.OUT_EVERY_S, native=True, writer=True),
        "robot": dict(half=True, thin_near=True, chunks=False, lut=True, out_every=L.OUT_EVERY_S, native=True, writer=True),
    }
    from r1ai import native
    has_native = native.lib() is not None
    variants = {n: v for n, v in variants.items() if has_native or not v["native"]}
    result = {"native": has_native, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "host": os.uname().nodename, "machine": os.uname().machine,
              "python": sys.version.split()[0], "load_avg": [round(x, 1) for x in os.getloadavg()], "frames": len(ks),
              "cv2": not args.no_cv2 and _has_cv2(), "keyframe_s": args.keyframe_s, "network": net_ms, "variants": {}}
    for name, v in variants.items():
        result["variants"][name] = run_variant(L, Rectifier, camera_to_map, Session, ses, ks, jpgs, preds, cam, v, args.keyframe_s)
        print(name, json.dumps(result["variants"][name]), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({n: r["total_ms"] for n, r in result["variants"].items()}))
    return 0


def run_variant(L, Rectifier, camera_to_map, Session, ses, ks, jpgs, preds, cam, v, keyframe_s):
    """Median ms per step on the frame loop. With v["writer"], the map files and the depth thumbnail go to the live
    worker's writer thread: the loop pays for the copy (frozen()), and the writing is timed apart ("writer_ms", other core)."""
    from PIL import Image
    from r1ai import native

    lib = native._LIB
    if not v["native"]:
        native._LIB = None  # the NumPy path

    tmp = Path(tempfile.mkdtemp())
    try:
        shutil.copy(ses.path / "session.json", tmp / "session.json")
        s2 = Session(tmp)
        cloud, fused, rect = L.LiveCloud(s2, 0.05), L.FusedMap(s2), Rectifier(cam, L.W, L.H)
        T = {k: [] for k in ("decode", "rectify", "points", "chunk", "depth_png", "map_update", "map_files", "writer_png", "writer_files")}
        clock, last_out, writes = 0.0, -1e9, 0

        def timed(name, fn):
            t = time.perf_counter()
            r = fn()
            T[name].append((time.perf_counter() - t) * 1e3)
            return r

        for k, jpg, pred in zip(ks, jpgs, preds):
            if v["half"]:
                img = timed("decode", lambda: _decode_half(jpg))
            else:
                img = timed("decode", lambda: np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")))
            rgb, valid = timed("rectify", lambda: rect(img))
            got = {}
            # every variant fuses the same depth (the network ran once, on the full-size decode)
            pts, cols, _ = timed("points", lambda: L.frame_points(rgb, valid, pred, rect.pinhole, "yolo", k, 6.0, out=got))
            timed("chunk", lambda: cloud.add(k["i"], pts if v["chunks"] else pts[:0], cols if v["chunks"] else cols[:0]))
            if v["writer"]:  # the loop hands over the arrays (no copy: they are new each frame)
                timed("writer_png", lambda: _save_depth(L, cloud, k["i"], got["depth"], valid, v))
            else:
                timed("depth_png", lambda: _save_depth(L, cloud, k["i"], got["depth"], valid, v))
            c2w = camera_to_map(k["x"], k["y"], k["yaw"], rect.pinhole.pitch_deg, rect.pinhole.height_m)
            timed("map_update", lambda: fused.integrate(got["depth"], valid, rgb, rect.pinhole, c2w, thin_near=v["thin_near"]))
            clock += keyframe_s
            if clock - last_out >= v["out_every"]:
                if v["writer"]:
                    fz = timed("map_files", fused.frozen)
                    timed("writer_files", fz.snapshot)
                else:
                    timed("map_files", lambda: fused.snapshot())
                last_out, writes = clock, writes + 1
        med = {k: round(float(np.median(x[2:] or x)), 2) for k, x in T.items() if x}
        # the map files are written on a share of the frames: their cost per frame is spread over the frames between
        share = writes / len(ks)
        med["map_files_per_write"] = med.pop("map_files", 0.0)
        med["map_files"] = round(med["map_files_per_write"] * share, 2)
        med["map_files_share"] = round(share, 2)
        med.setdefault("depth_png", 0.0)
        med["total_ms"] = round(sum(med[k] for k in ("decode", "rectify", "points", "chunk", "depth_png", "map_update", "map_files")), 1)
        med["writer_ms"] = round(med.pop("writer_png", 0.0) + med.pop("writer_files", 0.0) * share, 1)
        return med
    finally:
        native._LIB = lib
        shutil.rmtree(tmp, ignore_errors=True)


def _decode_half(jpg):
    from PIL import Image

    im = Image.open(io.BytesIO(jpg))
    im.draft("RGB", (im.size[0] // 2, im.size[1] // 2))
    return np.asarray(im.convert("RGB"))


def _save_depth(L, cloud, i, depth, valid, v):
    if v["lut"]:
        cloud.save_depth(i, depth, valid)
        return
    # the 30 Oct thumbnail: the Turbo polynomial per pixel and PIL's default PNG compression
    d = np.where(valid & np.isfinite(depth) & (depth > 0), depth, np.nan)
    x = 1 - np.log(np.clip(d, L.DEPTH_NEAR_M, L.DEPTH_FAR_M) / L.DEPTH_NEAR_M) / np.log(L.DEPTH_FAR_M / L.DEPTH_NEAR_M)
    x = np.clip(np.nan_to_num(x, nan=0.0), 0, 1)[..., None]
    rgb = (np.clip(np.stack([x[..., 0] ** n for n in range(6)], -1) @ L._TURBO.T, 0, 1) * 255).astype(np.uint8)
    rgb[~np.isfinite(d)] = (40, 40, 46)
    from PIL import Image

    (cloud.dir / "depth").mkdir(exist_ok=True)
    Image.fromarray(rgb).save(cloud.dir / "depth" / ("%06d.png" % i))


def _has_cv2():
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


def rknn_runner(path, w, h):
    """YOLO26n-depth on the RK3588 NPU (rknn_2026-10-31/yolo26n_512_fp16.rknn): float NCHW input, RGB / 255, the frame
    stretched to 512 x 512; the output's first channel resized back to the rectified view."""
    from PIL import Image
    from rknnlite.api import rknn_runtime

    # the robot keeps librknnrt in /usr/lib/aarch64-linux-gnu; rknnlite only looks in /usr/lib (don't touch system dirs)
    rknn_runtime.RKNNRuntime._get_rknn_api_lib_path = lambda self, *a, **k: "/usr/lib/aarch64-linux-gnu/librknnrt.so"
    from rknnlite.api import RKNNLite

    r = RKNNLite(verbose=False)
    assert r.load_rknn(path) == 0
    assert r.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) == 0

    def run(rgb):
        x = np.asarray(Image.fromarray(rgb).resize((512, 512), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255.0
        out = np.asarray(r.inference(inputs=[x], data_format="nchw")[0], np.float32).reshape(512, 512)
        d = np.asarray(Image.fromarray(out).resize((w, h), Image.BILINEAR), np.float32)
        d[~np.isfinite(d) | (d <= 0)] = np.nan
        return d

    return run


if __name__ == "__main__":
    sys.exit(main())
