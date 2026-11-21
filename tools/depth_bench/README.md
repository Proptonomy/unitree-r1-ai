# Depth bench: single-camera depth models, the RK3588 NPU build, and the LiDAR check

Results and what they mean: [docs/depth-models.md](../../docs/depth-models.md). Interactive page (private):
https://claude.ai/artifact/6S4x6YwicSZzYnPGSdk2hr (its source is `index.html` here, data from `build_viz.py`).

These are experiment scripts, not part of the `r1ai` package or its tests. Everything they produce (models, scans,
outputs, the venv) stays in this folder and is gitignored.

## Setup (Mac, Apple Silicon)

```bash
cd tools/depth_bench
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision "transformers>=4.50" timm pillow opencv-python-headless \
  "numpy<2.3" huggingface_hub scipy click trimesh onnx onnxscript onnxruntime open3d laspy pye57
# MoGe pins a CUDA-only torch index and pulls gradio: install it without its dependencies
uv pip install --python .venv/bin/python --no-deps git+https://github.com/microsoft/MoGe.git git+https://github.com/EasternJournalist/utils3d.git
```

## Scripts

| script | what it does |
| --- | --- |
| `bench.py [models]` | depth per lobby keyframe for each model; floor truth (camera 1.05 m up) + shape vs MapAnything; `out/results.json` |
| `fuse.py <sources>` | log-odds voxel fusion with free-space carving (`DenseGrid`), top-down costmaps, obstacle precision/recall vs MapAnything |
| `tokens.py` | MoGe-2 ViT-S quality and speed against its token count |
| `timing.py` | per-stage processing time on the Mac (CPU stages single-threaded) |
| `export_onnx.py`, `export_moge.py` | ONNX exports: DA2 Small at 336×518; MoGe-2 ViT-S at 600 tokens, 280×420, NCHW points output |
| `moge_host.py` | the host side of MoGe on the robot: exp remap of the head output, linear shift solve with the known focal, metric scale |
| `sim_post.py` | post-processing of Rockchip-simulator outputs (`rknn/sim_*.npz`) |
| `build_viz.py` | images, point clouds and metrics for `index.html` |
| `scan_fuse.py <scan dir> <out.ply>` | fuse an iPhone LiDAR scan's keyframes (Proptonomy Scan raw layout) into one cloud |
| `lidar_eval.py` | load any scan format, level it, find the robot camera in it (search + ICP), render LiDAR depth, compare |
| `real_eval.py x y look_x look_y` | every model on one robot frame against Njål's processed scan (`scan/robot/points.ply`, `mesh.ply`) |
| `real_metrics.py x y look_x look_y` | the same, split into floor / walls / everything (walls from `sim-scene.json`) |
| `new_models.py predict\|score\|consistency\|timing\|memory` | 2026-10-31 candidates (UniK3D, YOLO26-depth, Depth Anything 3) against MoGe-2 300: LiDAR, distance, lobby, cross-keyframe consistency, Mac timing, peak memory; `out/new/` |
| `export_new.py <name>` | ONNX of a candidate at its live input, checked against PyTorch; `rknn/convert_any.py` builds it for the RK3588 (FP16) and runs Rockchip's simulator, `rknn/cmp_sim.py` compares that with ONNX Runtime |
| `build_viz_new.py <published viz dir> [out dir] [extra scores.json]` | the page's data for the 31 Oct models (YOLO26 sizes, MoGe-2 300, UniK3D, DA3): LiDAR images, per-frame depth, speed per tile, sizes table |
| `lingbot_eval.py <checkpoint> [start frames] [--dtype fp16] [--frames dir]` | LingBot-Map (streaming 3D) on the lobby walk and the LiDAR frame: depth, keyframe consistency, camera poses vs MapAnything, streaming speed |
| `pipeline_bench.py <session> [--depth cache\|torch:yolo\|rknn:<file>] [--no-cv2]` | one keyframe from camera to map with the live worker's own code (`r1ai.recon.live`), single-threaded, in follow mode: decode, rectify, points, chunk, depth thumbnail, map update, map files; variants before (30 Oct) / now / robot (no chunks). Runs on the robot too (python3.8, numpy, PIL; a copy of `src/r1ai`) |
| `dp2_stream_walls.py [sizes]` | Depth Pro 2 streaming vs one frame at a time on the tape-measured walls (a fresh stream per capture, last frame scored); the `dp2_*` models live in `new_models.py` (setup: `git clone https://github.com/apple-aiml-research/ml-depth-pro-2 vendor/ml-depth-pro-2`, `uv pip install --python .venv/bin/python av pillow-heif matplotlib` and `uv pip install --python .venv/bin/python --no-deps -e vendor/ml-depth-pro-2`) |
| `coreml_timing.py [rounds]` | Depth Pro 2 Core ML packages (`out/coreml`, made by `vendor/ml-depth-pro-2`'s `python -m demo.export stream -m depthpro2-<s|b> -w <1|4> -s 352x544 -o out/coreml`; needs `coremltools==9.0`) on the GPU and the Neural Engine, interleaved, idle and with the GPU busy |
| `avp_bench/` | the same packages timed on the Vision Pro: `TEAM=<team> avp_bench/build.sh` installs DepthBench (never launches it), open it on the headset, then `avp_bench/build.sh fetch` and `.venv/bin/python avp_bench/compare.py` |
| `avp_depth/` | R1 Depth, the visionOS app: the robot's camera in 3D with Depth Pro 2 on the headset, the crown as a distance dial (avp_depth/README.md) |
| `profile_moge.py [frame]` | where MoGe-2 300 spends its time per module, with and without the unused normal/mask heads, and half-precision weights |

## The NPU build (`rknn/`)

```bash
cd rknn && docker build --platform linux/amd64 -t rknn-toolkit2:2.3.2 .   # amd64: the arm64 wheels need onnxoptimizer from source
../.venv/bin/python ../export_moge.py 600 moge2_vits_600_nchw.onnx 280 420
docker run --rm --platform linux/amd64 -v "$PWD":/work rknn-toolkit2:2.3.2 python convert_head.py fp16
```

`rknn-toolkit2` 2.3.2 matches the robot's `librknnrt` 2.3.2 and needs `onnx==1.16.1`. **Use `convert_head.py`**: it cuts
the network at the points-head output. The full network's last resize and exp remap exceed an NPU register field
(`REGTASK: The bit width of field value exceeds the limit ... 0x1fff`). Rockchip's simulator still gives the right
answer, but the real chip returns garbage; `find_regtask.py` prints those lines and `convert_taps.py` exports intermediate
tensors to bisect such faults on the device. Don't use INT8 (34 % depth error on the chip).

## On the robot (`robot/robot_bench.py`)

Installed only under `/root/r1exp` (an exception to "nothing installed on the robot", for this measurement):

```bash
ssh root@<robot> 'pip3 install --no-deps --target /root/r1exp/py "rknn-toolkit-lite2==2.3.2" && pip3 install --target /root/r1exp/py "ruamel.yaml<0.18"'
scp robot/robot_bench.py ../../src/r1ai/recon/geometry.py rknn/moge2_vits_600_head_fp16.rknn root@<robot>:/root/r1exp/
ssh root@<robot> 'cd /root/r1exp && OPENBLAS_NUM_THREADS=1 PYTHONPATH=/root/r1exp/py:/root/r1exp \
  CYCLONEDDS_URI=file:///unitree/etc/cyclonedds_noshm.xml nice -n 10 python3 robot_bench.py'
```

`rknnlite` only looks for `librknnrt.so` in `/usr/lib`; the robot has it in `/usr/lib/aarch64-linux-gnu`, so the script
points the runtime there instead of touching system folders. Frames come from `videohub` (api 1001).

`robot/robot_pipeline.py` (same setup, plus `robot_bench.py` next to it) runs grab+rectify, the NPU and depth+map as three
threads for `DURATION` seconds (default 60) and reports steady frames/s, per-stage times, the walking controller's CPU share
before and during, and temperatures. The robot doesn't move. First try 2026-10-30: controller CPU unchanged (76 % -> 80 %),
NPU/SoC 44-47 C, but `videohub` grabs time out now and then under load (the script now retries); the full 60 s run is still
to do.

