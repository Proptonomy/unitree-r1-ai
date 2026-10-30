# Single-camera depth models for the R1 (benchmark 2026-10-30)

Question: which model turns the R1 AIR's one fisheye camera into the best 3D for walking around safely, and can it
run on the robot's own RK3588 NPU? Interactive comparison (point clouds, per-frame depth, top-down maps):
https://claude.ai/artifact/6S4x6YwicSZzYnPGSdk2hr (private). Code and data: `~/projects/r1-depth-bench` on Mathias's
laptop (`bench.py`, `fuse.py`, `moge_host.py`, `rknn/`), not in this repo.

## Setup

- Data: the 11 keyframes of the real lobby walk (`autowalk-20261024-171834`), rectified as in docs/recon3d.md
  (518×336, 110°, pitched 20°).
- **Floor truth**: each model's own metric output, no correction; a RANSAC plane through the floor pixels gives
  the camera height (camera model: 1.05 m) and the floor tilt.
- **Shape**: AbsRel against MapAnything's multi-view depth after one scale per frame.
- **Occupancy**: depth fused into 5 cm log-odds voxels (each ray marks the voxels it passes through as free and its
  end as occupied; heights measured above each frame's fitted floor), then obstacles 0.10–1.6 m above the floor
  compared with MapAnything's map within 10 cm. One scale per model for the whole walk (a one-time calibration).
- MapAnything's own metric scale is 13% short (floor 0.924 m below the camera); ×1.156 (its alignment to dead reckoning) puts
  it at 1.068 m, so the 1.05 m camera constant holds.

## Results

| model | floor below camera (1.05) | tilt err | shape AbsRel | δ<1.25 | obstacles found / precision | Mac M1 Max (busy) |
| --- | --- | --- | --- | --- | --- | --- |
| MapAnything (reference, 11 views) | 0.92 (×1.156 → 1.07) | 7.2° | – | – | – | pod |
| **MoGe-2 ViT-S**, FOV given | 1.24 | 3.0° | **3.7 %** | 100 % | **0.96 / 0.59** | 335 ms |
| MoGe-2 ViT-S, 600 tokens, ONNX + NumPy host (robot pipeline) | 1.17 | 5.5° | 3.1 % | 100 % | – | 74 ms (torch) |
| **MoGe-2 ViT-S, RK3588 FP16** (Rockchip simulator) | 1.16 | 5.6° | **3.1 %** | 100 % | **0.98 / 0.50** | NPU timing pending |
| MoGe-2 ViT-S, RK3588 INT8 (simulator) | 0.62 | 20.3° | 8.6 % | 92 % | 0.98 / 0.31 | – |
| MoGe-2 ViT-B | **1.04** | 4.6° | 2.4 % | 100 % | 0.97 / 0.40 | 638 ms |
| MoGe-2 ViT-L | 1.18 | 4.5° | 2.7 % | 99.8 % | 0.95 / 0.24 | 1408 ms |
| MoGe-2 ViT-S, FOV *not* given | 1.50 | 2.0° | 6.0 % | 100 % | – | 355 ms |
| Depth Pro (Apple) | 0.96 | 1.4° | 5.1 % | 99.7 % | 0.94 / 0.23 | 5411 ms |
| Depth Anything V2 Small metric (live layer today) | 2.80 | 2.5° | 7.5 % | 96.9 % | 0.87 / 0.53 | 46 ms |

What this means:
- **MoGe-2 ViT-S is the model for the robot.** Best shape of the small models, and it accepts our known FOV (without it, scale is
  43% off). Its metric scale is about 15% long, so keep the floor/one-time calibration, as the live layer does for DA2.
- **Token count barely matters for shape**: 600 tokens 3.8 %, 3600 tokens 3.7 %, at 74 vs 435 ms. Only the raw scale gets
  noisier at low token counts.
- **FP16 on the NPU loses nothing** (simulator, same numerics as the chip). **Don't use INT8**: naive per-tensor
  quantisation of the ViT tilts the floor 20°. Mixed precision (attention and LayerNorm kept in FP16) is untested.
- DA2 has a left-to-right depth lean (ratio to the reference 2.50 at the left edge and about 2.1 at the right, in every frame).
  In the fused map that rotates the walls, so replacing it in the live layer would also sharpen `/map3d`.
- Fusion: the log-odds grid with free-space carving keeps the map clean where single frames disagree. Heights must be taken above
  the fitted floor, not an assumed one; otherwise a few cm of floor error fills the map with phantom obstacles.

## On the NPU (built, not yet timed)

- Export: MoGe-2 ViT-S (`Ruicheng/moge-2-vits-normal`), normal head removed, fixed input 1×3×280×420 (600 tokens),
  outputs: affine point map and metric scale. The mask output folds to a constant in this checkpoint, so treat every pixel as valid.
  The encoder's antialiased resize has no ONNX op; the host resizes to 280×420 itself, so the in-model resize is a no-op exported
  without antialiasing (ONNX vs torch max diff 5e-7).
- Host post-processing (`moge_host.py`, NumPy only): with the focal known, the z-shift is linear least squares
  (x = (z+s)·(u−cx)/fx, same for y); depth = (z+s)·scale.
- Compile: `rknn-toolkit2==2.3.2` (matches `librknnrt` 2.3.2 on the robot) in Docker **linux/amd64** (the arm64 wheels need
  `onnxoptimizer` from source) with `onnx==1.16.1` (1.17 removed `onnx.mapping`). mean 0 / std 255 folded in, so the robot feeds
  uint8 RGB. Files: `moge2_vits_600_fp16.rknn` (85 MB), `_i8` (44 MB); DA2 Small fp16/i8 as well.
- Next on the robot: `rknn-toolkit-lite2` 2.3.2 (cp38 aarch64) in a separate folder under `/root`, frames from `videohub` (api 1001),
  time FP16 on 1 vs 3 NPU cores. Note the repo rule "nothing installed on the robot": this experiment would break it, so decide first.
