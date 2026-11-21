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
- **The full-network build above is wrong on the real chip** (right in the simulator). Use the head-cut build; see
  "On the robot" below. Scripts and steps: `tools/depth_bench/`.

## Closed glass wall vs. multi-view stereo (frames 1–7 of the lobby walk)

In frames `000001.jpg`–`000007.jpg` of `autowalk-20261024-171834`, the robot walks straight toward a closed floor-to-ceiling
glass window/door with a metal floor sill while the bright courtyard is visible through the glass:

| Frame | True sill distance (from floor-ray row of metal sill) | MapAnything multi-view (`conf_keep`) | Single-camera floor-anchored depth + stixel (`r1ai.obstacle`) |
| --- | ---: | ---: | ---: |
| `000001.jpg` | `3.12 m` | `3.96 m` (sees courtyard through glass) | **`2.99 m`** (`-0.13 m`) |
| `000002.jpg` | `2.63 m` | `3.24 m` (through glass) | **`2.47 m`** (`-0.16 m`) |
| `000003.jpg` | `2.36 m` | `2.89 m` (through glass) | **`2.22 m`** (`-0.14 m`) |
| `000004.jpg` | `2.08 m` | `2.63 m` (through glass) | **`2.02 m`** (`-0.06 m`) |
| `000005.jpg` | `1.88 m` | `2.41 m` (through glass) | **`1.84 m`** (`-0.04 m`) |
| `000006.jpg` | `1.72 m` | `2.15 m` (center `4.5 m` through glass) | **`1.72 m`** (**`0.00 m`**) |
| `000007.jpg` | `1.53 m` | `4.50 m` (glass pane dropped) | **`1.55 m`** (**`+0.02 m`**) |

Because multi-view stereo triangulates high-contrast background features through the glass and masks out the low-texture glass pane,
it reports 4.5 m of free space straight through the closed window in frame 7. The single-camera floor-anchored depth + baseboard
stixel scanner (`src/r1ai/obstacle.py`) anchors on the sill/mullion contact with the floor plane and tracks the barrier to within
0–16 cm across all 7 frames.

## Closed-loop obstacle avoidance in `src/r1ai` (`obstacle.py`, `pilot.py`, `recon/live.py`)

`src/r1ai/obstacle.py` turns each rectified camera frame (`518×336`, 110°) into a 21-bin polar clearance scan (`-50°..+50°`),
updates a 2D log-odds occupancy grid (`Memory.occupancy`, exposed on `GET /api/obstacle` and `GET /api/memory`), and feeds
a VFH+ / Tangent-Bug local avoidance planner in `pilot.decide()`:

1. **Perception (`ObstacleScanner`):**
   - `mode="auto"` / `"depth"`: fuses floor-plane-relative 3D point-cloud obstacle ranges (`0.12 m < z - z_floor < 1.30 m`,
     `depth < 0.86 * floor_depth`) with vertical depth-gradient baseboard stixels (`stixel_depth_scan`), plus a 1-parameter
     near-toe floor scale fallback (`robust_floor_scale`) when a close wall occludes the mid-field floor.
   - `mode="fast"`: pure-NumPy ground-plane chromaticity/luma stixel scanner (~3 ms/frame, no PyTorch required).
   - `src/r1ai/recon/live.py` and `POST /api/recon/live` now also accept `model="moge"` (`Ruicheng/moge-2-vits-normal`).
2. **Robot-envelope inflation (`inflate_ranges`):**
   - Each obstacle at `(r, az)` casts an angular shadow of `arcsin(0.38 m / r)` across neighbouring azimuth bins (`0.25 m` body
     radius + `0.13 m` clearance margin) to produce `safe_ranges_m`.
3. **Zero-oscillation tangent gap planner (`plan_avoidance`):**
   - **Hard collision veto:** caps forward steps by `scan.forward_clear_m - 0.70 m` even when a VLM reports open floor ahead.
   - **Early tangent steering:** when an intermediate obstacle lies within `1.60 m` on the line to a farther goal and an open
     corridor (`>= 2.0 m`) exists to the side, selects the passable azimuth gap closest to the goal with side-commitment
     hysteresis (`avoid_side`).
   - **Anti-oscillation tangent rule:** after rotating to face an open tangent gap, forces at least one forward translation step
     along the tangent (and caps re-acquisition turns to the verified scan sector) before turning back toward the goal.

![Closed-loop obstacle avoidance simulation](img/r1-obstacle-avoidance-sim.png)

Reproduce the 4-scenario closed-loop benchmark (`R1AirSim` fisheye lobby with `Depth Anything V2 + Stixel` and `SimRobot`
room with `Camera Stixel`, 4/4 goals reached with 0 collisions vs. 0/4 for the baseline VLM pilot):

```bash
uv run --extra depth python scripts/sim_obstacle_avoidance.py
```


## Speed per frame (Mac, 2026-10-30; robot not timed yet)

CPU steps timed single-threaded on the M1 Max (load ≈ 18–27), a best case for the robot's slower, busy A76/A55 cores:
grab frame 20–30 ms (measured **on the robot**, videohub API) · JPEG decode 1 ms (800×450) · rectify 19 ms · resize 1 ms ·
depth from network output 2.4 ms · **map update 127 ms** (was 1,045 ms with a per-voxel Python loop; now a dense NumPy grid
`fuse.DenseGrid`, same maps) → about 150 ms of CPU per frame on the Mac. In the map update, voxel writes take 65 ms for 1.1 M
free-space samples, so sampling free space more sparsely is the next saving.
Networks on the Mac GPU: MoGe-2 ViT-S 600 tokens 70 ms, full 346 ms, ViT-B 537 ms, ViT-L 1,584 ms, Depth Pro 6.3 s, DA2-S 36 ms.
MoGe-2 ViT-S 600 on the Mac **CPU**: 494 ms on 4 cores, 1.7 s on 1, which is why it has to run on the NPU.

## On the robot (measured 2026-10-30 23:05, hanging on its stand, walking controller running, load ≈ 11 on 7 cores)

`rknn-toolkit-lite2` 2.3.2 under `/root/r1exp/py` only (an exception to "nothing installed on the robot", made for this
measurement on Mathias's request; nothing else on the robot changed). CPU steps single-threaded at `nice 10`, medians of 20:

| step | robot | Mac (1 core) |
| --- | ---: | ---: |
| grab frame (`videohub` api 1001, 1280×720 JPEG) | 22 ms | – |
| decode JPEG 1280×720 | 13 ms | 1 ms (800×450) |
| rectify to 518×336 | 66 ms | 19 ms |
| resize to 280×420 | 3 ms | 1 ms |
| **MoGe-2 ViT-S FP16 on the NPU** | **289 ms** (3 cores) · 342 ms (1 core) | – |
| exp remap + shift solve + scale | 7 ms | 2 ms |
| map update (dense log-odds grid) | 315 ms | 127 ms |

About 0.7 s per frame step after step; about 2 frames/s if the CPU steps of one frame run while the NPU does the next.
**Note (31 Oct):** that map update and rectify were `robot_bench.py`'s own copies (an `np.unique` per update, a 200-try
RANSAC floor fit, an old NumPy rectify), not the live worker's code, which had already dropped them; see "Camera to map
on the robot's budget" below for today's code and `pipeline_bench.py`, which times the shipped code instead.
INT8 is faster (209 ms) but 34 % off on the chip. DA2 Small FP16 at 518×336 takes 419 ms.

**The NPU fault.** The first FP16 build returned depth around 0.1 m instead of 1–2.5 m on the robot, while Rockchip's
simulator matched ONNX. Bisecting with intermediate outputs on the device (`convert_taps.py`): everything up to the
points-head output (1×3×320×480) matched ONNX (correlation 1.000); the final bilinear resize to 280×420 and the exp remap
did not. The compiler had warned `REGTASK: The bit width of field value exceeds the limit ... limit: 0x1fff, value: 0x5090`
(a register field over 13 bits), which the simulator ignores. **Fix**: compile only up to `/m/points_head/output_blocks.4`
and do the exp remap on the CPU on the 320×480 grid (`moge_host.head_depth`, intrinsics scaled to that grid; no resize
needed). On the robot this matches ONNX to 0.1 % depth error.

## Checked against an iPhone LiDAR scan (Framdrift 3rd floor, 2026-10-30)

Ground truth: Njål's scan `20261030-154521` (Proptonomy drive, Engineering/Robot scans), processed `robot/` outputs (map frame, z up).
The robot hung in the meeting room; Mathias's hint "x 14.8, y 8, looking towards x 13, y 6". The pose search near the hint
(also fitting scale, since the hanging camera's height is unknown) plus ICP put the camera at **x 14.40, y 7.79, 219°, 1.29 m above
the floor** (ICP residual 1.9 cm); all MoGe variants and Depth Pro agree within about 15 cm and 5°. The scan's floor drifts 10–14 cm across the
floor, so the area is levelled on the local floor first. LiDAR depth is ray-cast from the TSDF mesh at that pose.

AbsRel after one scale per frame, on pixels whose LiDAR ray lands on the floor or a wall of the map (52 % of the image):

| model (same robot frame) | floor + walls | floor | walls | δ<1.25 | raw metres vs LiDAR |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MoGe-2 ViT-S, robot NPU FP16** | **3.8 %** | 3.1 % | 4.1 % | 95 % | ×1.125 |
| MoGe-2 ViT-S 600 tokens, Mac ONNX | 3.8 % | 3.2 % | 4.2 % | 95 % | ×1.127 |
| MoGe-2 ViT-S, Mac full resolution | 4.1 % | 1.7 % | 3.9 % | 98 % | ×1.176 |
| MoGe-2 ViT-B | 5.2 % | 2.8 % | 4.0 % | 96 % | ×1.114 |
| MoGe-2 ViT-L | 5.3 % | 3.0 % | 4.0 % | 96 % | ×1.054 |
| Depth Pro | 5.6 % | 4.8 % | 3.2 % | 96 % | ×1.114 |
| Depth Anything V2 Small metric | 8.0 % | 5.3 % | 8.3 % | 97 % | ×3.219 |

On all pixels every model scores 11–14 %, because of the glass wall the LiDAR saw through and chairs moved since the scan,
so that number says more about the scene than the models. MoGe-2 ViT-S on this camera reads about 12 % too far: a fixed
calibration factor of about 0.89 (the floor-anchored scale in `recon/live.py` already does this per frame).

## The live model: MoGe-2 ViT-S at 300 tokens (decided 2026-10-30 evening)

Asked for the fastest model that is still good, with distance to objects mattering too. Token sweep on the Mac GPU
(`tools/depth_bench/token_sweep.py`; shape error vs MapAnything on the lobby walk, and vs the LiDAR on floor + walls):

| tokens | network input | Mac GPU | lobby | LiDAR |
| ---: | --- | ---: | ---: | ---: |
| 150 | 140×210 | 42 ms | 3.8 % | 6.4 % |
| 200 | 154×252 | 45 ms | 3.6 % | 4.2 % |
| **300** | 196×308 | **55 ms** | **3.0 %** | **3.7 %** |
| 400 | 224×350 | 58 ms | 3.5 % | 4.6 % |
| 600 | 280×420 | 73 ms | 3.8 % | 4.2 % |

Distance in real metres after the live layer's own floor scaling, against the LiDAR (`distance_eval.py`; camera 1.29 m up
on the stand), median absolute error:

| model | objects < 3 m | 0.3-1 m | 1-2 m | 2-3 m |
| --- | ---: | ---: | ---: | ---: |
| MoGe-2 ViT-S 200 | 19 cm | 14 cm | 14 cm | 48 cm |
| **MoGe-2 ViT-S 300** | **18 cm** | 16 cm | 15 cm | **35 cm** |
| MoGe-2 ViT-S 600 | 20 cm | 17 cm | 15 cm | 41 cm |
| Depth Anything V2 Small metric | 32 cm | 35 cm | 22 cm | 37 cm |

- 300 tokens is faster than 600 and the most accurate. Depth Anything is only about 20 ms faster per frame and has twice the distance
  error close by. That time doesn't matter at about one keyframe per second, where map fusion was the bigger cost.
- **Every model reads objects about 10-12 % too far even after floor scaling** (one frame on the stand, where the camera's
  tilt may contribute). Keep obstacle margins with that in mind until a walking test settles it.
- The live layer now uses `MOGE_TOKENS = 300`; `POST /api/recon/live` defaults to `model: "auto"` (MoGe-2 when installed,
  else Depth Anything V2), and the viewer's Build 3D and `/map3d` use it. MoGe-2 is not in the `depth` extra (its own
  dependencies pull in gradio and don't lock); install it with
  `uv pip install scipy && uv pip install --no-deps git+https://github.com/microsoft/MoGe.git git+https://github.com/EasternJournalist/utils3d.git`.
  A plain `uv sync` removes it again.
- The bridge builds 3D by default: at start (and after a map switch or memory reset) it records keyframes and runs the live
  worker with the best installed model until it shuts down, so the 3D view and the memory map fill in as the robot walks.
  `r1ai bridge --no-build-3d` turns that off; without the `depth` extra it stays off and records nothing.
- In the live worker on the Mac: depth 59 ms, map fusion 107 ms (rays every 4th pixel instead of 3rd, halving it), about 250 ms per view in total.
- NPU: a head-cut 300-token build compiles without the register warnings (`rknn/convert_head300.py`); time it on the
  robot next (the 600-token build took 289 ms on 3 cores).

## New candidates: UniK3D, YOLO26-depth, Depth Anything 3 (2026-10-31)

Question: does any newer small model beat the live MoGe-2 ViT-S at 300 tokens on speed without losing distance accuracy?
Licences ignored (the robot isn't commercial): UniK3D is CC BY-NC, YOLO26 AGPL-3.0, DA3 Small Apache-2.0.
Script: `tools/depth_bench/new_models.py` (predict, score, consistency, timing, memory) and `export_new.py` +
`rknn/convert_any.py` + `rknn/cmp_sim.py` for the NPU check. Same data and scores as above: the robot frame against the LiDAR
(floor + walls, then distance after the live layer's floor scaling, camera 1.29 m), and the 11-keyframe lobby walk against
MapAnything. The baseline is the live layer's own `Depth("moge")` and reproduces the numbers above (LiDAR 3.7 %, lobby 3.0 %,
obstacles 18 cm), so the harness matches.

Inputs as they would run live: MoGe 518×336 → 196×308; UniK3D at its lowest trained size (resolution level 0: 200–240 k
pixels, 364×560 for our frame), plus one run at 100 k pixels (below its trained range) for speed; YOLO26 stretched to a
square as trained (768) and at 512; DA3 Small at its default 504 (322×504) and 336. UniK3D gets our camera (pinhole for the
rectified frame; for the raw 1280×720 / 800×450 fisheye our equidistant lens as `Fisheye624` with zero distortion, or nothing).
Its raw-fisheye points are sampled into the rectified 518×336 view (same 20° pitch, so z carries over) to be scored on the
same pixels. DA3 gets no camera: it only uses intrinsics together with poses, and the robot has none.

**Accuracy** (LiDAR: AbsRel after one scale per frame; distance: median absolute error after floor scaling; lobby: AbsRel
vs MapAnything after one scale per frame, and the camera height (truth 1.05 m) and floor tilt error from the model's own metres):

| model | LiDAR floor + walls | floor | walls | δ<1.25 | raw m vs LiDAR | obstacles < 3 m | 0.3–1 m | 1–2 m | 2–3 m | lobby | lobby cam height / tilt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MoGe-2 ViT-S 300 (live)** | **3.7 %** | 3.8 % | 2.6 % | 96 % | ×1.09 | **18 cm** | 16 cm | **15 cm** | 35 cm | 3.0 % | 1.18 m / 4.3° |
| UniK3D ViT-S, rectified | 4.2 % | 3.4 % | 2.9 % | 97 % | ×1.21 | 30 cm | 14 cm | 20 cm | 50 cm | **2.7 %** | **1.09 m** / 6.2° |
| UniK3D ViT-S, rectified, 100 k px | 5.6 % | 3.7 % | 3.1 % | 96 % | ×1.21 | 32 cm | 17 cm | 23 cm | 46 cm | 2.8 % | 1.09 m / 7.4° |
| UniK3D ViT-S, raw fisheye + our lens | 5.6 % | 4.6 % | 3.9 % | 95 % | ×1.29 | 35 cm | 16 cm | 22 cm | 52 cm | 6.6 % | 1.41 m / 2.9° |
| UniK3D ViT-S, raw fisheye, no camera | 8.6 % | 6.7 % | 7.2 % | 94 % | ×1.59 | 34 cm | 33 cm | 26 cm | 38 cm | 11.3 % | 2.25 m / 13.4° |
| YOLO26n-depth 768 | 8.4 % | 8.8 % | 7.6 % | 92 % | ×1.99 | 23 cm | 21 cm | 21 cm | 52 cm | 11.6 % | 3.07 m / 10.0° |
| YOLO26n-depth 512 | 8.3 % | 9.5 % | 6.5 % | 94 % | ×1.89 | 21 cm | 22 cm | 20 cm | 30 cm | 10.2 % | 6.2 m / 9.6° |
| YOLO26s-depth 768 | 9.8 % | 9.1 % | 7.3 % | 90 % | ×1.77 | 33 cm | 32 cm | 27 cm | 42 cm | 11.2 % | 2.10 m / 12.7° |
| DA3 Small 504, one view | 6.4 % | 5.5 % | 7.1 % | 91 % | relative | 24 cm | **9 cm** | 18 cm | 34 cm | 3.3 % | relative / 4.3° |
| DA3 Small 336, one view | 7.6 % | 5.2 % | 6.8 % | 92 % | relative | 28 cm | 15 cm | 19 cm | 33 cm | 5.7 % | relative / 1.5° |
| DA3 Small 504, 4-keyframe window | – | – | – | – | – | – | – | – | – | 3.2 % | relative / 4.1° |
| DA3 Small 504, 8-keyframe window | – | – | – | – | – | – | – | – | – | 3.2 % | relative / 4.1° |

(Windows: the newest keyframe plus the 3 or 7 before it, keeping the newest frame's depth, as the live worker would. The
robot hung still for the LiDAR frame, so there is no multi-view LiDAR test.)

**Speed, memory, consistency, NPU** (Mac M1 Max, **load average 110–125** from other work during every run, so the
milliseconds are pessimistic; each model was timed interleaved with MoGe-2 300 in the same process, median of 20 after
warm-up, and the ratio to MoGe in the same round is the fairer number. CPU: 4 threads; DA3 runs under its own float16 autocast even on the CPU, so its CPU times are pessimistic. Memory: fresh process per model, 5
frames on MPS; the MPS number is the allocator's pool, which grows in steps, so read it as coarse. Parameters: YOLO26n 6.4 M,
YOLO26s 13.2 M, the ViT-S models about 35 M each. Consistency: the lobby keyframes warped into each other with
MapAnything's poses after the live layer's floor scaling, median relative disagreement (MapAnything against itself: 0.5 %),
and the spread of each frame's raw scale to MapAnything):

| model | Mac GPU | Mac CPU | peak RSS / MPS pool | frames disagree | raw scale spread | RK3588 build (FP16, Rockchip simulator) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **MoGe-2 ViT-S 300 (live)** | 72 ms (×1) | 527 ms (×1) | 0.44 / 1.20 GB | 2.4 % | 3.7 % | built and timed on the robot (see above) |
| UniK3D ViT-S, rectified | 147 ms (×2.1) | 830 ms (×1.6) | 0.60 / 1.35 GB | 2.1 % | 4.3 % | builds, simulator matches ONNX (corr 0.99999), but 25 k `REGTASK` register-width warnings (the fault class that broke MoGe's last resize on the chip) and Atan/Acos fall back to the CPU |
| UniK3D ViT-S, rectified, 100 k px | 97 ms (×1.3) | 501 ms (×0.9) | 0.62 / 1.30 GB | 2.1 % | 3.3 % | as above |
| UniK3D ViT-S, raw fisheye + our lens | 156 ms (×2.2) | 796 ms (×1.6) | 0.68 / 1.26 GB | 2.1 % | 5.8 % | as above |
| **YOLO26n-depth 512** | **26 ms (×0.35)** | **153 ms (×0.33)** | 0.54 / 0.09 GB | 5.2 % | 16 % | **builds clean: no REGTASK, simulator matches ONNX (corr 0.9999, median 0.6 %)**; plain CNN, Ultralytics also exports `format="rknn"` |
| YOLO26n-depth 768 | 32 ms (×0.46) | 302 ms (×0.54) | 0.51 / 1.12 GB | 4.3 % | 9.1 % | same network |
| YOLO26s-depth 768 | 35 ms (×0.48) | 353 ms (×0.67) | 0.66 / 1.13 GB | 4.7 % | 5.2 % | same family, not built |
| DA3 Small 504, one view | 135 ms (×1.9) | 1.76 s (×3.4) | 0.70 / 1.24 GB | **1.6 %** | 7.1 % | not built: exports to ONNX (after replacing `cartesian_prod`) and runs in ONNX Runtime, but rknn-toolkit2 2.3.2 crashes on the RoPE gathers (`gather_to_conv` IndexError; with that rule off, its own shape inference fails on the same gather), also after onnxslim. Needs the RoPE tables baked in as constants first |
| DA3 Small 336, one view | 110 ms (×1.6) | 906 ms (×1.7) | 0.82 / 0.27 GB | 3.0 % | 6.7 % | as above |
| DA3 Small 504, 4-keyframe window | 272 ms (×3.8) | 9.1 s (×16) | 0.86 / 1.35 GB | 2.0 % | 7.2 % | variable view count: not an NPU candidate |
| DA3 Small 504, 8-keyframe window | 551 ms (×7.8) | – | 0.80 / 2.17 GB | 1.6 % | 7.7 % | as above |

What this means:
- **Keep MoGe-2 ViT-S 300 as the live model.** Nothing new is both faster and as accurate. It has the lowest obstacle error
  (18 cm within 3 m), the best LiDAR score, and is the only model with a working build on the robot's NPU.
- **YOLO26n-depth is the only faster one**: 2.8× faster on the Mac GPU and 3× on the CPU at 512, and the cleanest NPU story
  (a plain CNN that compiles without warnings and matches in the simulator). But its shape is 2–3× worse (8.3 % vs 3.7 %
  against the LiDAR, 10 % vs 3.0 % on the lobby), its own metres are useless on this camera (camera height 3–6 m instead
  of 1.05; it has no FOV input), its floor fit holds only 54 % inliers (MoGe 79 %), and its scale wanders 16 % between
  keyframes. After floor scaling the obstacle error is 21 cm against MoGe's 18 cm, so it is a usable fallback where speed
  is all that matters (e.g. if the NPU's MoGe build stays too slow), not a replacement. On the NPU it is the likeliest to
  be fast (6.4 M parameters, convolutions only), but its exported head ends in a full-size resize and an exp, the same tail
  that went wrong on the chip for MoGe; no register warnings this time, still check it on the robot before trusting it. Its keyframes disagree by 5 % when
  warped into each other (MoGe 2.4 %), which would blur the fused map.
- **UniK3D ViT-S** has the best lobby shape (2.7 %) and the best raw scale (1.09 m camera height), but it is 2× slower
  (its smallest trained input is 3.5× MoGe's pixels), its floor and walls disagree in scale (×1.19 vs ×1.26), so after
  floor scaling obstacles come out 30 cm off (+18 % too far), and its NPU build has the register warnings that broke MoGe.
  **On the raw fisheye it is worse than on the rectified frame** (LiDAR 5.6 vs 4.2 %, lobby 6.6 vs 2.7 %) at the same cost,
  and much worse without our lens model (8.6 %, 11 %): rectifying first (2 ms on the Mac with the OpenCV remap now, 66 ms measured on the robot before it) is cheaper than
  that loss. Its one real win: the best 0.3–1 m error of the metric models (14 cm; only DA3 is lower).
- **Depth Anything 3 Small** is relative, slower (×1.9 on the GPU, ×3.4 on the CPU) and worse on the LiDAR (6.4 %). Its near
  range is the best of everything (9 cm at 0.3–1 m) and its frames agree best after floor scaling (1.6 %), but at 2–3× the
  obstacle error beyond 1 m. **Multi-view does not help the live worker**: frames from one call share a scale (spread 0.8–1.1 %
  inside a window, against 7 % for single views), but the live worker keeps only the newest frame of each sliding window, and
  those still differ in scale by 7–8 % between windows; the live floor scaling already removes most of that (frames disagree
  1.6–2.0 % with windows, 1.6 % without). Lobby accuracy is the same (3.2 vs 3.3 %) at 4–8× the time. A window would only pay
  off if a whole window's depths were fused together, as a batch step, not per keyframe.
- Every model still reads obstacles 12–23 % too far after floor scaling on this one frame (MoGe +12 %), as noted above.
- Setup quirks: UniK3D and DA3 install with `--no-deps` plus their real dependencies (see the script's docstring); DA3 needs
  `KMP_DUPLICATE_LIB_OK=TRUE` on the Mac (a second libomp); UniK3D's camera module computes in float64, which ONNX Runtime and
  the NPU refuse, so `export_new.py` casts it to float32; DA3's RoPE uses `torch.cartesian_prod` (no ONNX export, replaced by
  a meshgrid). xFormers isn't available on the Mac; both fall back to plain attention.

### Retest, one model per process (2026-10-31, 01:00)

The first run timed every model interleaved with MoGe in one process while the laptop sat at load 110–125. This retest
starts a fresh process per model with nothing else heavy running (load 23–38), 3 warm-up and 20 timed calls on the lobby
frames (`new_models.py`'s models; median ms). Accuracy was re-predicted and re-scored from scratch and matches the first
run. YOLO26n was also tried at 384 and 640, and on a padded square instead of the stretched one it was trained on.

| model | Mac GPU | Mac CPU (4 threads) | LiDAR floor+walls | obstacles < 3 m | floor plane inliers | lobby |
|---|---:|---:|---:|---:|---:|---:|
| **MoGe-2 ViT-S 300 (live)** | 43.8 | 413 | **3.7 %** | **17.6 cm** | **0.79** | 3.0 % |
| YOLO26n-depth 384 | **11.5** | **43** | 11.5 % | 53.0 cm | 0.77 | 10.5 % |
| YOLO26n-depth 512 | 13.8 | 89 | 8.3 % | 21.3 cm | 0.54 | 10.2 % |
| YOLO26n-depth 640 | 15.2 | 131 | 8.9 % | 25.6 cm | 0.56 | 10.3 % |
| YOLO26n-depth 768 | 18.8 | 187 | 8.4 % | 23.4 cm | 0.56 | 11.6 % |
| YOLO26n-depth 512, padded square | – | – | 16.3 % | 33.7 cm | 0.41 | 12.7 % |
| YOLO26s-depth 768 | 25.7 | 279 | 9.8 % | 33.1 cm | 0.53 | 11.2 % |
| UniK3D ViT-S, rectified | 78.0 | 357 | 4.2 % | 29.6 cm | 0.79 | 2.7 % |
| UniK3D ViT-S, rectified, 100k px | 51.4 | 226 | 5.6 % | 31.7 cm | 0.79 | 2.8 % |
| DA3 Small 336 | 47.0 | 394 | 7.6 % | 27.5 cm | 0.74 | 5.6 % |
| DA3 Small 504 | 66.0 | 986 | 6.4 % | 23.5 cm | 0.75 | 3.3 % |

Alone, MoGe takes 44 ms, not the 72 ms of the loaded run, so the "YOLO is 3× faster" ratio holds: 512 is 3.2× faster
on the GPU and 4.6× on the CPU. **YOLO26n 512 is the only candidate that is much faster and still close on obstacle
distance** (21 vs 18 cm within 3 m), but its scene shape is 2.2× worse and only half its floor points lie on one plane
(MoGe four in five), which is what bends walls in the fused map. Padding to keep the aspect ratio makes it clearly worse:
the model expects the stretched square it was trained on. 384 is fast but its distances fall apart.

**Decision:** MoGe-2 stays the live model on the laptop (44 ms of a ~120 ms frame). YOLO26n 512 is the candidate for
the robot itself, where speed decides and MoGe needed NPU workarounds: a clean RK3588 build (compiler and simulator),
not yet timed on the chip; best used for the obstacle check (distances), not for the map's shape.

**Update (2026-10-31, 01:10): YOLO26n-depth 512 is now the live default** (Mathias's call: speed first).
`r1ai.recon.live --model yolo`, and `auto` (the bridge's build-3D-by-default worker, the 3D page) picks it when
Ultralytics is installed (it is in the `depth` extra; the weights, 12 MB, download to `~/.cache/r1ai/models` on first
use), else MoGe-2, else DA2 metric. The whole worker on the 129-keyframe Framdrift walk: depth 32 ms against MoGe's 97 ms
in the same (loaded) conditions. The price shows in the floor plan: with the simulator's true walls drawn over both
(blue; the walk's dead-reckoned poses are the same for both), MoGe's walls mostly sit on the real ones and its main
direction (14°) matches the building, while YOLO's floor and walls spill outside the rooms (distances read long further
out) and its main direction comes out at 1°. Use `--model moge` (or the 3D page's MoGe option) when the map's shape
matters more than speed.

![MoGe (left) and YOLO26n (right) live floor plans with the true walls in blue](img/live-map-moge-vs-yolo.png)

## Making the depth step faster, and a Hugging Face scan (2026-10-31)

Where MoGe-2 ViT-S at 300 tokens spends its time on the Mac GPU (`tools/depth_bench/profile_moge.py`: an MPS sync around
each top-level module, median of 20; laptop load about 50):

| part | ms |
| --- | ---: |
| ViT-S encoder | 12.8 |
| neck | 6.9 |
| points head (the depth) | 7.4 |
| **normal head (unused)** | **7.2** |
| **mask head (unused)** | **7.2** |
| scale head | 0.4 |
| MoGe's own pre- and post-processing in `infer()` (resize, shift solve, output resize) | 17.1 |
| total | 59.0 |

- **Dropping the two unused heads saves about 30 %**: 50–61 ms → 35–41 ms over three alternating runs, with depth
  **identical** (max difference 0). MoGe skips any head that isn't there: `del model.normal_head, model.mask_head` after
  loading. **Done in `recon/live.py` (2026-10-31)**: the live `Depth("moge")` call went from about 54 to 38 ms on the Mac
  GPU (median of 6 alternating rounds of 20 frames, load about 40). Checked on 51 frames from 20 recorded walks: inside
  the rectified view depth is bit-identical and the mask removed no pixel there; it only marks the black border outside
  the fisheye's view, which the live layer drops with the rectifier's `valid` anyway. (It matters with `--model moge`;
  YOLO26n is the default.) The NPU build already leaves both heads out: it is cut at the points head and the metric scale.
- **Half-precision weights: no reliable gain** on MPS (56 vs 56 ms in one run, 45 vs 50–61 ms in another, depth within
  0.07 %). The model is small enough that the GPU waits on dispatch more than on arithmetic. `use_fp16` itself only
  autocasts on CUDA.
- The ViT is only a fifth of the time. Of the rest, a third is MoGe's Python-side pre/post-processing, which could be
  trimmed (we only need depth at 518×336, with the focal known), and a quarter is the unused heads.
- **Rust (or C) would not speed up the networks.** Their maths already runs in compiled native kernels (Metal on the Mac,
  the NPU on the robot), and Python only passes tensors between them. Where native code can pay off is the robot's CPU
  side: the map update was the biggest step there (315 ms on 2026-10-30, before the fusion was made 2× faster and before
  keyframes every 0.5 s), and it is mostly scattered voxel writes. Algorithmic cuts come first (fewer free-space samples),
  as with rectify, which an OpenCV fixed-point remap took from 47 to 2 ms on the Mac.
- On the robot, in order: time the 300-token head-cut MoGe build and YOLO26n 512 on the NPU; overlap the CPU steps of one
  frame with the NPU run of the next (about 2 frames/s estimated above); mixed INT8 (attention and LayerNorm kept in
  FP16) is untested, full INT8 was faster (209 ms) but 34 % off on the chip.

Hugging Face scan for newer fast, good models (2026-10-31; `depth-estimation` models by recent likes, trending and
creation date, plus model cards; none benchmarked here):

| model | what it is | worth testing? |
| --- | --- | --- |
| `Ruicheng/moge-3-vitl`, `moge-3-vitg` (Aug 2026) | MoGe-3: MoGe with a sparse 3D refinement step; ViT-L (370 M) and ViT-g (1.25 B) only | not for speed: MoGe-2 ViT-L already took 1.4 s here; no ViT-S released |
| `facebook/hyden-mogev2-metric-point` (Mar 2026) | gated, no public card; name suggests a MoGe-2 metric point-map variant | ask for access, then run `new_models.py` on it |
| `Arm/depth-anything-v3-small-mix-precision` (Sep 2026) | DA3 Small as LiteRT/ExecuTorch FP16, 158 ms on one phone Arm CPU thread at 504×378 | no: DA3 Small is relative and scored 6.4 % on the LiDAR (MoGe 3.7 %) |
| `google/tipsv2-b14-dpt` (Apr 2026, LiteRT version too) | TIPSv2 ViT-B/14 with a DPT depth head | probably not: base-size backbone, larger than ViT-S |
| `open-noodle/distill-any-depth-small`, DA2 ONNX re-uploads | relative depth, older architectures | no |
| `huawei-bayerlab/marigold-v2-0`, `cyun9286/PURE`, `robbyant/lingbot-depth`, `nvidia/c-foundationstereo-s` | diffusion depth, multi-view reconstruction, RGB-D depth completion, stereo | no: not fast single-camera models |
| AsyncMDE (arXiv 2603.10438, no HF release found) | a frozen foundation model on keyframes plus a 3.8 M-parameter fast path in between, 161 frames/s on a Jetson AGX Orin | the idea fits our keyframe worker (MoGe on keyframes, a tiny model between); no code to try yet |

Nothing on Hugging Face beats MoGe-2 ViT-S on metric quality at its size, and nothing small is both faster and better
than YOLO26n-depth on speed. The cheapest speedup found is the head drop above.

The same Ultralytics package also has detection, segmentation, pose and open-vocabulary models that could serve other
parts of the robot: docs/vision-models.md.


## YOLO26-depth: all five sizes (2026-10-31)

Every YOLO26-depth size (n, s, m, l, x) at 512 and 768 px (stretched to a square, as trained), scored like the candidates
above (`new_models.py`; LiDAR frame, distance after the live floor scaling, lobby walk, keyframe consistency). All eleven
were timed **interleaved in one process** so they shared the laptop's load (GPU run at load 58–74, CPU at
43–59; MoGe already without its unused heads), median of 20 after warm-up; peak RAM is a fresh process per model.

| model | params | Mac GPU (× MoGe) | Mac CPU, 4 threads (× MoGe) | LiDAR floor + walls | obstacles < 3 m | lobby | keyframes disagree | floor points on one plane | peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO26n-depth 512** | 6.4 M | 26 ms (×0.44) | 120 ms (×0.62) | 8.3 % | 21 cm | 10.2 % | 5.3 % | 54 % | 0.59 GB |
| YOLO26n-depth 768 | 6.4 M | 36 ms (×0.58) | 204 ms (×1.05) | 8.4 % | 23 cm | 11.6 % | 4.3 % | 56 % | 0.59 GB |
| YOLO26s-depth 512 | 13.2 M | 28 ms (×0.43) | 153 ms (×0.79) | 13.9 % | 55 cm | 12.6 % | 6.0 % | 69 % | 0.65 GB |
| YOLO26s-depth 768 | 13.2 M | 40 ms (×0.64) | 284 ms (×1.22) | 9.8 % | 33 cm | 11.2 % | 4.7 % | 53 % | 0.65 GB |
| YOLO26m-depth 512 | 23.3 M | 36 ms (×0.58) | 250 ms (×1.28) | 11.4 % | 45 cm | 8.3 % | 4.8 % | 71 % | 0.76 GB |
| YOLO26m-depth 768 | 23.3 M | 58 ms (×0.97) | 391 ms (×1.98) | 10.2 % | 37 cm | 9.8 % | 4.5 % | 78 % | 0.75 GB |
| YOLO26l-depth 512 | 27.7 M | 39 ms (×0.66) | 314 ms (×1.58) | 8.2 % | 23 cm | 14.9 % | 6.5 % | 64 % | 0.78 GB |
| YOLO26l-depth 768 | 27.7 M | 67 ms (×1.20) | 532 ms (×2.68) | 7.0 % | 22 cm | 10.8 % | 5.0 % | 64 % | 0.78 GB |
| YOLO26x-depth 512 | 57.0 M | 68 ms (×1.17) | 500 ms (×2.32) | 8.6 % | 24 cm | 8.1 % | 4.8 % | 65 % | 0.82 GB |
| YOLO26x-depth 768 | 57.0 M | 143 ms (×2.35) | 709 ms (×3.72) | 8.9 % | 32 cm | 10.5 % | 4.2 % | 75 % | 0.96 GB |
| **MoGe-2 ViT-S 300 (heads dropped)** | 35.1 M | 57 ms (×1.00) | 208 ms (×1.00) | 3.7 % | 18 cm | 3.0 % | 2.4 % | 79 % | – |

- **Bigger is not better on this camera.** No size beats the nano on obstacle distance (21 cm at 512), and none gets near
  MoGe-2 (3.7 % on the LiDAR, 18 cm, 3.0 % on the lobby). The best YOLO LiDAR score is l at 768 (7.0 %) at 2.6× the nano's
  time; the best lobby score is x at 512 (8.1 %), 2.6× slower. s at 512 is the worst of all (13.9 %, 55 cm). The limit is the
  scene (a wide rectified fisheye, a low camera) more than the network's size.
- **512 beats 768 for the nano** on obstacles (21 vs 23 cm) and time (26 vs 36 ms GPU, 120 vs 204 ms CPU); 768 helps the
  larger sizes a little on the LiDAR, not on obstacles. YOLO26n-depth 512 stays the right YOLO for the live default.
- Every size keeps only 53–78 % of floor points on one plane (MoGe 79 %) and disagrees 4–7 % between keyframes (MoGe 2.4 %),
  which is what makes the YOLO floor plan rougher.
- The interactive page (https://claude.ai/artifact/6S4x6YwicSZzYnPGSdk2hr) now has these sizes in the LiDAR grid, the
  speed/accuracy chart, the network table, a sizes table, and per-frame depth for MoGe-2 300, the five sizes, UniK3D and
  DA3, each tile with its time per frame (`build_viz_new.py` builds that data; `index.html` is the page).

## Floor plans per model against the simulator's true layout (2026-10-31, 02:20)

`tools/depth_bench/floorplan_bench.py` records one deterministic walk in the R1 AIR simulator (Framdrift 3rd floor,
no people, fake clock): A* on the true layout through the rooms, a full turn at each stop, ~1,225 keyframes recorded by
the bridge's own Memory. Twice: with exact poses (the sim's odometry errors at zero: only depth differs) and with the
sim's odometry errors (what the robot would have). Each model then runs the live worker on its own copy, and its
floor plan (straight walls, floor, clutter) is scored against the true walls and furniture rasterised at 10 cm, inside
the region it mapped. Precision: share of the drawn wall length within 20 / 35 cm of something real; recall: share of
the real walls and furniture there within 35 cm of a drawn wall.

| exact poses | wall precision 20 / 35 cm | wall recall 35 cm | wall to truth (median) | main direction error |
|---|---:|---:|---:|---:|
| YOLO26n-depth 512 | 0.34 / 0.43 | 0.18 | 50 cm | 3.8° |
| **MoGe-2 300** | 0.58 / 0.70 | 0.28 | 14 cm | 2.2° |
| DA2 metric | 0.47 / 0.60 | 0.35 | 30 cm | 0.2° |
| hybrid, MoGe every 2nd | 0.59 / 0.72 | 0.31 | 20 cm | 2.2° |
| hybrid, MoGe every 3rd | 0.67 / 0.77 | 0.33 | 10 cm | 2.2° |
| hybrid, MoGe every 4th | 0.66 / 0.76 | 0.29 | 10 cm | 1.2° |

With the sim's odometry errors: YOLO 0.28 / 0.39 (60 cm), MoGe 0.46 / 0.64 (30 cm), hybrid every 3rd 0.48 / 0.63
(22 cm). Floor IoU is 0.65-0.69 for every model (the floor spills ~18 % past the walls for all of them: not a depth
difference).

**Speed, the whole worker per keyframe** (first 250 keyframes, each mode twice back to back, load 31-38, MoGe-2 without
its unused heads): YOLO26n 68-77 ms, MoGe-2 76-84 ms, hybrid every 4th 84-86 ms, every 3rd 91-96 ms.

What this says:
- The floor plan's straight walls need MoGe's shape: YOLO's walls are 2-3× further from the real ones.
- The hybrid draws as good a floor plan as MoGe alone, but costs more per frame than MoGe alone now that MoGe skips its
  unused heads (~38 ms): it runs both networks plus a second grid. It stays available (`--model hybrid`,
  `--plan-every N`) and is not the automatic default.
- MoGe alone is ~10 % slower per frame than YOLO alone on the Mac and better on everything else here (and on obstacle
  distance against the LiDAR, 18 vs 21 cm). YOLO's case is the robot's NPU, where MoGe needed workarounds.
- Building this bench found two bugs, both fixed: the floor plan's main direction was pinned to 0° by grid aliasing
  (every map was rotated by the building's angle), and the memory map re-anchored odometry after every gap in its
  readings, locking in dead-reckoning heading errors (median pose error 6.1 m on this walk, now 0.53 m).

![Floor plans of YOLO26n, MoGe-2, DA2 metric and the hybrid (every 3rd), exact poses; blue: the true walls and furniture](img/floorplan-models-vs-truth.png)

## LingBot-Map: streaming 3D reconstruction (2026-10-31)

[LingBot-Map](https://github.com/Robbyant/lingbot-map) (Robbyant, Apache-2.0; `robbyant/lingbot-map`, 4.6 GB checkpoint, about
1.2 B parameters) is a different kind of model from the depth networks above: it takes frames one by one, keeps the earlier
ones in a KV cache, and returns depth **and** the camera pose for every frame, like MapAnything but online. Run with
`tools/depth_bench/lingbot_eval.py` (own venv; FlashInfer is CUDA-only, so `use_sdpa`; its 3D RoPE table is complex128,
which MPS can't hold, so the script casts it to complex64) on the lobby walk's 11 keyframes (2 or 8 frames to start, the rest
streamed), and as a single view on the LiDAR frame (the robot hung still, so no multi-view test there).

| model | lobby shape | keyframes disagree | raw scale spread | camera poses vs MapAnything | LiDAR floor + walls | obstacles < 3 m | Mac GPU per frame |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| MoGe-2 ViT-S 300 | 3.0 % | 2.4 % | 3.7 % | none (needs odometry) | **3.7 %** | **18 cm** | 38–57 ms |
| YOLO26n-depth 512 (live default) | 10.2 % | 5.3 % | 16.6 % | none | 8.3 % | 21 cm | **26 ms** |
| Depth Anything 3 Small, one view | 3.3 % | 1.6 % | 7.1 % | none | 6.4 % | 24 cm | 66 ms |
| **LingBot-Map, streaming (2 start frames)** | **2.7 %** | **1.3 %** | **2.9 %** | **4.8 cm RMSE over 2.1 m, 0.8° (max 1.5°)** | 5.3 % (one view) | 25 cm (one view) | 0.7–1.0 s (fp16) |
| LingBot-Map, streaming (8 start frames) | 2.8 % | 1.4 % | 2.2 % | 4.6 cm, 0.6° (max 1.3°) | – | – | 8.0 s for the 8, then 1.1 s (fp32) |

- **Poses**: camera positions after one similarity alignment to MapAnything's (metres through MapAnything's ×1.156), and
  rotations as each frame's turn relative to the first (the walk turns up to 32°; a near-straight walk leaves an absolute
  alignment loose about its own line, which first showed up as a constant 17° "error"). Its own focal estimate is 182 px
  against the true 181, with no FOV given. Depth is up to scale (camera height 0.31–0.34 "units"), so the live floor scaling
  still applies.
- **Best map-making numbers of anything tested**: the best lobby shape, keyframes that agree best after floor scaling,
  the steadiest raw scale, and poses good enough to build a map without odometry. As a single-view depth model on the
  LiDAR frame it is behind MoGe-2 (5.3 vs 3.7 %, 25 vs 18 cm on obstacles), though it has the most floor points on one
  plane (82 %).
- **Speed (M1 Max, MPS)**: fp16 gives the same accuracy as fp32 (to 0.01 %). One frame alone 0.67 s; streamed frames
  0.7–1.0 s on the lobby walk and 1.1 → 1.3 s over a 24-frame walk, rising as the cache grows (every frame attends to all
  cached ones; the model keeps a 64-frame sliding window plus the start frames). Peak RAM 8.9 GB. On a laptop already deep in
  swap (others' work), a 64-frame run thrashed and was stopped; the timings above are from runs with memory to spare.
- **Not a robot-NPU model**: 35× MoGe-2 ViT-S's parameters and a growing, variable-length cache; the RK3588 runs MoGe
  in 289 ms. **Where it fits**: on the laptop as the map and pose source at keyframe rate (about one keyframe per second
  keeps up), replacing the MapAnything pod and the dead-reckoned poses, while YOLO26n or MoGe-2 keeps doing the fast
  per-frame obstacle depth. Not tried yet: the MLX port (`uqer1244/mlx_lingbot-map`, int8/int4 weights), which may be
  faster on Apple Silicon, and a long real walk against the LiDAR map once one is recorded.
- On the interactive page: a LingBot-Map table, its LiDAR row and chart point, and its per-frame depth on the lobby walk.

## Depth Anything 3: every size, and up close (2026-10-31, 13:20)

Only DA3 Small had been tested. Now Base, Large 1.1, Mono Large and Metric Large too (Metric: metres = output × focal /
300, focal in pixels at the processed size), all at 504 px, on the same checks as above (`new_models.py predict/score/
consistency/timing`, names `da3b_504`, `da3l_504`, `da3mono_l_504`, `da3metric_l_504`, `da3metric_l_336`). Giant (1.1 B
parameters) left out. Mac GPU timed in one process with MoGe-2 300 at load 12–19 (MoGe 34 ms in the same rounds).

| model | params | Mac GPU | LiDAR floor + walls | raw metres vs LiDAR | obstacles < 3 m | 0.3–1 m | lobby | keyframes disagree | own camera height (1.05 m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MoGe-2 ViT-S 300** | 35 M | **34 ms** | **3.7 %** | ×1.09 | **18 cm** | 16 cm | **3.0 %** | 2.4 % | 1.18 m |
| DA3 Small | 34 M | 70 ms (×2.0) | 6.4 % | up to scale | 24 cm | **9 cm** | 3.3 % | **1.6 %** | – |
| DA3 Base | 135 M | 128 ms (×3.8) | 7.2 % | up to scale | 29 cm | 20 cm | 3.9 % | 2.0 % | – |
| DA3 Large 1.1 | 411 M | 339 ms (×10) | 5.1 % | up to scale | 24 cm | 18 cm | 3.6 % | 2.8 % | – |
| DA3 Mono Large | 334 M | 248 ms (×7.2) | 8.3 % | up to scale | 35 cm | 13 cm | 9.6 % (floor tilted 19°) | 3.2 % | – |
| DA3 Metric Large | 334 M | 254 ms (×7.3) | 7.9 % | **×1.00** | 29 cm | 28 cm | 4.6 % | 2.8 % | 1.24 m |
| DA3 Metric Large, 336 px | 334 M | 137 ms (×4.0) | 7.5 % | ×1.01 | 30 cm | 29 cm | 5.2 % | 2.7 % | 1.22 m |

**Up close** (`tools/depth_bench/close_range.py`): the bridge's own `Locator` (floor scale at the first look, then
carried) on the simulator's elevator call button from 1.3 m down to 0.3 m, at the offsets and headings the reach step
really ends up at, with the button's true box (so the error is the depth model's alone). 3D error:

| model | 1.3 m | 1.0 m | 0.6 m | 0.45 m | 0.3 m |
| --- | ---: | ---: | ---: | ---: | ---: |
| MoGe-2 ViT-S 300 | 5 cm | 9 cm | 13 cm | 47 cm | 49 cm |
| YOLO26n-depth 512 | 37 cm | 19 cm | 31 cm | 2 cm | 34 cm |
| DA3 Small / Base / Large 1.1 | 5–9 cm | 29–70 cm | 72–98 cm | 70–102 cm | 93–145 cm |
| DA3 Mono Large | 5 cm | 18 cm | 40 cm | 28 cm | 67 cm |
| **DA3 Metric Large, floor-scaled** | **2 cm** | **10 cm** | **5 cm** | **2 cm** | **12 cm** |
| DA3 Metric Large, its own metres (no floor fit) | 22 cm | 4 cm | 4 cm | 4 cm | 19 cm |

- **MoGe-2 stays the best general model** (LiDAR, obstacles, lobby, and 2–10× faster than any DA3). Bigger DA3 is not
  better on this camera: Base is worse than Small, Large 1.1 is the best DA3 on the LiDAR (5.1 %) at 10× MoGe's time,
  Mono Large bends the floor.
- **DA3 Metric Large is the one new thing worth having**: the first model whose own metres match the LiDAR (×1.00 on the
  real robot frame) and the only one that stays within a few cm of a wall filling the view. Every scale-free model
  (MoGe, DA3 Small/Base/Large) reads a close wall far too far once the floor's scale no longer applies; a metric model
  with a fixed focal-based scale doesn't have that failure. YOLO26n's 2 cm at 0.45 m is luck (19–37 cm at the other
  spots).
- Where it fits: the reach step's cross-check on the laptop (the bridge runs there; 0.25 s per look, a few looks per
  press), not the live map (7× MoGe's time, rougher shape) and not the robot's NPU (DA3's RoPE gathers crash
  rknn-toolkit2, above). Today's reach doesn't use depth up close (floor edge + camera ray, within 2 cm in the sim); on
  real floors, where the floor edge may be harder to find, Metric Large is the fallback to try. Simulator frames only so
  far; its own metres were 17 % long at 1.3 m on rendered frames, though right on the real one.
- Not wired into the bridge (31 Oct): the task passes 4/4 in the sim without depth up close, the package would add a
  334 M-parameter dependency to the bridge's environment, and nothing has been tested on real frames near a wall yet. Worth
  doing once a real-robot reach finds no floor edge. The live map stays on YOLO26n (speed: 14 vs 44 ms); the task's
  Locator already prefers MoGe-2 (steady scale), and `--model hybrid` adds MoGe-2 for the floor plan.
- On the interactive page: "Depth Anything 3: every size" and "Up close: locating the elevator button"
  (`build_viz_da3.py` builds `viz/da3.json`).

## Camera to map on the robot's budget (2026-10-31, 03:40)

Question: how much faster can one keyframe get from camera to map, with the robot's CPU in mind (RK3588: 4 A76 + 4 A55
cores, already at load ≈ 8–11 from `state_estimator` and `r1_controller`; the network goes on the NPU)?

**The benchmark, rebuilt.** `tools/depth_bench/pipeline_bench.py` times the live worker's own functions
(`r1ai.recon.live`), single-threaded, in follow mode (a keyframe every 0.5 s while walking, each one the newest when it
is processed), on 60 keyframes of the floor-plan bench's sim walk. It runs on the robot unchanged (Python 3.8, NumPy, PIL,
a copy of `src/r1ai`; `--depth rknn:yolo26n_512_fp16.rknn` for the NPU). The old robot figures came from a separate copy
of the pipeline that had drifted from the live code, which is why its 315 ms map update no longer describes what runs.

**Mac, one core** (M1 Max, load 18–28 from other work; medians, ms per keyframe, the network not included):

| step | before (30 Oct worker) | now | now, no point chunks |
| --- | ---: | ---: | ---: |
| decode JPEG | 2.6 (1280×720) | 1.6 (decoded at 640×360) | 1.7 |
| rectify (OpenCV) | 1.1 | 1.1 | 1.1 |
| floor scale + points | 7.1 | 6.9 | 7.1 |
| point chunk (`/map3d` only) | 4.9 | 4.8 | 1.0 |
| depth thumbnail (viewer's depth camera) | 21.9 | 7.7 | 7.8 |
| map update (log-odds grid, free space) | 28.6 | 20.6 | 20.6 |
| fused map + top-down files, per frame | 24.6 (every frame) | 12.4 (every 2nd) | 12.2 |
| **total** | **90.8** | **55.0** | **51.4** |

What changed (`src/r1ai/recon/live.py`, `obstacle.py`):
- **Half-size decode**: a 1280×720 JPEG is decoded straight to 640×360 (`Image.draft`, DCT scaling). The 518×336 view
  needs 181 px per radian at its centre; the half-size fisheye still has 251, and towards the edges both sizes are
  upsampled. After floor scaling, YOLO depth differs from the full-size decode by 1.7 % (median per frame), against 0.9 %
  from shifting the same frame by one pixel. On the robot this step was 13 ms, so the saving is larger there.
- **Depth thumbnail**: the Turbo colours from a 256-entry table instead of a 6th-order polynomial per pixel, and PNG at
  zlib level 1 (2.5 ms against 20 ms, twice the bytes: ~50 KB).
- **Fewer free-space updates, the same carving**: rays 4 px apart are closer together than a 5 cm voxel near the camera,
  so there only every 2nd ray (to 0.85 m) or every 4th ray (to 0.42 m) in both directions carves; beyond that all do.
  31 % fewer grid updates per frame; per frame 0.08 % of the voxels the full carving reaches are missed, and after 60
  frames the occupied voxels differ by 0.07 %. The grid update itself is now in place (no temporaries), 7.8 → 6.5 ms.
- **Map files at most once a second** (`--out-every`, the viewer polls them every 1.5 s), plus once more when the
  keyframes stop, so the last frames always reach the map. The depth thumbnail is still written for every newest frame.
- **`--no-chunks`**: the per-keyframe point chunks only feed `/map3d`; the viewer's 3D view reads `fused.bin`.

**Tried and dropped: carving along fewer rays everywhere** (free space along every 8th pixel's ray, hits along every
4th). The map update drops from 24 to 8 ms, but phantom depth is then no longer carved away: walls 117 cm from the truth
(was 50), wall precision 0.25 (was 0.34), floor IoU 0.61 (was 0.67). Free-space carving is what cleans YOLO's noise.

**Quality** (floor-plan bench, YOLO26n, same walks as above):

| walk | code | wall precision 20 / 35 cm | wall to truth | wall recall 35 cm | floor IoU | floor outside truth |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| exact poses | before | 0.34 / 0.43 | 50 cm | 0.18 | 0.67 | 18.2 % |
| exact poses | half decode only | 0.46 / 0.55 | 30 cm | 0.26 | 0.67 | 18.1 % |
| exact poses | now | 0.46 / 0.55 | 30 cm | 0.26 | 0.67 | 18.1 % |
| sim odometry | before | 0.28 / 0.39 | 60 cm | 0.17 | 0.65 | 19.0 % |
| sim odometry | now | 0.33 / 0.39 | 70 cm | 0.18 | 0.64 | 19.1 % |

So the map is as good as before: better on one walk, mixed on the other (YOLO's frame-to-frame noise moves single walls
by 10–20 cm between runs).

**On the robot (projection, not measured: the robot was offline).** The 30 Oct robot steps ran 2.5–3.5× slower than the
Mac's single core. At that ratio the CPU part is about 130–180 ms per keyframe with OpenCV. Without OpenCV, the NumPy
rectify costs about 12 ms on the Mac (≈ 35–45 ms on the robot); `opencv-python-headless` has an aarch64 wheel for the
robot's Python 3.8, and nearest-neighbour sampling would be 1.4 ms but changes the image, so it is not used. The network
is the other half: MoGe-2 600 tokens takes 289 ms on the NPU (measured); YOLO26n 512 has a clean FP16 build
(`rknn_2026-10-31/yolo26n_512_fp16.rknn`, simulator matches ONNX) and is a plain CNN, so it should take a fraction of
that, but it is untimed. With the network on the NPU and the CPU steps of one frame overlapping the next frame's network,
the CPU part sets the pace: about 5–7 keyframes/s, more than the 2 per second the robot records while walking.

### Rust and a second core (31 Oct, 04:05)

**Rust, for the one loop NumPy does badly.** Free-space carving is ~330 k voxel steps per keyframe; in NumPy that is a
chain of whole-array temporaries (ray index, step, positions, keys, bounds, flat index) before one scatter. `native/r1map`
(Rust, a plain C ABI, loaded with `ctypes` by `r1ai/native.py`, so it needs no Python headers and works with the robot's
Python 3.8) walks each ray once and updates the grid in place, with a per-voxel stamp so a voxel crossed by several rays
of a frame changes once, exactly as the NumPy path does. The grid comes out bit-identical (`tests/test_native.py`, 130
random frames). Map update **20 → 4.8 ms**. Build with `scripts/build_native.sh`; without the library everything falls
back to NumPy (`R1AI_NATIVE=0` forces it). The other steps don't justify Rust: decode and rectify are already native
(libjpeg-turbo, OpenCV), and the rest are a few vectorised passes over 518×336.

**A second core, for the files.** The map files (fused map, top-down with straight walls) and the depth thumbnail are
written on a writer thread from copies of the touched part of the grid (`FusedMap.frozen`, 0.9 ms), one write at a time;
if it is still busy the round is skipped, since the next keyframe brings a newer map. The frame loop's work for a
keyframe ends once it is in the grid. Splitting the carving itself over cores would not pay: it is memory-bound and
already 4.8 ms. Overlapping the network (NPU on the robot, GPU on the Mac) with the previous frame's CPU steps is the
other place more cores help; that matters when keyframes queue up, not for one keyframe's latency.

**Mac, one core per thread** (pipeline_bench.py, load 22–28, ms per keyframe, network not included):

| | before (30 Oct) | NumPy, today | **Rust + writer thread** | same, no point chunks |
| --- | ---: | ---: | ---: | ---: |
| frame loop | 87.4 | 53.7 | **19.3** | **15.7** |
| writer thread (other core) | – | – | 19.1 | 19.2 |
| map update inside it | 27.6 | 20.2 | 4.8 | 4.8 |

On the robot (2.5–3.5× the Mac's single core on 30 Oct) that is roughly 40–70 ms on the frame loop plus a second core
for the files: projected, not measured.

### The network, the points and overlapping keyframes (31 Oct, 04:35)

- **YOLO26n through Core ML on the Mac**: the live worker exports YOLO26n-depth to ONNX once
  (`~/.cache/r1ai/models/yolo26n-depth-512.onnx`) and runs it with ONNX Runtime's Core ML provider (`MLComputeUnits:
  ALL`, which puts it on the GPU through Apple's stack): **9.5 ms against 15.3 ms** in PyTorch on MPS, the same depth
  (median difference 0.0001 %; the upsampling to 518×336 copies Ultralytics' `align_corners=True`). Neural Engine only
  is slower (40 ms); ONNX Runtime on one CPU core takes 274 ms, so off the Mac PyTorch stays. `R1AI_YOLO_TORCH=1`
  forces PyTorch. (coremltools 9 can't convert the model directly: its torch frontend fails on a cast.)
- **Calling YOLO's model directly instead of `predict()`** saves only 0.5 ms: not done.
- **Points on the kept pixels only**: the per-frame point cloud uses every 2nd pixel, and now only those are
  back-projected and edge-tested (against their full-size neighbours, `edge_mask_sub`), with the same points as before:
  6.7 → 5 ms. Not worth Rust.
- **Overlap**: the next keyframe's decode, rectify and network run on a second thread while the current one is fused
  (`--no-overlap` turns it off). One keyframe's latency stays the same; keyframes per second nearly double. The whole
  floor-plan walk (1,225 keyframes, Mac load ≈ 5): **50.0 s → 26.5 s**.
- **384 px input instead of 512**: on the Mac GPU only 11.3 against 12.6 ms, and walls 42 cm from the truth against 30;
  512 stays the default (`--yolo-imgsz 384` for trying it on the robot's NPU, where size matters more).

Floor plan with all of it (exact poses): wall precision 0.46 / 0.55, walls 30 cm from the truth, floor IoU 0.67, as
before. CPU stages on one Mac core (pipeline_bench.py, network not included): frame loop 16.1 ms (13.5 without point
chunks), the writer thread 18 ms on another core. One keyframe from camera to map on the Mac: decode + rectify 3.5,
network 12.6, points and the rest on the loop ≈ 15, map update 4.6: **about 35 ms** (load ≈ 7; 84 ms this morning at
load ≈ 17).

Next on the robot, in order: `robot_bench.py` (grab + NPU: YOLO26n 512, MoGe-2 300 and 600) and `pipeline_bench.py
--depth rknn:yolo26n_512_fp16.rknn` with a copy of `src/r1ai`, both under `/root/r1exp`; check YOLO's NPU output
against ONNX before trusting its time (its tail is a full-size resize and an exp, the step that broke MoGe's first build).


## Against tape-measured truth on the real robot, calibrated camera (2026-11-03)

`tools/depth_bench/gt_wall_eval.py`: a flat wall square in front of the standing robot at tape distances 0.50 / 0.96 /
1.50 / 2.00 / 2.50 / 3.00 m (`~/.r1ai/robot-checks/depth-gt-20261103`), the camera from docs/robot.md (1.115 m, 17.16 deg
at body pitch 0, plus each frame's IMU pitch and odometry height). Truth per pixel of the live 518 x 336 rectified view =
the nearer of the floor and the wall plane, scored in a central band (-15..+10 deg) that holds only wall and floor (its
floor-wall line checked against the real baseboard in every capture). Wall error = median |d - truth| / truth after the
live layer's own floor scaling (YOLO with its power law, as live). Shape = one scale on wall + floor. Mac M-series, MPS.

| model | wall error, mean 0.96-3 m | at 0.96 m | at 3.00 m | shape | ms |
|---|---|---|---|---|---|
| DepthPro | 5.4 % | +9 % | +5 % | 2.7 % | 4370 |
| **DA3 Small 504** | **7.1 %** | +9 % | +7 % | **2.7 %** | 64 |
| UniK3D ViT-S, rectified | 7.6 % | +10 % | +5 % | 3.1 % | 76 |
| DA2 metric indoor S (live option) | 7.6 % | +9 % | -11 % | 6.1 % | 36 |
| DA2 relative S | 8.0 % | -14 % | -1 % | 4.8 % | 35 |
| DA3 Metric Large 504 | 9.3 % | +13 % | +4 % | 4.3 % | 212 |
| MoGe-2 ViT-B 300 | 9.7 % | 0 % | +16 % | 3.1 % | 56 |
| MoGe-2 ViT-S 300 (live option) | 10.6 % | +6 % | +17 % | 2.9 % | 30 |
| YOLO26n-depth 768 | 10.6 % | +20 % | -13 % | 4.9 % | 18 |
| MoGe-2 ViT-L 300 | 10.7 % | +5 % | +20 % | 3.5 % | 99 |
| DA3 Base / Large 504 | 10.1 / 10.9 % | +14 / +13 % | +9 / +11 % | 3.9 / 4.4 % | 120 / 300 |
| YOLO26s-depth 768 | 16.8 % | +30 % | -25 % | 6.5 % | 25 |
| **YOLO26n-depth 512 (live default)** | **17.3 %** | **+43 %** | -2 % | 9.0 % | 13 |
| DA3 Mono Large | 17.7 % | +13 % | +16 % | 4.6 % | 222 |

- **The live default is the worst usable model up close**: YOLO26n-512 put the wall at 0.96 m at 1.37 m. Near walls is
  where the robot hit things. DA3 Small and DA2 metric are about 2.4x better near and far; MoGe-2 S drifts long with range.
- **No floor in view breaks the floor scaling for every model.** At 0.50 m the wall fills the picture, the fit takes the
  wall for the floor, and every scaled model put the wall 80-130 % too far (about 1 m). Only DA2 relative's fit refused.
  The floor inlier share separates it cleanly: 0.25-0.45 at 0.50 m, 0.60-0.85 wherever real floor is seen. Gate the
  scale at about 0.5 and keep the last good keyframe's scale instead.
- Raw metres (no scaling) are not usable alone: best DA3 Metric Large (12.5 % mean, -14 % at 0.50 m), MoGe-2 B 18 %,
  MoGe-2 S 41 %, YOLO and DA2 metric 2-4x too far.
- Most models read the wall 5-10 % long after scaling while the floor in the same band comes out within 0-3 % (DA3
  Small: wall +5-9 %, floor +0-2 %), so the floor fit is right and the models place walls slightly further than the
  floor relative to each other (or the lens sits a few cm behind the face where the tape started). One room, one wall,
  six distances: a first truth set, not a final ranking. The bench scales exactly as live (power law for YOLO only,
  `live.POWER_KINDS`).

### The same models on today's maps and camera recordings (2026-11-03)

**3D maps** (`tools/depth_bench/map_bench.py`): the live worker's own code rebuilt the five sessions that moved
(135042, 140555, 140943 on dead reckoning; 141402, 145545 with ssh odometry; 111-243 keyframes each) per model with the
calibrated camera, in copies (`out/maps/`). Gravity = how far a frame's floor tilts from the down its pose says, wall-for-
floor fits (> 30 deg) left out; floor = fused points below 0.12 m (median height, 10-90 % spread; 5 cm voxels).

| model | gravity median, per session (135042 / 140555 / 140943 / 141402 / 145545) | floor spread | ms per keyframe (whole pipeline) |
|---|---|---|---|
| YOLO26n 512 (live) | 4.9 / 4.8 / 3.4 / 3.5 / 26.3 deg | 25-35 cm | 34 |
| MoGe-2 S 300 | 4.9 / 6.9 / 4.8 / 6.4 / 8.6 | 20-45 cm | 52 |
| DA2 metric | 15.3 / 16.1 / 15.3 / 18.1 / 13.7 | 25-40 cm | 56 |
| DA3 Small 504 | 4.4 / 5.9 / 2.9 / 6.0 / 7.3 | 20-40 cm | 83 |

The gravity check samples only 4-8 frames per session, so differences of a degree or two are noise. What holds: DA2
metric bends the floor in every map (13-18 deg) despite its good wall distances, so it's out; YOLO reads 26 deg on
145545 (the arms-and-desk session) where the others stay at 7-9. The floor medians of -2.5 to -12.5 cm are partly the
metric itself (points below 0.12 m keep the downward noise and cut the upward), and 5 cm voxels make the spread coarse.
No doubled walls were found. With the floor-inlier gate
(>= 0.5, else the last good scale) 20-28 % of keyframes reused the last scale in every session that went near walls
(1-2 % on the open walk 140943); the map scores barely move, since they don't measure distance to near walls (the wall
truth above does).

**Camera recordings** (`tools/depth_bench/video_bench.py`): the 11 `feed-*.mp4` files (56 min) at 2 fps, at most 120
frames each (1218 frames), poses matched by time, the live floor scaling with the gate. Flicker = median |log(d_t /
d_t-1)| between consecutive frames while the robot stood still (pure depth noise); near change = how much the forward
corridor's nearest-obstacle distance (what the walking reflex reads) changes between those frames.

| model | floor fit passes | flicker while still | near-distance change | ms |
|---|---|---|---|---|
| YOLO26n 512 (live) | 89 % | 2.5 % | 0.9 % | 15 |
| MoGe-2 S 300 | 85 % | 1.6 % | 1.0 % | 30 |
| DA2 metric | 87 % | 1.2 % | 0.5 % | 35 |
| DA3 Small 504 | 88 % | 1.4 % | 0.6 % | 62 |
| UniK3D ViT-S | 91 % | 1.2 % | 0.8 % | 74 |

**Choice:** DA3 Small 504 for the live map on the laptop: the best wall distances (7.1 %, 2.4x the live YOLO near
walls), the best shape (2.7 %), straight maps, low flicker; 62 ms a frame, 83 ms a keyframe end to end. Whatever the
model, gate the floor scale on its inlier share (>= 0.5): close walls otherwise read up to twice as far. DA3 Small is
Apache-2.0 (its model card, checked 2026-11-03). Not built for the robot's NPU yet (the robot has DA2 metric and MoGe builds).

### Fair timing: the network alone, interleaved (2026-11-03)

The "ms" above timed each model through its own wrapper. `tools/depth_bench/fair_timing.py` times only the forward pass,
on the same rectified frame, all models loaded together and timed in 40 interleaved rounds (MPS, M-series Mac):

| model | network only | input |
|---|---|---|
| YOLO26n 512, live path (ONNX on Core ML, whole call) | 9.4 ms | 512 x 512 |
| YOLO26n 512, PyTorch MPS | 20 ms | 512 x 512 |
| MoGe-2 S 300 (heads stripped, as live) | 27 ms | 300 tokens |
| DA2 metric S | 39 ms | 336 x 518 |
| DA3 Small 336 | 43 ms | 224 x 336 |
| DA3 Small 504 | 63 ms | 322 x 504 |

- The wrapper numbers were close for the networks; DA3's `inference()` adds ~13 ms of CPU resizing on top (avoidable).
- fp16 (autocast) changes nothing on MPS: PyTorch keeps most of these ops in fp32 there.
- The speed-up that works is the runtime: YOLO 20 -> 9.4 ms on Core ML. DA3 Small does not get it that way: its ONNX
  export matches PyTorch (max diff 1e-5) but ONNX Runtime's Core ML provider runs only 788 of 857 nodes (the rotary
  position embedding's Gather/Slice/Neg are unsupported), so the graph splits into 22 pieces with CPU hops between them:
  100-138 ms (onnxsim folding: still 22 pieces, 126 ms), slower than PyTorch. Next step would be coremltools straight
  from the traced model, or rewriting the rotary embedding as precomputed constants for the fixed input.
- Rust can't speed up the networks (GPU math); it already took the map update from 20 to 4.8 ms (native/r1map). The
  live pipeline around the network costs ~20 ms a keyframe (rectify ~10 ms, points, fuse).
- **DA3 Small at 336 is both faster and at least as accurate**: wall error 5.6 % mean over 0.96-3 m (7.5 / 3.0 / 4.5 /
  4.9 / 7.9 %; 504 gave 7.1 %), shape 2.7 %, 43 ms network (63 at 504). On five captures the gap is within noise; it
  is not worse. The live pick is DA3 Small 336.

## Depth Pro 2 (Apple, 19 Nov 2026), all four sizes (2026-11-21)

[Depth Pro 2](https://apple-aiml-research.github.io/ml-depth-pro-2) ([arXiv 2611.26603](https://arxiv.org/abs/2611.26603)):
metric depth from one camera, sharp edges, and a video mode in which each frame attends to the frames before it (a
key-value cache), trained for steady depth over time. Sizes S 24 M / B 97 M / L 334 M / H+ 872 M parameters (DINOv3
encoders). **Weights are under Apple's research-only licence ("non-commercial scientific research"), unlike DA3 Small
(Apache-2.0), the live pick.** Wrapper `new_models.DP2` (`dp2_<size>`, `_2x`, `_stream`); setup in its docstring
(repo cloned into `tools/depth_bench/vendor/`, gitignored). Our focal is always given, so its FOV estimator is skipped
(on our view it guessed f = 208 px against the true 181 px). Every test is the one used for the models above, re-run
on this Mac (M5 Pro, MPS) with today's `r1ai` code. The baselines reproduce the 3 Nov wall numbers exactly; their LiDAR distance
figures moved by 1-3 cm and the lobby tilt by up to 2 deg since 31 Oct (the camera was recalibrated in between, bf2a543 /
4d8c4a7), so the rows below are all from today's run.

The network takes the frame at its native size. Two sizes: the live 518 x 336 view, and `_2x`, re-rectified from the
raw fisheye at 1036 x 672 (same 110 deg) and averaged back down. The README warns that small inputs lose detail and can
shift the scale. bf16 vs fp32 changes nothing (S 10.4 vs 10.2 %, H+ 8.4 vs 8.5 % wall error).

**Tape-measured walls** (`gt_wall_eval.py`, as in "Against tape-measured truth"; mean over 0.96-3 m; raw = its own
metres with no floor scaling; shape here averaged over the same five distances, without 0.50 m, so DA3 Small reads
2.9 % where the section above gave 2.7 %):

| model | wall error | at 0.96 m | at 3.00 m | shape | raw metres, mean error | raw at 0.50 m |
|---|---|---|---|---|---|---|
| DA3 Small 336 (live pick) | 5.6 % | +8 % | +8 % | 2.9 % | 38 % (scale-free) | – |
| Depth Pro (v1) | 5.4 % | +9 % | +5 % | 2.6 % | 96 % | +168 % |
| MoGe-2 S 300 | 10.6 % | +6 % | +17 % | 2.8 % | 42 % | +18 % |
| DA3 Metric Large 504 | 9.3 % | +13 % | +4 % | 4.5 % | **13 %** | -14 % |
| Depth Pro 2 S | 10.4 % | +18 % | +13 % | 4.2 % | 30 % | +31 % |
| Depth Pro 2 B | 6.7 % | +9 % | 0 % | 3.6 % | 26 % | +28 % |
| Depth Pro 2 L | 7.5 % | +10 % | +5 % | 3.3 % | 19 % | +20 % |
| Depth Pro 2 H+ | 8.4 % | +10 % | +8 % | 3.4 % | 22 % | +40 % |
| Depth Pro 2 S 2x | 10.7 % | +12 % | +12 % | 4.0 % | 23 % | +20 % |
| **Depth Pro 2 B 2x** | **5.0 %** | +6 % | +2 % | **2.5 %** | 19 % | +13 % |
| Depth Pro 2 L 2x | 6.6 % | +9 % | +5 % | 2.9 % | 17 % | -22 % |
| Depth Pro 2 H+ 2x | 7.5 % | +9 % | +8 % | 3.1 % | 18 % | -24 % |

With the wall filling the view (0.50 m), floor scaling fails for every model (80-116 %, as before); the floor-inlier
gate still catches it (0.23-0.36).

**LiDAR frame, distances and the lobby walk** (`new_models.py score`; lobby error = median per-pixel error against
MapAnything after one scale per frame, the mean being swamped by the next column). The `2x` rows re-rectify the raw
frame themselves: on the LiDAR frame that lands 2.5 px (mean) off the stored view the LiDAR was aligned to, and the
lobby's raw frames are only 800 x 450, so there 2x is upsampled. Read those rows as indicative:

| model | LiDAR floor + walls | raw metres vs LiDAR | objects < 3 m | 0.3-1 m | 2-3 m | lobby error | lobby pixels read > 3x too far |
|---|---|---|---|---|---|---|---|
| MoGe-2 S 300 | **3.7 %** | x1.09 | **20 cm** | 18 cm | 37 cm | 2.7 % | 0 % |
| DA3 Small 336 | 7.6 % | scale-free | 31 cm | 17 cm | 33 cm | 4.9 % | 0 % |
| UniK3D ViT-S | 4.2 % | x1.21 | 34 cm | 16 cm | 54 cm | 2.7 % | 0 % |
| Depth Pro 2 S | 7.2 % | x1.09 | 32 cm | 26 cm | **24 cm** | 2.6 % | 0.4 % |
| Depth Pro 2 B | 5.3 % | x1.23 | 30 cm | 16 cm | 46 cm | 3.9 % | **4.1 %** |
| Depth Pro 2 L | 6.0 % | x1.09 | 30 cm | 26 cm | 44 cm | 2.2 % | 3.3 % |
| Depth Pro 2 H+ | 6.7 % | x1.10 | 30 cm | 22 cm | 67 cm | **1.7 %** | 1.4 % |
| Depth Pro 2 B 2x | 3.8 % | x1.14 | 34 cm | 20 cm | 45 cm | 2.7 % | 1.0 % |
| Depth Pro 2 H+ 2x | 4.8 % | x1.10 | 28 cm | 20 cm | 62 cm | 1.7 % | 3.7 % |

**Glass reads as infinitely far.** The far pixels in the lobby are the dark glass exit doors and the edges of the
windows: Depth Pro 2 puts them up to about 13,000 km away (its "sky"), where MapAnything and every other model
put the door at its distance (red below: pixels read more than 3x too far; top H+, bottom B). Every size does it (B and L the most, up to 4 % of the
lobby image). To a map or the walking reflex that is free space through a closed glass door, the case the stixel scanner
was built for ("Closed glass wall" above). Any use of it needs a far cut-off (treat > ~10 m as unknown, not free) and the stixel / floor-contact
check of `obstacle.py` kept in charge of barriers. Its typical pixel is otherwise the most accurate of all here
(H+ 1.7 % vs MoGe 2.7 %).

![Depth Pro 2 reads the dark glass doors as infinitely far](img/depth-pro-2-glass-far.png)

**Camera recordings: flicker** (`video_bench.py`, the 11 recordings of 3 Nov, 1218 frames at 2 fps, live floor scaling
with the gate). `_stream` = unbuffered streaming, window 16, a fresh stream per video. At 2 fps the 16-frame window
spans 8 s of history; at the camera's real frame rate it would span far less (not measured).

| model | floor fit passes | flicker while still | near-distance change | ms (wrapper) |
|---|---|---|---|---|
| YOLO26n 512 | 89 % | 2.5 % | 0.9 % | 10 |
| MoGe-2 S 300 | 85 % | 1.6 % | 1.0 % | 18 |
| DA3 Small 336 (live pick) | 87 % | 1.6 % | 1.6 % | 22 |
| DA3 Small 504 (3 Nov run) | 88 % | 1.4 % | 0.6 % | 62 |
| Depth Pro 2 S | 87 % | 1.7 % | 0.7 % | 15 |
| Depth Pro 2 B | 89 % | 1.2 % | 0.6 % | 28 |
| Depth Pro 2 H+ | 90 % | 0.6 % | 0.6 % | 135 |
| Depth Pro 2 B 2x | 88 % | 0.9 % | 0.6 % | 102 |
| **Depth Pro 2 S, streaming** | 89 % | **0.46 %** | **0.20 %** | **17** |
| **Depth Pro 2 B, streaming** | 89 % | **0.39 %** | **0.24 %** | 36 |

Streaming is the real gain: 3-4x steadier than the single-frame models of similar speed (per frame only H+ comes near,
0.6 % at 135 ms), and the obstacle distance the walking reflex reads jitters 0.2 % instead of 0.6-1.6 %, at about the
cost of one frame (S 17 ms).

**Is the streamed depth also right?** Flicker only says it is steady. `dp2_stream_walls.py`: per wall capture (12 frames,
robot standing), a fresh stream steps through the frames and the last one is scored as in the wall table, against the
same frame done alone (0.96-3 m):

| model | wall error | bias | shape |
|---|---|---|---|
| Depth Pro 2 S, one frame | 10.2 % | +10.1 % | 4.1 % |
| Depth Pro 2 S, streaming | 8.7 % | +8.4 % | 3.9 % |
| Depth Pro 2 B, one frame | 6.9 % | +6.0 % | 3.9 % |
| Depth Pro 2 B, streaming | 6.3 % | +5.3 % | 3.6 % |

Streaming costs no accuracy (slightly better). This is the robot standing still: whether the streamed depth lags while
it walks or turns is not measured yet.

**Speed, network only, interleaved** (`fair_timing.py`, 40 rounds, M5 Pro, load ~4.7; the 3 Nov table above was a
different, older Mac, so these rows replace it for comparisons):

| model | input | ms |
|---|---|---|
| YOLO26n 512, live Core ML path | 512 x 512 | 7.5 |
| MoGe-2 S 300 | 300 tokens | 20 |
| DA3 Small 336 | 224 x 336 | 24 |
| DA3 Small 504 | 322 x 504 | 36 |
| Depth Pro 2 S | 336 x 518 | 18 |
| Depth Pro 2 B | 336 x 518 | 36 |
| Depth Pro 2 L | 336 x 518 | 94 |
| Depth Pro 2 H+ | 336 x 518 | 174 |
| Depth Pro 2 S / B / L / H+ 2x | 672 x 1036 | 49 / 108 / 310 / 588 |

**What this means**

- **Not a drop-in replacement for the live pick (DA3 Small 336).** One frame at a time, the best version (B at 2x,
  108 ms) ties DA3 Small on the walls (5.0 vs 5.6 %, within the noise of five captures) at 4.5x the time. S, the only
  size as fast as DA3 Small, is worse on the walls (10.4 %) and close up (26 vs 17 cm at 0.3-1 m). Bigger is not better: B beats L and
  H+ on the walls at both sizes.
- **Its streaming mode is the new thing worth having**: S streaming is as fast as DA3 Small and 3.5x steadier, which
  is what stops the map and the walking reflex from twitching while the robot stands; B streaming (36 ms) is about as
  accurate on the walls as DA3 Small (6.3 vs 5.6 %) and 4x steadier. Next: check for lag on a walking recording, then
  try B streaming in the live worker behind a flag, with the far cut-off above.
- Its own metres are not good enough to skip floor scaling: 17-30 % mean error raw (DA3 Metric Large 13 %).
- The glass failure and the research-only licence both count against using it on the robot.
- Not tried: the Core ML export (Apple publishes `apple/DepthPro2-coreml`; Core ML took YOLO from 20 to 7.5 ms, so S
  streaming might go well under 17 ms), the robot's NPU (DINOv3 uses rotary position embeddings, the same kind of op
  that crashed rknn-toolkit2 on DA3), and the robot at the camera's real frame rate.

### Depth Pro 2 on Core ML: GPU vs Neural Engine (2026-11-21)

Apple's own export (`vendor/ml-depth-pro-2/demo/export`: float16, residual stream and attention logits scaled to stay in
range), S and B, single frame (`w1`) and with a 4-frame state window (`w4`, Apple's default for the released packages),
at 352 x 544 (sizes must be multiples of 32; the 518 x 336 view is edge-padded, as PyTorch pads it internally). Wrapper
`new_models.DP2CoreML` (`dp2cml_<s|b>_w<1|4>_<gpu|ane>`). Core ML's compute plan puts **every op on the Neural Engine**
for all four packages under CPU_AND_NE (nothing falls back to the GPU or CPU).

**Same numbers as PyTorch.** On the 2.00 m wall frame, Core ML S vs PyTorch S: median difference 0.1 % (GPU), 0.2 %
(Neural Engine). On the tape walls (`dp2_stream_walls.py --models`, last of 12 frames, 0.96-3 m):

| model | wall error | shape |
|---|---|---|
| S, PyTorch, one frame | 10.2 % | 4.1 % |
| S, Core ML w1, GPU and Neural Engine (identical) | 10.0 % | 4.1 % |
| S, Core ML w4 (PyTorch window 4: 9.4 %) | 9.3 % | 4.2 % |
| B, Core ML w1 | 6.8 % | 3.8 % |
| B, Core ML w4 (PyTorch window 4: 6.5 %) | 6.5 % | 3.6 % |
| (PyTorch window 16, above: S 8.7 %, B 6.3 %) | | |

**Flicker on the recordings** (`video_bench.py`, as above):

| model | flicker while still | near-distance change | ms (wrapper) |
|---|---|---|---|
| DA3 Small 336 (live pick) | 1.64 % | 1.63 % | 22 |
| S, Core ML w1, GPU | 1.85 % | 0.75 % | 8 |
| **S, Core ML w4, GPU** | **0.69 %** | **0.26 %** | **10** |
| S, Core ML w4, Neural Engine | 0.70 % | 0.26 % | 28 |
| B, Core ML w4, GPU | 0.48 % | 0.22 % | 20 |
| S, PyTorch window 4 / 16 | 0.71 / 0.46 % | 0.29 / 0.20 % | 15 / 17 |

A longer window is steadier (S: 1.85 % alone, 0.69 % with 4 frames, 0.46 % with 16); export with `-w 8` or `-w 16`
if the extra memory and time are acceptable.

**Speed** (`coreml_timing.py`: interleaved, 40 rounds, M5 Pro; "GPU busy" = a second process doing fp16 matmuls on
the GPU non-stop, standing in for the Vision Pro's renderer):

| model | idle | GPU busy |
|---|---|---|
| S w1, Core ML GPU | 7.1 ms | 54.7 ms |
| S w1, Core ML Neural Engine | 14.2 ms | **16.6 ms** |
| S w4, Core ML GPU | 10.2 ms | 84.1 ms |
| S w4, Core ML Neural Engine | 27.9 ms | **31.2 ms** |
| B w1, Core ML GPU / Neural Engine | 13.7 / 32.9 ms | 90.9 / 35.6 ms |
| B w4, Core ML GPU / Neural Engine | 19.9 / 58.9 ms | 120.6 / 63.6 ms |
| S, PyTorch MPS | 15.7 ms | 111.2 ms |
| DA3 Small 336, PyTorch MPS (live pick, wrapper) | 24.2 ms | 179.1 ms |

- **On the Mac (the robot's bridge): Core ML on the GPU.** S w4 at 10 ms is 2.4x faster than the live DA3 Small and
  2.4x steadier, but its walls are worse (9.3 vs 5.6 %). B w4 at 20 ms is as fast as DA3 Small, 3.4x steadier and
  close on the walls (6.5 vs 5.6 %): the candidate for the live map, with the far cut-off for glass.
- **On a Vision Pro: the Neural Engine.** Its time barely moves when the GPU is busy (+10 %), while every GPU path
  slows 6-8x. S w4 on the Neural Engine (28-31 ms, ~30 fps) is the one to run next to rendering.
- The memory notes in Apple's demo README: S about 1.5 GB at 854 x 480; our 544 x 352 is smaller.

**On the Vision Pro itself** (DepthBench, `tools/depth_bench/avp_bench`, visionOS 27.2.1, M5, idle, 40 runs after
warm-up; the headset's output matches the Mac's Core ML output to 0.0-0.3 % median, so the wall numbers above hold):

| model | GPU | Neural Engine | load (first time, compiles for the device) |
|---|---|---|---|
| S w1 | **12.2 ms** | 16.7 ms | 3-6 s |
| S w4 | 19.1 ms | 37.4 ms | 1-4 s |
| B w1 | 33.4 ms | 40.2 ms | 3-4 s |
| B w4 | 49.6 ms | 86.2 ms | 0.5-6 s |

1.2-2.5x the M5 Pro's times (Neural Engine 1.2-1.5x, GPU 1.7-2.5x). These are idle: under rendering the GPU column
slows (6-8x on the Mac) and the Neural Engine column doesn't. S w4 on the Neural Engine (27 fps) keeps up with R1
Depth's own cap of 15 frames per second from the bridge.

### R1 Depth: the robot's view in 3D on the Vision Pro (2026-11-21)

`tools/depth_bench/avp_depth/` is a visionOS app. It runs Depth Pro 2 on the headset on the R1's raw camera, from the
bridge (`GET /api/frame.jpg` only) or from a bundled 90 s office walk, and stands the result in the room at life size
(the robot's floor on yours) or as a 1:5 tabletop model. The Digital Crown sweeps a distance dial through it: the
slice at that distance glows cyan, what lies beyond dims or hides, and anything in the robot's walking path (±35 cm,
15 cm-1.25 m high) nearer than 0.8 m turns orange, with the distance shown. Freeze and save the frame as a
floor-frame PLY.

- **The crown:** visionOS gives apps the crown only as the immersion amount of a progressive immersive space
  (`digitalCrownRotation` is watchOS-only in the SDK), so the dial is that amount, 0.4-12 m on a log scale. The
  panel's slider sets the same dial.
- **Run so far:** the simulator (CPU, ~3 fps): the recording, the live path against a stand-in bridge serving a robot
  frame (right token, wrong token, 503), both views and the labels. Not yet on the headset.
- **The same numbers as the bench:** `check.sh` runs the app's depth code on the Mac against `new_models.DP2CoreML`
  and `floor_scale` on the 2.00 m wall capture. Same 49,122 floor pixels, scale 0.802 vs 0.801, depth within 0.18 %
  median, wall error 3.4 vs 3.7 %, the nearest thing in the path 1.94 m (wall at 2.00 m).
- **The path warning on the recording**, re-implemented in Python (S w4, the same thresholds) at 1 fps: it fires on
  34 of 90 s. In the flagged frames it marks real things near in the path (chairs, the bin, walls and panelling while
  turning in the corridor); one flagged frame shows nothing orange (the corridor's 25th pixel under 0.8 m was an edge
  case). Frames it didn't flag weren't checked for misses. Two false alarms were fixed first: the lens's black border
  reads as near (the 6 px next to it are now unknown), and the floor at the bottom edge reads up to 10 cm high (hence
  the 15 cm floor clearance).

