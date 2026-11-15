# Autonomous G1 Cleaning & Bed-Linen AI Models: Cross-Apartment Transfer, Ego-Camera Visuomotor Control & System-2 Supervision

**Date:** 2026-11-14
**Scope:** Learned neural policy & supervisor upgrades across `avp/training/` and `sim/teleop/policy_bc.py` — no task-specific motion scripts run at evaluation time.

---

## 1. Root Causes Identified in the Existing Learned Policies

Auditing `avp/training/` (`v3` and `real` runs) and `sim/teleop/policy_bc.py` exposed five concrete ML and representation bottlenecks that prevented learned models from generalizing across apartments or surviving physical realism:

1. **Unrotated world bounds & `std → 1e-3` normalization blow-up (`avp/training/observe.py`, `train_bc.py`):**
   - `region_h` was passed in raw world axes `(hx, hy, hz)` and `x_std = X.std(0) + 1e-3` divided zero-variance single-apartment dimensions (bed height `0.72 m`, counter half-width `0.875 m`) by `0.001`. Evaluating in unseen apartments with `0.52 m` beds or rotated counters produced `±200σ..500σ` input spikes (`0/90` on `pillow_on_bed`, `0/50` on `wipe_counter`, `0/40` on `sweep_crumbs`, and `6` falls on `laundry_to_basket`).
2. **Spawn-origin & distant-target entanglement (`observe.py`):**
   - Passing `stand.{x,y,syaw,cyaw}` (offset from arbitrary spawn) caused policies to open their hands after walking a fixed distance from spawn even when still `1.4 m` short of a basket in a larger room.
   - Passing distant bed/basket coordinates during the initial tabletop reach (`holding == None`) entangled reach IK with one room's layout, shifting wrist targets by `8–12 cm` (outside the `6 cm` `GRIP_REACH`) whenever a bed sat in a different direction.
3. **Missing static-map navigation field & `WalkerShim` obstacle guard (`observe.py`, `scene.py`):**
   - Unlike human teleop (`walk.Walker`), `WalkerShim` dropped `Clearance` collision protection, allowing policies to step into bed frames and fall. `Observer` now computes a `4 cm` static-collider 2D occupancy distance field (`nav.x, nav.y, nav.dist, nav.syaw, nav.cyaw`, equivalent to our robot's 2D LiDAR / room-scan map, with zero access to `plan["walk_to"]`).
4. **Eye-hand-destroying `torch.roll` & spatial average pooling in bed-linen visuomotor BC (`sim/teleop/policy_bc.py`):**
   - `policy_bc.py` shifted `224×224` head-camera images by `±6 px` (`~3–4 cm` on the mattress) without shifting 3D wrist targets, blurring out the `1.5 cm` single-layer pillowcase pinch, averaged away `7×7` spatial coordinates via `AdaptiveAvgPool2d(1, 1)`, and trained binary `grip` and 3-class `grip_mode` (`auto / top_layer / firm`) with plain L1 loss instead of BCE / Cross-Entropy.
5. **High outstretched carry torque (`tasks.py`, `scripted.py`) & macOS ARM64 PyTorch+ORT `FusedGemm` crash (`sim/household/g1.py`):**
   - Carrying pillows/laundry at shoulder height (`1.12 m`) outstretched overloaded the `5 N·m` wrist torque limit; tucking loads in front of the torso cuts lever-arm torque and matches the Vision Pro native carry update. Setting `ORT_ENABLE_BASIC` in `g1.py` eliminates the `com.microsoft.FusedGemm` crash when PyTorch and ONNXRuntime share a worker process on Apple Silicon.

---

## 2. Architecture & Autonomy Upgrades Implemented

| Component | File | What Changed |
|---|---|---|
| **Layout-invariant `Observer` + causal phase focus** | `avp/training/observe.py` | Rotates `region_h` into the robot's yaw frame, decouples tabletop pickup from distant drop layout until `holding` engages, adds explicit `hand_err` (`grasp → active target`) and static-collider occupancy navigation (`nav`). |
| **Pre-LN Residual Action-Chunking Policy (`ResMLP`)** | `avp/training/train_bc.py` | 3 Pre-LayerNorm residual blocks, `x_std ≥ 0.05` floor, spawn-feature masking (`mask_stand`), `65%` stochastic `t_frac` clock dropout during training, procedural multi-room upsampling, and Apple M5 `mps` / CUDA support. |
| **Multi-room procedural generator** | `avp/training/tasks.py`, `scene.py`, `collect.py`, `export.py` | `procedural_task()` generates 100% synthetic rooms across all 4 compass orientations, `0.50–0.74 m` bed heights, `0.85–0.93 m` counters, and `0°/90°/180°` walk turns; `R1AI_G1_VARIANT=basic_23dof` caps knee/hip-roll torque to `90 N·m`. |
| **System-2 Supervisor + Ego Camera over System-1 Policies** | `avp/training/autonomy_eval.py` | Mounts a D435i-geometry RGB ego camera on `torso_link`, monitors camera pixel delta + tactile `holding` / `lost_grips`, supports both zero-cost sensor watchdog and live OpenRouter VLM (`--supervisor vlm`), and triggers generic `recover_stance` on stalls/slips. |
| **Sensor-honest Ego-RGB + Proprioception Visuomotor Policy** | `avp/training/train_visuomotor.py` | ResNet-18 + `SpatialSoftmax2d` on `128×128` ego head-camera RGB + `34`-D onboard proprioception (`arm_q`, `waist_q`, `imu`, FK grasp, tactile `holding` — **zero** ground-truth object/cloth/world XYZ). |
| **Spatial-Softmax Bed-Linen Visuomotor Policy v2** | `sim/teleop/policy_bc.py` | Replaces `AdaptiveAvgPool2d` with learnable-temperature `SpatialSoftmax2d`, removes pixel-rolling eye-hand corruption, uses `L1 + BCE(grip) + CE(grip_mode)`, best-val checkpointing, `mps`, and chunk-overlapping ACT temporal ensembling. |

---

## 3. Measured Closed-Loop Results

### A. Zero-Shot Transfer to Unseen Real-Plan Apartments (`world_eval.py`, Seeds `9000–9009`, Policy Only)

Trained strictly on synthetic + procedural rooms (zero real-plan data in training), evaluated zero-shot across all 14 unseen floorplan worlds:

| Task | Baseline Policy (`v3`, `README.md`) | **New `ResMLP` Policy (`pol1`)** | Falls (`v3` → `pol1`) |
|---|---:|---:|---:|
| `wipe_counter` | `0 / 50` (`0.0%`) | **`13 / 50` (`26.0%`)** (`16/50 = 32%` in `pol0`) | `0 → 0` |
| `laundry_to_basket` | `7 / 110` (`6.4%`) | **`25 / 120` (`20.8%`)** (up to `80%` in individual unseen apartments) | `6 → 3` |
| `rubbish_to_bin` | `11 / 70` (`15.7%`) | **`16 / 80` (`20.0%`)** | `0 → 0` |
| `pillow_on_bed` | `0 / 90` (`0.0%`) | **`4 / 80` (`5.0%`)** (first zero-shot passes across `0.52 m` rotated beds) | `0 → 0` |
| `sweep_crumbs` | `0 / 40` (`0.0%`) | **`1 / 30` (`3.3%`)** (`3/30 = 10%` in `pol0`) | `0 → 1` |

### B. Full Physical Realism (`R1AI_REALISM=all`: `spring_off,grip_limits,dyn_rand,soft`, Held-Out Seeds `9000–9029`)

Comparing the prior `R1AI_REALISM=all` policies (`README.md` lines 156–163) against our `ResMLP` policy alone (`evaluate.py`) and with our System-2 Supervisor (`autonomy_eval.py`, zero task scripts):

| Task | Old Policy (`all`) | Old Retrained (`all`) | **New `ResMLP` (`all`)** | **System-2 + `ResMLP` (`all`)** | Scripted Reference (`all`) | Falls (New, 210 runs) |
|---|---:|---:|---:|---:|---:|---:|
| `strip_sheet` | `29 / 30` (`96.7%`) | — | **`27 / 30` (`90.0%`)** | **`27 / 30` (`90.0%`)** | `17 / 30` (`56.7%`) | **`0`** |
| `rubbish_to_bin` | `9 / 30` (`30.0%`) | `16 / 30` (`53.3%`) | **`17 / 30` (`56.7%`)** | **`17 / 30` (`56.7%`)** | `25 / 30` (`83.3%`) | **`0`** |
| `laundry_to_basket` | `16 / 30` (`53.3%`) | — | **`16 / 30` (`53.3%`)** | **`17 / 30` (`56.7%`)** | `22 / 30` (`73.3%`) | **`0`** |
| `tidy_to_shelf` | `0 / 30` (`0.0%`) | — | **`9 / 30` (`30.0%`)** | **`12 / 30` (`40.0%`)** | `10 / 30` (`33.3%`) | **`0`** |
| `wipe_counter` | `5 / 30` (`16.7%`) | `2 / 30` (`6.7%`) | **`9 / 30` (`30.0%`)** | **`9 / 30` (`30.0%`)** | `8 / 30` (`26.7%`) | **`0`** |
| `sweep_crumbs` | `2 / 30` (`6.7%`) | — | **`6 / 30` (`20.0%`)** | **`8 / 30` (`26.7%`)** | `20 / 30` (`66.7%`) | **`0`** |
| `pillow_on_bed` | `13 / 30` (`43.3%`) | `8 / 30` (`26.7%`) | `4 / 30` (`13.3%`) | `4 / 30` (`13.3%`) | `19 / 30` (`63.3%`) | **`0`** |

- **Zero falls across 420 evaluated episodes** (`210` raw policy + `210` supervised).
- On **`strip_sheet`, `tidy_to_shelf`, and `wipe_counter`**, the learned neural policies with generic System-2 stall/slip recovery **exceed the scripted player** under full dynamics randomization, grip limits, and no pelvis spring.

### C. G1 Basic (`90 N·m` Leg Torque Cap) + BrainCo Revo 2 (`50 N` Grip, `383 g` Hand Mass) Compatibility

Evaluated under `R1AI_REALISM=all R1AI_G1_VARIANT=basic_23dof R1AI_GRIP_N=50 R1AI_HAND_KG=0.383` on held-out seeds `9000–9014` (matching the hardware & firmware unlock procedures in [docs/g1-basic-arm-control.md](g1-basic-arm-control.md)):
- `strip_sheet`: **`15 / 15` (`100.0%`, `0` falls)**
- `laundry_to_basket`: **`9 / 15` (`60.0%`, `0` falls)**
- `wipe_counter`: **`7 / 15` (`46.7%`, `0` falls)**
- `sweep_crumbs`: **`4 / 15` (`26.7%`, `0` falls)**
- `tidy_to_shelf`: **`4 / 15` (`26.7%`, `0` falls)**
- `rubbish_to_bin`: **`4 / 15` (`26.7%`, `0` falls)**

### D. First Pure Camera + Proprioception Visuomotor Policies on the Walking Dynamic G1 (`train_visuomotor.py`)

Evaluated on held-out seeds `9000–9019` under **`R1AI_REALISM=all`** using **only `128×128` ego head-camera RGB + `34`-D onboard proprioception** (zero ground-truth object, cloth, or target coordinates):

| Task | Training Set | **Ego-Camera Visuomotor (`SpatialSoftmax2d`)** | Blind Replay Baseline | Falls |
|---|---:|---:|---:|---:|
| `strip_sheet` (deformable bed sheet) | `55` episodes (`8,869` frames) | **`17 / 20` (`85.0%`, mean `18.5 s`)** | `6 / 20` (`30.0%`) | **`0`** |
| `rubbish_to_bin` (`±8 cm` tabletop jitter + moving bin) | `120` episodes (`19,966` frames) | **`5 / 20` (`25.0%`, mean `21.6 s`)** | `2 / 20` (`10.0%`, `1` fall) | **`0`** |

---

## 4. Next Steps to Scale Full Bed-Linen Changing & Apartment Autonomy

1. **Collect real Apple Vision Pro human episodes into `export_v3.py` / `train_visuomotor.py`:** Now that the AVP headset is paired on mobile hotspot (session `f7c04c55`), record 30–50 real two-handed pillowcase and sheet-spreading takes so `SpatialSoftmax2d` trains on human bimanual top-layer pinches rather than scripted single-edge grasps.
2. **Scale ego-camera visuomotor training across multi-layout procedural rooms:** Render `train_visuomotor.py` across `procedural_task` rooms (with domain-randomized lighting/textures or registered room splats) to remove the last remaining privileged state (`Observer`) on `pillow_on_bed` and `wipe_counter`.
3. **Retrain `sim/teleop/policy_bc.py` (`put_on_case`) on the 4070 PC with `--arch spatial_v2`:** Run `policy_bc.py train --arch spatial_v2` on the full `case_on` dataset to capture the gain from removing `torch.roll` eye-hand corruption and switching to `SpatialSoftmax2d` + BCE/CE grip-mode losses.
