# Cloth benches on the GPU (standard method)

The standard way to run cloth benches is many worlds at once on the 4070 PC's GPU (MuJoCo Warp). The scene is the
one the CPU bench builds, exported once. **The GPU screens and ranks. Any result that drives a decision is
confirmed on CPU MuJoCo** (`--cpu-check`). Full tasks with the walking robot stay on CPU (see
[docs/gpu-cloth-research.md](../../../docs/gpu-cloth-research.md)).

## Commands (from the repo root on the Mac)

```bash
# once per PC (or after a version bump): venv C:\r1ai\gpucloth\.venv-mjw, MuJoCo 3.17 + MuJoCo Warp 3.17 + Warp 1.19,
# flex contact cap made configurable (patch_cap_all.py)
sim/household/gpu_cloth/run_pc.sh --setup

# 1. export the CPU bench's scene (pillow_bench.Bench): out/gpu/pillow_on.{mjb,npz,json}
sim/household/.venv/bin/python sim/household/gpu_cloth/export_bench.py --state on      # or --state started

# 2. run it batched on the GPU: 256-1024 worlds, one stroke length per world, with the CPU check
sim/household/gpu_cloth/run_pc.sh --model sim/household/out/gpu/pillow_on \
    batch_bench.py models/pillow_on --worlds 1024 --pull 0.2,0.5 --cpu-check 8
```

`run_pc.sh` copies `gpu_cloth/*.py`, `bags.py`, `linen.py` and `gpu_bench.py` to `C:\r1ai\gpucloth\run`. A model is
uploaded only when its size changed: the Dex5 scene is 53 MB and the link is slow. `--cap N` sets `MJW_FLEX_CAP`, which
only matters for cloth-cloth contact (duvet in cover).

## Files

| file | what |
|---|---|
| `export_bench.py` | builds `pillow_bench.Bench` on the Mac and writes the model, the start state and the ids the driver needs |
| `batch_bench.py` | `BatchBench`: the bench's verbs over N worlds (wrists, finger PD, pinch with slip, pillow hold, `inside`), `demo_off` with per-world parameters. Engines: `gpu` (MuJoCo Warp, one CUDA graph per step) and `cpu` (the reference). `--vs-bench` (Mac, CPU) checks that the driver reproduces `pillow_bench.Bench` exactly |
| `step_bench.py` | steps/s of an exported scene with the controls held constant: try a new scene here first |
| `case_bench_gpu.py` | the first pillow-in-case test (mocap boxes, no fingers) |
| `contacts_by_pair.py`, `patch_cap_all.py`, `bag_newton.py` | the contact-cap research and the Newton test |
| `setup_pc.ps1`, `run_pc.sh` | the PC venv and the runner |

## The acceptance rule

The GPU's contact differs from CPU MuJoCo's. CPU MuJoCo makes one contact per (cloth triangle, geom), so the same
point repeats 4-5 times. MuJoCo Warp keeps one per 1 mm. The GPU is also not bit-reproducible: identical worlds drift
apart by a few mm in a second. So:

- Judge the GPU on the task measure, against CPU's own chaos floor (CPU vs CPU with 1e-4 m/s start noise), which
  `--cpu-check N` reports for N worlds spread over the sweep. Ranking agreement: `score_rank_corr`.
- The task measure is `BatchBench.inside`, the pillow-frame slices of `pillow_scenes.inside`: cloth above and below
  the pillow, within its width. A world whose pillow left the bed is not scored. The length-only `bags.covered` (behind
  `Bench.inside`, kept here as `inside_lengthwise` for `--vs-bench`) reads 97 % for a pillow on the floor beside its
  case, and a pillow dragged off the bed reads as "case off": both are false winners.
- Accept a GPU sweep when its rank correlation with CPU is at least the CPU floor's and the best parameter agrees.
  Otherwise use CPU for that question.
- Before using a result, confirm the chosen setting on CPU (the bench itself, or `batch_bench.py --engine cpu`).
- Measured 2026-11-03, `demo_off` over 1024 worlds, stroke lengths 0.02 to 0.5 m, 8 of them checked on CPU:

  | measure | GPU vs CPU | CPU floor |
  |---|---|---|
  | inside share per stroke, mean difference | 0.10 / 0.17 / 0.13 / 0.14 | 0.10 / 0.18 / 0.20 / 0.15 |
  | pillow on the bed, same answer per stroke | 100 % | 100 % |
  | cloth shape after the demo (mean vertex distance) | 23 cm | 25 cm |

  The GPU is inside CPU's own spread. The sweep also shows that `demo_off` as written cannot succeed on this bench.
  The pillow starts at the foot edge, and each stroke draws it toward the foot. Only strokes under ~7 cm (5.5 % of
  worlds) keep it on the bed, and those barely move the case (score 0.98-1.0). The first version of this check scored
  with the length-only measure and no bed check, and named 0.5 m the best stroke: that pull drags the pillow off the
  bed.

### Contact stiffness: `--dup`, and why stock MuJoCo Warp is not enough

Stock MuJoCo Warp (`--dup 1`) **passed stroke settings that CPU fails**. In the pillow stroke sweeps (`pillow_sweep.py`)
its best regions passed 81-82 % on the GPU, and CPU failed all 8 settings checked from them, for both take-off and
put-on. CPU MuJoCo's 4-5 duplicate contacts per point make cloth contact stiffer, and cloth-on-pillow friction and
squeeze larger. `--dup K` (`stiffen_cloth_contacts`) raises the solimp impedance of the cloth's contacts as if each had
K copies. `calibrate_dup.py` runs the same 24 random settings on CPU (clean and with start noise) and on the GPU at
several K, 4 copies each:

| task (CPU pass rate) | K = 1 | 1.5 | 2 | 3 | 4 | CPU floor |
|---|---|---|---|---|---|---|
| take-off (4 %): pass/fail agrees with CPU | 72 % | 98 % | 96 % | 96 % | 96 % | 100 % |
| take-off: enclosed share at the end, mean difference | 0.37 | 0.14 | 0.06 | 0.045 | 0.045 | 0.017 |
| put-on (38 %): pass/fail agrees with CPU | 52 % | 47 % | 44 % | 52 % | 56 % | 67 % |
| put-on: enclosed share at the end, mean difference | 0.084 | 0.084 | 0.087 | 0.095 | 0.071 | 0.063 |

K = 4 was the default until the case's edges were stiffened (bags.EDGE_SOLREF 0.008, linen.VERSION 22). Since
then **K = 2 is the default**; see the recalibration at the end. Calibrate again for a new bench or cloth. Put-on's
pass/fail sits at the chaos floor: CPU agrees with itself on only 67 % of settings, and the GPU's copies agree on 75 %.
No engine finds a robust put-on region there, so score it on the enclosed share, not on a 0.9 cut.

## Sizing

- Dex5 scene (2 hands with 20 finger joints each, 76-vertex case): **`--nconmax 600`**, the driver's default. At the
  first version's ~290, MuJoCo Warp's flex candidate buffer overflowed (`flex candidate overflow`, bit 8). Watch
  `overflow_bits` in the output: 512 (solver iterations) and 1024 (line search) are normal. Anything else means
  contacts were dropped.
- Speed, demo included: 256 worlds 148x real time, 1024 worlds 178-223x. One CPU core runs the same bench at 2.4x (M1 Max)
  to 5.5x (the PC) real time.
- `--dup K` (above): at K = 3-5 the case and pillow also rest at the CPU's height, though the cloth's mean vertex
  distance from the CPU run after the 1 s settle stays at 2-3 cm.
- The case's edge constraint: before ad84a8c, `pillow_bench.Bench` and `linen.prepare` cleared every equality, the
  cloth's flex edge equality included, so their case was limp and stretchy (0.82 -> 1.18 m under a 24 N pull). Exports
  made before that commit need redoing.

## Pillowcase stroke sweeps (2026-11-03)

`pillow_sweep.py`: each world draws its stroke parameters and runs up to five strokes as `pillow_scenes` does. PRIM
then finds the widest box of settings that passes, checks it on fresh samples, and confirms settings on CPU. All runs
at `--dup 4`, pillow mid-bed (`export_bench.py --center`).

- **Take-off** (from `on`): 0.1 % pass. CPU confirms one isolated setting; its neighbours fail.
- **Put-on, three methods** (`--task on3`, from `--state apart --center --in-x 0.25`, which is pillow_on's start).
  Scored on the enclosed share at the end (0 if the pillow left the bed), 2048 worlds, rigid hands:

  | method | mean enclosed | pass (>= 0.9) | best box (fresh-sample check) | CPU on 2 box settings |
  |---|---|---|---|---|
  | push | 0.15 | 0.3 % | lift 0.08-0.15, pull 0.15-0.29: 0.35 (0.25) | 0.25, 0.25 |
  | pull_over | 0.10 | 0.1 % | above >= 0.07, lift >= 0.09: 0.29 (0.24) | 0.25, 0.08 |
  | lift_pull | 0.14 | 1.4 % | mouth 0.30-0.40, raise 0.06-0.18, above <= 0.11: 0.47 (0.44) | 0.75, 0.50 |

  No method has a wide passing region. lift_pull is the only one with a clear trend:
  - mouth: 0.33-0.40 m gives 0.28, under 0.25 m gives 0.06. The best is at the top of the range, so higher is worth
    trying.
  - raise: 0.05-0.10 m gives 0.23, 0.20-0.25 m gives 0.04.
- **Robot-like hands** (`--hands robot`: compliant wrists fitted to the R1, K = 170 N/m, tool slip at 80 N, slip per
  policy step) are **not validated**. Even replaying the robot's own logged wrist poses and grip timing, the bench does
  not reproduce the robot's passing pillow_off: the case stays on (0.92 vs the robot's 0.0), although the pinch counts
  and the pillow's motion match. Under these hands every method scored about 0 and the pillow mostly left the bed. Bench
  passes with rigid hands are the transferable result. Bench failures are inconclusive.

### Bench vs robot scene, and the pull-out force (2026-11-03)

**The bisect.** The scene model and the bench differ in nothing that matters:
- Solver options are identical (CG, implicitfast, 4 ms, 30 iterations, elliptic cone).
- Contact parameters are identical, apart from the mattress damping ratio (0.8 vs 1.0).
- The settled start states match (276 case-pillow contacts in each).

Replaying the robot kinematically inside the scene's own model reproduces the robot's pass (enclosed 0.0 at the end).
It still passes with robot collisions off, with the mattress damping at 1.0, and with the bench's larger support. The
bench replay of the robot's wrist poses fails (0.92), and the difference is **which cloth points are pinched**. By the
first pinch the bench's case sits 3 cm further along -x relative to the pillow. The 0.26 m grip then takes a column of
points one over (vertices 20-52 instead of 34-66). Copying the robot's own pinch constraints into the bench brings it
to 0.42. So the two models agree up to chaos, and the outcome hangs on which column the grip catches. That is the
"4 of 9 nearby settings pass" fragility.

**Pull-out force** (`pullout.py`): one hand pinches the case's closed end (both layers), the other welds to the pillow
and draws it out at 0.1 m/s for 0.6 m. Slip limits are off and the hands' own contacts are off. "Force" is the
pillow hand's weld force over the first 0.3 m, median / peak.

| engine | case_mu 0.2 | 0.35 | 0.5 | 0.65 | 0.8 | case length after (rest 0.80 m) | enclosed after |
|---|---|---|---|---|---|---|---|
| CPU MuJoCo | 9 / 26 N | | 14 / 27 N | | 17 / 45 N | 0.98 m at 0.2 | 0.83, 0.42, 0.92 |
| GPU, K = 4 | 11 / 26 N | 15 / 34 N | 16 / 45 N | 17 / 45 N | 17 / 45 N | 0.81-1.07 m | 0.42-0.92 |
| GPU, K = 1 (one contact per point) | 1.1 / 10 N | | 4.3 / 14 N | | 11 / 17 N | 0.79-0.82 m | 0.33-0.42 |

- **CPU and K = 4:** the case grips the pillow 3-8x harder than single contacts do. It stretches 20-35 % (its edge
  constraints are soft), and the pillow does not come out in 0.6 m.
- **K = 1:** the force scales with friction, as μ times the pillow's weight would (0.6 kg: 1.2-4.7 N for one surface).
  The case keeps its length, and the pillow slides out.
- **Calibration:** a real cotton case barely stretches. If the luggage-scale pull-out force comes out at a few newtons,
  the duplicate-contact stiffness is the artifact, and CPU MuJoCo is the model to fix: drop duplicate cloth contacts,
  stiffen the case's edge constraint, or lower its friction to match.

### After the stiffer case edges (bags.EDGE_SOLREF 0.008, linen v22, 2026-11-03)

**Pull-out force** (`pullout.py`, same test as above). The case no longer stretches (0.80 m before and after), and the
pillow comes out (enclosed 0.33 after 0.6 m) at every friction:

| engine | case_mu 0.2 | 0.35 | 0.5 | 0.65 | 0.8 |
|---|---|---|---|---|---|
| CPU MuJoCo, median / peak | 1.9 / 26 N | 3.9 / 32 N | 5.9 / 34 N | 8.2 / 37 N | 10.7 / 39 N |
| GPU, K = 4 | 1.5 / 29 N | 4.3 / 35 N | 6.5 / 38 N | 9.1 / 41 N | 14.2 / 45 N |
| GPU, K = 1 | 0.6 / 10 N | 1.6 / 12 N | 2.7 / 14 N | 3.9 / 15 N | 5.1 / 17 N |

The median grows with friction, about as μ times the pillow's weight would (CPU: 13 N per unit of friction). The peak
is the start, before the pillow moves.

**The robot's take-off on the bench.** Replaying the robot's wrist poses now gives 0.67 after stroke 2 and 0.17 at
the end (the robot: 0.58 and 0.0). Before the stiffer edges it was 1.0 and 0.92.

**Recalibrated K** (`calibrate_dup.py`, take-off, 24 random settings; CPU passes 33 %, CPU agrees with itself 96 %):

| K | 1 | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| pass/fail agrees with CPU | 45 % | 73 % | **88 %** | 78 % | 71 % |
| enclosed share at the end, mean difference (CPU floor 0.07) | 0.61 | 0.31 | 0.21 | 0.16 | 0.31 |

**Grip selection under drift** (`grip_test.py`). The robot's pillow_off stroke was run with the case's start moved up to
±3 cm in x and y relative to the pillow:
- **CPU, default nearest grip** (radius 0.26, 10 points, both layers): 24 of 24 pass.
- **CPU, box grips** (`manip.Pinch.close(box=...)`): 0.06 x 0.1 x 0.2 m with 20 points, and 0.1 x 0.1 x 0.2 m with 12
  points, each pass 22 of 24.
- **GPU at K = 2:** the default passes 96 of 96, and so do the box grips.
- **GPU at K = 4:** passes only 0-10 %. K = 4 is now too sticky.

With stiff edges the default grip is no longer fragile, and the box grip does not beat it. `box=(hx, hy, hz)` stays
available as an option; it takes every vertex in a world-axis box around the grasp point, with an even share per
layer.

**Put-on, three methods, stiff edges and K = 2** (`--task on3 --dup 2 --case-mu MU`): pillow_on's start, rigid hands,
2048 worlds per friction. Scored on enclosed share x pillow on the bed. "Box" is the widest high-scoring region,
checked on 256 fresh samples. The CPU columns are the box's centre and one more setting.

| method | case_mu | mean | pass (>= 0.9) | box on fresh samples (mean, pass) | CPU: centre, 2nd (GPU in brackets) |
|---|---|---|---|---|---|
| push | 0.35 | 0.05 | 0.2 % | 0.07, 0 % | 0.0 (0.42), 0.0 (0.25) |
| push | 0.8 | 0.03 | 0 % | 0.05, 0 % | 0.0 (0.0), 0.25 (0.0) |
| pull_over | 0.35 | 0.05 | 0 % | 0.06, 0 % | 0.0 (0.0), 0.0 (0.0) |
| pull_over | 0.8 | 0.04 | 0 % | 0.04, 0 % | 0.0 (0.0), 0.25 (0.0) |
| **lift_pull** | 0.35 | 0.19 | 10 % | **0.63, 44 %** | **1.0** (0.92), 0.58 (0.0) |
| **lift_pull** | 0.8 | 0.19 | 8 % | **0.54, 28 %** | 0.83 (0.92), 0.75 (0.75) |

lift_pull's box at both frictions:
- mouth 0.22-0.26 m up to 0.40 m (the top of the range), raise 0.05-0.12 m (0.14 at friction 0.35);
- grip_r 0.18-0.30 m, above 0.02-0.14 m;
- hold_dy and lp_pull unconstrained (-0.2-0.3 m and 0.3-0.6 m).

The CPU centre (mouth 0.31-0.33, raise 0.09, lp_pull 0.45, grip_r 0.24, 10 points, above 0.07-0.09, hold_dy 0.05)
reached 1.0 at friction 0.35 and 0.83 at 0.8. push and pull_over put the case on at no setting and no friction.
