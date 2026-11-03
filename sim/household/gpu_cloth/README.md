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

## Duvet vs cover: pull resistance against a first-principles estimate (2026-11-03, CPU MuJoCo)

`duvet_pull.py`: one duvet and its cover on the bed (linen's side model), pulled at a constant 0.1 m/s through the
side model's mocap helpers. The table gives the median force; peaks are the start, before the cloth moves. Real
estimate: Coulomb with gravity as the only normal load and μ 0.3-0.5 for fabric on fabric and on the sheet. For S,
duvet 8.8 N and cover 4.9 N (top layer 2.45 N); for NORDIC, 10.8 N and 6.4 N.

| case | real, S | sim S now | sim S, recommended | real, NORDIC | sim NORDIC now | sim NORDIC, recommended |
|---|---|---|---|---|---|---|
| cover_off: cover slid off a held duvet, μ(2 top + duvet) + μ_sheet(duvet + cover) | 8-14 N | 35 N | 12 N | 10-17 N | 28 N | 14 N |
| duvet_out: duvet drawn out of a cover held at its closed end, μ(2 top + duvet) | 4-7 N | 15 N | 5 N | 5-9 N | 6 N | 7 N |
| free_duvet: dragged on the sheet, μ_sheet x duvet | 2.6-4.4 N | 6.9 N | 3.2 N | 3.2-5.4 N | 8.6 N | 3.9 N |
| squeeze at rest: duvet + 2 x top layer (no μ) | 13.7 N | 58 N | 19 N | 17.2 N | 40 N | 25 N |
| cover_on: started cover, duvet held by one row, opening drawn toward the foot | ~3-9 N | 34 N | 19 N | ~4-11 N | 31 N | 23 N |
| top_layer: started cover, top layer's edge only | ~1-2 N | 40 N | 14 N | ~1-3 N | 31 N | 15 N |
| jam: fully-on cover, opening drawn toward the foot, duvet pinned | (a lock, not friction) | 144 N | 115-130 N | | | |

- **Recommended for S:** sheet (support) friction 0.4 instead of 0.9; cover_gap 0.07; duvet_radius 0.015; cover 0.92 x
  2.02 m.
- **Recommended for NORDIC:** sheet friction 0.4; cover 1.60 x 2.10 m.

**What explains each gap:**
- **The mattress/sheet friction**, 0.9 at priority 2, so it wins every cloth-on-mattress contact. It doubles the free
  duvet and adds about 10 N to cover_off. Real cotton on cotton is 0.3-0.5.
- **The squeeze is geometry: the cover is too tight around the duvet's flex radius.** The bag puts its side seams at
  mid-height, with the layers at ±gap, so the duvet's thick edge lifts the cover and tensions it. The squeeze
  multiplies every cover friction. It falls with a larger cover_gap, a smaller duvet radius or a wider cover (S:
  58 -> 19 N). NORDIC's cover is only 2.5 cm wider each side than a duvet 8 cm thick, so it needs 1.60 m (40 -> 25 N).
  A real duvet's fill compresses at the edges; a flex radius cannot.
- **The cover's friction** (0.35) is within the real range. 0.3 changed little.
- **The edge stiffness** (EDGE_SOLREF 0.008) is not to blame. Softer edges lower the jam but let the cloth stretch
  20-35 % (the pillowcase bench).
- **The jam (115-145 N) is a geometric lock, not friction.** From the fully-on cover, the closed end meets the
  duvet's head end within about 8 cm. A "held pull from cover_on" measures this lock.
- **Pinning the whole duvet** wedges the cover's bottom layer between the pinned duvet and the mattress: cover_on
  reads 75 N median and 150 N peak. Holding one row, as a hand does, reads 34 N.
- **Still 3-10x after the fixes: cover_on and top_layer.** Both start from linen.prepare's bunched, started cover.
  The likely causes are the bunch's folds and CPU MuJoCo's duplicate contacts (on the pillowcase, CPU was 2x a
  single-contact GPU run after the edge fix). Neither is a parameter in linen.Spec.

**NORDIC v24 (e5cbb16) as committed, with contact counts.** Medians in N, then the mean contact count during the
pull (for squeeze: at rest, fully on). Cover start height as in sim/teleop/scene._support.

| variant | squeeze | cover_on | cover_off | duvet_out | free_duvet | top_layer |
|---|---|---|---|---|---|---|
| v24 as committed | 43 / 2524 | 31 / 1356 | 21 / 1969 | 12 / 1995 | 8.7 / 223 | 13 / 1209 |
| sheet friction 0.4 | 39 / 2427 | 33 / 1482 | 15 / 2037 | 9.6 / 2001 | 3.9 / 265 | 15 / 1515 |
| + cover 1.60 x 2.10 | 20 / 3313 | 23 / 860 | 10 / 2728 | 6.5 / 2674 | 3.9 / 265 | 8.1 / 886 |
| + cover 1.60 x 2.10 and duvet grid 5 x 9 (was 7 x 11) | 20 / 2428 | 22 / 785 | 9.7 / 2141 | 6.4 / 2164 | 3.9 / 145 | 9.8 / 878 |

- **Contact count and the fixes:** the roomier cover raises the contact count (+31 % fully on, 0.25 -> 0.18x real time
  at rest) because more of the cover lies on the duvet. The sheet friction does not change the count.
- **What dominates the count:** duvet-cover contacts, about 70 %, one per (vertex, element) pair on CPU.
- **Keeping today's speed:** the duvet grid at 5 x 9 keeps today's count with the roomy cover's physics.
- **For speed:** cover 9 x 11 + duvet 5 x 9 cut the count to 1648 (0.41x real time at rest), but the coarse cover
  squeezes again (32 N).

### lift_pull: the bench's winner against the teleop game's rules (2026-11-03, CPU)

`liftpull_vs_game.py`: the CPU-confirmed winner (mouth 0.33, raise 0.095, pull 0.45, grip_r 0.24, case_mu 0.35),
with one of the game's constraints at a time. Each variant runs 8 worlds, with the case's start drifted ±1 cm. The
score is enclosed x pillow on the bed. "Bottom under" counts worlds whose bottom layer ended under the pillow; "on
top" counts worlds where the case ended on top of it.

| variant | mean | pass >= 0.9 | pillow on bed | bottom under / on top |
|---|---|---|---|---|
| winner | 0.65 | 4/8 | 8/8 | 6 / 1 |
| pillow weld slips at 60 N | **0.00** | 0/8 | 6/8 | 6 / 1 |
| pillow held 10 cm from its entering end | 0.61 | 3/8 | 8/8 | 8 / 0 |
| raised by turning about the far bottom edge | 0.44 | 0/8 | 7/8 | 5 / 2 |
| both of the above | 0.46 | 2/8 | 8/8 | 6 / 1 |
| case friction 0.5 | 0.48 | 2/8 | 7/8 | 7 / 1 |
| case 0.15 m beyond the pillow | 0.75 | 1/8 | 8/8 | 8 / 0 |
| both layers taken (not top only) | 0.21 | 1/8 | 8/8 | 5 / 3 |
| all the game's rules | **0.00** | 0/8 | 0/8 | 1 / 3 |
| winner, hands not touching the pillow | 0.67 | 1/8 | 8/8 | 6 / 1 |
| 60 N slip, hands not touching the pillow | 0.65 | 0/8 | 8/8 | 6 / 1 |
| all the game's rules, hands not touching the pillow | **0.68** | 1/8 | 8/8 | **8 / 0** |

**What breaks the winner: the pillow weld's slip limit, and only because of the hand's own contact with the pillow.**
- **Where the force comes from:** the welded pillow is held at its top surface, so the hand's geoms sit inside it, and
  contact and weld fight. During the raise and the set-down the weld force reaches a median of 30-54 N, p90 280-1000
  N and peaks of 2.8 kN. A 60 N limit lets go of the pillow then.
- **The pull itself needs less:** p50 34 N, max 51 N.
- **With the hand's contact with the pillow off,** the 60 N limit does nothing, and with every game rule the method
  keeps the bottom layer under the pillow in 8/8 worlds (mean 0.68).
- **Smaller effects:** turning about the far edge, friction 0.5 and both layers each cost some.
- **Robustness:** the winner itself is not robust. It mostly stops at 0.75 enclosed, and only 4 of 8 drifted starts
  pass.
