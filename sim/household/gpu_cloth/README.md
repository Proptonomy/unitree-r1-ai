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

**K = 4 is the default** in `batch_bench.py` and `pillow_sweep.py`; calibrate again for a new bench. Put-on's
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
