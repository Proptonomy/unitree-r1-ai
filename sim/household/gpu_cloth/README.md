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

## Sizing

- Dex5 scene (2 hands with 20 finger joints each, 76-vertex case): **`--nconmax 600`**, the driver's default. At the
  first version's ~290, MuJoCo Warp's flex candidate buffer overflowed (`flex candidate overflow`, bit 8). Watch
  `overflow_bits` in the output: 512 (solver iterations) and 1024 (line search) are normal. Anything else means
  contacts were dropped.
- Speed, demo included: 256 worlds 148x real time, 1024 worlds 178-223x. One CPU core runs the same bench at 2.4x (M1 Max)
  to 5.5x (the PC) real time.
- `--dup K` stiffens the GPU's cloth contacts as if each had K copies. At K = 3-5 the case and pillow rest at the CPU's
  height, but the cloth's mean distance from the CPU run gets no smaller (2.2 cm at K = 1 to 2.9 cm at K = 5 after 1 s),
  so it is off by default.
