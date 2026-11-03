# Running the cloth simulation on an NVIDIA GPU (2026-11-03)

Question: can the household cloth tasks (duvet cover, pillowcase, sheet) run on the RTX 4070 PC (`ssh gpu4070`, native
Windows 11, 12 GB) instead of CPU MuJoCo, and with which simulator? Builds on "GPU and CPU benchmark (2026-11-03)" in
[household-sim.md](household-sim.md). All runs used their own venvs in `C:\r1ai\gpucloth` (`.venv-mjw`: MuJoCo 3.17 +
MuJoCo Warp 3.17 + Warp 1.19; `.venv`: Newton 1.7.0), while the loop's 16 workers kept running. Scripts in
[sim/household/gpu_cloth/](../sim/household/gpu_cloth/) (copies run from `C:\r1ai\gpucloth\research`).

## Short answer

- **MuJoCo Warp is the only GPU path that runs our scenes unchanged** (same MJCF, flexcomp, edge equalities, contact
  priority, connect pinches, the walking robot). Its flex contact differs from CPU MuJoCo in two ways, both by design.
  Most of the "missing" contacts are duplicates the CPU keeps (below). There is **no supported setting** for the
  flex-flex cap in 3.17; a 6-line patch makes it configurable.
- With the cap raised, duvet_trial agrees with CPU at 2-5x the chaos floor after 0.2 s and **1.2-2.3x after 1 s**, where the
  chaos floor itself has grown to 3-7 cm. Throughput is unchanged (24-29x real time at 64-256 worlds, the whole CPU does
  10-16x).
- **NVIDIA Newton 1.7 installs and runs cloth natively on Windows.** Our duvet-in-cover at our resolution (125
  vertices) stayed contained with VBD self-contact and ran at 61-79x real time at 64-256 worlds. But the robot would have to
  move to a different solver with experimental coupling, and Newton pins MuJoCo 3.15, so our 3.17 models do not load in
  its MuJoCo solver.
- **Pillow-in-case bench** (mattress box, rigid pillow, one 76-vertex case, two mocap hands, no robot) runs on stock
  MuJoCo Warp within its contact limits at **~300x real time at 1024 worlds** (75 900 steps/s; 134x at 256, 280x at
  4096), about 4-5x the whole CPU. It does not agree within the chaos floor (which is under 1 mm here): the case is
  1.0 cm and the pillow 1.6 cm from the CPU run after 2 s, and the pillow's covered share differs by 2 points.
- **Standard method since 2026-11-03:** cloth benches run batched on the GPU and are confirmed on CPU
  ([sim/household/gpu_cloth/README.md](../sim/household/gpu_cloth/README.md)). The Dex5 pillow bench runs at 148-178x real
  time at 256-1024 worlds. Stock MuJoCo Warp passed stroke settings that CPU fails (its single contacts are softer than
  CPU's 4-5 duplicates); with `--dup 4` (cloth contacts stiffened to match) the GPU agrees with CPU on take-off pass/fail
  96 % of the time. Calibrate `--dup` per bench (`calibrate_dup.py`) before trusting a GPU sweep.
- Recommendation: the GPU pays off only for **batched, scripted cloth benches** (many worlds of one small scene, every
  world stepping in lockstep). Stay on CPU for the full tasks with the robot. Details at the end.

## Simulators surveyed

| simulator | cloth model | cloth-cloth / self contact | robot + policy in the same sim | Windows | licence | maturity |
|---|---|---|---|---|---|---|
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 3.17 | MuJoCo flex (edge equality / elasticity), soft constraints | discrete; flex-flex pairs capped at 50 by farthest-point sampling, flex-geom deduplicated at 1 mm | yes, the same engine as now; Warp arrays to torch | yes (pip, CUDA 13) | Apache-2.0 | flex still marked experimental; very active |
| [MJX](https://mujoco.readthedocs.io/en/latest/mjx.html) (JAX) | none ("Not supported" for flex) | - | - | JAX CUDA: WSL2 only | Apache-2.0 | flex only via `impl='warp'`, i.e. MuJoCo Warp |
| [Newton](https://github.com/newton-physics/newton) 1.7.0 | VBD (also XPBD, Style3D, semi-implicit) | VBD: vertex-triangle + edge-edge self-contact, penetration-free bound ("DAT"); XPBD/semi-implicit have no self-contact | robot in `SolverMuJoCo` (MuJoCo Warp, pinned at 3.15) or `SolverFeatherstone`, cloth in `SolverVBD`, coupled ([experimental](https://isaac-sim.github.io/IsaacLab/main/source/concepts/coupled_solvers.html)); VBD itself has only "limited joint support" ([solver table](https://newton-physics.github.io/newton/stable/solvers/index.html)) | yes (installs and runs, tested) | Apache-2.0 | 1.0 GA in March 2026, monthly releases; VBD API marked experimental |
| Warp's own `warp.sim` | - | - | - | - | - | removed in Warp 1.10 in favour of Newton ([changelog](https://nvidia.github.io/warp/changelog.html)) |
| [Isaac Sim / Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/concepts/deformables.html) (PhysX 5) | FEM surface deformables (particle cloth deprecated in 5.0) | `selfCollision` flag | yes (PhysX articulations) | yes, but the [minimum GPU](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) is a 16 GB RTX 4080 | Isaac Sim licence | surface deformables beta in 5.x; a [forum report](https://forums.developer.nvidia.com/t/isaac-sim-5-1-ubuntu-thin-sheet-deformable-beta-deprecated-behaves-like-rigid-little-no-visible-deformation/359023) of thin sheets staying rigid |
| [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) 1.4.5 | PBD cloth, or FEM cloth through its libuipc IPC coupler | IPC: always on, penetration-free, with friction | yes, two-way, torch-native; [IPC examples](https://github.com/Genesis-Embodied-AI/genesis-world/tree/main/examples/ipc) include a Franka handling two cloths | pyuipc has Windows wheels; core GPU on native Windows not confirmed in docs | Apache-2.0 | very active; the 43M FPS headline was [disputed](https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is) and is not for cloth |
| [libuipc / pyuipc](https://github.com/spiriMirror/libuipc) 0.0.29 | IPC: shell cloth, FEM, affine bodies | penetration-free (valid geometry, converged solves) | URDF links, joint constraints | Windows wheels (CUDA 12.8) | Apache-2.0 | pre-1.0, active |
| [GIPC / StiffGIPC](https://github.com/KemengHuang/Stiff-GIPC) | GPU IPC | penetration-free | no | Windows + Linux | MPL-2.0 (ask the authors for commercial use) | research code; [StiffGIPC](https://arxiv.org/abs/2411.06224) claims up to ~10x over earlier GPU IPC |
| [Codim-IPC](https://github.com/ipc-sim/Codim-IPC) | codimensional IPC | penetration-free | no | CPU, Ubuntu/macOS | MIT | last push 2023 |
| [Taichi](https://github.com/taichi-dev/taichi) / DiffTaichi | mass-spring examples | basic | no | yes | Apache-2.0 | last release July 2025 |
| [FleX / PyFleX / SoftGym](https://github.com/Xingyu-Lin/softgym) | PBD particles | particles | limited | Linux / Docker (CUDA 9.2) | BSD-3 | stale since 2022 |

Benchmarks built on these: [GarmentLab](https://arxiv.org/html/2411.01200v3) and
[DexGarmentLab](https://arxiv.org/abs/2505.11032) on Isaac Sim; [ClothesNet](https://arxiv.org/pdf/2308.09987) on
DiffClothAI; [DiffCloth](https://github.com/omegaiota/DiffCloth) (CPU, 2024); [DaXBench](https://github.com/AdaCompNUS/DaXBench)
(own JAX simulator, 2023); RoboVerse wraps GarmentLab. Newer methods: [VBD](https://arxiv.org/abs/2403.06321) (TOG 2024,
Newton's cloth solver), DAT (SIGGRAPH 2026, its penetration-free bound), [OGC](https://graphics.cs.utah.edu/research/projects/ogc/)
(TOG 2025: 246k vertices, 50 layers, 6.3 ms per step on a 4090; not in Newton yet). ManiSkill3 has no cloth and no GPU
simulation on native Windows.

Not verified: published speed numbers for MuJoCo Warp flex or Newton cloth; Genesis core GPU on native Windows; any
example of an ONNX/torch policy driving a humanoid next to two-way coupled cloth, in any engine.

## MuJoCo Warp: the contact limit

**No supported setting.** In `mujoco_warp/_src/collision_flex.py` (3.17), above `_filter_flex_candidates_sorted`:

> Note: MuJoCo Warp uses proximity deduplication (1 mm threshold) instead of Farthest Point Sampling (FPS) limited to
> mjMAXCONPAIR for flex-geom collisions. Flex self-collision and flex-flex collision apply proximity deduplication
> before FPS. TODO(thowell): Figure out an FPS version that utilizes a configurable mj_maxconpair.

`nconmax` / `naconmax` (in `put_data`) only size the whole contact buffer. The cap is `MJ_MAXCONPAIR =
mujoco.mjMAXCONPAIR` (50), compiled into the kernels with `wp.static`. Upstream: issue
[#1709](https://github.com/google-deepmind/mujoco_warp/issues/1709) asks for exactly this (open); CPU MuJoCo 3.16
already applies the 50 limit only to rigid and interpolated flexes ([changelog](https://raw.githubusercontent.com/google-deepmind/mujoco/main/doc/changelog.rst)).
PR [#1726](https://github.com/google-deepmind/mujoco_warp/pull/1726) (open, ~16k lines) ports MuJoCo's `ipc` contact
for dim-2 flexes (penetration-free, CCD, supports edge equality; needs the discrete integrator and CG, frictionless).
Frictionless contact would break our cover-slides-over-duvet tasks, so it is not a drop-in.

**The patch.** The first agent's patch replaced 4 of the 6 uses of the constant; the per-group gate
(`if total_active <= MJ_MAXCONPAIR`) and the loop count of the non-graph path were left at 50.
`gpu_cloth/patch_cap_all.py` replaces all six with `MJW_FLEX_CAP` (environment variable, read at
import; each new value recompiles the cloth kernels once).

**Where the contacts go** (duvet_trial start state, one world, `gpu_cloth/contacts_by_pair.py`):

| pair | CPU | CPU after 1 mm dedup | GPU cap 50 | GPU cap 400 |
|---|---|---|---|---|
| cover1-duvet1 (flex-flex) | 360 | 191 | 50 | 181 |
| cover2-duvet2 | 260 | 104 | 50 | 103 |
| cover-bed (flex-geom, a mesh) | 251 / 257 | 45 / 45 | 45 | 45 |
| duvet-bed | 27 / 50 | 8 / 16 | 8 / 16 | 8 / 16 |
| cover1-cover2 | 20 | 2 | 2 | 2 |
| strip_bed: sheet-pillow | 116 | 22 | 22 | 22 |

So the cloth-bed and sheet-pillow gaps are **not** dropped contacts: CPU MuJoCo makes one contact per (element,
geom), and the up to six triangles around a vertex produce the same point several times; MuJoCo Warp keeps one per
1 mm. With the cap raised, the GPU has the CPU's distinct contacts to within 5 %. No buffer overflowed at
`nconmax` 4000 or 40000 (the only overflow bit set was `ITERATIONS`: the solver at its 30-iteration cap, as on CPU).
The physics still differs, because the CPU's duplicates are extra constraint rows (nefc 4468 vs 1993), which make the
contact stiffer and the friction weigh more.

**Agreement and speed** (duvet_trial, constant controls, `gpu_bench.py --agree 250`; mean distance of the cloth
vertices from the CPU run; floor = two CPU runs 1e-4 m/s apart):

| | after 0.2 s | after 1 s |
|---|---|---|
| CPU chaos floor | duvet 0.7-0.8, cover 0.7-0.9, pelvis 0.2 cm | duvet 5.1-7.4, cover 2.9-5.2, pelvis 21 cm |
| GPU, cap 50 (stock) | duvet 8.7-9.1, cover 5.1-7.6, pelvis 8.4 cm | duvet 11.5-20.0, cover 2.7-10.4, pelvis 28 cm |
| GPU, cap 400 | duvet 1.8-4.5, cover 1.6-3.5, pelvis 0.8 cm | duvet 8.7-11.6, cover 5.9-6.9, pelvis 30 cm |

pillow_trial with cap 400: case1 1.1 cm vs floor 0.7 and case2 10 cm vs 4.3 after 1 s. Throughput did not change with
the cap: duvet_trial 316 steps/s for 1 world (1.3x real time), 64 worlds 24.6x real time (256 worlds ran out of memory
at `nconmax` 3000; with the stock cap and ~2000 they ran at 29x); pillow_trial 256 worlds 79x. The PC's whole CPU does
10-16x (duvet) and 20-30x (pillow), so the GPU is at most 2-3x the CPU for these robot scenes, as the earlier benchmark
found.

## Newton: duvet in cover

`pip install "newton[examples]"` alone resolved to newton 0.2.0, which fails to import with Warp 1.19
(`warp.config.verbose`). `newton[examples]==1.7.0` installs and runs, but **pins mujoco and mujoco-warp to 3.15**:
Newton's `SolverMuJoCo` cannot load our 3.17 `.mjb` exports, and the robot scenes would need re-export or an MJCF
reload under 3.15. The stock `cloth_twist` example runs headless (`python -m newton.examples cloth_twist --viewer null`;
173 s for 60 frames, nearly all of it first-run kernel compilation).

`gpu_cloth/bag_newton.py` builds our duvet cover (`bags.bag_points`, 5 x 11, two layers joined on three sides, 85 vertices) and
a 4 x 10 duvet (40 vertices) inside it on a bed box, `SolverVBD` with self-contact (radius 6 mm, margin 12 mm),
2.5 ms substeps, 10 iterations, friction 0.35. Settle 0.5 s, then pull the opening edge (kinematic vertices) 0.375 m
away from the closed end at 0.25 m/s.

- Containment: no duvet vertex left the cover's footprint or passed through the top layer in 2 s; 1 of 40 was more than
  5 mm below the bottom layer throughout (at the seam, likely the ray test, not a pass-through). All finite.
- The duvet slid with the cover: 37.6 cm of the cover's 41 cm. Same friction everywhere (Newton's `soft_contact_mu` is
  one value per model; MuJoCo's contact priority, which lets the cover slide on the duvet, has no counterpart).
- Speed (pull phase, CUDA graph per 10-substep frame): 1 world 1025 substeps/s (2.6x real time); 64 worlds 61x;
  256 worlds 79x; 1024 worlds 69x. With no robot in it.

## Pillow-in-case bench on MuJoCo Warp

`gpu_cloth/case_bench_gpu.py`: linen.py's case side model without the robot or the apartment (support box 1.6 x 2 m,
the rigid pillow from `linen.add_pillow`, one case from `linen.case_xml`: 6 x 8 grid, 76 vertices), the case started
half on (opening at the pillow's middle), and two mocap "hands" (boxes without contact), each pinching three opening
vertices with connect equalities and pulling the opening toward the pillow's bare end at 0.2 m/s. Stock MuJoCo Warp
3.17 (cap 50; this scene has no cloth-cloth pair, so the cap never applies). nv 234, 7 equalities.

**Contact limits: fine.** No buffer overflow at `nconmax` 630 per world (only the `ITERATIONS` bit, as on CPU). CPU
keeps 140-170 contacts, the GPU 36-41; the CPU's own contacts deduplicated at 1 mm are 33-34. As in duvet_trial, the
difference is the CPU's duplicates (nefc 742 vs 340), not missing contacts.

**Agreement: close in absolute terms, outside the chaos floor.** This scene has almost no chaos (no robot, the floor is
under 1 mm), so the floor is a strict test:

| | after 0.2 s | after 1 s | after 2 s |
|---|---|---|---|
| CPU chaos floor (case / pillow) | 0.05 / 0.04 cm | 0.05 / 0.04 cm | 0.07 / 0.12 cm |
| GPU vs CPU (case / pillow) | 0.38 / 0.30 cm | 0.88 / 0.72 cm | 1.02 / 1.60 cm |
| pillow covered, CPU / GPU | 53.3 / 53.5 % | 57.6 / 58.6 % | 58.5 / 60.8 % |

So the GPU drifts about 1 cm in 2 s from the CPU (7-20x the floor), and the task measure differs by 2 points.
That is a different contact model (one contact per point instead of one per triangle), not noise. A bench result
from the GPU should be checked on CPU before it is trusted in the full tasks.

**Throughput** (CUDA graph per step; hands moved by a kernel in the graph; RTX 4070, the loop busy on the CPU):

| worlds | steps/s per world | world-steps/s | real time |
|---|---|---|---|
| 1 (incl. first-step compile: 22.6 s for 500 steps) | - | - | - |
| 256 | 131 | 33 600 | 134x |
| 1024 | 74 | 75 900 | **304x** |
| 4096 | 17 | 70 100 | 280x |

One CPU core ran the same scene at about 820 steps/s (3.3x real time) on the busy PC. The whole CPU is at most about
20 such runs at once, about 65x real time in the best case, so the GPU is roughly **4-5x the whole CPU** for this
bench, flat from about 1024 worlds. The team's hand bench (`sim/household/pillow_bench.py`: two Dex5 hands with 20
PD-driven finger joints each and `manip.Pinch`, Python that picks the cloth points near the grasp and lets them slip
past a force limit) adds 40 joints, finger-cloth contacts and per-step Python. On the GPU the pinch logic would have to
become a Warp kernel (connect equalities toggled per world through `eq_active`) and the finger PD a control kernel;
the speed above is the ceiling for that bench, not a measurement of it.

## The pillow bench batched (Dex5 hands)

The standard method's first bench (see [sim/household/gpu_cloth/README.md](../sim/household/gpu_cloth/README.md)).
`pillow_bench.Bench` exported (mattress block, pillow, 76-vertex case, two Dex5 hands with 20 PD finger joints each,
pinch and pillow-hold equalities; nv 274, 155 equalities, 42 meshes). `batch_bench.py` drives it with the same verbs.
On CPU it reproduces `Bench`'s `demo_off` exactly (case vertices 0.0 cm apart).

- Contact buffer: at `nconmax` 292 per world the flex candidate buffer overflowed (bit 8, contacts dropped; the
  candidates before deduplication exceed the final count). 500-600 is enough.
- Speed, `demo_off` included (4 strokes, 9.2 s simulated, host-side pinch events): 256 worlds 148x real time, 1024
  worlds 178x. One PC core does about 5.5x, the M1 Max 2.4x. On the PC that is about 2-3x the whole CPU when it is
  idle, and the GPU's capacity comes on top of the loop's CPU workers.
- Agreement on the task measure (pillow-frame inside share, pillow on the bed; 8 stroke lengths 0.02-0.5 m on CPU):
  inside per stroke differs from CPU by 0.10-0.17, within CPU's own floor of 0.10-0.20. Pillow on/off the bed agrees in
  every case. (A first check with the length-only `bags.covered` named 0.5 m the best stroke. That stroke pulls the
  pillow off the bed: a false winner. As written, demo_off keeps the pillow on the bed only below ~7 cm per stroke.) The cloth's shape differs from CPU by 2.2 cm after the 1 s
  settle. Identical GPU worlds drift 0.4 cm apart in that time, so the GPU is not bit-reproducible.

## Recommendation

**Full tasks with the robot (duvet cover, pillowcase, strip bed): stay on CPU MuJoCo.** The GPU gives at most 2-3x
the PC's whole CPU, the cloth behaves differently from the CPU (duplicate contacts, the flex-flex cap needs a patch), and
every run in a batch would have to share one model and step in lockstep. Today each task is a Python script with its
own branches per step (the walking policy and arm IK, pinch checks, slip limits, phase changes, instability stops);
on the GPU these become batched tensor code: the ONNX policy run on all worlds at once (torch / onnxruntime-gpu on
`wp.to_torch` views), IK and the pinch logic as Warp kernels or masked tensor ops, and per-world resets. That is a
rewrite of each task script, not a port, for 2-3x.

**Cloth benches without the robot: the GPU fits.** A small scene (mattress box, rigid pillow, one case, two mocap
hands), many worlds in lockstep, each with its own parameters or hand path, is the shape the GPU is good at: no
policy, the hands are mocap positions written by one kernel, the pinches are connect equalities already supported by
MuJoCo Warp. Measured: about 300x real time at 1024 worlds, 4-5x the whole CPU, with the cloth about 1 cm from the
CPU's after 2 s. Stay on MuJoCo Warp for these (same MJCF as the CPU tasks, so a result moves back to CPU unchanged);
apply `patch_cap_all.py` if a scene has cloth-cloth contact; check a bench's results against CPU runs of the same
scene on a sample, since the contacts differ.

**Newton** is the option to watch if cloth fidelity matters more than staying on one engine (VBD self-contact that
does not pass through, explicit thickness, finer meshes at similar cost). Moving there means: cloth rebuilt with
`add_cloth_mesh` (bags.py's points and triangles carry over directly), pinches as particle-body attachments (new in
1.7), one friction value instead of contact priority, the robot in `SolverMuJoCo` at MuJoCo 3.15 and the cloth in
`SolverVBD` through the experimental coupling, and every task script rewritten for batching as above. Re-check when
Newton moves to MuJoCo 3.17+ and the coupling leaves experimental.

Not worth trying now: Isaac Sim (12 GB is below its minimum; deformable surfaces in beta), Genesis + IPC (promising
penetration-free cloth with two-way robot coupling, but native Windows GPU unconfirmed and a full port), FleX/SoftGym
(stale, Linux), MJX (no flex in JAX).
