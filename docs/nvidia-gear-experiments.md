# GEAR adoption: experiments and implementation order

Proposed backlog, 2026-11-11. Links: [research](nvidia-gear-research.md), [skill discovery](robot-skill-discovery.md), [AVP data audit/runbook](avp-linen-data-plan.md). These experiments have not been executed by this documentation change. Budgets and acceptance bars are planning choices, not predicted performance.

Implementation follow-up: [offline capture/export tools, grouped policy training and bounded JSON skill trials](robot-data-tools.md) are now available with focused validation. A local MuJoCo primitive probe ran; it did not complete the linen task. Native headset capture, full comparative learning/search experiments and physical transfer remain outstanding.

## Order of work

First make one capture portable and one simulation evaluation trustworthy. Then test skill discovery and human-data benefit. Add photoreal room appearance and large models only where an experiment shows a benefit.

| Priority | Work package | Existing integration points | Concrete deliverable |
|---|---|---|---|
| P0 | One real AVP capture with stereo or a calibrated external fallback | `avp/app/AVPCapture`, `avp/mac/merge_takes.py`, `take_report.py` | A reviewed raw episode and measured sync/calibration/visibility report |
| P0 | Portable export and observation audit | `avp/mac/export_lerobot.py`, `sim/teleop/export_lerobot.py`, `demo_rec.py` | Native stereo ingest, masks/lineage, versioned v3 export, explicit policy feature allowlist and upstream loader round-trip |
| P0 | Freeze evaluation and mechanics | `sim/teleop/scene.py`, `case_bench.py`, `cloth_bench.py`, `sim/household/judge.py` | Immutable task/checks/physics manifests; development/validation/test split with distinct configurations |
| P1 | Skill-discovery pilot | `sim/household/autoloop.py`, `trials.py`, `sim/teleop/bot.py` | Bounded program API, trace logger, isolated runner, candidate registry and skill verification |
| P1 | Small aligned human + sim corpus | `tools/demo_recorder`, `avp/mac/retarget.py`, `sim/teleop/demo_rec.py` | Human episodes and compatible achieved robot demonstrations with parent IDs |
| P1 | One measured hybrid bedroom | `avp/splats/prep_scan.py`, `finish_splat.py`, `avp/worlds/FORMAT.md` | Registered appearance, collision and dynamic linen; verified robot-view renderer |
| P2 | Annotation comparison | Current labels plus optional research-only Flora | Human-reviewed segment/reward accuracy and total cost report |
| P2 | Human-data co-training | `sim/teleop/policy_bc.py`, LeRobot adapter | Controlled human+sim vs sim-only held-out evaluation |
| P3 | SimFoundry component pilot | Separate Linux GPU environment; world import adapter | One rigid interaction area and checked affordance-preserving variants |
| Release-dependent | GR00T 2 / Turbo evaluation | Model-independent observation/action adapter | Check available release, terms, embodiment, memory and latency before a benchmark |

All paths are repo-relative. New harnesses/adapters are proposed; the table does not imply they already exist. Respect the world's access policy before transferring any captured property data. No remote machine or GPU availability was checked for this report.

The minimum next two implementation PRs are (1) calibrated capture, native stereo/mask ingest and a causal v3 reader round-trip, then (2) an isolated sensor/evaluator boundary and fixed-budget search harness. Keep splat rendering and external-human-data adoption as separate measured extensions.

## Experiment 1: prove data integrity before collecting more

Collect a short calibration motion and a complete pillowcase episode, including a deliberate occlusion and regrasp. Use the device-local tracking copy. If enterprise stereo is unavailable, use a calibrated external rig and label it as that source.

Compare raw frames/tracks with exported and reloaded frames at the start, middle and end. Verify correct left/right views, frame timing, camera transforms, hand laterality, masks, units and outcomes. Use the proposed numeric QC bars in the [runbook](avp-linen-data-plan.md). Include a clock-jump or interrupted recording fixture in exporter checks. Passing a synthetic app test alone does not pass real sensor capture.

Stop scaling if raw stereo cannot be ingested, hand/video alignment drifts, the loader drops metadata, or hidden hands become plausible-looking targets without masks. Fix the adapter, then repeat only affected checks.

## Experiment 2: discover a better pillowcase strategy

Choose one teleop task and freeze its mechanics. Prefer full `case_on` after the flat-opening stage is observable; use `case_on_started` as a separately labelled simpler curriculum task, not a substitute for the complete task. Include removal and basket placement when claiming a full swap.

Start with single-stance reachable subtasks. The current arm/grip/crouch action representation does not establish base mobility or access to all mattress corners. An oracle mechanics probe can identify missing reach/grasp capability before learning; keep that diagnostic separate from sensor-based evaluation.

Proposed first campaign: 10 development configurations, 10 validation configurations and 30 held-out configurations across at least three layout/material families. Fix a budget such as 20 candidate programs and 200 development episodes per arm; measure actual time/cost in a short baseline before committing to it. Avoid numeric seeds that recreate the same physical reset. Seal held-out results until code and library freeze.

Compare:

1. Existing scripted controller.
2. Existing parameter search under the same execution budget.
3. Program search without a reusable skill library.
4. Program search with a frozen, independently verified library.

Keep model, observations, primitives, physics, reset rules and evaluation identical. Track simulator steps as well as episode count, model/compute spend and wall time, with fixed caps and a reported cost/performance curve. Charge each arm for failed attempts and recovery. Record library creation separately from reuse. Use a second task or different linen geometry for the transfer test; same-task gains alone do not establish transferable discovery.

Primary metric: complete held-out task success after release/settling. Report paired outcomes, uncertainty, wall time/model cost, number of interventions, recovery success, force/collision violations and first failure mode. A useful pilot gate is at least 5 additional completions out of 30 over parameter search, with no additional safety-limit violations and improvement on a second task. Treat that as a screening signal; use an adequately powered follow-up before a broad robustness claim.

If failures cluster at opening/one-layer grasp despite good planning, collect corrective manipulation data or improve the primitive's learned motor policy. Do not spend unlimited reasoning tokens on a missing physical capability.

## Experiment 3: does human capture help the motor policy?

Keep one rights-cleared local dataset and a fixed robot/sim demonstration budget. Train the same architecture in two conditions: sim/robot-only, and that same set plus aligned human data. Add a third condition using a reviewed external human subset only when compatible semantics and terms are established.

Use entire unseen collector/room/material groups for evaluation and keep source/target labels and normalizations explicit. Evaluate closed-loop manipulation, not wrist replay accuracy alone. Record infeasible human targets, achieved robot tracking and grip assumptions. Compare generalization and collection time per additional successful task. Retain failures for recovery and contrastive labels even if the behaviour-cloning loss uses successful actions only.

Advance only if the added data improves held-out completion or reduces required robot demonstrations at a fixed success level. A policy that predicts smooth joints but cannot open a case has not passed.

## Experiment 4: real apartment appearance versus geometry

Use one privately permitted bedroom scan. Create the same physics world in two rendering conditions: simple calibrated mesh/textures and registered static splat plus dynamic geometry. Hold physics, actions, cameras and reset states fixed.

Evaluate held-out robot-height viewpoints, object localization, occlusion and policy task success. Record visual/metric alignment independently. The robot observation renderer must actually use the tested representation. Separately compare measured and generated collision geometry; do not mix a visual change and a physics change in one claimed ablation.

Test cloth removal/insertion with the person and dynamic linen absent from the static splat. Reject duplicate objects, floating geometry, false openings or a bed collider that disagrees with the visible edge. A successful simulation should remain successful with an independent camera/evaluator and modest material variation.

The SimFoundry extension should begin with a counter or bed-side rigid workspace, not a whole multi-level apartment or inferred cloth. Compare reconstructed geometry against simple measured primitives. Prefer the simpler representation if it gives equal control performance and lower cost.

## Experiment 5: measure annotation usefulness

Prepare a human-reviewed set of successful, failed, occluded and partially complete episodes. Compare the existing annotation method with Flora in a permitted research environment or another appropriately licensed model. Split long episodes without losing global timestamps or handoff context; Flora's example captioning runner limits input to 120 seconds.

Measure action-boundary accuracy, caption correctness, failure recall, false-success rate, review minutes, runtime and cost per video minute. Calibrate rubrics on missing-case-end, closed-mouth, pillow-off-bed and slip examples. Use output confidence/unknown where supported, and retain model/version and human edits. Dense labels using future frames stay offline; they cannot validate a causal online sensor.

Adopt a model only if it reduces total reviewed-label cost without increasing false-success acceptance. Flora's production-scale throughput figures are not the performance of the public inference examples on our hardware.

## Experiment 6: progress to physical proof

After simulation gates, select a target embodiment that can execute the required contacts. The R1 AIR's stock WebRTC gestures are not a dexterous manipulation interface; rooted arm paths have separate watchdog/safety requirements described in [vision-pro.md](vision-pro.md). Simulated G1/H2 hands do not exist on our AIR simply because their data is in the repo.

Prepare a separately authorized, supervised trial with calibrated limits, bridge enforcement, STOP, an operator and a physical reset procedure. Start with one bounded manipulation, then full pillowcase cycle, second linen type, second room, duvet/sheet and finally combined apartment work. Record all attempts and interventions. Do not begin autonomous physical exploration as part of a simulation campaign.

For each claim, report the robot/hand, sensors, task start/end conditions, trial count, failure classes and interventions. Keep simulated success, held-out simulation transfer and observed physical completion separate.

## Compute and adoption boundaries

- Keep the current MuJoCo loop and existing Isaac engine; their prior [comparison](isaac-sim.md) is task-specific historical evidence, not a fresh speed benchmark.
- Run the first data and harness work locally without new large model downloads. Schedule shared GPU use after measuring a small workload; do not assume a 12 GB card fits the full GEAR stack.
- SimFoundry's documented full installation targets Linux/CUDA and substantial disk/VRAM. Use a separate reproducible environment if its component pilot is worthwhile.
- Flora's public reference targets much larger GPUs than ours and separate dependency environments. Research licence and resource requirements must be resolved before product adoption.
- GR00T 2's December code announcement is a revisit trigger, not a reason to block capture/export or promise a release date for our integration.
- Defer hardware purchases, all-data downloads and full benchmark reproduction until a focused experiment identifies their value.

## Completion evidence for the next implementation PRs

Each work package should include a small reproducible fixture or recorded episode, changed format/API contracts, focused validation and an explicit result boundary. Preserve valid results across documentation changes. Dataset compliance requires a real upstream reader round-trip; contact realism requires measured mechanics; physical capability requires observed physical completion. None is established by this research commit alone.
