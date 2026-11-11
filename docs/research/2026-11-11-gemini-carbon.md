# Gemini 4 Carbon consultation: GEAR and Vision Pro

Date: 2026-11-11. Purpose: an independent design opinion on the [GEAR research](../nvidia-gear-research.md), with emphasis on skill discovery, AVP data collection and simulation of real apartments. Recommendations are proposals; this is not independent experimental validation.

## Method and evidence boundary

Used the installed OpenCode CLI with the exact model `google-vertex/gemini-4-carbon`, agent `plan`. `opencode models` listed that model. The completed design consultation used a supplied factual briefing from our source/repository audit and explicitly prohibited tools, edits, tests, simulations, services, hardware and credentials. It is a model design review, not a second claim to have reproduced the papers.

Consultation session: `ses_e344375fbffeLgG067iu53FhOJ`. The first response was obtained with:

```text
opencode run --standalone --model google-vertex/gemini-4-carbon --agent plan --format json
```

The follow-up used the same session and model. Raw CLI events remain temporary work artifacts; they are not committed because they include internal tool/session material unrelated to the research deliverable.

## Briefing supplied

- Existing Mac MuJoCo household/teleop cloth simulations, a historically measured Windows RTX 4070 12 GB Isaac secondary engine, scripted parameter search and a behaviour-cloning baseline.
- AVP raw 27-joint tracking with masks and device-local files; stereo recorder source with frame times/intrinsics/extrinsics, explicitly untested on the headset; v2.1 exporters and IK-retargeted G1 actions.
- Existing scan-to-splat tools and separate MJCF collision/world format.
- Verified source boundaries: ASPIRE's trace/debug/evaluate/skill loop; GR00T 2's announced December code release; SimFoundry's public rigid/articulation pipeline; Flora's research licence and large models; Human-1M's 100K-hour public subset and v3-based schema.
- The user's goal: capture linen changes and cleaning with stereo/hand tracking, reuse broad human knowledge, and test robots interacting with the actual reconstructed apartment.

## Initial Carbon recommendations

Carbon identified deformable contact, occlusion and embodiment mismatch as the likely bottlenecks. It prioritized a real headset capture test, immutable source data, source/target separation, mask propagation and open-format migration ahead of large model integration.

It recommended a hybrid world: splat appearance, collision/rigid/articulated geometry and separate cloth dynamics. It endorsed keeping the existing simulation engines rather than replacing them wholesale, and treating GR00T 2 as a future policy component.

For discovery it distinguished scalar parameter mutation from learning new primitive compositions, recovery, active observations and contact strategies. It proposed ASPIRE-style failure traces and promotion only after held-out improvement. It emphasized causal observations, simulator-grounded scoring and a small feasibility test before policy training.

It also proposed specific schedules, a combined Human-1M/ASPIRE/splat experiment, and broad claims about licensing and hardware fit. Those were not adopted as established facts.

## Challenges sent back

The follow-up explicitly challenged six points:

1. Human-1M's CC BY 4.0 declaration still requires attribution and use review. Flora output use needs analysis of the applicable terms; a general claim of legal “contamination” is too broad.
2. Seventeen G1 action values encode an arm/grip/crouch representation, not demonstrated dexterous fitted-sheet capability or full robot dynamics.
3. Old 12 GB Isaac measurements do not guarantee a new scene fits. Agreement between two simulators is useful evidence against a solver-specific exploit, not proof of real physics.
4. A splat drawn in the headset is not necessarily rendered into the MuJoCo policy's input image. That path needs an explicit adapter/check.
5. Changing pretraining data, skill search and rendering together confounds the cause of a gain. Evaluate each separately.
6. Physics scores, visual checks and human/mechanical measurements should complement each other. Wipe coverage is a proxy for one aspect of cleaning; it does not prove hygiene. Perfect cloth state belongs only in the evaluator for sensor-based claims.

The proposed revision was: one calibrated AVP take → native stereo/mask export and reader round-trip → fixed observation/evaluator contracts → equal-budget script/parameter/program search comparisons with and without skill memory → separate human-data and splat experiments. We requested the minimum next implementation PRs, acceptance criteria and evidence that would falsify this approach, without invented schedules or hardware performance.

## Carbon's follow-up and resulting refinements

Carbon accepted all six corrections and added useful challenges:

- Scope initial tests to reachable single-stance subtasks, or explicitly supply supported base repositioning. Arm/grip/crouch actions cannot establish whole-bed or whole-apartment capability.
- A single take proves serialization/capture only. Generalization requires multiple collector/room/material groups; distinct reset hashes and configuration families matter in simulation too.
- Keep evaluator code, privileged exception details and reset information outside the coding agent's readable workspace, not merely outside the action API.
- Account for simulator steps, failed rollouts, model cost and wall time, rather than comparing episode counts alone.
- Add a causality check: altering future sensor samples must not alter an earlier online observation feature. Preserve an explicit exception for future action chunks used as supervised targets.

It proposed two implementation PRs: **calibrated AVP capture plus lossless-source/v3 round-trip**, then **a sensor-isolated evaluator and controlled search harness**. We keep the optional splat-policy-camera integration as a separate experiment to preserve attribution. Native raw video can remain byte-identical; re-encoded training video needs declared tolerances and derivative hashes, not a false claim of lossless pixel round-trip.

Its falsification tests were capture alignment failure, unreachable contact mechanics even with an oracle controller, no held-out search gain under the allowed sensor/budget boundary, and evaluator false positives on adversarial partial-completion cases. These are reflected in the backlog. Simulator force/contact fields remain allowed only when the stated observation contract has an equivalent measured sensor; the proposal does not blindly ban useful real tactile sensing.

## Decisions reflected in the documentation

Adopted: preserve raw evidence; migrate through adapters; explicit masks/uncertainty; source-aware training; bounded code discovery; immutable evaluator/physics; independent skill verification; held-out room/collector/material groups; hybrid reconstruction; and separate physical authorization.

Rejected as unproven: guaranteed 4070 feasibility, promised implementation times, automatic Human-1M/robot semantic compatibility, a splat as complete interaction physics, and research-demo success rates as expected results on the R1 AIR.

The resulting work packages and falsifiable checks are in [the experiment plan](../nvidia-gear-experiments.md). The detailed capture gaps are in [the AVP pipeline audit](../avp-linen-data-plan.md). This consultation informed the design; it did not implement the planned adapters or run the experiments.
