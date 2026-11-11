# NVIDIA GEAR research: skills, data and real apartments

Researched 2026-11-11 against repository base `c380d2d`. This is a research and implementation plan, not a report of new simulation or hardware results. The [experiment backlog](nvidia-gear-experiments.md), [skill-discovery design](robot-skill-discovery.md), and [Vision Pro data audit and collection runbook](avp-linen-data-plan.md) make the recommendations actionable. [Gemini Carbon consultation](research/2026-11-11-gemini-carbon.md) records the separate design discussion.

## Recommended direction

Build a closed loop around our existing simulations: **capture human work → identify reusable operations → try programs in simulation → inspect failures → validate repairs → retain useful skills → collect corrective demonstrations → train motor policies**. Use a reconstructed apartment as the visual and spatial context, with independently calibrated interaction physics.

The biggest immediate opportunity is ASPIRE's method. Our [`autoloop.py`](../sim/household/autoloop.py) already searches task parameters, but it cannot discover a new strategy outside the controller it is tuning. Add program and recovery discovery above it. Keep learned visuomotor policies below that planner for manipulation that is difficult to script. This extends the existing [autonomy plan](autonomy-plan.md), rather than replacing it with another simulator.

| Resource | Verified availability on research date | Best use here | Important boundary |
|---|---|---|---|
| [GR00T 2](https://research.nvidia.com/labs/gear/gr00t-2/) | Research page and whitepaper link; page announces code for December | Prepare camera/state/action adapters and aligned human/robot demonstrations | No verified released GR00T 2 integration; G1 demonstrations do not establish R1 AIR compatibility |
| [ASPIRE](https://research.nvidia.com/labs/gear/aspire/) | [Code and runbooks](https://github.com/NVlabs/ASPIRE) available | Trace-driven discovery and transfer of code skills and recoveries | Its primitive API and benchmark embodiments differ from ours |
| [SimFoundry](https://research.nvidia.com/labs/gear/simfoundry/) | [Public V0](https://github.com/NVlabs/SimFoundry) supports rigid objects and articulations; some research stages remain forthcoming | Reconstruct a measured interaction area and generate meaningful scene/object variations | Not a released solution for bedroom cloth mechanics or whole-apartment reconstruction |
| [Flora](https://research.nvidia.com/labs/gear/flora/) | [Inference code](https://github.com/NVlabs/Flora) and [weights](https://huggingface.co/collections/nvidia/flora) released | Offline action segmentation, language annotation and failure triage | Research-only licence; large models and sample inference are costly |
| [Data hardware prototypes](https://research.nvidia.com/labs/gear/hardware-prototypes/) | [Designs, BOMs and software](https://github.com/NVlabs/GR00T-DataHardwarePrototypes) available | Improve contact/hand measurements if optical capture proves insufficient | Collection devices do not upgrade the AIR's actuators or control interface |
| [Human-1M Explorer](https://huggingface.co/spaces/nvidia/PhysicalAI-Human-1M-Explorer) | [100K-hour public subset](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K), schema and previews available | Find task strategies, language and hand-motion priors; align our collection format | Collection headline is 1M hours; public release is 100K. Human trajectories are not robot actions |

Availability was checked through primary project pages, repository READMEs and source files. Hugging Face pages failed in the web reader; their public raw files and API were readable. No full dataset, weights, GPU job or robot run was started. The [source ledger](research/nvidia-gear-2026-11-11-sources.json) records revisions and retrieval hashes.

## GR00T 2: prepare the interface and data now

GR00T 2 jointly predicts future video and action chunks. Its agentic examples separate task planning, manipulation and recovery; Turbo uses SONIC whole-body control on a G1. The project reports 40% zero-shot trial success across 50 target-robot-unseen tasks, rising to 95% with five demonstrations per task. These are author-reported results on their platform, not an expectation for linen handling or our robot. The page's December release announcement is the practical dependency. [Project source](https://research.nvidia.com/labs/gear/gr00t-2/)

Our preparation should be model-independent:

- Preserve synchronized head and optional wrist views, language instructions, measured state and action timing.
- Store original human trajectories, IK targets, achieved robot poses and actual robot actions separately. Keep embodiment and action normalization explicit.
- Put any future WAM behind a bounded skill interface with cancellation, timeout, observation freshness and independent outcome checks.
- Keep ACT/our existing [`policy_bc.py`](../sim/teleop/policy_bc.py) as the measurable baseline. Revisit GR00T 2 when code, weights, model terms and a supported inference/training path can be verified.

Visual steering suggests an experiment: provide an object/hem target with a camera ID, pixel coordinates, depth uncertainty, intended hand and timestamp. Re-localize before contact. Marks should express intent; IK, contact limits and collision checks still determine feasible motion. This is a proposed adaptation, not a supported GR00T 2 feature in this repo.

## ASPIRE: discover reusable robotic knowledge

ASPIRE grows a library of textual skills by inspecting detailed tool traces, repairing control programs and re-executing them. It also searches alternative programs and task sequences. Its public workflow distinguishes development, unseen-check and held-out evaluations, and verifies whether a proposed skill lets another agent reconstruct the repair. Its limitations include fixed primitives, imperfect success detection, expensive search and stale library entries. [Paper](https://arxiv.org/abs/2607.00272), [implementation](https://github.com/NVlabs/ASPIRE)

For us, reusable discoveries include opening only the upper case layer, supporting a pillow before pulling, changing grasp after a slip, stepping to restore reach, and recovering from a closed mouth. These are hypotheses to test, not validated new skills. A parameter sweep can optimize a pull distance; program search can discover that a support or regrasp must precede the pull.

Start with our existing teleop pillow tasks, expose a small perception/action API, record evidence at primitive boundaries, and permit the coding agent to change only the candidate program. Freeze physics and scoring during each campaign. Keep simulation-only capabilities and unobservable state out of the deployment-facing API. The [detailed design](robot-skill-discovery.md) defines promotion, retrieval and evaluation.

## SimFoundry: reconstruct interactive context, then vary it

The paper reconstructs interactive scenes from video and studies object, scene and task variations. It reports mean sim/real policy-performance correlation of 0.911 in its evaluation. Its stated assumptions constrain stability processing to tabletop-style layouts; inferred geometry and physical properties remain imperfect. That evidence does not validate our bed or apartment tasks. [Paper](https://arxiv.org/abs/2606.28276)

The public README lists Linux/CUDA, roughly 250 GB installation space and gated components. It documents a low-VRAM path for a 24 GiB card because default mesh generation needs roughly 29 GiB. Background automation and robot data generation/training/evaluation are listed as forthcoming. Our documented Windows 4070 12 GB host is not a verified full-pipeline target. [Release requirements](https://github.com/NVlabs/SimFoundry#requirements)

Use the idea selectively:

1. Keep the apartment shell from our existing metric scan pipeline. Reconstruct one bed-side or counter workspace first.
2. Recover separate movable assets and measured dimensions, mass, friction and articulation limits. Inspect support surfaces and collisions.
3. Keep splats for appearance, meshes/primitives for contact, and linen as separate deformable objects. Do not bake the demonstration's hands or moving linen into a static background.
4. Generate cousins that preserve the task's affordance: different bed heights, access sides, pillow sizes, basket locations, clutter and camera/lighting conditions. Reject impossible layouts and label guessed geometry.

An MJCF adapter is additional work; SimFoundry's native OmniGibson output is not a drop-in replacement for [`scene.xml`](../avp/worlds/FORMAT.md). Compare its benefit against simply measuring and editing our current scene before adopting the full stack.

## Flora: annotate and diagnose, with independent ground truth

Flora separates temporal segmentation, action captioning and reward scoring. Its paper describes a 9B segmenter and 27B caption/reward models. The public repository supplies inference examples, not training code or its industrial production serving system. Dense reward processing uses future context, so those labels belong offline. [Paper](https://arxiv.org/abs/2610.31779), [inference guide](https://github.com/NVlabs/Flora)

Use a small labelled sample of our own videos to compare it with current annotations: opening, insertion, pulling, smoothing, release, slips and failed grasps. Feed uncertain or conflicting intervals to a human. Keep the scorer separate from the program proposer and retain geometric/contact checks; a convincing image alone must not pass an episode.

The released [licence](https://github.com/NVlabs/Flora/blob/main/LICENSE) limits use to non-commercial research/evaluation. Do not silently incorporate Flora or its outputs into a commercial training/deployment pipeline; record provenance and resolve permitted use first. Its reference setup uses H100 80 GB GPUs and substantial weight storage. No 4070 fit or quoted production cost is assumed. Use a separately licensed annotator or human labels for the product path until terms are settled.

## Hardware prototypes: capture what optical tracking misses

GEAR DexUMI records 16 DoF per hand with five fingertip sensors measuring normal/shear forces; GEAR UMI is a handheld gripper; GEAR Neck provides a three-axis actively steered egocentric view. These are data-collection designs with separate hardware/software licensing, not controllers for our AIR. [Hardware overview](https://research.nvidia.com/labs/gear/hardware-prototypes/), [software and licence scope](https://github.com/NVlabs/GR00T-DataHardwarePrototypes)

Prioritize Vision Pro plus calibrated external video first. If case-layer separation or contact remains ambiguous, compare a glove/exoskeleton or robot-like handheld tool on a small aligned set. A gripper makes demonstrations closer to a gripper robot, but may remove the human finger strategy needed for a five-finger hand. Measure the target embodiment's benefit before buying or building. Defer an active neck until camera viewpoint is a measured bottleneck; the AIR has no actuated head.

## Human-1M: use broad experience without losing physical meaning

The public subset couples egocentric video, timed task/subtask language, camera/head poses and hand tracking in a LeRobot v3-based layout. Its schema specifies calibration, source/scene/collector identifiers, tracking masks and confidence. The explorer clusters tasks using motion/contact/affordance/goal structure as well as language. [Dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/blob/main/README.md), [field reference](https://huggingface.co/spaces/nvidia/PhysicalAI-Human-1M-Explorer/blob/main/SCHEMA.md), [explorer source](https://huggingface.co/spaces/nvidia/PhysicalAI-Human-1M-Explorer/blob/main/README.md)

Search for pillowcase changes, duvet insertion, fitted sheets, folding, cloth opening, wiping, waste collection and basket placement. Match by contact mechanics and success conditions, not just an object name. The checked preview gallery contains sewing and other textile work, but this research did not verify a downloadable bed-linen cohort or its suitability. Record actual episode IDs and review footage before claiming coverage.

Use these examples as strategy/retrieval priors first. A later co-training experiment must compare local robot/sim data alone against the same data plus a rights-cleared human subset. Track joint mappings, masks, embodiment, source weights and held-out collectors/scenes. Broad knowledge is most useful when it helps select a technique and recognize failure; motor transfer still requires embodiment alignment and contact evidence.

## What changes simulation capability

| Capability | Existing foundation | Proposed improvement | Evidence needed |
|---|---|---|---|
| New strategies and recovery | Parameter search and scripted controllers | ASPIRE-style bounded program search and skill memory | Better fixed-budget held-out task completion, including library ablation |
| Real apartment context | Scan-to-splat plus separate world physics | Calibrated hybrid scene with independently movable objects | Metric and visual registration, valid collisions, no duplicate static objects |
| Cloth interaction | MuJoCo linen tasks; secondary Isaac experiments | Fit materials/grips to measured pulls, slips and drapes | Held-out force/travel/deformation comparison; no helper-driven success claims |
| Better demonstrations | AVP tracking and external video recorder | Stereo/calibration ingest, masks and open format adapters | Fresh headset capture and loader round-trip, not synthetic capture tests alone |
| Transferable policies | Behaviour cloning and retargeting | Source-aware human + robot/sim co-training | Gains over robot/sim-only control on unseen rooms and linen |
| Whole-apartment work | Navigation and chores/world tooling | Compose verified local skills with reset and recovery | End-to-end completion, retained object constraints and intervention counts |

First prove one pillowcase cycle in one measured bedroom. Expand to duvet/sheet and then apartment cleaning. A robot replaying a person's joints, a successful game score and a successful physical linen change are three different milestones.
