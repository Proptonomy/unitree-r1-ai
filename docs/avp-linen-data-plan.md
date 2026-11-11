# Vision Pro → reusable linen data → an interactive apartment

Research and pipeline audit, 2026-11-11, base `c380d2d`. This extends [Vision Pro setup](vision-pro.md), [`avp/README.md`](../avp/README.md) and the [GEAR research](nvidia-gear-research.md). Proposed requirements below are not implemented or headset-validated by this documentation change.

## Can the headset accelerate proof?

Yes: capture what a skilled person sees and how their hands move, use the same room for simulation, and collect corrections where the simulated robot fails. This can reduce manual annotation and concentrate collection on difficult contacts. It does not make a human replay into a robot policy or establish physical task success.

Apple's [EgoDex project](https://github.com/apple-aiml-research/ml-egodex) demonstrates Vision Pro-based paired video and 3D pose collection at scale. [Apple's enterprise API presentation](https://developer.apple.com/videos/play/wwdc2025/223/) confirms access to left/right main cameras for stereo processing. Raw camera access remains entitlement/licence dependent; hand tracking and a rendered headset view are different signals. Verify access on our actual device before planning stereo collection. Do not treat a spatial movie or screen recording as a calibrated robotics dataset.

Best architecture: **one immutable capture, multiple versioned derivatives**. Keep raw human signals, canonical hand/camera tracks, reconstructed world, retargeted robot demonstrations, model annotations and learned-policy datasets connected by stable IDs and hashes. That lets future open models use the original evidence without another capture campaign.

## Current pipeline audit

Evidence here is static source inspection; earlier measured results in linked documents retain their original scope and dates.

| Area | Implemented foundation | Gap / required next step |
|---|---|---|
| Raw hands/head | [`Wire.swift`](../avp/app/AVPCapture/Wire.swift), [`Tracker.swift`](../avp/app/AVPCapture/Tracker.swift), [`wire.py`](../avp/mac/wire.py): source IDs, sequence/timestamp, 27 hand joints, per-joint tracked bitmask | Preserve complete raw joints/masks in portable exports; document mapping to 21-joint conventions |
| Lossless copy | [`TakeRecorder.swift`](../avp/app/AVPCapture/TakeRecorder.swift): device-local length-prefixed packets; [`merge_takes.py`](../avp/mac/merge_takes.py) imports original takes | Add immutable manifests, file hashes, capture/software/calibration versions and explicit derivative lineage |
| Stereo recording | [`VideoRecorder.swift`](../avp/app/AVPCapture/VideoRecorder.swift): left/right HEVC files, frame timestamps, intrinsics and extrinsics | Code says not run on headset. Record actual format, rectification/distortion, dropped frames and pair IDs; validate frame/pose alignment |
| External cameras | [`demo_recorder`](../tools/demo_recorder/README.md) records device-local video, tracks and clock sync | Ping alignment plus clap is not calibrated stereo; measure clock drift, camera extrinsics, video start lag and rolling-shutter effects |
| Capture QC | [`take_report.py`](../avp/mac/take_report.py) checks tracking and sync; source filters exclude synthetic input from AVP export | Add multi-camera frame/decode/calibration checks and task-specific visibility/contact QC; retain failed takes with reasons |
| Human export | [`avp/mac/export_lerobot.py`](../avp/mac/export_lerobot.py): v2.1, human body-relative state, G1 IK actions, optional external videos | `--videos` discovers recorder camera JSON; does not ingest native `cam_left/right.mov` plus `*.frames.jsonl` calibration. Add that adapter explicitly |
| Hand validity | Raw 27-joint bitmask; AVP exporter has hand-level `seen`, holds stale values when hidden | Derived feature set omits full raw joint validity. Carry joint/hand masks and age through training; never learn stale poses as new evidence |
| Sim export | [`sim/teleop/export_lerobot.py`](../sim/teleop/export_lerobot.py): v2.1, action/state/cloth; excludes test and old-grip episodes by default | State includes success/coverage and privileged cloth features. Define policy feature allowlists; retain these fields only for evaluation/diagnosis where unobservable |
| Learned baseline | [`policy_bc.py`](../sim/teleop/policy_bc.py): image/state → action chunks | A training split and loader compatibility do not establish sensor parity; audit each used feature against the intended robot |
| World reconstruction | [`prep_scan.py`](../avp/splats/prep_scan.py), [`finish_splat.py`](../avp/splats/finish_splat.py), [`worlds/FORMAT.md`](../avp/worlds/FORMAT.md): map-frame appearance plus separate physics | AVP video→calibrated reconstruction/world registration is additional work. Existing scan conversion expects Polycam-style camera/point inputs |

Conclusion: the pipeline has good capture and provenance foundations, but **is not yet a verified end-to-end Human-1M-compatible stereo collection pipeline**. Documenting the target does not complete migration. Prioritize lossless stereo/calibration ingest, masks and a real loader round-trip before collecting at scale.

## Collection protocol: one bedroom first

### 1. Capture a static room independently

Take a slow, overlapping scan of the room with no person or moving linen in view. Include the floor, bed edges, both working sides, basket, doors and approach paths. Capture robot-height and low viewpoints, not only the wearer's eye height. Use a metric reference and fixed markers visible from several views. Record bed, mattress, pillow, case and duvet dimensions separately.

Build the static Gaussian splat and independent collision shell in one measured world frame. Record `T_world_from_capture`, marker poses, floor/gravity alignment and calibration uncertainty. Hold out a separate scan path/view set to check appearance and geometry. A renderer that looks convincing from the scan trajectory may fail at a robot's lower camera height.

### 2. Calibrate the recording rig

- Verify the headset's entitlement and actual left/right frame production. Store native images/video and per-frame source timestamps before resampling.
- Retain each camera's intrinsics, resolution, projection/distortion model, rectification state, exposure timing and transform direction. Left/right view labels must be physical labels, not inferred from file order.
- Record head/world pose at image exposure time by time-aligned interpolation and explicit tracking validity. Record clock domain and any interpolation/extrapolation used.
- For external side/wrist cameras, estimate offset and drift against the headset; measure residual alignment on visible motion or a shared sync target. A clap alone does not establish persistent millisecond accuracy.
- Check hand reprojection on visible fingertips in both views and known marker positions. Preserve relocalization events as new world-frame segments or explicitly estimated transforms; never join a coordinate jump silently.

Proposed pilot targets, not external standards or measured results: p95 left/right pairing error ≤5 ms; p95 video/hand alignment residual ≤15 ms; median visible-fingertip reprojection error ≤5 pixels at the evaluation resolution; independently measured scale error ≤2%; bed-edge registration error ≤2 cm. Report distributions and failures. If the device or rig cannot meet a target, adjust the task/error budget explicitly instead of relabelling a failed take as calibrated.

### 3. Record natural task episodes and useful failures

Start with pillowcase off, opening a flat clean case, pillow insertion, complete swap and old-case placement. Then duvet removal/insertion, fitted sheet removal/tucking, wiping a counter and collecting rubbish. Do not call a full linen change proved by a partial pillow insertion.

Record normal speed and preserve idle/recovery intervals in raw data. Capture both successful and failed attempts, including slips, both-layer grasps and failed openings. The wearer says or selects the task and outcome; add timed instructions afterwards. Keep a side view because hands and objects become occluded inside a case; tracking loss is an annotation, not permission to invent fingers.

For the first pilot, target roughly 30 complete human swaps across at least three collectors, three room/bed configurations and two linen/pillow types. Use a balanced subset rather than demanding every combination initially. It is enough to expose pipeline and strategy problems, not enough to claim broad generalization. Hold out entire collector/room groups, and increase diversity before episode count. Record contacts that matter: which layer, mouth open/closed, support hand, insertion, pull, slip, regrasp and release.

Keep consent, rights, source IDs and access policy with the dataset. Property scans can contain restricted information: follow [`worlds/FORMAT.md`](../avp/worlds/FORMAT.md), including its local-only handling of worlds derived from restricted plans. Raw private captures and generated worlds do not belong in git, public model hubs, unrelated drives or remote GPU hosts without an allowed data route. Public schemas/code can be shared independently.

### 4. Measure the mechanics separately

Stereo and hand pose do not measure fingertip force, cloth layer contact, mass, friction or stiffness. Add simple controlled pull/slip/drape experiments with known distances and, where feasible, a force gauge. Measure cloth opening, pillow compression and slip thresholds. Use external cameras and material measurements to calibrate simulation; do not infer every parameter from attractive video.

Try wearable/handheld instrumentation only when it resolves a measured ambiguity. Label inferred contact and grip confidence as estimates. Compare bare-hand demonstrations with robot-like gripper demonstrations if the target robot cannot reproduce the human grasp.

## Open format and semantic compatibility

Use [LeRobot v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) as the main training interchange target and retain adapters for consumers expecting v2.1 or model-specific formats. V3 uses metadata to map episodes into shared Parquet/video files; changing a version string does not migrate a dataset. Pin the writer/reader version and use the upstream API or converter where compatible. Keep extra calibration/annotation/provenance tables alongside the standard format with a documented schema.

Use [Human-1M's field reference](https://huggingface.co/spaces/nvidia/PhysicalAI-Human-1M-Explorer/blob/main/SCHEMA.md) as a mapping reference, not a claim of automatic interoperability. Preserve:

| Group | Required meaning |
|---|---|
| Identity | Globally unique episode/take ID; anonymized collector, rig, scene and object/material IDs; capture source and actual/synthetic status |
| Timing | Original per-stream timestamps, monotonic clock domain, sync estimate/drift/residual, video PTS, dropped frames, export sampling policy |
| Images | Named left/right head views and optional wrist/side views; exact calibration, exposure/rectification and video intervals |
| Human state | Raw 27 ARKit joints plus names/masks; explicit 21-joint mapped derivative; head/camera pose; transform and quaternion conventions |
| Task language | Overall goal; contiguous timed, hand-specific actions; source/model/human review; actual failures and recoveries |
| Robot derivative | Robot model/hand version, joint order/units/limits; requested and achieved pose, IK error, contact, policy action timing and normalization |
| Outcome | Overall and stage outcomes, evaluator version, confidence/unknown, intervention/reset history and human review |
| Provenance | Raw and derivative file hashes; source/code/model versions; calibration revision; licence/consent/access; parent episode and retargeting version |

Store metres and seconds; label axes, handedness, transform direction and quaternion order everywhere they change. ARKit/world, camera optical, body-relative, robot base, MuJoCo and RealityKit frames differ. Keep original metric trajectories in addition to any shoulder-relative normalization. A normalization useful for robot imitation can destroy the room location needed for reconstruction if it is the only retained copy.

Human motion belongs in human observations/trajectory fields. G1 joint commands generated by IK are a labelled derivative, not measured human ground truth or real robot demonstrations. A physical robot dataset needs its actual observed state and actual command semantics. Do not concatenate these action spaces because the vectors have compatible lengths.

Mask missing joints in loss computation and in data selection. Save validity/age separately from numeric values. If an API supplies only tracked/not-tracked, do not manufacture a calibrated confidence score. Keep torso/shoulder estimates separate from observed head/hand tracks. Preserve original timing when an inference system uses prediction; collect non-predicted or explicitly timestamped predicted poses for learning.

## Using broad open knowledge

1. Index external task/subtask language and verified contact patterns, with source and rights. Retrieve by mechanics/affordance as well as text.
2. Map human tracks into a canonical named skeleton without discarding source-specific joints or masks. Validate mapping visually and numerically.
3. Retarget only feasible segments to the intended embodiment. Save limits, IK residuals and achieved execution; filter based on measured failure rather than smooth-looking trajectories.
4. Create aligned local pairs: human capture and simulated robot teleoperation for the same task/state. Later add supervised physical robot pairs where the platform supports them.
5. Compare policy training with local sim/robot data alone against the same data plus rights-cleared human data. Use separate source sampling/normalization; report the human-data delta.

Human-1M's card declares CC BY 4.0. EgoDex's data terms and Flora's research-only terms differ; open access does not give uniform commercial rights. Keep licence and attribution attached to every derived artifact and training manifest. Future GR00T 2 terms must be checked at release. Avoid claiming access to all world knowledge: formats and adapters enable reuse, while coverage, physical semantics and permitted use still need checking.

## A Gaussian splat plus physics, in the same real space

```text
static room scan ─→ calibrated cameras/points ─→ static 3DGS appearance
              └─→ measured collision shell / articulated furniture
task captures ─→ human tracks + timed actions ─→ retarget / learn / discover
linen measurements ─→ deformable cloth + pillow/material parameters
                     ↓
shared metric world + robot dynamics + task evaluator
                     ↓
robot-view observations → policy → physics → updated observations
```

The existing [world package](../avp/worlds/FORMAT.md) already separates `splat.spz`, `scene.xml`, robot-specific physics and tasks. Build on that separation. The [scan converter](../avp/splats/prep_scan.py) already preserves a measured map frame; add an AVP source adapter instead of another incompatible world format. [Splatfacto's documentation](https://docs.nerf.studio/nerfology/methods/splat.html) explains the visual representation; a radiance field alone does not supply the cloth/contact model.

Mask the person and all objects to be simulated independently out of the static splat. Otherwise a pillow moved by physics still appears in its old position. Render dynamic robot/rigid/cloth geometry with correct camera poses and occlusion against the static scene. Verify that the robot's training images actually include the splat: a RealityKit headset overlay does not automatically appear in a MuJoCo offscreen camera. Either add a registered compositing/rendering path with valid depth or use calibrated mesh/textures for policy cameras initially. Do not claim the splat improved policy training until this image path is tested.

Treat cleaning evidence precisely: moving crumbs out of a region can prove a simulated removal task; traversing a sponge over a surface is a coverage proxy. Neither proves real cleanliness or hygiene. Define soil removal/transfer measurements and evaluate unseen surfaces for the physical task.

## Acceptance before scaling collection

- One real take produces decodable stereo/side views, raw tracks, calibration, timed labels and a machine-readable quality/provenance report. Native stereo must survive export.
- A pinned upstream LeRobot loader reads the new dataset and sample clips/rows align after reload. Verify masks, episode boundaries, action timing, transforms and language intervals, including failure/occlusion cases.
- Test causality by truncating or changing future sensor samples and confirming earlier online observation features stay unchanged. Future action chunks are supervised targets, not observation inputs. Preserve raw file hashes; declare tolerances and derivative hashes for video re-encoding/resampling.
- Retargeting is reproducible from raw data; held-out capture replays respect target limits and contact constraints. Report achieved errors, not only IK targets.
- A room package has independent metric checks, working collisions, movable assets and calibrated linen; robot camera rendering agrees with held-out real viewpoints.
- Policies are evaluated without oracle/future features on unseen room/collector/linen groups. Split all derivatives of one capture/world together; freeze training normalization/statistics.
- Simulation completion, transfer to a second room, and supervised physical completion are reported separately. No fresh headset/hardware test was performed in this research task.
