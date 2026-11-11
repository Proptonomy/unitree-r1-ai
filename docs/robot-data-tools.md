# Capture integrity and bounded simulation skills

Implemented from the [GEAR recommendations](nvidia-gear-research.md). These tools run offline and never connect to the robot bridge. The headset was unavailable during implementation; native recording on the device and physical calibration remain separate checks.

## A separate dataset environment

The dataset writer uses the official LeRobot 0.7.0 API and PyAV 15.1.0. Keep their dependencies separate from the bridge and existing simulator:

```bash
uv venv --python 3.12 .venv-data
uv pip install --python .venv-data/bin/python -r avp/requirements-dataset.txt
```

Set `CAPTURE_TAKE` to the private local directory containing a take. Set `DATASET_OUT` to a **new** private local output directory. Follow the access restrictions in [the world format](../avp/worlds/FORMAT.md); these tools do not authorize uploading captured property data.

## Preflight before collecting more

```bash
.venv-data/bin/python avp/mac/capture_check.py "$CAPTURE_TAKE" --decode-video --json
```

It checks raw packet completeness, native left/right files and per-frame calibration, monotonic timestamps, tracking QC, stereo pairing, frame age, decoded frame count and video PTS alignment. Missing geometry evidence remains explicitly unmeasured. Old recorder files without rectification metadata produce a warning; do not infer a stereo geometry convention from that warning.

Default native files are `tracks.avp` (preferred over the live `avp.tracks.avp` copy), `meta.json`, `cam_left.mov`, `cam_right.mov` and matching `cam_left.frames.jsonl` / `cam_right.frames.jsonl`. `avp.sync.jsonl` is retained when present; native camera and hand timing uses the shared device clock, not a guessed Mac clock offset.

## Portable human observations

```bash
.venv-data/bin/python avp/mac/export_v3.py "$CAPTURE_TAKE" --out "$DATASET_OUT" --archive-raw
```

The writer creates and finalizes a real v3 dataset in a staging directory and publishes it only after all selected takes complete. It refuses an existing output, duplicate source tracks, malformed/truncated data, synthetic sources, missing stereo or excessive timing skew. Failed real takes require `--include-failed`; non-ARKit sources require an explicit `--allow-source`. `--tracks-only` is an explicit camera-free export, never a silent fallback.

Preserved features include the full 27-joint ARKit skeleton, a named 21-joint derivative, per-joint validity masks, hand/head sample age, head pose, stereo frames, original source indices/timestamps, exposure timestamps and per-frame intrinsics/extrinsics. Sampling uses only observations at or before the output's device time; occlusion never becomes an invented valid joint. Invalid nonfinite numeric fills are masked and the originals remain in raw storage.

`meta/capture_manifest.json` records dependency versions, original hashes, source metadata, QC and timing envelopes. `--archive-raw` copies and verifies byte-identical originals under `raw/<episode_id>/`. Training video is re-encoded; the manifest distinguishes it from raw capture. Outcome/task-review metadata is offline provenance, not a policy observation.

This is an **observation-only human dataset**. It contains no fabricated robot actions. All human joints remain in ARKit world coordinates with xyzw quaternions; camera extrinsics retain the source's column-major convention. The 21-joint mapping is not automatic Human-1M camera-frame compatibility. Rig/world registration and robot retargeting must be explicit, versioned derivatives with separate achieved-state evidence. The existing v2.1 retargeted exporter remains available for its existing consumers.

## Bounded skill trials

The new [`skill_program.py`](../sim/teleop/skill_program.py) accepts a small declarative JSON language: `move`, `grip`, `release` and `wait`. It validates operation count, finite deltas, displacement, physics-tick and wall-time budgets. It never evaluates Python, imports candidate plugins or routes to hardware. A JSON program receives only filtered simulated wrist poses and commanded grip, not the evaluator state; these observations are not a validated physical sensor system.

The operator's result files contain the seed and geometric scores. This is a restricted data-language interpreter, not a general security sandbox for a coding agent with filesystem access. Do not give an autonomous proposer access to private evaluator/reset files or accept generated Python in this runner.

Wall-time checks occur between ticks; they cannot interrupt a hung native physics call. Use an independently isolated worker/watchdog before a large autonomous search campaign. Failed trials are explicitly marked, and a geometric score is not accepted as verified mechanical success after execution or release failure.

Using the existing simulator environment and cached public robot assets:

```bash
sim/household/.venv/bin/python sim/teleop/run_skill.py \
  sim/teleop/skills/regrasp_probe.json --task case_on_started --seed 7 \
  --out "$SKILL_TRIAL_OUT" --max-ticks 90 --settle-ticks 15
```

`SKILL_TRIAL_OUT` must be new. The example is deliberately labelled an unvalidated primitive probe. It is not a discovered pillowcase controller. Every run saves the candidate, before/requested/achieved primitive trace, actual reset fingerprint, physics source hashes, budgets and a separate after-release/settling task score. Runtime failures retain partial traces and sanitized error classes. The evaluator's geometric cloth state never becomes a program observation.

`verify_partitions()` checks development/validation/held-out assignments against actual reset hashes and explicit independent group IDs; different numeric seeds alone do not pass. This is a foundation for [skill discovery](robot-skill-discovery.md), not a completed evolutionary search or verified transferable skill library. The next capability is perception-grounded targets and independently verified recovery skills, compared at fixed cost against the current controllers.

## Validation boundary

Focused tests exercise causal future-sample invariance, occlusion masks, corrupt calibration/timestamps, truncated packets, synthetic/duplicate rejection, failed-export cleanup, byte-identical raw archival, and an actual write/read round-trip through the official LeRobot reader including stereo decoding. Primitive tests cover budget cancellation, traces, rejection of arbitrary code/unknown fields and partition leakage. A local MuJoCo probe separately checks the simulator adapter.

These checks do not establish on-headset camera operation, physical reprojection accuracy, improved task success, real finger grasping or sim-to-real transfer. Use the [capture acceptance gates](avp-linen-data-plan.md) before scaling collection.

## Learned-policy data integrity

The existing `sim/teleop/policy_bc.py train` now splits **whole independent episode groups before constructing frame samples**, and calculates normalization on training episodes only. By default, shared take/collector/scene/parent IDs and identical reset/world configurations join transitively, so related data cannot leak into validation. Skill-labelled demonstrations are cut into contiguous runs; an action chunk cannot jump between distant occurrences of a phase. Fewer than two independent groups fails with an actionable collection message.

The default `--observation-profile proprioceptive` selects named wrist pose, commanded grip, stance and torso features. The semantic held-object category and simulated force/reach fields require explicit `--observation-profile oracle`. Neither option establishes a physical sensing implementation. `--group-by reset` is an explicit simulation-only alternative to the conservative `all` grouping; report the chosen grouping with any result. `--validation-fraction` and `--split-seed` control a reproducible partition.

Checkpoints retain the feature order, input projection, normalization scope and split provenance; inference applies the same projection and does not download pretrained weights merely to load a checkpoint. Named wrist indices also fix the old right-wrist offset: the current recorder's right wrist starts at column 17, whereas the old code used 18 and could subtract position from quaternion data. Legacy checkpoints use the old transformation, with a research/oracle warning, to avoid silently changing their learned inputs. Retrain to obtain the corrected contract and grouped validation.

## Implementation collaboration

The [earlier Carbon consultation](research/2026-11-11-gemini-carbon.md) informed these changes. Live OpenCode `gemini-4-carbon` implementation/review was attempted again: the coding session failed on credentials, the alternate provider rejected its key, and a later read-only review timed out. These attempts produced no code or clean review verdict. The coordinating agent implemented and self-reviewed this batch, with focused executable validation. Pairing can resume when that provider path is working; no successful external review is claimed.
