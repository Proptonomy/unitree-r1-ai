# Skill discovery for our household robots

Design proposal, 2026-11-11. Companion to the [GEAR research](nvidia-gear-research.md) and [experiment plan](nvidia-gear-experiments.md). No discovery harness or newly validated robotic skill is claimed by this document.

## What to borrow from ASPIRE

Use the cycle **observe → propose a program → execute bounded primitives → inspect traces → repair → evaluate → distil a reusable skill**. Textual procedural memory, executable controller code and learned motor weights are different artifacts. Keep them linked, versioned and separately evaluable.

ASPIRE's [paper](https://arxiv.org/abs/2607.00272), [iterative-debugging workflow](https://github.com/NVlabs/ASPIRE/blob/main/.claude/skills/iterative-debugging/SKILL.md) and [LIBERO runbook](https://github.com/NVlabs/ASPIRE/blob/main/docs/libero-pro.md) provide concrete patterns. Its public runbook warns that different numeric seeds can select repeated saved states; evaluate actual distinct layouts. We should adapt the method to our linen tasks before importing its full perception/planning stack.

## Start from the code we have

| Existing path | Current responsibility | Discovery extension |
|---|---|---|
| [`sim/household/autoloop.py`](../sim/household/autoloop.py) | Explore/mutate task parameters and rank completed runs | Retain as parameter baseline and local optimizer inside a candidate strategy |
| [`sim/household/trials.py`](../sim/household/trials.py) | Short trials of pieces of larger tasks | Use for cheap mechanics probes; separately evaluate the full task |
| [`sim/household/judge.py`](../sim/household/judge.py) | Measured checks and visual verdict | Freeze checks; add temporal evidence and calibrated uncertainty without letting the agent edit the judge |
| [`sim/teleop/scene.py`](../sim/teleop/scene.py) | Task resets, seeded variation, reach/grip/contact rules and task scoring | Put a public observation/action boundary around it; reserve full state for evaluator |
| [`sim/teleop/bot.py`](../sim/teleop/bot.py) | Scripted demonstration/controller | Baseline; source of initial primitive compositions, not the only allowed strategy |
| [`sim/teleop/demo_rec.py`](../sim/teleop/demo_rec.py) | Record policy demonstrations | Associate each rollout with strategy and skill versions, observation contract and action lineage |
| [`sim/teleop/policy_bc.py`](../sim/teleop/policy_bc.py) | Learned action chunks from successful demos | Learn difficult local motor behaviour from verified execution and corrective demos |
| [`src/r1ai/tasks.py`](../src/r1ai/tasks.py) | Bridge task planning/execution | Future consumer of compatible promoted skills; never import candidate sim code into the live bridge |

The teleop and household task implementations have different observations, scoring and hand abstractions. Pick one task API for the pilot; do not combine their pass rates as one benchmark.

## Define the agent's boundary before search

The first pilot should expose only camera observations, calibrated depth where supported, robot state, tracked/estimated affordances, measured or explicitly simulated grip telemetry, and bounded actions. Examples of proposed primitives:

| Primitive | Contract |
|---|---|
| `observe(view, region)` | Return frame timestamp, camera calibration, sensor masks and source; no hidden score or cloth vertex identities |
| `locate(target)` | Return pose/region with uncertainty and observation evidence; permit `unknown` |
| `move_hand(side, target, duration)` | Reach/collision/speed validation; return achieved pose and refusal reason |
| `grasp(side, target, mode)` | Target affordance and supported grip mode; return observed grip/contact evidence |
| `release(side)` | Release with resulting observation; no invented object placement |
| `step_base(delta)` | Capped motion, supported embodiment only, collision and balance checks |
| `wait(duration)` / `stop()` | Bounded wait and immediate cancellation semantics |

The names above are a design, not existing endpoints. A `target` must be grounded from allowed observations. Avoid a hidden primitive such as `open_case_perfectly()` that solves the experiment's hard part for the agent. If a primitive cannot separate layers, discover that limitation and request motor-policy/data work rather than pretending program search can solve it.

Keep two observation contracts: **research oracle** for mechanics diagnosis, and **deployable sensors** for transfer claims. A simulated grip-kind label, cloth coverage or perfect object pose is oracle information unless a real sensor/estimator supplies it. Log sensor availability and estimation error; report results for each contract separately.

## Trace every primitive boundary

Each run should retain:

- Task, scene/world/linen hashes, reset state, seed, reset family, embodiment, physics/grip version, candidate code hash and parent strategy IDs.
- Allowed observation schema and camera IDs; before/after frames and timestamps; selected targets, confidence and evidence crops.
- Requested and achieved action, reach/collision checks, contact or slip, peak loads, duration, timeout and cancellation/refusal events.
- Success predicates and failure code from a separate evaluator; visual judge model/version and human adjudication where available.
- Model/provider/version, prompts or reproducible prompt hashes, token cost, wall time, physics time and the full failure/recovery history.

Store full videos once and reference intervals. Preserve failed attempts. An agent should inspect the first meaningful divergence, not receive only a final score or thousands of unstructured frames.

Useful failure classes: wrong target; missed opening; both layers grasped; no grasp; grip slip; unreachable pose; lost tracking; occluded evidence; excessive force; pillow leaves bed; case incomplete; collision; timeout; invalid reset. Distinguish perception, planning, control and simulator defects so the search does not compensate for broken physics.

## Search programs as well as parameters

Use a bounded campaign with fixed tasks, observations, mechanics and evaluation budget:

1. Record the frozen scripted and parameter-search baselines.
2. Give the proposer initial observations and relevant existing skills. Generate a small number of distinct strategies.
3. Execute on development layouts. Inspect failed primitives and identify a repair hypothesis.
4. Change candidate code or its parameters only. Run the same development cases for each version.
5. On a validation partition, select the strategy and retrieval policy. Freeze code, skill library, sensor contract and thresholds.
6. Evaluate once on held-out worlds/linen/reset families. Report all outcomes and interventions.
7. Distil reusable lessons only from reproducible evidence, then verify the lesson independently before promoting it.

Cap candidate count, model spend, simulated seconds and per-attempt time. Stop search on infrastructure errors; do not count a missing renderer or corrupt reset as a control failure. Failed resets and retries remain in the accounting. Do not enlarge the allowed API, change cloth friction or weaken success thresholds to rescue a candidate mid-campaign.

## What a skill record should contain

A versioned record, proposed example:

```yaml
id: support_pillow_before_drawing_case
status: proposed
embodiments: [g1_sim]
task_family: pillowcase_on
requires: [observable_case_mouth, two_supported_hands]
preconditions:
  - pillow is supported and reachable
  - case opening is visible or localized with bounded uncertainty
procedure:
  - support the pillow before drawing the case
  - use a short pull, then observe progress and grip
recovery:
  - if progress stalls, stop the pull and inspect mouth and grip
completion: case coverage and both end conditions pass; pillow remains supported
evidence: []
limits: [not physically validated, no claimed numeric operating envelope]
```

This is an unvalidated hypothesis, not a new working skill. A promoted record additionally needs source and licence, trace/code references, supported parameter/force envelope, failure cases, development and held-out results, verified compatibility and superseded versions. Avoid fixed scene coordinates; store relative geometry and perception requirements. Link text guidance to executable implementations without requiring a single hard-coded trajectory.

Verification should attempt to reconstruct the repair from the skill description without the proposer's code. Measure whether it helps a different initialization or related task. Reject entries that merely repeat the task, describe an unsupported capability, omit a critical parameter, or rely on undocumented helper state.

## Retrieval and curriculum

Retrieve by goal, material, contact mode, manipulation phase, embodiment, available sensors and failure signature. A language embedding is useful for candidate retrieval; capability filters and evidence determine applicability. Keep library version fixed during final evaluation. Retire entries invalidated by new physics, new grippers or contradictory evidence.

Prioritize skills that unblock many tasks: localize cloth opening, pinch one layer, support an object, detect slip, regrasp, restore reach, verify coverage and place discarded linen in a basket. Then compose pillow off/on/swap, duvet and sheet tasks. Schedule new tasks partly to fill gaps and partly to check transfer/backward compatibility.

ASPIRE-style textual memory and policy learning reinforce each other: programs generate and diagnose demonstrations; motor policies execute local contact behaviours; failure traces identify which demonstrations to collect next. Do not require a frontier coding model in a high-frequency motor loop.

## Prevent convenient but misleading success

- Keep the evaluator and physics immutable to the candidate. No access to `score()`, full cloth vertices or reset metadata through the observation API used for transfer claims.
- Audit attachments, welds, collision exclusions, fixed bases and semantic grip modes in each scene. Force-limited helpers can be useful abstractions, but their success is not proof of a real finger grasp or balance.
- Verify full completion after release and settling: case coverage plus both ends, pillow on bed, old case in laundry, no damaged/implausibly stretched cloth. Stage success alone is insufficient.
- Freeze the split by real collection unit and actual physical configuration, not adjacent video frames or numeric seed alone. Keep split provenance in the run manifest.
- Separate offline labels from online observations. Future frames, final reward and subtask hindsight cannot enter the policy's input at an earlier instant.
- Run code in an isolated execution environment with bounded resources and no credentials, network access, private mounts or hardware routes. A Python tool allowlist alone is not a security boundary. Keep evaluator source/reset data inaccessible to the coding agent as well as the runtime, and sanitize privileged details from exceptions. The model proposer can use an API broker outside that environment.

For physical operation, all existing bridge, STOP, duration, freshness and hardware-authorization rules remain mandatory. Discovery agents remain simulation-only. A promoted simulation skill requires separate calibration and supervised real-world validation; it never gains permission to drive hardware merely by passing a benchmark.

## Demonstrate useful learning

Compare equal-budget **script**, **parameter search**, **program search without memory**, **program search with memory**, and eventually **program + learned motor policy**. Report task success and confidence intervals, recovery rate, interventions, time, calls/cost, force/collision violations and failure classes. Count the cost of creating the library separately from its reuse cost.

The decisive result is a frozen skill library improving previously unseen tasks/layouts at lower total adaptation cost. More generated skills, higher training scores or attractive replay footage do not establish that result.
