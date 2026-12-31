# Autonomy plan: from a scripted bot to a robot that changes bed linen on its own

2026-11-11 extension: [ASPIRE-style skill discovery](robot-skill-discovery.md), [Vision Pro data and real-room simulation](avp-linen-data-plan.md),
and [separate experiments for program search, human-data transfer and Gaussian splats](nvidia-gear-experiments.md).
These are proposed next steps, not new completed milestones.

2026-12-31: walking to another room by itself on the real R1 AIR is a separate, smaller thing: [what we learned](autonomy-learnings.md), [code](../tools/autonomy/README.md).

Mathias, 2026-11-05: the goal is not a hand-written sequence of moves. Given the task "change bed linen", the robot
walks to the bed, finds the pillows wherever they are, and plans and controls its arms and body itself: it plans its
motions, acts, and keeps evaluating and re-planning from its cameras, hand telemetry and other senses. We simulate
that on the 4070 PC, starting with one pillow and its case, then the whole bed.

## Where we are (honest)

`sim/teleop/bot.py` is a **scripted controller**: a fixed sequence of steps written by hand (lift the closed end 10 cm
at a time, shake, drop, step, pinch the top layer, push, re-grip). It reacts to sensing (the grip detector, the
measured opening, the pillow's depth, grip force, reach), but every rule is ours. Nothing learns, and no model decides.
The AI so far is offline: pose models and Claude labelled the user's own videos (docs/human-demos.md), and Claude
wrote and tuned the script. Its results in random rooms with realistic hands: the gravity take-off 21/24, the whole
swap 6/24 (docs/teleop-trials/night-20261104.md). Each new realism (random rooms, colliding hands, a fluffy pillow)
needed new hand-written rules, which is why it stays brittle.

The script is still useful, but not as the product: it becomes the **demonstrator** that generates training data, and
its stages become the first skills a planner can call.

## How real robot autonomy is built (2025-2026)

The systems that now fold laundry and work in unseen homes share one shape: a slow reasoning layer over a fast
learned motor layer.

- **System 2, the planner (~1-10 Hz):** a vision-language model looks at the camera images and the task, breaks the
  task into steps, checks from the images whether a step worked, and re-plans when it did not. Physical Intelligence's
  [Hi Robot](https://physicalintelligence.company/research/hirobot) ([paper](https://arxiv.org/pdf/2502.19417)) puts a
  VLM over its π0 policy; NVIDIA's GR00T N1 and Figure's Helix name the same two layers
  ([overview](https://survey-humanoid-revolution.pages.dev/en/ch09), [LeVERB for humanoid whole-body
  control](https://arxiv.org/html/2506.13751v2)).
- **System 1, the visuomotor policy (~30-100 Hz):** a learned network maps camera images, joint states and hand
  sensing to short chunks of motion. π0 and π0.5 do cloth folding this way; Figure's Helix learned laundry folding
  with the same architecture and only a new dataset ([Figure](https://www.figure.ai/news/helix-learns-to-fold-laundry)).
  Deformable-object models are trained on thousands of hours of demonstrations and then corrected on their own
  failures, DAgger-style ([DeMaVLA](https://arxiv.org/abs/2605.31286)); tactile sensing for cloth is still open
  ([review](https://arxiv.org/pdf/2607.06706)).
- **System 0, the body controller (~1 kHz):** inverse kinematics, joint control and balance, below the policy.
- **The data comes from teleoperation and simulation.** For the G1, LeRobot records head-camera (640 x 480, 30 fps)
  datasets in MuJoCo and fine-tunes π0.5 from a base checkpoint
  ([LeRobot G1](https://huggingface.co/docs/lerobot/en/unitree_g1)); NVIDIA's G1 workflow does the same with GR00T in
  Isaac Lab ([GR00T workflow](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_workflow.html),
  [course](https://docs.nvidia.com/learning/physical-ai/gr00t-e2e-workflow/latest/index.html)); Unitree publishes
  [unitree_IL_lerobot and unitree_sim_isaaclab](https://github.com/UnitreeRobotics) and an RL setup on MuJoCo
  ([unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)).

## Our stack

| Layer | What | Rate | First version |
|---|---|---|---|
| System 2: planner | a VLM over the head camera and a telemetry summary: splits "change the pillowcase" into skills, checks each from the image, re-plans on failure | ~1 Hz | Claude through the API |
| System 1: skill policies | learned visuomotor policies, one per skill at first, then one conditioned on the skill's text: camera + proprioception + grip/force telemetry in, action chunks out | 10-30 Hz | ACT or diffusion policy trained on the PC's 4070 (12 GB) |
| System 0: body | the existing kinematics (`kinematics.solve_arm`), arm and hand self-collision filter, height and reach limits, then joint control | every tick | in the sim now |
| Base | walk to the bed, step along it | | kinematic stance + side/forward steps now; the repo's leg policies later |

**Actions.** The first policies output end-effector pose changes plus grip, at 10-30 Hz. The body layer turns them
into joint angles (IK) and enforces the limits, so every joint's motion is planned and logged; switching the policy to
joint-space actions is a drop-in change once the arm is a jointed model instead of mocap hands. This is how the G1
LeRobot path works too (arm IK through pinocchio).

**Observations.** A head camera rendered every step (RGB, plus depth, which the G1's D435 also gives), the arm's joint
and hand states, and the hand telemetry the sim already has: what the grip holds (pillow / case / opening / both /
nothing), grip force against its limit, contact, and reach. Measured 2026-11-05: MuJoCo renders a 320 x 240 head
camera inside the step loop on the PC, headless over ssh, at 8.0 steps/s with physics alone at 8.7 (0.29x real time
per process): the cloth physics is the limit, not the camera.

**Skills (generic, composed by the planner, never one task-specific tool):** `grasp(at, what)`, `lift_to(height)`,
`drag(direction, distance)` in 10 cm moves with re-grips, `press_and_drag`, `release`, `shake`, `step_to(position)`,
`look(region)`. The script's stages map onto them; the user's video techniques (top layer only, short moves, gravity
take-off, pinch-and-pull, upright drop) are demonstrations of them.

## Milestones

Days, not weeks, for the first two; the full bed is a months-long effort.

1. **One skill learned end to end (1-2 days): the take-off.** Head camera + proprioception + grip telemetry, EE-delta
   actions, LeRobot dataset format. ~200 successful scripted demonstrations across random rooms, recorded on the PC
   (at ~140 episodes an hour with 8 processes). Train ACT or a diffusion policy on the 4070. Evaluate closed-loop in 12
   rooms the demonstrator never saw. Report: demonstrator vs learned policy success.
2. **The planner and the full swap (days):** the put-on as a second skill; Claude as System 2 choosing skills from
   the camera, checking them and re-planning; the whole swap closed-loop in random rooms, foam and fluffy pillows.
3. **Learning from failures (weeks):** DAgger on the policy's own failures; the user's hand-pose recordings retargeted
   as extra demonstrations; a π0.5 or GR00T fine-tune (LoRA on the 4070 if it fits, else a RunPod GPU).
4. **Walk to the bed and find the pillows (weeks):** the robot starts across the room; the planner looks for the bed
   and pillows; base locomotion from the repo's leg policies.
5. **The whole bed (months):** duvet and cover, sheet. The duvet's old scripted bots score 0/4 (cover off) and 0/4
   (cover on) in random starts.

## Rules that carry over

- Keep the realistic world: colliding hands and arms, random rooms, both pillows. The policy learns inside those
  limits; never relax them for a better number.
- Measure every claim on the PC across many random rooms (one run per room is noisy); mark invalid runs as invalid.

## Results

### Milestone 1: the take-off, learned (2026-11-05)

- **Data:** 300 scripted take-offs in random rooms (seeds 1000-1299), recorded by `demo_rec.py` at 10 Hz (224 x 224
  head camera, 37-number state, 18-number action). Training used the successful ones (285 successful episodes, 68716 train / 3616 val samples, state 37, action 18, chunk 10, device cuda).
- **Policy:** `policy_bc.py`: ResNet-18 + state MLP -> 1 s action chunks, L1 loss; 30 epochs on the 4070 (~100 min,
  val L1 0.126 after 1 epoch -> 0.019).
- **Closed loop in 24 unseen rooms (5000-5023):** the learned policy **23/24**
  ([report](teleop-trials/20261105-0340-eval-case_off.md)), the scripted expert **24/24**
  ([report](teleop-trials/20261105-0347-eval-case_off.md)). The policy takes 14-17 s, the expert 21-36 s: it learned
  one smooth motion where the script sometimes drags the case off a second time. Failure: room 5006.
- Videos from the robot's head camera: `sim/household/data/teleop/videos/learned-takeoff-v1-s5000-headcam.mp4`
  (success), `...-s5006-headcam.mp4` (the failure).

### Milestone 2 so far: the put-on learned, the planner (2026-11-05)

- **Put-on demos:** 400 scripted put-ons in random rooms (seeds 2000-2399) with the grip's mode in the action (auto /
  top layer only / firm hold): about 43 % succeeded, those were the training set. `puton_v1.pt`, 30 epochs, val L1
  0.045 (the take-off's: 0.019).
- **Closed loop in 24 unseen rooms (6000-6023):** learned **5/24** ([report](teleop-trials/20261105-1028-eval-case_on.md)),
  the scripted expert **8/24** ([report](teleop-trials/20261105-1049-eval-case_on.md)). The policy reaches about 60 %
  of its teacher and succeeds partly in other rooms (6007, 6011, 6014). The ceiling is the teacher: the scripted
  put-on with realistic hands. Better put-on data (the person's press-and-drag and pinch-and-pull, teleoperation, or
  reinforcement learning on top of the policy) matters more than more of the same demos.
- **Planner** (`planner.py`): Claude Sonnet 5.5 over the head camera every 4 s, evidence-checked "done" (two looks),
  a deterministic progress watchdog and a generic `reset_hands` recovery. In the take-off's one failed room it judges
  correctly and retries, but the policy cannot leave the state its first try made: DAgger.
- **DAgger** (`localbot.py --policy --takeover`): the expert finishes from where the policy stalls and only its part
  is recorded. Take-off: 195 correction episodes from 200 rooms; `takeoff_v2` training.
