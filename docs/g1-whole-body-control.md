# G1 whole-body control: what others use, and what our simulation uses

2026-11-06. The pillow work moved to the dynamic G1 in `sim/household` (motors, weight, balance; the user: "we must
implement the real reach limitations and real physics simulation"). The first runs there showed the problem every
humanoid manipulation project meets: **the robot cannot keep its balance while its arms reach out over the bed.**
Lifting a cased pillow (about 1 kg) with the arms forward tilted the G1 12 degrees and its balance reflex let go; with
the arms only (no waist lean) it fell (pelvis down to 0.50 m). This page records how others solve that on the G1 and
what we do about it. Simulations focus on the G1 (and the H1); the R1 is skipped.

## Why our G1 could not balance a reach

`sim/household/g1.py` ran Unitree's own velocity policy (unitree_rl_lab, `velocity/v0`) for the legs and laid the arm
targets over it, the way Unitree's arm SDK does on the real robot. That policy was trained with its own arm motions
only: shown arm positions it did not command, it started stepping (measured: 0.4 m of drift while an arm reached), so
the simulation hid the real arms from it. Hidden, it cannot compensate for them: arms out front shift the centre of
mass and nothing in the controller answers. Unitree's documentation confirms the same split on hardware: `rt/arm_sdk`
drives the arms and waist over the walking controller, and with the arm weight at 1.0 the G1 ignores velocity
commands ([Robotics Knowledgebase, G1](https://vat.pages.dev/RoboticsKnowledgebase/roboticsknowledgebase.github.io/blob/e25f04f00ad0e76d908d3c07dc21e95907be312e/wiki/common-platforms/unitree-g1.md),
[Classmethod](https://dev.classmethod.jp/articles/unitree-g1-basic/)). For balance while reaching you need your own
whole-body controller.

## What others use

| Approach | What it is | Status for us |
|---|---|---|
| **GR00T-WholeBodyControl, decoupled** ([NVlabs](https://github.com/NVlabs/GR00T-WholeBodyControl)) | an RL policy for the lower body (legs + waist), trained with the upper body moving freely, plus IK for the arms. Used under NVIDIA's GR00T N1.5 / N1.6 VLAs. Two ONNX policies, Balance and Walk, 50 Hz; input 6 frames x 86 (command, base height, torso orientation, gyro, gravity, all 29 joints, last action), output the 15 lower-body joints | **integrated** (`R1AI_G1_POLICY=groot`), as LeRobot runs it |
| **GEAR-SONIC** (same repo, `nvidia/GEAR-SONIC`) | one whole-body controller driven by 64-D motion tokens (from SMPL poses, motion references or VR teleop), 50 Hz | later: needs motion references, not joint targets |
| **LeRobot G1** ([docs](https://huggingface.co/docs/lerobot/en/unitree_g1), [blog](https://huggingface.co/blog/nepyope/bringing-humanoids-to-lerobot)) | wraps GR00T (`GrootLocomotionController`, weights `nepyope/GR00T-WholeBodyControl_g1`), Amazon FAR's Holosoma and the SONIC decoder for the G1, in MuJoCo and on hardware; records head-camera datasets and fine-tunes pi0.5 | our reference for GR00T's inputs, gains and joint order |
| **Holosoma** (Amazon FAR, [PyPI](https://pypi.org/project/holosoma/)) | locomotion policies for the G1 and Booster T1 (PPO / FastSAC, ONNX, 200 Hz in LeRobot), arms shown at their default pose | an alternative lower body |
| **unitree_rl_lab / unitree_rl_mjlab** ([Unitree](https://github.com/unitreerobotics/unitree_rl_mjlab)) | Unitree's own RL training (Isaac Lab API on MuJoCo): velocity tracking, motion imitation | what we ran so far; no arm-aware balance |
| **NVIDIA G1 workflow** ([course](https://docs.nvidia.com/learning/physical-ai/gr00t-e2e-workflow/latest/index.html), [VLA tutorial](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_workflow.html)) | teleoperation, demonstrations, GR00T VLA post-training, evaluation in Isaac Lab, on top of the whole-body controller | the overall shape of our plan (docs/autonomy-plan.md) |
| Research controllers | **ULC** ([arXiv 2507.06905](https://arxiv.org/abs/2507.06905)): one policy tracking root velocity, height, torso rotation and both arms' joints, on a G1 with a 3-DoF waist; **ULTRA** ([arXiv 2603.03279](https://arxiv.org/abs/2603.03279)): unified multimodal loco-manipulation on a real G1; **CHILD** ([arXiv 2508.00162](https://arxiv.org/pdf/2508.00162)): whole-body teleoperation; general and cross-humanoid whole-body control ([2602.11929](https://arxiv.org/pdf/2602.11929), [2602.05791](https://arxiv.org/html/2602.05791v2)); HOMIE and AMO appear in their references (code not checked) | code availability not checked; candidates if GR00T falls short |

The pattern across them matches the three layers in docs/autonomy-plan.md: a fast learned **lower-body balance and
walking policy that sees the whole body**, **arm targets from IK or a learned visuomotor policy** on top, and a
planner above that.

## What our simulation does now

- `sim/household/g1.py`: `R1AI_G1_POLICY=groot` swaps Unitree's velocity policy for GR00T's Balance/Walk pair (Balance
  under a small command, Walk otherwise). It sees the real arm joints (no masking), commands the legs and the waist
  with LeRobot's per-joint gains (legs 150-300, waist 250, arms 40-80), and leaves the arms to our IK (`manip.ArmIK`,
  through the motors with gravity feed-forward). Waist lean requests from the IK are left out under it: GR00T owns
  the waist. The ONNX files download once into the asset cache.
- Runs happen on the 4070 PC only (`sim/teleop/pc_worker.py`; the laptop runs nothing).
- The posed-arm teleop scene (`sim/teleop`) stays as the fast prototype; its lessons (gravity lift, reach-in, short
  strokes, random rooms) are being moved here, where the robot's real reach and balance decide what works.

## Results

**2026-11-06, take-off on the dynamic G1 (Dex5 hands), PC (`pc_worker.py`):**

| Controller, method | Pillow still in the case | Balance |
|---|---|---|
| Unitree velocity policy, gravity lift | 1.00 | tilted 12 deg, balance reflex let go |
| **GR00T**, gravity lift | 0.83 | **upright throughout** |
| **GR00T**, lift, arms only (no waist lean) | 0.92 | **upright** (with Unitree's policy this fell) |
| GR00T, one-arm lift | 1.00 | upright; the one grip slipped |
| Unitree, one arm, standing 10 cm closer | 1.00 | no tilt; the grip slipped |
| **GR00T**, hands apart (the old method) | **0.00 (out)** | upright, but the pillow went off the bed |
| GR00T, hands apart, shorter strokes (push 0.05-0.1, pull 0.1-0.15, 8-10 strokes, or 15 cm closer) | 1.00 | upright; 4 variants |
| GR00T, lift, wider grip (radius 0.32, 16 points), 15 cm closer, with or without the waist | 1.00 | upright |
| GR00T, lift to 0.75 / 0.85 m, more toward the body, or one arm | 1.00 | upright; 4 variants |
| **GR00T, lift, fine case** (`linen: foam`, 11 x 16 points as in the teleop scene), 15 cm closer | 0.00 (out), pillow on the bed: "pass" with the 26 cm grip, **not valid** | upright |
| **GR00T, lift, fine case, 8 placements**: robot 12/15/18/22 cm back, pillow 25/30/35 cm in, foam and fluffy pillow | 8/9 pass, **with the 26 cm grip (not valid)** | upright in all 9 |
| GR00T, lift, fine case, grip radius 0.10 | 1.00 | upright; the pinch caught 0 points |
| GR00T, hands apart, fine case | 1.00 | upright; the pinch caught 0 points |
| GR00T, reach-in, fine case | 0.00 (out) | upright, but the pillow went off the bed |

GR00T's lower body keeps the G1 balanced while the arms reach and lift: the balance problem is solved. On the
household scene's coarse case (linen.S, 6 x 8 points ~10 cm apart) the closed-end pinch took 0-5 points and slipped
under the load, whatever the stroke. With the teleop scene's fine case (linen.FOAM) the same lift took 3, then 6,
then 9 points over three strokes and the pillow slid out by its own weight: **the first take-off on the dynamic G1,
with real reach, motors and balance.** **Withdrawn the same day:** the video showed the hands lifting the case 20 cm
above it. The grip tied every cloth point within `grip_r` (0.26 m) to the hand at its current offset, so the fingers
never touched the cloth. The 8/9 below is that grip's result, not a real one. Since then a grip takes only points
within `contact_r` (0.05 m) of the hand, and each pinch logs its nearest and farthest point. The grip radius still has to stay wide (0.26 m): at 0.10 it caught nothing,
since the hand stops up to 10 cm short of the closed end.

### Contact-only grips (2026-11-06 evening)

With a grip limited to cloth points within 5 cm of the hand (`contact_r`), the lift method from the table above is
honest, and it fails where the hand cannot get down to the cloth. Each pinch now logs the nearest cloth point
(`nearest_m`), which shows how far short the hand stopped:

| Posture while the hand goes down to the closed end (GR00T commands) | Hand to nearest cloth point | Pillow still in |
|---|---|---|
| old 26 cm grip (for comparison) | grabbed points 17-26 cm from the hand | 0.00 (not valid) |
| standing straight (height 0.74, no lean) | 14 cm | 1.00 |
| crouch to 0.65 m | 6-8 cm | 1.00 |
| torso pitch +0.3 (forward) | 7-11 cm | 1.00 |
| torso pitch -0.3 (backward) | 15-33 cm | 1.00 |
| **crouch to 0.58 m + pitch +0.3** | **2-7 cm, real 1-3 point grips** | **0.50** |

GR00T's base-height and torso-orientation inputs (LeRobot sends zeros) are what let the G1 reach the bed: positive
pitch leans forward. Next: lower, more lean, the robot nearer the closed end (`lift_dy`), more tries to press down.

**Fixed posture, contact grip, PC batch 2026-11-06 22:36** (crouch 0.52 m, pitch +0.3, robot 12 cm toward the closed
end, press 5 tries; foam and fluffy pillow, pillow 25 or 30 cm in):

| Robot from the bed | Passed | Notes |
|---|---|---|
| 0.10 m | 0/12 | the robot hits the bed frame and falls at 0.8 s, before anything happens |
| 0.13 m | 0/4 | |
| **0.15 m** | **6/7** (incl. both videos) | the hand within 2-5 cm of the cloth when it closes, 1-4 points held |
| 0.18 m | 1/4 | |
| 0.22 m | 0/4 | |

Around the best at 0.15 m (foam): crouch 0.48 falls (3/3); crouch 0.55 + pitch 0.3 fails, + pitch 0.25 passes;
pitch 0.2 and 0.25 pass, 0.35 and 0.45 fail (the hand ends 12-22 cm from the cloth). Videos with the hand on the
case: `sim/household/out/videos/g1_honest_lift_foam.mp4`, `g1_honest_lift_fluffy.mp4` (not committed).

A fixed posture fits one placement. `adapt=1` closes the loop on the measured gap: each try that leaves the hand
short crouches 2 cm lower and leans 0.05 rad more, and the next stroke starts from where the last one ended.

**Adaptive posture, 2026-11-06 22:53 (37 runs): 5 passed, 10 fell.** Growing the crouch and lean while the hand was
short drove the crouch toward 0.50 m and the lean to 0.35, both measured bad above (0.48 falls; past 0.3 the hand
ends further from the cloth). More lean is not more reach. **Next (`approach=1`):** keep the posture that works
(crouch 0.52, pitch 0.27) and step the feet instead: before going down, the robot walks (GR00T's Walk policy) to the
spot the passing runs stood on relative to the closed end (0.42 m behind it, 0.2 m beside it, never nearer the bed
than 0.145 m), as a person steps over to the pillow.

**Stepping in first (`approach=1`), 2026-11-06 23:21 and 23:49:** 4/23, then 2/20 with the hands raised while
stepping. The robot does not get nearer the mattress than 0.21-0.25 m: stepping, its left knee meets the bed frame
(the frame stands 4 cm proud of the mattress; logged by the new `step short` event). A start placed at 0.15 m is
valid (no robot-bed contact at t=1.5 s), but the robot cannot walk there. The "right little finger touching the bed"
in those logs was a bug in the logging: a cloth contact's geom -1 indexed the model's last body; fixed.

From 0.22 m, the middle of the closed end is 0.47-0.55 m from the base, too far even crouched and leaning.
**Next (`take_at=near_corner`):** take the closed end at its corner on the robot's side, 6 cm in along the seam,
about 15 cm nearer, as a person does.

**Near-corner grip, 2026-11-07 00:16 (27 runs): 2 passed.** The logs (per-reach `reached` errors against the pinch's
`nearest_m`) show why: the hand gets to 3.5-5 cm of its target and no nearer. That is the hand resting on the cloth
(the grasp site sits a few cm inside the closed hand), not the reach limit, which rarely fired. The 1-3 point grips
did not slip (no `slipped` events); under the cased pillow's weight the arm sagged 7-10 cm during the lift, and with
one corner held the case did not rise far enough for the pillow to slide. Five batches of stance and posture grids
since the honest grip went 17 % to 5 %: the next step is the user's own rule, **move the pillow when it is out of
reach** (`reposition=1`: 10 cm drags with a new hold each, the hand within 3 cm of the pillow through the case,
measured with `mj_geomDistance` (`Sim.hand_gap`), the pillow kept on the bed), so the closed end comes to where the
passing runs had it (0.42 m ahead, 0.2 m to the side).

**Why the results swung with the start distance (2026-11-07 01:30):** the robot was not where it started. Logging the
base around the crouch (the `crouched` event): from 0.24 m off the mattress, crouching to 0.52 m shoved the G1 back
0.41-0.42 m (0.19 m with the crouch blended over 2 s); a lean alone moved it 3.5 cm; from 0.34 m the crouch moved it
5-6 cm. The bent knees meet the bed frame (a box 4 cm proud of the mattress, 0.30 m tall). So every earlier pass came
from wherever the robot ended up after that shove, and the 0.28 m starts (which cleared the frame) passed 4/4 once
the pillow was dragged near. The method is now: stand back to `crouch_at` (0.34-0.42 m), crouch, drag the pillow
near in 10 cm holds, lift. (Earlier per-drag logs reported "base moved 0.0": `base_pos` returns a view into qpos;
fixed.)

**Take-off works on the dynamic G1 with honest grips (2026-11-07 01:18, 29 runs):** stand back to `crouch_at`, crouch
(blended over 1 s), drag the pillow near in 10 cm holds, lift the case by its closed end.

| crouch_at | Passed (foam, starts 0.15-0.35 m, pillow 0.25 / 0.30 m in) | Fluffy |
|---|---|---|
| 0.34 m | 7/8 | |
| **0.38 m** | **8/8** (+ the video run) | **4/4** |
| 0.42 m | 6/8 | |

No falls. In every 0.38 m run every cloth grip held points at most 5 cm from the hand (`farthest_m`), every pillow
drag had the hand within 2.8 cm of the pillow through the case (`hand_gap`), and the crouch moved the robot 3-7 cm
(it was 42 cm). Video: `sim/household/out/videos/g1_crouch_at.mp4` (3.5 min, not committed): 3-5 drag-and-lift
rounds take the pillow 100 -> 92 -> 80 -> 50 -> 0 % in, and it ends on the bed. Settings: `{"off_mode": "lift",
"reposition": 1, "crouch_at": 0.38, "posture_ramp": 1.0, "crouch": 0.52, "lean": 0.27, "press_tries": 5, "linen":
"foam"}`, `R1AI_G1_POLICY=groot`.

Next: the put-on on the dynamic G1 with the same lessons (contact-only grips, stand back before crouching, bring the
pillow and case near rather than reaching), then both in one run.

**Put-on, first honest try (`on_mode: honest_pull`, 2026-11-07 01:45, 17 runs): 0 % in, all of them.** The pillow
holds were honest (hand 0-4 cm into the cloth over the pillow), but the opening's grip took 0-2 points (often 0 on
the first press, the hand 6-15 cm off), and one or two points cannot draw the case: the cloth stretches there. With
the grasp site ~3.5 cm above the cloth, contact_r 0.05 m covers ~3.5 cm sideways, less than the Dex5's ~8 cm of
fingers. Next: contact_r 0.065 (~5.5 cm sideways), 5 cm draws, and pushing the held pillow into the held mouth
(`on_dir: push`, the user's own method).

**Put-on, second and third honest tries (2026-11-07 02:00 and 02:22).** Holding the pillow while the other arm reached
across the bed for the opening dragged the pillow off the bed (14/19, 0 % in). Reordered per move (take the opening
and lift the mouth, then hold the pillow, one 10 cm move, let go of both): the pillow stayed on the bed in 16/16, the
opening grips took 2-3 points, and pushing the held pillow into the held mouth got 8-25 % in (best: the pillow held at
its middle, its end raised 3 cm); drawing the mouth over the pillow got 0-8 %. Both sit 0.61-0.71 m ahead of the
crouched robot, and the case slides along with the pushed pillow (only the mouth's top layer is held).

**Put-on try 4 (2026-11-07 02:33, 17 runs): 8-33 % in, pillow on the bed in all.** The video shows the pillow never
entering: pushing it shoves the light case ahead, which bunches up at the pillow's far end (the 25-33 % is that
bunched cloth over the pillow's end). And the mouth was held 8-14 cm above the mattress while the foam pillow is 11 cm
thick: the opening's edge was at or below the pillow's top. Next: draw the mouth over the pillow with it held 16-24
cm up and the pillow's near end raised 3-10 cm, so the bottom layer can pass under it.

**Put-on try 5 (2026-11-07 02:51, 21 runs, mouth 16-24 cm up): 8-33 % again.** Per-move logs give the reason the
mouth height could not: the right hand never reached the pillow on the first move (`reach limited` 10-11 cm,
`reached` err 0.20-0.23 m, `pillow no contact`); the pillow was held only on the second move and the single move
then is all the progress. Out of reach, so per the user's rule it is brought near first (`on_bring`: the pillow
dragged in 10 cm holds, the case's opening drawn after it by the same amount).

**Put-on try 6, bring near first (2026-11-07 03:23, 7 runs): 8-33 % (one run reached 42 % mid-way).** The pillow
holds were honest (hand 0.6-3.5 cm into the cloth over the pillow), but four 10 cm drags moved the pillow 1-4 cm in
all: at full reach the arm cannot drag the 0.9 kg pillow across the mattress (the take-off's drags also moved it 1-3
cm each). So the pillow stays 0.61-0.65 m ahead of the crouched robot, where the second hand can just hold it.

### State at the end of the night (2026-11-07 03:40)

- **Take-off: solved on the dynamic G1 with honest grips.** `crouch_at 0.38` + crouch + drag the pillow near +
  gravity lift by the closed end: 13/13 (foam 8/8 + video, fluffy 4/4), no falls. Video:
  `sim/household/out/videos/g1_crouch_at.mp4`.
- **Put-on: not solved.** Six honest tries, 0 passes; best 33 % (42 % mid-run). Measured blockers, in order:
  1. reach: the bare pillow and the case's opening lie 0.6-0.7 m ahead of the crouched robot (it cannot stand
     nearer: its knees meet the bed frame); the pillow hand is at the edge of its reach and misses on first tries;
  2. force: dragging the pillow nearer at that reach moves it 1-4 cm per 10 cm commanded;
  3. the case slides along with the pushed pillow when only the mouth's top layer is held.
- **Full swap in one video: blocked on the put-on.**
- Next steps worth trying (not grids): (a) the put-on with the pillow placed where the take-off leaves it (on the
  robot's side of the bed, ~0.5 m ahead) instead of the scene's starting layout, since in the full swap that is
  where it will be; (b) lift the bare pillow with both hands (the user's "pick it up and reposition") instead of
  dragging it; (c) hold the case's mouth with both hands spread ~25 cm for the seating move, pillow unheld; (d)
  stiffer arm gains within the G1's motor limits for the drag (LeRobot's 40-80 are the walking defaults).

**Take-off robustness, 2026-11-07 03:32 (32 placements, crouch_at 0.38 recipe): 24/32, no falls.**

| Robot start from the mattress | Passed (pillow 0.23 / 0.27 / 0.31 / 0.35 m in, foam + fluffy) |
|---|---|
| 0.15 m | 8/8 |
| 0.22 m | 4/8 |
| 0.30 m | 6/8 |
| 0.35 m | 8/8 |

The failures left the pillow 83-100 % in; why the 0.22 m start does worst (the robot steps back 0.16 m to crouch)
is not checked yet. The 8 lower-friction runs (case_mu 0.3 / 0.5) of that batch failed on a full disk on the PC:
each run had written ~25 MB of per-frame lines (418 logs, 11.4 GB). Those logs were cut to their summary, rating and
event lines (`*.sum`), and `pc_worker.py` now drops the frame lines as they are written.

The 8 reruns (2026-11-07 04:03) passed 8/8, but **not as a friction test**: with `linen: foam`/`fluffy` the case's
friction is the spec's own 0.5 (`pillow_scenes._scene` sets `case_friction=0.5`), which overrides `case_mu`. So they
are 8 more placements of the same recipe (starts 0.15-0.35 m, pillow 0.25 / 0.30 m in): **take-off total 45/53
since the recipe (13/13, 24/32, 8/8)**, no falls. A real friction sweep needs `case_mu` to reach the fine case. Run
logs now 2 MB each instead of ~25 MB.

**Stiffer arms (`R1AI_ARM_GAIN`, 2026-11-07 04:13):** at 2x the arm-override gains the pillow drag still moved the
pillow 1-7 cm per four 10 cm holds and the put-on reached 0-25 %; at 3x one run crashed the solver
(`mj_stackAlloc: out of memory`). So the drag is not limited by the arm's stiffness; the soft weld holding the pillow
(solref 0.02) or the pillow sinking into the soft mattress are the next suspects. Take-off at 2x: 2/2 (one of them a
placement that failed at 1x). `case_mu`, when given, now reaches the fine case (it was overridden by 0.5).

**Take-off vs case friction and arm stiffness (2026-11-07 04:23, 32 runs, same 8 placements each):** case friction
0.3: 5/8, 0.8: 6/8, 1.0: 6/8; friction 0.5 with 2x arm gains: 7/8. No falls. Friction barely matters for the
gravity lift (the user's worry about too much friction applies to the drag-style methods, not this one). One
placement fails in all four (robot 0.30 m back, pillow 0.35 m in: the farthest pair, still out of reach after the
drags). **Take-off total on the recipe: 74/89 (83 %), no falls** (13/13, 24/32, 8/8, 3/4 at 2-3x gains, 26/32).

**Why bringing the pillow near failed (direct measurement, 2026-11-07 05:00):** holding the pillow honestly (hand 1.7
cm into the case over it, weld force 9 N), a 10 cm drag toward the robot moved the pillow 8.5 cm; a 10 cm drag
sideways (to the robot's left, across its body for the right arm) moved the hand 1 cm (10 cm error). The drag force
is fine. Two things stopped it: the sideways part of each drag, and the on-bed limit used (the pillow's centre at
least its half width + 3 cm from the edge), which leaves it 0.57 m ahead of a robot that crouches 0.38 m back.
A pillow may hang over the edge a little with its centre of mass on the bed: `pillow_margin` and `bring_y`.

**Put-on try 7, pillow brought 10 cm nearer (2026-11-07 04:49, 11 runs): 0 % at the end, 8-33 % during.** Dragging
only toward the robot, with the pillow allowed to hang over the edge a little, brought it 7-11 cm nearer (0.55-0.58
m ahead) and the opening after it. But each run ends at 0 %: the per-move log rises and falls (0.25 -> 0.08 -> 0.08;
0.25 -> 0.25 -> 0.0): the top layer is stretched over the pillow's end and springs back, while the bottom layer,
flat on the mattress, butts against the end. Every try so far held the pillow at its middle (raise 3-10 cm). Next:
hold it at the entering end and raise that end 12-18 cm so the bottom layer can pass under, as a person does.

**Put-on try 8, end lifted (2026-11-07 05:00, 11 runs): 8-33 % (42 % mid-run).** Holding the pillow at its
entering end often failed the contact test. Back to the user's videos (docs/human-demos.md,
docs/pillowcase-hands.md): the person lifts the pillow off the bed, pinches only the top layer of the opening
(lifted 5-10 cm), and draws the case over the pillow's leading end in **one 0.3-0.5 m motion with the hands coming
together, never letting go**; tries 2-8 let go after every 10 cm and the top layer sprang back each time. New
`on_mode: human`: the left hand holds the mouth's top layer above the pillow's height, the right holds the pillow at
its far end just off the mattress, and the hands converge in 10 cm steps without releasing; the pillow is set down
before the case is let go.

**Put-on try 9, human mode (2026-11-07 05:12, 19 runs): 0-33 % at the end, 50 % mid-run.** Holding the pillow at
its far end (0.2 m from its middle) never made contact (out of reach); at 0.12 m it held, and with the hands
converging without letting go the case rose to 42-50 % on, then fell to 0-33 % when let go (half on, it slides
back). The hands converged only 11 cm in 50 cm commanded (0.44 -> 0.33 m apart): along the bed is across the body
for both arms, the G1's weak direction (1 cm per 10 cm commanded, measured). A person at the bed side converges
sideways; the G1 should turn partly along the bed so converging is forward and back: `face_yaw`.

**Put-on try 10, facing along the bed (2026-11-07 05:26, 11 runs): 0-25 %.** Turning 0.4-0.7 rad let the hands
converge much further (0.44 -> 0.15-0.26 m apart in some strokes, against 0.33 square to the bed), so the direction
finding holds. But the pillow did not go in: the video shows the drag that brought the pillow near had turned it
~30 deg off the case's axis, the case lay crumpled beside the pillow's end rather than in line with it, and the
turned robot crouched against the nightstand. At 1.0 rad the opening was never taken. Ten honest put-on tries:
0 passes; each fixed one measured blocker (holds out of reach, the pillow dragged off the bed, springback on
release, convergence across the body) and exposed the next (alignment of pillow and case after moving them).
**Open design questions for the morning:** (1) keep the pillow and the case's opening aligned while bringing them
near (drag them together, or square the pillow to the case before the put-on); (2) whether the scene's put-on start
(pillow and case end to end along the bed, 0.6 m out) is the right one, since in the full swap the pillow comes
from the take-off, ending on the robot's side of the bed; (3) a lifted-pillow put-on (the housekeeper's), which
needs the pillow held off the bed by its end with the case's mouth pulled over it.

**Put-on try 11, facing along the bed without moving the pillow first (2026-11-07 05:37, 13 runs): 0 % in all 13 (one
run 25 %).** The hands converged well (0.45-0.59 -> 0.22-0.29 m apart). The video shows why nothing went in:
held near one end and lifted, **the pillow turns in the hand by ~90 deg about the vertical** (it is welded to the
hand, so it follows the wrist; in the turned stance the arm's motion yaws the wrist) and ends up crosswise, with the
case under it rather than around it. `reach(keep_orient=True)` only keeps a held tool's up axis, so it cannot stop
this. Next: hold the pillow's heading (the wrist's yaw) while it is carried, then rerun try 11.

**Put-on try 12, heading held (2026-11-07 05:48, 15 runs): 0-8 %.** With `keep_heading` the held pillow's axis now
holds within 0-15 deg over a stroke (it swung ~90 before). But it is already turned when taken (logged axis -136,
+117, -78, +92 deg, where 0 is along the bed), so the rotation happens before the hold: while the hand presses on it
or while the other hand takes the opening. 7/15 runs put the pillow off the bed. One run reached 67 % in on its
first move (then fell back as the pillow turned). Next: log the pillow's axis at each step before the hold to find
the step that turns it, and square the pillow to the case's axis before the put-on.

### Morning summary (2026-11-07 06:45)

- **Take-off works** on the dynamic G1 with honest grips: 74/89 (83 %), no falls, foam and fluffy, case friction
  0.3-1.0 (5-7/8 each). Recipe and video above.
- **Put-on does not work yet:** 12 honest tries, 0 passes; peaks of 42-67 % mid-run. Each try removed one measured
  blocker (out-of-reach holds, the pillow dragged off the bed, the mouth below the pillow's top, springback when
  letting go every 10 cm, converging across the body, the pillow swinging in the hand) and exposed the next (the
  pillow turned before it is held; pillow and case not aligned).
- **Full swap in one video:** blocked on the put-on.

**Put-on tries 13-14 (2026-11-07 06:01-06:10): why the held pillow was thrown, and what is left.** Per-phase logs
showed the pillow untouched (0 deg) through crouch, opening grip and mouth lift, then turned 76 deg and 1.1 m away
within 1.3 s of the hold: the weld hit 189 N (slip limit 80 N) and let go mid-swing. Easing the press before the hold
did not change it (12/15 slipped, 82-297 N). An A/B on one placement settled it: **`keep_heading` causes the slips**
(on: slipped at 87 and 187 N; off: held through all five moves, the pillow's axis drifting 9-23 deg). With the
pillow held and the hands converging to 0.26 m apart (2x arm gains), the pillow still did not go in (0 %): one
hand lifting the mouth's top layer at one point makes a tent about a hand wide, while the pillow is 0.32 m wide and
the opening 0.40 m; its corners meet the flat parts of the top layer and push the case along. In the user's video
the pushing hand's fingers go under the top layer with the pillow's corner. **What the put-on needs next:** a mouth
held open across its width (the top layer taken at two points ~0.25 m apart, or one hand's grip spanning the edge),
or the pillow's corner entered first under the lifted point and then swept across. Keep `keep_heading` off.

**Put-on try 15, wide mouth (2026-11-07 06:13, 13 runs):** square to the bed with the mouth lifted 0.30 or 0.36 m,
the case came **50 % on** (cloth above and below the pillow, `bags.enclosed`), the best end result so far, in both
runs, although the pillow was never held (the right hand missed it: "pillow no contact"); turned 0.4 rad: 0 %. The
hand-wide box grip of the edge (`mouth_box`) mostly caught nothing (its 3 cm depth across the edge is too thin).
The tall mouth let go appears to drape onto the pillow's end: next, `on_mode: drape` does that on purpose (lift
the mouth high, carry it over the pillow's end 10-20 cm, lower, let go, again; the other hand presses the pillow's
far end down, no hold).

**Put-on try 16, drape (2026-11-07 06:22, 13 drape runs + 2 controls): progress every stroke, best 58 % at the end
(67 % mid-run).** Lift the mouth's top layer 0.30-0.36 m, carry it 0.10-0.20 m over the pillow's end, lower, let go,
again: `inside` rose 8-17 % per stroke (e.g. 0 -> 17 -> 25 -> 42 -> 42 -> 58 %), most runs still rising at the
6-stroke limit; best: lift 0.30, 10 cm per stroke, the far end pressed 2 cm. Some runs lost it late (50 -> 25 -> 0 %).
The two controls (the try-15 settings) reproduced 50 %. Next: 12 strokes.

**Put-on try 17, drape with 12 strokes (2026-11-07 06:32, 13 runs): best 75 % at the end** (lift 0.33 or 0.36 m, 10
cm per stroke, far end pressed 2 cm), but the per-stroke log zig-zags (33 -> 75 -> 25 -> 75 -> 58 %): once the mouth
lies on the pillow, taking it and lifting it 0.3 m again peels it back. The fluffy pillow: 0 %; standing 0.10 m
further or nearer along the bed: 0 %. Next: `drape_low_after` / `drape_low`, lift the mouth only just clear of the
pillow's top once it is partly on.

**Put-on try 18, low re-lift (2026-11-07 06:48, 15 runs):** lifting the mouth only just clear of the pillow once it
was 25-40 % on made it worse (0-58 %); the two controls without it reproduced 75 %. Drape plateaus at 60-75 % and
zig-zags. Next, per the user's video (the pillow worked further in once its end is in): `finish_at` switches to
holding the case's closed end still and pushing the held pillow's bare end 8 cm deeper per stroke.

**Put-on try 19, finish stage (2026-11-07 07:05, 15 runs): never ran.** Whenever the drape crossed the switch
(40 / 55 %), the closed end (beyond the pillow) gave no grip or the pillow's bare far end was out of reach (gap
0.18 m), and the run idled. Drape-only controls: 50-58 % (75 % mid-run). Next: hold the mouth's top layer (by
then on the pillow, within reach) and the pillow 0.15 m from its centre (`finish_hold: mouth`, `finish_hold_dy`).

**Put-on try 20, finish holding the mouth (2026-11-07 07:23, 15 runs):** the mouth grip now takes 2-4 points, but
the pillow hold then fails (hand 8-15 cm from the pillow: the case covers it and the held mouth limits the reach),
so the finish adds nothing. Meanwhile the drape reached **83 % mid-run** (lift 0.36 m, 10 cm per stroke) and ended
at 75 %. A run stops as soon as the case is 90 % on (as a person would), and the drape swings by stroke, so the
next batch gives the best drape 20 strokes.

**Put-on try 21: first honest passes (2026-11-07 07:41, 14 runs of up to 20 drape strokes): 2/14.** Lift the mouth's
top layer 0.40 m, carry it 10 cm over the pillow's end, lower, let go, again (the other hand pressing the pillow's
far end 2 cm, no hold): **100 % on** after 12 strokes; lift 0.36 m, 8 cm per stroke: **92 %** after 17. Every cloth
grip in both held points at most 6.5 cm from the hand, the pillow was never gripped, no slips, no falls, the pillow
on the bed. The other 12 swung between 0 and 75 % (the drape is not monotone). Settings: `{"on_mode": "drape",
"on_lift": 0.4, "drape_dy": 0.1, "drape_press": 0.02, "strokes": 20, "crouch_at": 0.38, "crouch": 0.52, "lean":
0.27, "contact_r": 0.065, "max_pts": 16, "on_dy": -0.15, "in_x": 0.23}`, `R1AI_G1_POLICY=groot`, `R1AI_ARM_GAIN=2`.

**Put-on passes reproduce (2026-11-07 08:04):** rerun with video, the two passing settings gave 100 % and 92 % again
(the simulation is deterministic); nearby settings (lift 0.38 / 0.42, 8-9 cm strokes) gave 25-67 %, so the drape is
sensitive. Videos: `sim/household/out/videos/g1_puton_pass_40.mp4`, `g1_puton_pass_36.mp4`.

**The swap in one run, first try (`pillow_swap`, clean case at the head, 2026-11-07 08:07, 12 runs):** the take-off
part worked in **12/12** (dirty case 0 % on, carried off the bed and dropped), the put-on part reached 0-8 %. The
video shows why: the take-off slides the pillow out toward the foot (its case's opening) and leaves it at the edge,
turned 30-40 deg, so the clean case at the head lay 0.3-0.4 m past the pillow's end and the drape only bunched it.
Next: the clean case at the foot, turned to face the pillow (`swap_side: foot`), the drape mirrored (right hand on
the mouth, carried toward the head; the left presses the pillow's far end).

**Swap with the clean case at the foot (2026-11-07 08:56, 12 runs): take-off 12/12, put-on 0 %.** The logs show the
right hand's target, the clean case's opening, 0.55-0.64 m out of reach on every stroke: at the take-off scene's
pillow spot (0.3 m toward the foot from the bed's middle) a case at the foot hangs over the bed's foot end, its
opening off the mattress. `off_shift` moves the cased pillow and the robot toward the head to make room. (The fixed
camera also loses the robot when it steps to the foot; the video of that batch shows only the take-off.)

**Correction (2026-11-07 10:40): the drape put-on "passes" were not passes.** Their video
(`g1_puton_pass_40.mp4`) shows the clean case crumpled over the pillow's far end with most of the pillow bare.
`inside()` (`bags.enclosed`) counts a slice of the pillow's length as covered when any case cloth is above and below
it anywhere across its width; crumpled cloth at the end, with the pillow resting on part of the case, satisfies that.
So "100 %", "92 %" and the drape's 50-75 % were the measure, not the case. The put-on is now rated by `cover()`
(`bags.area_enclosed`: a 5 x 12 grid over the pillow's top, each cell needing cloth above and below), pass at
>= 0.85, in `judge.py` for pillow_on and pillow_swap; `inside()` stays for the take-off, where a crumpled case
cannot fake "out". The drape put-on is unproven until re-measured.

**Put-on re-measured and stuffing, first try (2026-11-07 10:36-11:00).** With `cover()` the two drape "passes"
covered 8 % and 18 % of the pillow. Stuffing (the user: "stuff the pillow into the case, not push it in"; mouth's
top layer lifted, the pillow's entering end squeezed, held and fed in 7-10 cm per stroke): 0-5 % in 12 runs, but
it never got to stuff: on the first stroke the pillow hand stopped 11-16 cm short of the pillow's entering end
(`reach limited`, `pillow no contact` at 0.10 m), and the case, let go, slid out of reach (0.5 m). The put-on's
blocker is still reach: the scene lays the pillow and the case 0.6-0.7 m in front of a robot that cannot crouch
nearer than 0.38 m from the mattress. Next: stuff after bringing the pillow near (`on_bring`, drags toward the robot
only: 8.5 cm per 10 cm commanded) or start the put-on where the take-off leaves the pillow (near the robot).

**Put-on, stuffing (2026-11-07 11:06-11:55).** After bringing the pillow near (`on_bring`): 0-8 % covered in 12 runs
(the case's mouth stayed 0.4-0.5 m from the pillow hand, or the pillow hand missed by 3-5 cm). With the case already
started over the pillow (`on_started`, the second phase of the user's put-on alone): foam 0-7 % (below the start:
the strokes pulled the case back off), fluffy 35 % (its mouth grabs never caught the case: that is the start).
(Two crashes fixed on the way: `linen.prepare` built two cases for the one-pillow scene; `Sim` prepared with the
import-time spec.)

### State, 2026-11-07 noon
- **Take-off works honestly**: 74/89 on fixed scenes, 13/18 randomized within +-10 deg, 35/35 inside the swap runs.
  Pillows lying turned (27-148 deg) mostly fail (1/6): a turn-the-pillow step is needed.
- **Put-on does not work on the dynamic G1 yet**, by any of the scripted methods tried (pull, push, drape, human
  hands-together, stuff, finish), measured with the area cover: best 18 %. The recurring blockers, all measured: the
  G1 crouched 0.38 m from the mattress reaches its hands 0.55-0.65 m out, about the edge of the pillow and case; the
  arm moves 1 cm sideways per 10 cm commanded; the mouth grip takes 1-3 cloth points.
- The earlier put-on "passes" (100 / 92 %) were a measuring error (corrected above).

**Bed edge closer (the user's choice, 2026-11-07 12:08, 10 runs).** The frame tucked 10 cm under the mattress
(`frame_inset`): crouching at 0.25 m from the mattress the G1 was shoved back 0.21-0.24 m (ended 0.43-0.46 m out,
farther than with the old frame), at 0.30 m 0.08-0.15 m (0.36-0.37 m). The knees now meet the mattress's side (it
spans 0.30-0.55 m): tucking the frame under does not let the G1 nearer. Take-off still passed (2/2); every put-on
got 0-3 % covered. What would: a crouch that keeps the knees back (more hip, less knee: GR00T is commanded height
and torso pitch only), kneeling, or a lower or thinner mattress edge.

**Pillow at the bed's edge (2026-11-07 12:23, 15 runs, pillow centre 0.15-0.19 m from the mattress edge): 0-3 %.**
With the pillow nearer, the case hand now cannot reach the case's mouth: the first grip missed by 0.14 m and every
later stroke by more (`reach limited` growing 0.05 -> 0.18 m, nearest point 0.23-0.27 m): the mouth or the robot moves
away stroke by stroke. Reach to both the pillow and the case's mouth at once, from one crouch 0.38 m out, is the
put-on's limit in every layout tried.

**Random sweep, 60 put-on configs (2026-11-07 12:20-13:20; frame tucked 5-18 cm, crouch 0.20-0.32 m out, height
0.48-0.60, lean 0.12-0.32, four methods with their own random settings, domain randomization on): 0 passes.**
Mean area covered: stuff 1 % (max 12 %), hands-together 1 % (8 %), drape 0 % (2 %), stuff on an already started case
29 % (max 75 %). The 75 % runs fell at 11 s after one grip: 75 % is the started case's own coverage (it starts ~70 %
on), so on a started case the strokes lowered it (to 0-7 % in the runs that kept going). No scripted put-on method
has raised the coverage on the dynamic G1. The take-off works (74/89 fixed, 13/18 randomized within +-10 deg, 13/24 at
any angle, 35/35 in the swap runs).

**Put-on by lift-drop, the YouTube method (2026-11-07 13:13, 14 runs): 0-3 % covered, the pillow off the bed in
9/13.** The hand held the pillow's end (honest, through the case) but its case pinch took 0 points, so the lift
carried the pillow and left the case; the end rose 0.16-0.21 m of the 0.30-0.45 commanded (a 0.9 kg pillow held at
one end, at reach); the mouth tugs never happened (the other hand's mouth grips took 0 points). The method needs
(1) a combined grip that really holds the case's closed end with the pillow (more than the fingertip contact
radius: the closed end lies on top of the pillow, 2-3 cm from the grasp site, under the palm), (2) more lift: the
G1's arm with the pillow at 0.55 m out cannot raise it far; holding it nearer its middle or with both hands
(the YouTube people use both hands at the corners) is the next try.

**Two hands at the corners (`liftdrop2`, 2026-11-07 13:25, 14 runs): the first put-on that raises the coverage, but
only in the air.** Each hand holds the pillow and the case under its palm, both lift: with the pillow lifted the
case covered **0.45-0.70** of it (started at 0.35-0.5): gravity slides it down, as in the YouTube videos. Laid back
down with the case still pinned it fell to 0-0.27 (the held closed end dragged it back). The end still rose only
0.21 m, and the right hand took 0-1 case points (left 3). Next: let go of the case at the top (keep the pillow),
shake, lay down slowly (`ld_free_case`, `ld_lay_s`).

**Correction (2026-11-07 13:55): `liftdrop2` did not raise the coverage in the air either.** The "0.45-0.70 while
lifted" is the started case's own coverage: every run started at 0.35 read exactly 0.45 when lifted, every run at
0.5 read 0.683, whatever the settings. Lifting added nothing, laying down took it away. With the case let go at the
top and laid down slowly (16 runs, 13:33): 0-10 % (fluffy 32 %), two falls. No put-on method yet raises the coverage
on the dynamic G1; the end of the pillow rises only 0.21 m with both hands, far from the upright pillow of the
videos.

**First put-on pass (batch 55, 2026-11-07 14:00).** 25 runs of `liftdrop2` with the YouTube arm targets
(`docs/human-demos.md`, "Arm motion, pose-tracked"): shakes of +-7 cm at 0.4 s a stroke (human) instead of +-3 cm at
0.15 s, and `ld_stand`: after lifting, the G1 stands up (base 0.62-0.74 m) holding the pillow's end.

- **Fluffy, `ld_stand` 0.70, `ld_lift` 0.6, human shake, case let go at the top: cover 1.0, no fall.** Coverage by
  step: start 0.75, stood up 0.75, lifted 0.80, case let go and shaken 0.92, laid down 0.92; second round 0.95,
  0.98, 1.0, laid down 1.0 (`case_inside` 1.0 too). Only the left hand had the pillow (the right was 4 cm off): the
  pillow hung from one corner, tilted up.
- The same without standing: 0.75 -> 0.55 lifted -> 0.10 final.
- Foam, every variant (shake size and timing, stand height 0.62-0.74, pitch, case kept or let go): 0-0.08. Both
  hands held it; the coverage stayed 0.75 in the air, then fell at each lay-down and re-grab (0.62, 0.45, 0.2, 0).
- Standing raises the held end only from 0.21 to 0.22-0.30 m above the mattress; one run fell (the +-3 cm control).

Next (batch 56): foam held by one corner (`ld_hands`), the passing settings over 6 randomized scenes, and a video.

**Batch 56 and a correction to the pass (14:15).** The passing settings repeat (fixed scene: cover 1.0 again; started
at 0.35: 0.50 -> 1.0). Over 6 randomized scenes (+-10 deg) 4 raised the cover (0.5/0.78/0.8/0.78 -> 1.0/0.98/1.0/0.9);
the rest lost it laying the pillow down after the case was let go (seed 5: 0.82 in the air, 0.07 laid down) or had
the pillow out of reach (balance reflexes, 0.3-0.5 m gaps). Holding with one chosen hand (`ld_hands`) was worse
(0.25, 0) than both hands where one happens to miss. Foam: still no pass (best 0.5).

**But the pass is not a finished put-on.** In its video (`sim/household/out/videos/g1_puton_fluffy_stand_pass.mp4`) the
pillow's mouth end shows, ~10 cm bare. `cover()`'s grid counts cloth within 0.11 m of each cell, so that reads 1.0.
New: `bare_end()` (the longer bare stretch at either end) in every put-on and swap result, and the judge requires
<= 0.04 m. To close it, `ld_tuck`: the YouTube put-ons' last move, the mouth's top edge tugged out over the end in
8 cm strokes while the other hand holds the pillow; and `ld_relatch` (grab the case again before laying down).

**Batch 57 (14:30): strict check.** Fixed scene: 4/5 pass with the case reaching within 1-2 cm of both ends
(the end face seen in the video is the pillow's end showing through the open mouth, not bare top). Randomized
(+-10 deg): 1/8 strict pass, plus seed 6 at cover 1.0 / bare 0.08 and seed 1 at 0.98 / 0.11. Findings:

- The mouth tuck (`ld_tuck`) never got a grip: 0 points every time (the mouth edge out of the hand's reach), and once
  it moved the pillow and lost coverage. Off.
- `ld_relatch` changed nothing measurable.
- **The loss is the lay-down.** In the air the cover reaches 0.8-1.0; laid straight down, the resting end slides out
  along the mattress (the held end comes down, the pillow's length is fixed), out of the case's mouth, which the
  mattress holds back: bare 0.13 m after the lay-down in every randomized run that lost it, and later strokes from
  a mostly-on case lose more. New `ld_lay_arc`: the hands come down on a circle round the resting end, in 4 steps,
  so that end stays put (batch 58).

**Batch 58 (14:45): the arc lay-down did not help.** 0/18 strict; the fixed scene went from bare 0.02 to 0.04-0.05,
the randomized runs unchanged (bare 0.06-0.12 at cover 0.92-1.0). The pillow still moved 4-6 cm while laid on the
arc, and the bare length after it was 0.13 m as before. Off. The likely cause is earlier: lifted by one end, the
pillow's mouth end rests on the mattress, and the case cannot slide past a end that stands on the bed (the humans
hold the whole pillow in the air; the G1 raises the end 0.25 m). Next (batch 59), the finishing move for that:
`ld_push`, one hand holds the case's closed end (palm-sized grip), the other pushes the pillow's bare end in, 8 cm a
stroke with new grips. `case freed` now also logs `bare_m`, to see the bare end in the air.

**Batch 59 (15:00).** Fixed scene 2/3 strict (bare 0.02); randomized 0/8 strict, near misses at cover 0.92-1.0 with
bare 0.08-0.14. With `bare_m` now logged in the air: after the case is let go and shaken the bare end is 0.02-0.07
in the good runs and 0.17-0.18 in the others; laying down adds 0-0.03. So the gap is mostly made in the air. The
push never happened: the closed-end grip took 0 points and the right hand was 0.16-0.36 m from the bare end (the
robot stands left of the pillow; the right hand also misses its corner by 4-8 cm in the lift). Batch 60: the push
side-steps first, to centre the robot between the closed end and the bare end (the user's rule: reposition when
out of reach).

**Batches 60-61 (15:10): why the push misses.** The side-step works (0.06-0.40 m) and the closed-end grip took 3
points once, but the pushing hand still stops 0.09-0.20 m short. Logged positions: base x 0.63-0.76, pillow centre
x 1.58-1.64, the bare end's hold point x 1.56-1.70, the hand at most x 1.31-1.33. The pillow lies 0.45-0.5 m into
the bed and turned diagonally (the lift-drop turns it), so the bare mouth end is 0.9-1.0 m ahead of the robot: out
of reach whatever the side-step. New `ld_square` (`_square_pillow`): drag the cased pillow, 10 cm a hold, toward a
goal pose square to the bed's edge, centred on the robot and as near as the bed allows. Each step holds the
reachable point nearest the end that is furthest off, so the same holds move and turn it (batch 62).

**Batches 62-63 (15:25): squaring the pillow.** The first version never moved it: "out of reach" every time (the
reach limit 0.58 m from the shoulder was below the leaning arm's real reach). Relaxed, the end's half was still
0.75-0.88 m from the shoulder in 4 runs; in the one run it acted (seed 7) it squared the pillow from 34 to 0 deg in
10 cm holds, but held only the pillow and dragged it out of its case (cover 0.77 -> 0). Fixed scene still passes
(cover 1.0, bare 0.02). Batch 64: the drags hold the case with the pillow (palm box grip on the case), squaring runs
before every lift-drop stroke as well (while the pillow is still near), and the contact check, not a reach limit,
decides whether a hold is possible.

**Batch 64 (15:45): squaring before every stroke made it worse, 0/10** (the fixed scene too). The one-hand drags
turned the pillow away from square (yaw off 0 -> 50 deg: the hold point is off-centre and the far end lags on the
mattress), the case grip under the palm often took 0 points, and each drag cost coverage. Batch 65: squaring with
both hands at once, one on each half, the two hold points moved together toward their goal (a rigid move, at most
10 cm); before the push only, and opt-in (`ld_square_each`) before every stroke.

**Batch 65 (16:00) and a change of course.** Two-hand squaring keeps the yaw near 0 but still costs coverage each
hold (the right hand never takes case points, so the pillow slides in the case), and the push never got a hold on
the pillow. Randomized: 0/7 strict again; fixed scene still passes. **Seven batches of finishing moves after the
lift-drop (tuck, relatch, arc lay-down, push, side-step, one- and two-hand squaring) all touched the pillow after a
good lift-drop and lost coverage; none closed a bare end. Leave `ld_tuck`, `ld_relatch`, `ld_lay_arc`, `ld_push`,
`ld_square`, `ld_square_each` at 0: they have only hurt.**

The one move that ever closed a bare end is a second lift-drop stroke (fixed scene: bare 0.11 -> 0.0, cover
0.92 -> 1.0). The stroke loop stopped at cover >= 0.85, so the randomized near misses (cover 0.85-1.0, bare
0.08-0.15) never got one. Now liftdrop2 strokes go on until cover >= 0.85 and bare_end <= 0.04 (batch 66).

**Batch 66 (16:15): strokes until the bare end closes.** Strict passes: fixed scene (bare 0.02) and **seed 4, the
first randomized strict pass** (second lift-drop: bare 0.069 -> 0.0, cover 1.0). Seed 1 closed in steps (bare 0.15
-> 0.13 -> 0.09 over three strokes, out of strokes at 4); started at 0.35, 0.03 after the last lay-down but 0.08 at
the end (it grows after the robot lets go: seed 6 too, 0.05 -> 0.10). Seeds 5, 7, 8 lost the case on a later
re-grab (0.85 -> 0.37 -> 0). Randomized 1/7 strict, 3 more within 10 cm.

Batch 67: 6 strokes; and the first full-swap attempt with this put-on. Every put-on pass started from a case
already over the pillow's end (`on_started`); the swap's clean case lies flat, so the put-on now chains drape
strokes (they reach 8-18 % cover) until `drape_until` (0.3), then lift-drops. Same chain for `pillow_on` from a
flat case.

**Batch 67 (16:40).** Started put-on, randomized, up to 6 strokes: seeds 1 and 6 strict passes (cover 1.0, bare
0.01 and 0.0; seed 1 needed 4 strokes: 0.78, 0.90, 0.97, 1.0), seeds 5, 7, 8 lost the case on a re-grab. With
batch 66's seed 4: **3 of 8 randomized scenes pass strictly.** The fixed scene started at 0.35 reached 1.0 but kept
stroking (bare hovering at 0.03-0.09, it grows after the robot lets go) and ended bare 0.10.

**The full swap is blocked on starting the case.** Take-off in the swap: clean (dirty case 0.0 inside). Put-on from
the flat clean case: drape strokes never get past cover 0.13 (`inside` 0.5-0.67: the case's end lies over the
pillow's end without wrapping it), so `drape_until` 0.3 was never reached and no lift-drop ran. Same for `pillow_on`
from a flat case (0.13, and 0.0 in a randomized scene). Batch 68: switch to lift-drops at 0.08-0.1.

**Batch 68 (17:00): an earlier switch does not start the case.** With `drape_until` 0.05-0.1 the lift-drop ran on
a drape-started case (cover 0.1, `inside` 0.5): the case came off at once (cover 0.1 -> 0 when let go), in
`pillow_on` and in the swap. The lift-drop needs the case about half on (`started_frac` 0.35 = cover ~0.5).
Batch 69: `start_mode: lift`, the user's own "insert the end" (docs/human-demos.md): one hand holds the pillow and
lifts it level 0.10-0.15 m off the bed, the other carries the mouth's top layer over its near end 0.15-0.25 m onto
it in 10 cm moves, the bottom layer staying under; then lift-drops.

**Batch 69 (17:20): the lift start got nothing.** Holding the pillow first, the case hand then took 0 points of the
mouth in every attempt (8/8 runs; the shared waist pulls the free hand back toward the held pillow), and the
pillow hand later lost contact (gaps growing 0.07 -> 0.16 m: the pillow was pushed away). Batch 70: the same stroke
in the drape's order, mouth first (the drape does get points), then the pillow held and lifted, then the mouth
carried over its end.

**Batch 70 (17:40): mouth first, then the pillow: still no start.** The mouth grab now works on the first stroke
(2-4 points) and the pillow is held and lifted, but the mouth slides off rather than over (best cover 0.067,
`inside` 0.33); from the second stroke on the mouth is out of reach (0 points). Flat start: 0/8 again.

### State of the put-on and the swap (2026-11-07 17:45)

| Phase | Method | Result |
|---|---|---|
| take-off (dirty case off) | `_stroke_lift`, crouch_at 0.38, reposition, gravity lift of the closed end | works: 74/89 fixed, 35/35 in swap runs, 13/24 any angle |
| put-on, case already over the pillow's end (cover ~0.5) | `liftdrop2`: one corner held through the case, stand up to 0.70, YouTube-sized shakes (+-7 cm, 0.4 s), case let go and shaken, laid down; repeat until cover >= 0.85 and bare <= 0.04 | fixed scene passes strictly; randomized 3/8 strict (seeds 1, 4, 6), measuring on 16 more seeds (batch 71) |
| put-on, starting a flat case | drape (cover <= 0.13), lift start (<= 0.07) | **unsolved**: the lift-drop needs the case about half on |

What the start needs, and what was tried: every human start (the user's videos, the YouTube how-tos) puts a hand
*inside* the case: fingers under the top layer with the pillow's corner (user), the case turned inside out over the
arm (mV), the case gathered like a sock over the hand (AMXcY), or the pillow folded narrower than the mouth (UgBD).
The scripted G1 holds cloth only from outside (contact pinches and palm box grips), and from its crouch at the bed
side the mouth and the pillow's end are at the edge of its reach once the other hand holds anything (shared waist).
Options not yet tried, roughly in order of promise:

1. **Fold the pillow ("chop the middle", UgBD).** Fluffy only: one hand presses the pillow's middle down, the pillow
   folds narrower than the mouth, the other hand carries the mouth over the folded end. No hand inside.
2. **Stand at the pillow's end, not its side.** The robot faces along the pillow's length with the case's mouth
   toward it: the mouth and the pillow's end are both straight ahead and near, the arms can hold the mouth open
   with both hands (one per corner) and the pillow slides in when pushed from its far end... which is out of reach;
   or the pillow is first dragged toward the mouth (10 cm holds, as `_square_pillow`).
3. **A hand-in-the-corner grip for the sim** (the user's grip): weld the pillow corner and pin the case's corner
   points around the hand at once, i.e. what the hand inside the case corner does. `docs/human-demos.md` names it;
   it is a grip the real G1 hand could make (fingers into the corner), unlike the fake far grips of the past.

**Batch 71 (17:55): the started put-on over 16 more randomized scenes: 5/16 strict** (seeds 9, 17, 21, 23, 24;
all five had cover >= 0.75 after the first stroke). With seeds 1-8: **8/24 strict, 33 %.** No falls; the pillow
left the bed in 5. The failures collapse in one step: on a second stroke the case, let go at the top, slides off
(seed 11: lifted 0.75 -> freed 0.07; seed 13 after a lay-down at 0.58). The lifted end was found from the case's
closed-end points, which fold back over a crumpled case, so the robot held the mouth end. Now the end comes from the
pillow's own length axis, signed by where the closed end and the opening lie (`_closed_axis`). Batch 72 tests the
corner-grip start (`start_mode: corner`, the user's grip); batch 73 reruns all 24 seeds with the axis fix.

**Batch 72 (18:20): the corner-grip start got no cloth.** Each hand's pinch was limited to the 3 edge points round
its target: 0-1 points (the right hand 0 in 8/8 runs), the pillow never held through it, cover 0. Swap: take-off
clean, put-on 0. Now the pinch may take any point of the mouth's top edge, as the drape's does (batch 74).

**Batch 73 (18:50): the axis fix made it worse, reverted.** All 24 seeds with `_closed_axis`: 4/24 strict (seeds 3,
17, 21, 23) against 8/24 without it; four earlier passes failed (1 and 6 now end at cover 0.92-1.0 with 0.09-0.14 bare,
4 and 9 lost the case), and the pillow left the bed in 6. The runs are sensitive: small changes to where the hand
goes flip individual seeds both ways, so seed-by-seed comparisons need the whole set, not a few seeds. The started
put-on stands at **8/24 strict (33 %)** with the closed end found from the case's own points.

**Batch 74 (19:15): corner start, any edge point: still no start.** One hand takes 2-3 points, the other 0; the
cloth-carrying hand never lands on the pillow within contact (pillow held in 1 of ~30 attempts), cover <= 0.12.
Swap: take-off clean again, put-on 0. Four start methods tried (drape, lift, lift mouth-first, corner): none gets
a flat case past cover 0.13. The start is the open problem; the next candidates are the ones above that change the
setup rather than the stroke: fold the (fluffy) pillow narrower than the mouth, or stand at the pillow's end.

**Batch 75 (19:45): holding the case through the early lift-drops (`ld_free_min`) did not start it either.** From
the drape's state (the mouth lying over the pillow's end, cover 0.1) the lift took the cover to 0 at once (the
held corner lifts the pillow, the case's top layer lies on it, the bottom layer never gets under). Swap: take-off
clean, put-on <= 0.13. Batch 76: `start_mode: tent`, the user's insert: the case hand holds the mouth's top layer up
just above the pillow (a tent over the bottom layer), the other hand holds the pillow behind its middle, lifts it
4-7 cm off the bed and feeds it 10 cm into the mouth, sets it down, takes a new hold; 3-5 feeds per tent.

**Batch 76 (20:15): the tent start fed the pillow 0.3-0.5 m without it entering** (`inside` 0 after most feeds,
best cover 0.1): in the video the case is a crumpled lump by the time the pillow arrives, and the pillow's end
pushes it rather than going between its layers. Swap: take-off clean, put-on 0.

**Is the case too small?** The fluffy pillow is 0.34 x 0.15 m in section (girth ~0.9 m with the rounding), the case
0.40 m wide (girth 0.80): the pillow has to be squeezed in (a note in `linen.py` says so), and the foam one (0.86)
too. Real cases are a few cm larger than their pillow. The lift-drop works because it starts with the pillow's end
already inside; every flat-case start pushes against that squeeze. The user's rule: if the force needed is too
high, adjust. New `case_w_d` / `case_l_d`; batch 77 runs the three start methods with the case 8-14 cm wider and
6 cm longer, and the swap with it.

**Batch 77 (20:45): a bigger case on the robot: worse** (the mouth's edge moved further out; every pinch 0 points).
That mixed reach into the case-size question, so:

**The free-hand bench answers it (`sim/household/bench_start.py`, 20:55): the cloth is fine, the robot is the
problem.** On pillow_bench (two mocap hands, no robot, no reach limit), the flat case beside the pillow, the tent
start (the left hand pinches the mouth's top layer in its middle and holds it 5-12 cm above the pillow; the right
hand holds the pillow behind its middle, lifts it 4-8 cm, feeds it 10 cm into the mouth, sets it down, new hold):
**17/17 runs put the case fully on (cover 1.0, or 0.95 once) in 5 feeds**, for the fluffy and the foam pillow, the
case as it is or 6-12 cm wider, case friction 0.3-0.8. Cover per feed ~0.2, 0.42, 0.62, 0.84, 1.0; the mouth does
not move. No lift-drop needed. So every flat-start failure on the G1 is execution: holding the mouth still with one
hand while the other feeds, from where the robot stands. Batch 78 logs the robot's tent per feed (pillow, mouth,
both hands) to find where it departs from the bench.

**Batch 78 (21:15): where the robot departs from the bench: depth.** Logged per feed: the pillow's centre at
x 1.58-1.59 (0.25 m into the bed), the pillow hand at x 1.31-1.34, "reach limited" 0.05-0.13 m on every feed; the
pillow never moved (y 5.54-5.58 across three feeds). The mouth hand held the mouth's near part (x 1.43 vs its
middle 1.47-1.49). The bench's hands had no such limit. The user's rule applies (pillow out of reach: move it; he
works with the pillow at the bed's edge, right in front of him): the pillow may now lie with its centre 0.17 m from
the mattress edge (`in_x`), and `tent_near` holds the pillow and pinches the mouth on their near halves. Batch 79.

**Batches 79-89 (21:30-23:30): the flat-case start on the robot, step by step to the bench's numbers.**
- 79-80: the pillow at the bed's edge (`in_x` down to 0.10; the case kept on the mattress, it had slid off) - the
  pillow hand still stopped 0.1-0.2 m short (x 1.10-1.16): both arms on one waist, the robot crouched 0.45 m back.
- 81-84: nearer holds (`tent_near`), the mouth arm riding (`tent_keep` 0): no change. 85: standing and leaning
  reaches, but the arm holding the pillow sags (it cannot hold up under gravity stretched down from standing).
- 86: **a recessed bed frame** (`frame_inset` 0.15: the frame 15 cm in under the mattress, a platform bed; the
  user's "move the bed edge closer") lets the crouched knees go under the mattress: the robot crouches 0.31-0.38 m
  from the edge, the mouth pinch takes 3 points, the pillow hand reaches within 3 cm of its targets.
- 87-88: the mouth hand sank below the pillow's top (z 0.60), blocking the pillow: the tent re-read the hand's
  sagged position as its target every feed. 89: holding the commanded point: the mouth stays at z 0.74-0.85 and
  **the pillow goes in on the robot** for the first time: cover 0.02 -> 0.28 over 5 feeds (`inside` up to 0.42),
  lean 0.2. Each 10 cm feed moves the pillow only ~3 cm (the bench: 10 cm). Next: more feeds, tent until half on,
  then the lift-drop.

**Batches 90-93 (00:00-01:30): the first full put-on from a flat case on the robot.** 90-91: the tent took the
cover to 0.40-0.43 but each 10 cm feed moved the pillow ~3-4 cm, and the lift-drop started from 0.3 lost it.
92: the pillow hand was reach limited (45 "reach limited" a run, no slips): holding behind the pillow's middle,
the hold point travelled with the pillow away from the right shoulder. 93: `tent_back` 0.18 (the hold near the
pillow's rear end, which comes toward the shoulder as the pillow goes in): **cover 0.05, 0.23, 0.42, 0.55, 0.77,
0.90, 1.0 in seven 10 cm feeds; the lift-drop (side-step to the held end, one corner, stand up, shake, case let go,
laid down) left it at cover 1.0, bare 0.0. Strict pass** (`sim/household/out/videos/g1_puton_tent_back.mp4`: the
case goes on the pillow from flat, step by step). Settings: fluffy, `in_x` 0.17, `frame_inset` 0.15, `crouch_at`
0.22, `lean` 0.2, `start_mode` tent, `tent_near` 0.08, `tent_mouth_h` 0.10, `tent_back` 0.18, `tent_keep` 1,
`tent_pushes` 12, `drape_until` 0.5, `ld_follow` 0.12, liftdrop2 as before. With `crouch_at` 0.28 the tent reached
0.85-0.92 and the lift-drops then lost some (0.83, 0.68).

**Batch 94 (22:18): put-on from flat, randomized; the swap crashed.** `pillow_on` from a flat case with the batch-93
settings: fixed scene 1.0 / bare 0.038 (pass) and 0.93 / 0.11 with `tent_finish`; seed 1 pass (1.0 / 0.019); seed 2
0 (never started). The three full swaps took the dirty case off (inside 0.0) and then crashed placing the pillow:
`_square_pillow`'s new `goal` argument was overwritten by its own per-hand `goal` dict on the second step
(KeyError). Renamed to `place`; batch 95 reruns the three swaps (two with video).

**Batch 95 (22:33, read 2026-11-08): the full swap: take-off 3/3, placement 0/3, the put-on never started.** All three
took the dirty case off (inside 0.0, t 76 s). `swap_place` then barely moved the pillow: (1.683, 6.0) -> (1.677, 5.99),
goal (1.37, 6.14), so it stayed 0.48 m into the bed and 32 deg off square. The crouch shoved the robot to 0.435 m from
the edge, about 0.9 m from the pillow: the hands stopped 0.24-0.33 m short of their holds, reach limited up to 0.17 m,
balance reflex at 12 deg; the second hold failed its contact check (right hand 4.8 cm from the pillow) and the drag gave
up. Every tent feed then found no pillow (gap 0.13-0.26 m): cover 0.0. Runs 0 and 1 were identical (`tent_finish` never
engaged), and run 2 tilted 13 deg with 0 points. The chain breaks at the hand-off: the put-on alone works (batches
93-94), but the take-off leaves the pillow about 0.3 m deeper than it can start from.

**Batch 96 (11-08 11:32): standing to drag, placement only (`on_strokes` 0): 0/4.** Standing and leaning 0.03-0.10 m from
the edge did not get the robot closer: the knees touch the bed and stop it at x 0.97, 0.23 m from the edge (`step short`,
`left_knee_link`/`bed`). At height 0.74 the first hold failed its contact check (right hand 9-11 cm off). At 0.62, 0.10 m:
one real drag, x 1.564 -> 1.527 for a 10 cm command, then the second hold missed by 3 mm (3.3 cm vs 3.0) and the drag
gave up; the pillow then went back to 1.669 with no grip on it, so the failed hold or the withdraw shoved it. The pillow
after the take-off lies at about (1.56, 6.02), 31 deg off square, 0.36 m in. Batch 97: nearer, narrower holds
(`place_near`, `place_g`), up to two lower presses and three misses, the pillow logged per phase.

**Batch 97 (11:40): placement only, pillow logged per phase: reach solved at height 0.56, the pillow turns.** At `place_h`
0.62 the descent shoved the pillow about 9 cm deeper before each grip, more than the drag gained (5 cm), and holds kept
missing. At 0.56 (0.10 m from the edge, `place_near` 0.14, `place_g` 0.25): 13 holds out of 13, all in contact, the shove
down to about 3 cm, x 1.564 -> 1.436. It ended 8.6 cm from the goal but 73 deg off square (31 at the start): holding beside
the centre and pulling on a diagonal tows the pillow round. Batch 99 splits the drag: straight in, in line with the
centre, keeping the heading; then wide holds turn it square and shift it along the bed (`place_g2`, `place_near2`,
`place_x2`). Placement must end within 4 cm with the pillow near square (`placed_err_m`, `placed_yaw_deg`).

**Batch 99 (11:51): the two-phase drag: the straight pull works, squaring does not.** Pulling straight in, in line with
the centre (`place_near` 0.10): x 1.564 -> 1.444 -> 1.347 in two drags, heading 31 -> 33 deg, gaps honest. The wide
two-handed squaring then turned it to 74 deg and moved it the wrong way along the bed (y 6.02 -> 5.89, goal 6.14):
each hand coming down on an end shoved it 6-8 cm before the grip, and the drag won back 2-4. Height 0.52 was worse (a
shove of 8-15 cm a hold; the pillow ended at x 1.86). Batch 100: `_place_pillow`: straight pull; one hand pulls the
deeper end in to pivot it square; one hand tows it along the bed; a softer first press (`place_press`).

**Batch 100 (12:04): `_place_pillow`: square, but too near.** All four: 0.3-1.0 deg off square, within 3 cm along the bed,
no missed hold, every grip in contact (gap <= 0). But the pivot also drags the centre in, x 1.345 -> 1.137 over nine moves,
after the straight pull had already reached the goal's depth: the pillow ends at x 1.105, 9 cm past the mattress edge
(edge 1.20, goal 1.37), tipping (z 0.617 -> 0.582). `place_press` and `place_pivot_g` changed nothing much. Batch 101: the
straight pull stops 12 cm short (`place_x1`); the pivot takes the deep end in while too deep and the near end out once
past the goal's depth; depth corrected both ways. Full swaps, two with video.

**Batch 98 (11:44, first run on the M1): the flat put-on on 12 new random scenes: inconclusive.** 9 of 12 crashed at start:
several runs fetched the GR00T policy at once onto a fresh machine and read each other's half-written file (fixed: atomic
download, a check before launch). The other 3 (seeds 4, 6, 7) ended at cover 0.0, `case_on_bed` False, nearest cloth up to
0.78 m from the hand at the first pinch; PC seed 2 failed alike in batch 94. Batch 102 logs where the case lies.

**Batch 102 (12:20): why random flat put-ons never started: the scene threw the case off the bed.** At t = 1.5 s, before
the robot touched anything, the case lay on the floor on seeds 2, 3, 4, 7 (z 0.01-0.19, up to 1.2 m from the mattress) and
on the bed on seeds 1, 6. The split is the sign of the pillow's turn: every positive turn (+5.5 to +9.5 deg) lost it, no
negative one did, because the case's 0.55 m offset turns with the pillow and swings it over the mattress edge. So batch 94's
"seed 2 never started" and batch 98's three failures measured this bug, not the robot. `_case_dx` now keeps a turned case
on the mattress from its real corners; `case_turn` 0 leaves it square to the bed. Batch 103: 14 seeds of each, on the M1.

**Batch 103 (12:24, M1, 28 runs): the first real pass rate for the flat put-on: 3/14 with the case turned, 5/14 square.**
The case now starts on the bed in all 28; it leaves later, towed. Two failures: misalignment (the mouth drifts toward the
robot while the pillow stays deep; every pass started within 4 cm of the mouth in depth, the worst runs 15-16 cm off and
never recovered; the feed goes straight along the bed regardless), and a stall at tent cover 0.5-0.65, from which the
lift-drop lost the case (final 0.0). Batch 108: `tent_steer` (each feed pulls toward the mouth's depth), `tent_flat`.

**Batch 104 (12:39, M5, fast `pillow_place` scene): grip stiffness.** Control: the rigid weld reproduces the swap (yaw 81 deg
in drag), so the fast scene is a fair test. Why the grip mattered: the pillow's grip was a 6-DOF weld from its centre to the
wrist, so position-only IK copied every forearm swing onto it (the sponge had been made a ball joint for this reason).
A soft torque scale (0.2-0.01) is worse in a new way: anchored at a hand on top, the pillow tips instead of sliding (2 cm for
a 10 cm pull). The continuous hold (`place_mode` hold) reaches yaw 0.3 deg once, but each new descent shoves it up to 12 cm
along the bed. Gemini 4 Argon's independent read (opencode) agrees on the weld and puts lift-and-place first; its point
for later: a palm on a pillow is not a grip at all ("magic flypaper"), to be tested with `place_friction` 1 and perception
noise (`place_noise_xy`, `place_noise_yaw`). Batch 107: `place_flat` (flat, free to twist under the palm), `place_clear`.

**Batch 106 (12:40, PC): how precise must the placement be?** The put-on from a flat case, the pillow started off its place
(`case_turn` 0): yaw -15, -10, +5, +10, +15 deg pass, -5 just misses (0.9 / 0.118), +-25 fail (0.0): **about +-15 deg, not my
guessed 10.** Along the bed it is one-sided: 5-10 cm further from the mouth fails (0.0), +5 cm 0.83, +10 cm passes (1.0 / 0.0, the
pillow's end already under the mouth). Depth: `in_x` 0.17 and 0.25 pass, 0.21 fails: chaotic rather than a limit, so judge by pass
rates over seeds, not single runs.

**Batch 107 (12:50, M5, `pillow_place`): the placement works.** `place_flat` (each tick the grip's rotation is re-aimed at the
pillow lying flat under its present heading: it cannot tip about the hand, it may twist under the palm) with `place_mode` hold
(one continuous two-handed hold moves it rigidly): **all four variants within 4.5-6.1 cm and 1.7-8.2 deg, no missed hold**; the same
without `place_flat`: 16-58 cm or 37 deg off or off the bed; `place_mode` drag stays bad with or without it (yaw 45-90 deg). What
is left is 3-4 cm on the far side of the goal, the put-on's bad side: `place_bias` aims 5 cm toward the mouth. Realism note:
a grip by touching the top of a pillow is still an assumption (`place_friction` tests it without a weld).

**Batch 110 (13:05, M5): robustness of the placement.** Perception error passes: with 1, 2, 3 cm and 3, 5, 8 deg of error in the
robot's estimate of the pillow it ends 2.9, 7.2, 6.0 cm and 9, 8, 12 deg off, inside the put-on's turn tolerance. **Contact friction
alone fails, which is the finding that matters for the real robot** (`place_friction` 1: no weld, press 1-3 cm): the pillow is
shoved away, x 1.56 -> 1.75, and no pull moves it; gaps stay "honest" all the way. So a hand on top of a pillow cannot pull it in this
model, and the sim's hold has to be read as a real grasp, a handful of soft pillow between fingers and thumb. A rigid-box pillow
cannot test that; it stays an assumption until the pillow is soft or the hand is tried on a real one. Random starts: the run was
partly invalid (the scene's `yaw_range` stayed 180 deg, swinging the case round the pillow: seeds 1 and 4 had the goal off the
bed). Valid signal: the straight pull under the flat grip stalls at x 1.535 (seeds 6, 8: 22 moves, no progress) while the
continuous hold keeps working. Batch 111: `place_x1` larger (earlier hand-over to the hold), `yaw_range` 10, `case_turn` 0.

**Batch 108 (12:50, M1, 42 runs, `case_turn` 0): closed-loop feed.** `tent_steer` 1: 6/14 against the 5/14 baseline, within noise.
`tent_steer` 1 + `tent_flat`: 4/14. `tent_flat` alone: 1/14. So the flat grip that makes the placement work hurts the feed (one hand
lifting a pillow must control it). Over 42 runs only cover after three feeds predicts the outcome (pass 0.48, fail 0.28; r 0.54);
heavier pillows do better (r 0.30), the early geometry predicts almost nothing. Runs split: tent cover 1.0 passes, a stall below
about 0.85 ends at 0. **How a stalled run loses everything:** on letting go the case's near side hangs over the mattress edge (lowest
point x 1.07, 13 cm past it), then slides off; the next strokes pinch it further. **The structural cause:** the pillow must lie at the
edge to be in reach (`in_x` 0.17) and the 0.54 m case must stay on the mattress, so the case's centre sits about 12 cm deeper than the
pillow's: the pillow goes in off-centre, past the mouth's near corner. Batch 112: the lift-drop sooner (`tent_finish` 0), a higher feed
lift (`tent_lift` 0.07), the mouth held nearer the case's centre (`tent_near` 0.04).

**Batch 109 (13:03, PC): the full swap with the new placement: 0/6, the placement did not carry over.** All six took the dirty case off
(inside 0.0, t 76 s). Runs 0, 2, 4 are identical to each other and 1, 3, 5 likewise, so `place_lift` and `place_bias` never mattered: the
straight pull under the flat grip stalled and went deeper (x up to 1.83, misses; the other group 37.9 deg), the continuous hold never
started. The placement ended 20-47 cm off and the put-on got at most 0.55. In the fast scene the same pull had crept in: the two are not
interchangeable on this. Batch 113: the straight pull with the rigid lock (it moved 12 cm a pull, batch 99), the final hold flat.

**Batch 105 (12:39, PC, the pillow teleported after the take-off; test only, never a pass): a second scene bug.** Best run: cover 1.0, 9 cm
bare, score 0.987, just short. But the tent stalled at 0.80 where the standalone put-on reaches 1.0: from about fed 0.4 the pillow gains 1 cm a
feed. The clean case's closed end sits at y 6.992, unmoving across the logged stages, past the mattress's head end (6.88) and against the
headboard (the standalone put-on: 6.565): `off_shift` 0.45 had pushed everything toward the head, so the case had nowhere to go. A lift-drop from
0.72 loses the case (0.02). So batches 95-113 could not have passed however good the placement. Batch 114: full swaps at `off_shift` 0, 0.15,
0.25 with the rigid pull and the flat hold; batch 115: the teleport control at the same shifts. Batch 113 stopped: it had the same jam.

**Batch 115 (M5): the teleport control without the jam: 0/3 (cover 0).** One run each and chaos dominates, so this says little alone, but the
jammed run had reached 1.0: the headboard may have helped by keeping the closed end from sliding with the pillow. Mining batches 103 and 108 (42
runs): on the second feed passes advance the pillow 9.3 cm, failures 6.0, for the same 10 cm command (r 0.48); the hand is twice as far from
its hold point in failures (r -0.36); the mouth slides more. `tent_track`: extra moves until the pillow itself has gone 10 cm.

**Batch 111 (M5, 24 runs, corrected random starts): `place_x1` 0.12 gives 4/8 good placements;** 0.20 and 0.32 are worse (2/8, 3/8). The failing
seeds never start the hold: the flat-grip straight pull pushes the pillow out of reach. Batch 116: the rigid pull on the same scenes.

**Batch 114 (13:39, PC): the first complete swap on the G1.** `off_shift` 0.15 (the clean case's closed end on the mattress, the placement in reach),
`place_mode` hold, `place_flat`, `place_pull_rigid`, `place_clear` 0.14, `place_bias` 0.05, `tent_steer` 1, `tent_finish` 1: dirty case off (inside 0.0, t 74 s), one
continuous hold places the pillow 7 mm from its goal at 2.3 deg (t 100 s), seven-odd feeds and it is in: **cover 1.0, bare 0.0, rating pass, score 1.0, t 307 s**, every
pinch within contact (farthest 6.5 cm), no reflex, no reach limit, no slip. The same with `place_clear` 0.06: placed to 4 cm and 1.2 deg, tent cover 1.0, then a later stroke
loosened it: 0.88 / 0.12. `off_shift` 0 and 0.25 miss the placement (31-33 deg). One run on a fixed scene: not yet a rate. What it rests on: the hold on the pillow is a weld that
a real hand must earn with a real grasp (batch 110), and the pillow is a rigid box. Batches 118-119: the same over random scenes, with video.

**Batch 120 (14:10, PC): how hard must the hands grip? Peak 28.1 N, within the real hand's rating.** The Dex5-1's published numbers: 10 N per fingertip, 3.5 kg palm-down (about 34 N)
([Robotics 24/7](https://www.robotics247.com/article/unitree-releases-new-dex5-1-humanoid-robot-hand), [RoboStore](https://robostore.com/products/unitree-dex5-1)); the sim had allowed 80 N (`TOOL_SLIP_N`). The batch-114 pass with a limit of 200 N: 30 holds, peak 28.1 N, p90 25.9, median 6.9 (the
pillow's own weight): take-off and placement 23-28 N, feeds median 6.5, at most 12.7. At 35 N: the identical run, no slip. At 20 N: 11 slips, cover 0.05. At 10 N: 47 slips, placement 49 cm off. So the swap
needs 20-28 N per hand and has about 6 N of margin on a palm-down rating. What this does not show: that fingers can apply it to a soft pillow without a handle; that remains the assumption of batch 110.

**Batch 118 (14:04, PC): the pass reproduced on video, but random scenes 0/4.** Fixed scene: identical pass, `sim/household/out/videos/g1_swap_full_pass.mp4` (306 s: dirty case off onto the floor, pillow placed, the
clean case on, cover 1.0). Seeds 1-4 fail, the pillow off the bed in all four. Seed 1 and 4: the placement holds it at x 1.37-1.39, then it is knocked to 1.29 on the withdraw and 1.22 in the next crouch: the arms at home reach over the
edge. Seeds 2, 3: the take-off itself fails (inside 0.83, 0.5) with the pillow on the floor: the swap now started the cased pillow at `in_x` 0.17, right at the edge, a value only the put-on needs. So: `place_in_x` (the put-on's start
apart from the swap's), `hands_clear` (hands up before the body or the arms move). Batch 119 stopped for this.

**Gemini 4 Argon, second read (opencode), asked to attack the result.** Its numbers are estimates and some of its "known" labels are unsourced (the Dex5's finger lengths), and it misreads the feed as going away from the robot; what it adds and is worth testing: (1) the 6.5 cm pinch radius and the selection of top-layer
points only are generous, a fingertip touches about 1 cm and nothing singles out a layer of flat cloth; (2) force limits ignore the torque at the hand, a hold on top of a 0.7 kg pillow; (3) a rigid box cannot buckle, a pillow pushed against a snag folds; (4) the top-of-pillow hold is not a grasp
a hand can make, the real one slides fingers under an edge. So: `contact_r` swept down, torque logged per hold (`peak_nm`), an articulated pillow next.

**Batch 117 (M5, 28 runs): `tent_track` 7/14 against 6/14 without.** It does advance the pillow more (11.6 cm against 10.3 on feed 2), the pass count is within noise. With batch 108 on the M1 the rate is about 40-50 %. Seeds 7, 12, 14 pass on both machines; 3, 6, 8, 9, 13 fail on both;
2, 4, 5 flip between machines: part structural, part chaos. The case's edge often overhangs the mattress from the start (lowest x 1.167-1.203, edge 1.20) despite the 2 cm margin: cloth bulges past its size. Batch 123: `case_margin` 0.05, 0.08.

**Batch 122 (PC, 21 runs): the assumptions squeezed.** A pillow that can buckle (`pillow_k`, three hinged sections, on the fixed scene and seeds 1, 7, 10): 2/12 pass, one at the softest (k 1, seed 7: cover 1.0 / bare 0); the rigid box passes most of these scenes. So the method survives
buckling but loses much of its rate. Pinch radius (`contact_r`): 5 cm 1/3, 4 cm 1/3, 3 cm 0/3 (the pinch finds nothing; the grasp site sits about 3.5 cm above the cloth, so this may be how the pinch is measured rather than the physics). **The torque about the hand: peaks of 4-11 N m**, far above what fingers could hold
(10 N at 10 cm is about 1 N m). The force check of batch 120 never saw this. Next: `grip_slip_nm`.

**Batch 121 (14:36, PC, 12 runs): two fixes confirmed, one break of mine.** `place_in_x` with the swap starting the pillow deeper (`in_x` 0.25, 0.30): **the take-off 12/12** (inside 0.0, random seeds included, against 2/4 failing), the pillow on the bed 12/12. `hands_clear` on the withdraw: no knock (1.380 -> 1.378).
But the put-on never started (0 feeds in all 12): raising the hands before the crouch tipped the robot (16.5 deg, balance reflex), and the case's position was measured from the pillow's start, so a deeper start took the mouth out of reach (x 1.51). Also some placements looped 20 holds at 1 cm: the goal past the mouth cannot be reached.
Batch 125: hands tucked by the body before the crouch, the case where it was whatever the pillow's start, the placement stops when it no longer improves.

**Batch 124 (15:30, PC): the torque limit breaks the pass.** No limit: pass, peak 9.3 N m about the hand (take-off up to 9.3, placement 6.8, feeds median 3.5, max 7.3). 8 N m: fail (10 slips, placement 49 cm off, no feed). 5 N m (the wrist motor's rating in this model): fail, 21 slips. 3 N m: fail, 46 slips. 1.8 N m: fail. The
take-off still gets the case off in all of them. Part of this may be an artifact (the weld locks orientation against a wrist the position-only IK lets swing, so they fight, and a palm on something soft would not), so the limit may be stricter than the task needs. But the honest reading stands: **the swap passes in the sim on a hold that no real
grip has been shown to make.** Next: how little torque can the task be done with: lower feed lift, holds nearer the centre.

**Batch 125 (15:33, PC): swap across scenes 0/10:** tucking the hands before the crouch tips the robot too (29-79 balance reflexes a run, none in the pass). Removed: with the withdraw fixed the crouch does not need it.

**Batch 126 (16:00, PC, the put-on alone): how little torque can it use?** **`tent_lift` 0.02 passes at the wrist motor's limit: `grip_slip_nm` 5: cover 1.0, bare 3 cm, 4 slips, peak 5.5 N m**, and without a limit: 1.0 / 0.001 at the lowest median of the passing runs (2.56 N m, against 3.14 at 4 cm). `tent_lift` 0 fails, `tent_back` 0.10 fails, `tent_ko` fails, `tent_flat` nearly (0.53, tent 0.95).
So the feed can stay within the wrist's rating; still far above what fingers hold (about 1 N m at 10 N, 10 cm). The placement (6.8 N m) and the take-off (up to 9.3) remain the heavy parts.

**Batch 128 (16:20, PC, `pillow_place`, 24 runs): the placement is robust but heavy.** Without a limit, rigid pull plus flat hold (`place_clear` 0.14, no lift): 5/6 random starts good. But peaks of 34-80 N and 10-17 N m (one 80 N slip). At the wrist's 5 N m: 1/6, at 3 N m: 0/6. Likely in large part an artifact: two position-controlled hands, one rigid body, a stiff weld: a
closed loop without give, tracking errors turning into internal force. Batch 129: `grip_soft`, the holds' time constant, for the give of fingers on something soft.

**Batch 129 (16:36, PC, `pillow_place`): a compliant grip cuts the loads 3-5 times, and the placement still works.** The time constant of the hold (`grip_soft`), seeds 3, 6, 10:
0.05 s: peak 25-32 N, 3-10 N m. 0.1 s: 15-19 N, 1.4-5.7 N m. **0.2 s: 9-16 N, 1.4-4.2 N m (median 0.84-3.6), good placements 2/3 and the third 8.2 cm / 8.8 deg, and with the wrist's 5 N m limit the same runs: no slip.** 0.4 s: 6-17 N, but the placement goes (13-25 cm off). The stiff weld: 34-80 N, 10-17 N m.
So most of those loads were the closed loop of two stiff holds on one rigid body fighting itself, not what the task asks for. The median torque is near what a finger grip might hold (about 1 N m; some placements still need 4). Batch 130: the whole swap with soft holds and realistic limits.

**Batch 123 (M5, 28 runs): `case_margin` does not help.** 0.05: 4/14, 0.08: 3/14 (one run lost), against 7/14 at 0.02 (batch 117). More margin keeps the case on the bed more often but takes the mouth further from the hand. Left at 0.02.

**Batch 127 (16:16, PC, stiff holds, `tent_lift` 0.02, 12 swaps): no strict pass.** Fixed scene at `in_x` 0.17: cover 1.0, 7 cm bare. Take-off 12/12. The placement mostly misses at the deeper starts and on seeds: the far hand stops 7-13 cm above the pillow, the near hand on it: the robot stands midway to the goal, the pillow 20-30 cm to its side (a real take-off leaves it 35-40 cm along the bed from its goal,
while the fast `pillow_place` scene started it 12 cm away, so that scene had been too easy). Batch 132: `place_restep` (over the pillow again before each hold), `from_dy` -0.35.

**Batch 112 (M1, 13:34, stopped at the client's limit, 43 of 56 read):** the lift-drop sooner (`tent_finish` 0): 0/14 and 1/12. `tent_lift` 0.07: 6/14, no change. `tent_near` 0.04: 0/3 so far.

**Batch 130 (16:48, PC, 12 full swaps): the swap passes at realistic limits, on a random scene too.** `grip_soft` 0.2 and 0.1, `grip_slip_n` 35 (the Dex5's 3.5 kg palm-down), `grip_slip_nm` 5 (the wrist motor's rating), `tent_lift` 0.02, `in_x` 0.21, `place_in_x` 0.17, `hands_clear` 0.2, `off_shift` 0.15. **3/12 pass; the take-off 12/12.**
- Seed 3, 0.2 s: cover 1.0, bare 0.0, **peak 16.5 N, 2.96 N m (median 1.65), no slip**. Pinches within contact (farthest 6 cm). Nine balance reflexes at t 116-123 (tilt about 13 deg), no fall.
- Fixed scene, 0.1 s: pass, peak 34.9 N, 4.77 N m, 16 holds. Seed 3, 0.1 s: pass, 23.4 N, 5.69 N m, 4 slips.
- The failures are placements: the far hand misses (batch 127), the pillow out of reach (37-61 cm off); batch 132 tests `place_restep`.

What the passes rest on, plainly: the pillow is a rigid box (three hinged sections pass less often, batch 122); a hold is a weld given by touch, with force, torque and now a give that are plausible for a hand but no grasp that a hand has been shown to make on it (batch 110); pinches take cloth within 6.5 cm and the top layer only (batch 122);
the robot reads the true state. 3/12 is not a rate to build on, and the two 0.1 s passes need more force and torque than the 0.2 s one.

**Batch 131 (M5, 28 runs, the put-on alone, `tent_lift` 0.02, 35 N, 5 N m): soft holds cost no pass rate.** `grip_soft` 0.2: 5/14; 0.1: 6/13 (one run did not report), against 6-7/14 with stiff holds and no limit. Most peaks 7-15 N and 2-4 N m (median 1.5-3), almost no slips. So the stiffness was not helping. Seeds 3, 4, 6, 8, 9, 10, 11 fail at both, stalling in the tent at 0.7 or below: the feed's stall is now what limits the rate.

**Batch 132 (17:37, PC, `pillow_place`, realistic start 35 cm along the bed, 35 N, 5 N m, `grip_soft` 0.2): `place_restep` does not help.** Without: 4/6 good placements, no reflex, no slip. With, `place_mid` 0.5: 3/6; 0.25: 2/6; 0: 2/6 (slips, one 107.6 N). Small numbers, but no case for it: left off.

**Batch 133 (17:40, PC): both soft-hold passes reproduced on video.** `sim/household/out/videos/g1_swap_soft_seed3_pass.mp4` (random scene, 0.2 s, 227 s) and `g1_swap_soft_fixed_pass.mp4` (fixed scene, 0.1 s): cover 1.0, bare 0.0, rating pass.

**Where the swap stands (2026-11-08).** Full swap at 35 N and 5 N m: 3/12; take-off 12/12; placement about 4/6 in its fast scene; put-on alone about 40 %. What limits the rate, in order: the feed's stall (seeds 3, 4, 6, 8, 9, 10, 11 fail with any grip tried), the placement's misses. What limits belief in it: a hold is still a weld given by touch and the pillow a rigid box (batches 110, 122), the pinch is generous and picks the top layer (batch 122), the robot reads true state, and 9 balance reflexes in the best run. Next, most useful first: the stall's cause on those seeds; the swap with a hinged pillow and soft holds together; a grasp a hand can make on a soft pillow (under the edge), which needs a soft pillow to test.

**Batches 134-138 (2026-11-09, PC, the put-on alone, seeds 1-14, `grip_soft` 0.2, 35 N, 5 N m): what the feed's passes rest on.** Started from two Vision Pro takes (unlabelled, nothing known about what they contain, closures unreliable in cloth): with both hands low, one hand was still while the other moved only 3-5 % of the time, both moved 22-30 %. The tent feed held the mouth hand still. That was a reason to test a moving mouth hand, not evidence for it. Rates are over runs that reported; 11 of 210 runs did not (the two checked, batch 134: `mj_stackAlloc` overflow, 26-27 thousand contacts).

| Batch | Feed | Pass |
|---|---|---|
| 134 | holds, mouth hand still | 4/14 |
| 134 | holds, mouth hand 3 cm a feed (`tent_draw`) | 7/14 |
| 134 | holds, 6 cm a feed | 2/12 |
| 135 | 3 cm, `tent_stop` 0.97 | 7/14 |
| 135 | 5 cm, `tent_stop` 0.97 | 6/14 |
| 135 | 3 and 5 cm, `tent_center` 1 | 3/12, 4/12 |
| 136 | palm push (`tent_shove`), mouth still / 3 cm | 2/13, 1/13 |
| 137 | `tent_clear` 0.14: push, 6 and 10 cm behind | 1/14, 2/13 |
| 137 | `tent_clear` 0.14: holds, 3 cm | 2/14 |
| 138 | `tent_park` 0.15: push, `tent_clear` 0.14 | 2/13 |
| 138 | `tent_park` 0.15: holds, 3 cm, `tent_clear` 0.06 / 0.14 | 1/14, 0/13 |

- `tent_draw` 0.03 against still, same seeds: three more pass (7, 11, 14), none lost. Too few to call it proven. At 6 cm the case is pulled back off a covered pillow (cover 1.0 falling to 0.5 by feed 12), which `tent_stop` fixes. With `tent_stop` most passes finish in 56-78 s rather than about 120 s (seed 11: 162 s), at most 13.9 N and 3.83 N m, no slips, no reflexes, bare length 0-4 cm. None of this has run in a full swap yet.
- **The hold feed's passes rest on contact nobody planned.** At 6 cm clearance the hands knock the pillow 6-22 cm across the bed before the feed starts, and the hand moving between holds apparently drags or shoves it (up to 7 cm in seed 7, the hand at its end). Passing seeds advance 13-18 cm on the second feed, most failing ones 5-8 (seeds 9 and 13 advance 13-14 and still fail). Take much of that contact away with higher paths (`tent_clear` 0.14) and 7/14 falls to 2/14, on the same seeds: five lost, none gained, and no balance reflex before the feed ends. The contact is physical, not a cheat, but nobody planned it, and a real robot would not get the same shoves. One batch, so a strong hint, not proof. Higher paths do not remove all of it: the pinch still shifts the pillow 3-13 cm.
- **`tent_park`'s results say little about that.** Raising the free hand while crouched sets off a balance reflex at t about 6.7 s, before the first feed, in 20 of 27 hold runs (the known trap with raised hands), so its 1/14 and 0/13 mix the lost contact with a disturbed robot. Only one reflex comes before the feed ends in those runs; the dozens after it are the recovery once a run has failed, in every batch.
- Parking the free hand mostly stops the shift during the pinch (seed 1: 13 cm to 2 cm, seed 2: 12 cm to 0), so the free hand was probably doing most of it (the reflex moves the robot too). On some seeds the parked hand sags back to 0.60-0.66 m and it still happens (seeds 7, 13, 14).
- `tent_center` (the mouth hand keeps the mouth over the pillow): the offset does shrink on some runs, and they still fail. Offset is not the whole cause. Left off.
- **The palm push is the most honest feed so far and not yet a working one.** No weld at all in the feed. It passes seeds holds have not passed in these batches (3, 4), in 28-104 s. When the hand gets behind the pillow it moves 8-10 cm a step; often it lands on top of the back end (hand at 0.75 m against a 0.62 m target, a few cm short of behind it), and the pillow creeps 1-3 cm a step. Not tried: starting further behind with a longer descent. A moving mouth hand shows no gain with the push (1/13 against 2/13).
- Seeds 6, 8, 9 and 10 passed in no batch here.
- `tent_keep` does nothing: its `if` is inside a comment since an earlier edit (`kp = {ch: keep}`, the default behaviour). The same run-on comments sit on the constants at the top of `sim.py`.

Next, most useful first: the push with a real descent behind the pillow; `tent_draw` 0.03 with `tent_stop` in the full swap; then the takes in `sim/household` terms once Mathias has recorded labelled ones (protocol sent 2026-11-09: skills A-E, phone on a tripod, claps, fingertip touches).

**Batch 139 (04:44, PC, 12 full swaps, the batch 130 configs plus `tent_draw` 0.03 and `tent_stop` 0.97): 1/12 against 3/12. Do not add these to the swap recipe yet.** Everything before the feed is unchanged: all 12 placements match batch 130 to the millimetre. Eight of them miss by 18-61 cm, and those runs fail either way; of the four good placements (at most 10 cm off), batch 130 passes three and this batch one (seed 3, 0.2 s; bare 0.4 cm). The first round is better where it counts (fixed scene: cover 1.0 against 0.6; seed 3, 0.1 s: 1.0 against 0.73), but those runs then repeat the tent for all 8 rounds and end at cover 0.83 and 0.48, bare 15 and 34 cm, where batch 130 finished in 2-3 rounds. Likely, not checked: the stop leaves the pillow short of deep, and each further round draws the case back. Placement remains the swap's largest loss (8 of 12).

**Batch 140 (12:47, PC, the four swaps whose placement was good, batch 130 configs): the stop was what broke the swap; the moving mouth hand alone ties.** `tent_draw` 0.03 without `tent_stop`: 3/4 (fixed 0.1, seed 3 at 0.2 and 0.1), the same three as batch 130; the fixed scene and seed 3 at 0.1 put the pillow in on the first tent round where batch 130 took two or three. With `tent_stop` 0.97 in the first round only (`tent_first`): 2/4. Seed 3 at 0.1 ends its first round at cover 1.0 but too shallow, the swap runs the tent again, and each round pulls the case back (cover 1.0 down to 0.5). Seed 2 at 0.1 fails all three ways (its tent never starts: cover 0-0.05). So `tent_stop` stays out of the swap. `tent_draw` 0.03 is no better on pass rate and slightly faster.

**Batch 141 (12:47, Mac, put-on, palm push with the push point 6 or 10 cm toward the robot, `tent_shove_settle` 0.8, `tent_clear` 0.14): 1/11 and 0/11, 5 runs lost to the arena.** The reach limit was not the whole story. Even at x 1.30-1.35, well within reach, the hand stops at z 0.65-0.77 against a 0.62 target. Most likely, not checked: palm down, with half-closed fingers reaching below the grasp point, the hand rests on the mattress or rides onto the pillow's edge instead of meeting its end face. Pushing the end face needs the palm turned upright, and the arm IK is position-only. Left there: the push needs hand orientation before it can be judged.

**MuJoCo arena.** The crashes are `mj_stackAlloc` out of memory at 26-27 thousand contacts, on the same seeds every time (5, 10, 13 in the push). `mj_memory_mb` 512 (opt-in, `spec.memory`): seed 3's run is identical event for event to the default (50 events), and seed 5, which crashed before, runs to the end. On from batch 142.

**Placement, why 8 of 12 swaps miss (diagnostic rerun on the Mac, fixed scene at 0.2):** the robot stands at `place_mid` 0.5, halfway between the pillow and its goal along the bed, and its step falls 10 cm short. The pillow then lies 20 cm to the robot's right (base y 5.73, pillow 5.53). Crouched, the hands end 25-30 cm along the bed from their targets (reach errors 0.2-0.3 m on the way down), and the left one lands past the pillow's end: 12 cm gap, three misses, no placement. Batch 142: `place_mid` 0.25 and 0.

**Batch 142 (13:28, PC, the 12 batch 130 swaps, `place_mid` 0.25 and 0, `mj_memory_mb` 512): 0/24.** Standing nearer the pillow fixes some placements and spoils others: good placements (at most 10 cm off) 4/12 at 0.25 and 3/12 at 0, against 4/12 at 0.5. The fixed scene at 0.2 goes from 38 cm off to 9 and 5 cm; seed 1 at 0.1 from 46 cm to 2 cm; seed 3 at 0.1 from 9 cm to 30 and 44. The put-on then fails after all 7 good placements, where its usual 40 % would give about 3. Its feed advances the pillow 1-3 cm a feed instead of 10, and cover stays at 0-0.4: the stall of the failing put-on seeds. The robot and pillow arrive at the feed in slightly different states, and the shoves the hold feed relies on (batch 137) do not happen. `place_mid` stays at 0.5.

**Where the swap stands (2026-11-09).** Still 3/12 at realistic limits (batch 130), and batch 140 reproduces it with `tent_draw` 0.03. This round made it clearer how little that rests on. The put-on's hold feed passes when the hands happen to shove the pillow along, and nothing in the script makes that happen. Any change upstream (hand paths, a parked hand, where the robot stood to place) moves it, and placement fails on two thirds of swaps because the robot stands out of reach. The honest feed, a push from behind, cannot be tested properly until the hand can be turned palm-upright: the arm IK is position-only. That, not more parameter search, is the next real step: orientation targets for the hands (the IK already has a `keep_orient` for held objects), then the push and a stance chosen from the pillow's position for placement.

**Batches 143-145 (2026-11-09 evening, PC, put-on alone, seeds 1-14): a push with the back of the hand. 0/84.** `reach()` now takes orientation targets for a hand (`orient`, `w_rot`; before, only a held object's axis could be kept). An IK probe from the crouch: the palm cannot face the pillow's end (63-68 deg off, or the hand 16-24 cm short); the back of the hand can (1-9 deg, 2-10 cm). Measured on the Dex5: the fingers curl toward +y in the right hand's grasp frame and toward -y in the left's, so the back of the hand is -y (right) and +y (left). `tent_shove_back`, `tent_shove_late`, `tent_shove_pre`, `tent_stand_dy`: all opt-in.
- 143 (turned on the way over, start 10 or 14 cm behind): 0/28. The hand stops on the pillow's top at z 0.78-0.82, 20-28 cm from its target. Seed 3 alone, whose pillow lay 35 cm in, got behind it and pushed it 29 cm (cover 0.83).
- 144 (turned only once down; also from 10 cm further back): 0/28, the hand in the same place.
- 145 (the robot first steps 10 or 18 cm toward the pillow's back end): 0/28, with 12-71 balance reflexes a run, and at 18 cm the mouth's pinch often fails.
- Why, measured at the push start (seed 1, video `sim/household/out/videos/g1_push_back_of_hand_seed1.mp4`): without the turn the hand comes down behind the pillow within 7.6 cm; turning it there takes it to 20 cm off. The arm follows its joint targets to 0.002 rad, so the limit is the solution itself: the IK's kinematic error is 15.6 cm, shoulder yaw and wrist roll at their limits. From 11 other seeds the best is 11 cm. The pillow's back end lies about 45 cm to the robot's right while its left hand holds the mouth 20 cm to its left, the waist pitched; the turned right hand cannot get there. The take-off and the pinch also knock the pillow 10-25 cm deeper first, which makes it worse.
- So a push from behind needs a different stance, not a better solve: the robot at the pillow's back end, facing along the bed, which leaves the mouth to something other than its left hand. Left there. The hold feed (batch 130) remains the only one that passes.

**Batches 146-150 (2026-11-10, PC, put-on alone, seeds 1-14, `mj_memory_mb` 512): the push after a stall, and why the hard seeds fail.**
- 146: hold feeds, then the back-of-hand push once a feed advances the pillow under 4 cm (`tent_shove_stall`) or after 3 feeds (`tent_shove_after`): 5/14 and 3/14, holds only 4/14. The turned hand still misses its start by 33-58 cm on most failing runs, though the pillow's end is now in front of the robot.
- 147: the little-finger edge instead (`tent_shove_edge`; the Dex5 fingers run index +z to little -z in both grasp frames): it gets there (4-29 cm, 5-22 deg). After a stall 4/14; from the start 0/14. On seeds 1, 5 and 13 it covered the pillow fully but stopped about 30 cm short of the closed end, and the repeated tent rounds then pulled the case back off.
- 148: the push goes on to the closed end (`tent_shove_deep`): edge 5/14, back of hand 5/14. Together they pass seeds 1, 5, 7 and 11 that holds alone lost in this batch, but none of 3, 4, 6, 8, 9, 10, 13.
- 149 (the case's open edge, both layers, and closed end now logged every feed): holds 4/14, edge 5/14. On the hard seeds the pillow stops at y about 5.95 and cover about 0.5 whether held or pushed: the case is the problem, not the feed.
- 150: with `tent_draw` 0.03, holds 7/14 and edge 7/14, the same seven seeds (1, 2, 5, 7, 11, 12, 14). Third batch at exactly 7/14 for `tent_draw` 0.03 (134, 135, 150), so for the put-on alone that is solid. The push adds nothing: passing seeds never stall.
- **How the hard seeds fail** (batch 150): every pass keeps the case's length (closed end to the bottom layer's mouth) at about 0.6 m and the bottom layer still (0-3 cm). Seeds 3, 4, 6, 8: the top layer is dragged forward by the pillow and folds back until the closed end lies past the mouth (length -0.12 to -0.39 m). Seeds 9, 10, 13: the case is shoved along, the bottom layer 13-20 cm. The mouth's top layer sits at the pillow's top height (z about 0.70 against 0.69), held at one point, and the bottom layer is held by nothing. Batch 151: the mouth held higher.

**Batch 151 (PC, holds with `tent_draw` 0.03, the mouth held higher): worse.** `tent_mouth_h` 0.18: 5/14; 0.24: 0/14 (0.12: 7/14, batch 150). The top layer's edge rises only 1-8 cm, and lifting it drags the bottom layer along (up to 20-25 cm) and folds the case on seeds that passed. 0.12 stays.

**Where the put-on stands (2026-11-10).** Alone, 7/14 with `tent_draw` 0.03 in three batches; the seven failures are the case deforming under the pillow (top layer dragged and folded, or the case shoved along), with the bottom layer held by nothing. Not fixed by: pushing instead of holding (back of the hand, little-finger edge, after a stall, to the closed end), centring the mouth, a higher mouth, a later or earlier stop. A person keeps the case from riding along, by holding both layers of the mouth or by pulling the case over the pillow rather than pushing the pillow in; the robot's one free hand is on the pillow. The Vision Pro takes A and B (protocol sent 2026-11-09) would show which a person does. The full swap is still 3/12 (batch 130), and placement still loses 8 of 12.
