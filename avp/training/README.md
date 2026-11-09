# Training by playing: cleaning tasks in the simulator

A person plays a cleaning task in the headset. Physics scores the attempt and it is recorded. Recordings become a dataset, a policy trains on it, and the policy runs in the simulator and is scored by the same check.

**Simulation only.** Nothing here can command a robot, and nothing here shows that a policy would work on one: see [What this does not show](#what-this-does-not-show).

Nobody has played these tasks yet: the headset was not available when this was built. A scripted player stands in for the person, marked `person: "scripted"`, sending head and hand poses through the same Mapper, Walker and IK a person's go through.

## Run it

```bash
# everything: play, record, validate, export, train on the PC, evaluate, takeovers, train, evaluate
sim/household/.venv/bin/python avp/training/run_loop.py --name mine --demos 300 --heldout 50 --rounds 2
python3 avp/training/report.py ~/.cache/r1ai/avp_training/mine

# one attempt, with a video
sim/household/.venv/bin/python avp/training/play.py wipe_counter --seed 3 --video out.mp4
# a policy on a seed it never saw
sim/household/.venv/bin/python avp/training/make_video.py --task rubbish_to_bin --policy <file>.pt --seed 9000 --out out.mp4
# the links, checked: no training needed
sim/household/.venv/bin/python avp/training/check_loop.py --takes
uv run --no-sync python -m pytest avp/training/test_tasks.py -q --rootdir=avp/training -p no:cacheprovider
```

Everything a run makes goes to `~/.cache/r1ai/avp_training/<name>/`. Datasets, weights and videos never go in git. `--train-on local` trains on this machine if the PC is away; `run_loop.py` falls back to it by itself.

## The pieces

| File | What |
|---|---|
| `tasks.py` | The FORMAT.md Task schema, the checks (position, speed, held), the task library, `for_room`, the fixtures for the Swift port (`fixtures/checks.json`) |
| `scene.py` | The task's world and the G1, wrapping `avp/mac/g1_live.py`; a policy's numbers enter where Mapper's and Walker's come out (`PolicyInput`), so it runs the same `G1Mirror.step` |
| `recording.py` | Writer, reader and validator for FORMAT.md's recordings. Validating re-scores the last row from the file and the model alone |
| `person.py`, `scripted.py` | A made-up person (the inverse of Mapper, checked to 1 mm) and the scripted player that steers by eye |
| `play.py`, `collect.py` | One attempt; attempts in parallel. `play.py --replay` runs a real take through the same path |
| `observe.py`, `export.py` | State and action, the same function live and from a file; LeRobot v2.1 layout, only attempts that passed, split by seed |
| `train_bc.py` | State-based behaviour cloning: an MLP predicting 1.2 s of actions, L1 on poses, cross-entropy on the pinch |
| `evaluate.py`, `world_eval.py`, `report.py` | Scoring on held-out seeds beside the scripted player and two baselines; in worlds from real plans, on this Mac; the table |
| `run_loop.py` | All of it |

## State and action

Both are in `observe.py`.

- **State:** true state, in the robot's yaw frame. Base height, gravity, velocity and where it is against its start; arm and waist joints; both grasp points; what each hand holds and how closed it was told to be; each thing's position and whether it's held; the target region; time as a share of the task's limit. A real robot has none of these things' positions handed to it.
- **Action, 10 Hz:** per hand the wrist target in Mapper's frame (position and a 6D rotation) and the pinch; then crouch and the base velocity command. 24 numbers.
- **Who runs it:** the policy predicts 12 steps; overlapping predictions are averaged, newer ones weighted more (ACT's temporal ensembling); a pinch is thresholded to on or off.

## Tasks

| Task | What passes |
|---|---|
| `wipe_counter` | Take the sponge, wipe the crumbs off the counter over the sink's edge: 6 of 8 crumbs off the top |
| `sweep_crumbs` | Take a hand brush, draw the crumbs over the table's near edge: 6 of 8 off |
| `strip_sheet` | Pinch the sheet with both hands, walk backwards: 90 % of its cloth vertices off the mattress. Doing nothing already has 47 % off, the drape |
| `laundry_to_basket` | Off a table, side-step, forward, let go over the basket: inside, still, not held |
| `pillow_on_bed` | Off a table, walk round, over the foot of the bed, let go: on the mattress, still, not held |
| `rubbish_to_bin` | Off the counter, walk back, let go over a bin: inside, still, not held |
| `tidy_to_shelf` | Two things from the table to a riser on it, one at a time: both on it, still, not held |

An attempt passes when its check has held for 1 s and the robot hasn't fallen.

Things the task geometry had to accept, each measured:

- **Reach.** The grasp point gets about 0.40 m ahead of the base and from 0.1 m across the body to 0.35 m out to its own side, at 0.75 to 1.05 m high. So the robot stands 0.18 m from a working edge, the crumbs fit in a patch 14 x 10 cm for the wipe, and `tidy_to_shelf` has two things and not three.
- **Clearance.** `Walker` won't take the robot nearer than 0.3 m to anything unless it started nearer. A hand then gets only 0.1 m past the edge of what it walks up to. So tasks that end at a bed or a basket start with the robot close to something.
- **Arms start down.** The model's zero pose has the forearms ahead, over a counter 18 cm away. `TaskMirror` starts them down at the sides.

## Results

Run `v3`, 2026-11-09, G1, on seeds 9000-9049 that no demonstration used (50 per task). Rounds: 0 trains on 2,259 scripted passes out of 2,800 attempts; rounds 1 and 2 add takeovers, where the scripted player finishes from wherever the policy got to (1,050 attempts each).
An interval on any one of these numbers is about +-13 points, so differences of 10-15 points mean little.

| Task | Scripted | Policy, round 0 | Round 1 | Round 2 | Blind replay | Nobody |
|---|---|---|---|---:|---:|---:|
| `strip_sheet` | 98 % | 100 % | 98 % | 98 % | 76 % | 0 % |
| `wipe_counter` | 84 % | 72 % | **88 %** | 84 % | 38 % | 0 % |
| `rubbish_to_bin` | 92 % | **62 %** | 58 % | 44 % | 20 % | 0 % |
| `laundry_to_basket` | 88 % | 46 % | **64 %** | 38 % | 52 % | 0 % |
| `tidy_to_shelf` | 66 % | 42 % | **54 %** | 16 % | 38 % | 0 % |
| `pillow_on_bed` | 68 % | 30 % | **48 %** | 46 % | 38 % | 0 % |
| `sweep_crumbs` | 82 % | 22 % | 38 % | **50 %** | 48 % | 0 % |

Bold: the best round. Choosing it on these same seeds flatters it a little. No held-out attempt by a policy fell. Training loss isn't in this table on purpose: no column of it says whether a task got done.

Read it like this:

- **Blind replay is the baseline that matters.** It plays one demonstration's actions whatever the state. A policy that doesn't beat it isn't shown to be reacting to anything. Clear wins: `wipe_counter`, `rubbish_to_bin`, `strip_sheet`. `laundry_to_basket`, `tidy_to_shelf` and `pillow_on_bed` are ahead by less than the noise; `sweep_crumbs` isn't ahead.
- **Takeovers helped once and then hurt.** Round 1 gained on most tasks. Round 2 fell back on most, and `tidy_to_shelf` fell to 16 %. Why isn't known yet: the takeover data has more varied states and the same small net, and this run didn't look further.
- **Grip limits.** Passes within 35 N and 5 N m, best round of each: `strip_sheet` 50 of 50 (there the limit isn't measured, as a cloth pinch isn't a weld), `tidy_to_shelf` 27 of 27, `rubbish_to_bin` 31 of 31, `sweep_crumbs` 23 of 25, `laundry_to_basket` 18 of 32, `wipe_counter` 14 of 44 (the median pass presses 46 N through the hold), `pillow_on_bed` 11 of 24.

Things that went wrong on the way, because they change what to trust:

- **Too-easy tasks.** At +-3 cm and an 11 cm pinch the policy (run `v2`) looked good: 96 % on the pillow. Blind replay got 90 %. Those numbers said nothing, which is why starts are wider and the pinch tighter now, and why the pillow's 96 % became 48 %.
- **A bug that looked like a result.** `wipe_counter` and `sweep_crumbs` scored 0/50 until the policy got the same forearm its demonstrations had (`scene.PolicyInput`). Those two rows above were rerun with the fix, with no retraining; the others don't use a forearm. Blind replay for those two was rerun with it too. Before finding this I'd blamed the net overfitting the crumbs' positions: crumbs in the state are now a count and a spread, but no measurement separates that from the forearm.

## Worlds from real plans

`world_eval.py`, on this Mac only: the same tasks placed by `avp/worlds/chores.py` on each world's own counters, tables and beds, the policies from the synthetic apartment, 10 seeds each. World names and numbers per world stay on this machine: `~/.cache/r1ai/avp_training/<name>/worlds/summary.txt`.

Policies of round 1 (with the forearm fix), against the scripted player, summed over the worlds that have each chore:

| Task | Worlds | Scripted | Policy |
|---|---:|---:|---:|
| `pillow_on_bed` | 9 | 69/90 | 0/90 |
| `sweep_crumbs` | 4 | 34/40 | 0/40 |
| `wipe_counter` | 5 | 27/50 | 0/50 |
| `rubbish_to_bin` | 7 | 40/70 | 11/70 |
| `laundry_to_basket` | 11 | 57/110 | 7/110 (6 falls) |

**The policies don't carry over to another layout.** The scripted player, which reads the layout, still does most of these; the policies learned one apartment's numbers. That's what a policy trained on one place with starts varied by centimetres does, and it is the main reason not to read the apartment's numbers as skill. What would change it: training across many layouts (`for_room` makes them), and state relative to the target, not to where the robot started.

## What the owner should play first

Nobody has played. When someone does, in this order:

1. **`rubbish_to_bin`.** One thing, one hand, a short walk, and it's the clearest sign the loop is learning something: policy 62 %, blind replay 20 %. Light enough to stay within a hand's limits. 20-30 good attempts tell us how far a person's data is from the script's.
2. **`wipe_counter`.** The most useful chore of these, and the policy does well on it, on a script's data.
3. Not `pillow_on_bed` yet: it asks for a grip no hand has, one-handed at the edge of a pillow.

The tasks have to be in the app first: `worldbuilder`'s packages carry them, the Safari route is in `avp/mac/xr_tasks.py`. The app's pinch and this one need to agree: see `scene.GRIP_REACH`.

## Realism

The numbers above rest on a spring at the pelvis, a grip with no limits, one set of exact dynamics, and rigid boxes for a pillow and a pile of laundry. `R1AI_REALISM` takes those away one at a time. Every attempt records which switches it ran with, in `realism` and `dyn`, and its grip in `grip_reach`, `grip_soft` and `tool_hold`. The app writes the same keys. In the app as of 2026-11-09, `spring_off` is "Help it balance" switched off and `grip_limits` is ported. `dyn_rand` and `soft` aren't ported. The grip reaches 0.11 m and every hold is a rigid weld. Missing keys mean training's defaults.

| Switch | What changes |
|---|---|
| `spring_off` | No `house.hold_at` force: the robot stands on GR00T's balance policy alone. |
| `grip_limits` | The weld that holds a thing gives way when the hand would need more than 35 N sideways or in tension, or 5 N m about the hand, for 3 ticks (60 ms) in a row. Then the weld is re-made where the thing has got to, so it slides in the hand. Once it has slid 5 cm or 0.6 rad since it was taken, the hand loses it. Pressing a thing down is the palm's job and isn't limited, and pressing lets the palm hold 0.8 N sideways per N of press. The sheet's pinch slips at manip's 20 N a point. |
| `dyn_rand` | Per attempt, from the seed on its own stream, so the starts don't change. Friction ×0.7-1.3 per thing, ×0.8-1.2 for all furniture and floor. Mass ×0.7-1.3 per thing. Size ×0.92-1.08 per thing. Arm torque limits ×0.8-1.05, leg and waist ×0.9-1.05. 0-60 ms latency on the arm and hand commands. |
| `soft` | Pillow and laundry as three sections on spring hinges (droop and turn), gripped and scored by the middle one. Stiffness 1.5 and 1.0 N m/rad, guessed. Not cloth: no section bends within itself. |

### What each step costs

Seeds 9000-9029, 30 attempts per cell, for the same starts in every column. Each step adds one switch to the one before. An interval on one cell is about ±17 points: read the large moves.

**The scripted player.** "Old player" is the player before 2026-11-09 afternoon. "Steps in" is the player as it is now: when the robot has been pushed 5 cm off its stand, the person steps past it so that Walker brings it back. Columns 3-6 ran on the M1, a different CPU, so the trajectories differ.

| Task | Nothing | No spring, old player | No spring, steps in | + grip limits | + randomized dynamics | + soft things (all) |
|---|---:|---:|---:|---:|---:|---:|
| `laundry_to_basket` | 29 | 24 | 21 | 24 | 17 | 22 |
| `pillow_on_bed` | 19 | 24 | 23 | 24 | 18 | 19 |
| `rubbish_to_bin` | 28 | 22 | 22 | 22 | 25 | 25 |
| `strip_sheet` | 29 | 23 | 22 | 22 | 17 | 17 |
| `sweep_crumbs` | 24 | 15 | 21 | 20 | 20 | 20 |
| `tidy_to_shelf` | 17 | 14 | 13 | 13 | 10 | 10 |
| `wipe_counter` | 26 | 6 | 14 | 13\* | 8 | 8 |

\* The grip-limit column for `wipe_counter` and `sweep_crumbs` ran with a fault since fixed: their ball-held sponge and brush counted every slip as a lost grip. The next two columns are with the fix.

**Policies and blind replay.** The round-1 policies above (trained with nothing switched on, on 300+ scripted passes per task), then the same under everything. Then the policies retrained under everything, on 90-130 passes each, for three tasks only, which was what the time allowed. Blind replay is the same baseline as before; "new" replays the new demonstrations.

| Task | Policy, nothing | Replay, nothing | Policy, no spring | Old policy, all | Replay, all | **Retrained, all** | Replay of new demos, all |
|---|---:|---:|---:|---:|---:|---:|---:|
| `laundry_to_basket` | 18 | 17 | 12 | 16 | 13 | | |
| `pillow_on_bed` | 18 | 14 | 16 | 13 | 11 | 8 | 15 |
| `rubbish_to_bin` | 18 | 6 | 10 | 9 | 3 | **16** | 3 |
| `strip_sheet` | 29 | 22 | 30 | 29 | 12 | | |
| `sweep_crumbs` | 11 | 15 | 5 | 2 | 7 | | |
| `tidy_to_shelf` | 15 | 9 | 1 | 0 | 11 | | |
| `wipe_counter` | 26 | 11 | 10 | 5 | 2 | 2 | 3 |

What these say:

- **The robot stands without the spring.** Falls stay at 0-2 per 30 in every cell, about what they were with it. What the spring did was hold position: pressing on the counter pushes the robot back 15 cm, out of reach (traced on `wipe_counter`), and nothing brings it back. `wipe_counter` falls from 26 to 6 and `sweep_crumbs` from 24 to 15. When the player steps back in, as a person would, they recover to 14 and 21. Wiping still loses most: each stroke shoves the robot sideways and turns it, and a lighter press didn't change that, since the grip's load stays near 100 N either way.
- **Grip limits as enforced cost little on their own:** 0-3 per task. Most of the forces over 35 N were short spikes or pressing down, which the palm carries. They matter once dynamics vary: `wipe_counter` and `sweep_crumbs` then slip 200-500 times in 30 attempts, and lose the sponge or brush 13-29 times.
- **Randomized dynamics cost the most of any one switch for the scripted player.** It loses 4-7 per task on laundry, pillow, the sheet and wiping. The player reads true state and corrects as it goes; it still drops things.
- **Soft pillow and laundry cost nothing measurable.** This is with the hinged sections they have, which are not cloth.
- **Policies trained without realism don't survive it.** Under everything: `tidy_to_shelf` 15 → 0, `sweep_crumbs` 11 → 2, `wipe_counter` 26 → 5, `rubbish_to_bin` 18 → 9. `tidy_to_shelf` breaks already on the spring's removal (15 → 1), cause not traced. Only `strip_sheet` holds at 29.
- **Retraining under realism recovered one task of three.** `rubbish_to_bin` 9 → 16, against 3 for blind replay of the same demonstrations: a policy that reacts. `pillow_on_bed` 8 is under its own replay's 15, and `wipe_counter` 2 is no better than replay's 3. Those had 90 and 62 passing demonstrations, against 130 for the rubbish. Fewer passes, harder data: not enough here to say which.

Faults found and fixed on the way, so none of the numbers above carry them:
- Randomized masses without recomputing MuJoCo's derived constants blew up grips, and MuJoCo silently reset the robot to the origin. `rubbish_to_bin` fell to 11/142. Attempts now stop with `diverged` if MuJoCo resets; none of the runs above did.
- The same code restored the bin's and the basket's positions from the first attempt in each process, undoing their per-seed move.
- Ball-held tools counted slips as lost grips (\* above).

Video: `~/.cache/r1ai/avp_worlds/_previews/policy_rubbish_to_bin_realism.mp4`, the retrained rubbish policy under all four switches, seed 9006, a pass. Numbers: `~/.cache/r1ai/avp_training/real/ladder.md`.

## The R1 AIR

The owner's robot is an R1 AIR, not a G1. None of these seven tasks suits it as they're defined, for three reasons:

- **No hands to pinch with.** The app's R1 has fixed fists, and every task here but one starts with a pinch. Wiping, sweeping with a brush, rubbish, laundry, pillow, tidying and stripping the sheet all need a grip the AIR doesn't have. A gripper on the wrist would change that; no such hand was modelled here.
- **Four-joint arms, no wrist.** Unitree's own R1 AIR model (`sim/mujoco-web/public/assets/models/r1/r1_air.xml`) has shoulder pitch, roll and yaw, and the elbow: nothing past the elbow moves. The fist's angle follows from the forearm's. A hand can't be laid flat on a counter or turned under a pillow's edge. (An earlier version of this page said five joints with a wrist roll. That came from `avp/mac/r1_teleop.py`'s docstring and the R1 EDU model in `sim/household/r1.py`, not from the AIR.)
- **Its arms aren't reachable over Wi-Fi.** Over WebRTC the arm SDK answers 3203 (docs/robot.md). Arm streaming runs only on the robot, through `rt/arm_sdk`, behind the bridge's safety path, and nothing here goes near it.

Size is not the problem. In that AIR model, at its start pose, the shoulder is about 0.98 m off the floor against the G1's 1.04 m. The upper arm is 0.22 m, and the elbow to the end of the fist is at most 0.29 m (a bound from the collision shapes), against the G1's 0.39 m shoulder to wrist. These numbers come from the model, not from measuring the robot, and a counter (0.90 m) or a table would be in reach.

Of the library, the one that could fit is sweeping crumbs off a table with the **side of a fist** and no tool. A bare-hand sweep was the first version here; with the G1's open hand it cleared 3-5 of 8 crumbs in 80 s, before the brush replaced it. Without a wrist, the fist's side meets the table at whatever angle the forearm gives it: untested. A pushing task (a cup slid to a mark, a door pushed to) would fit too. Neither has been built for the R1.

## What this does not show

These are the assumptions the numbers below rest on. They are in the sim, in both the scripted player and the policy:

- **The pinch is a constraint.** A closed hand whose grasp point is within 6 cm of a thing welds to it (`scene.GRIP_REACH`; `house.py`'s is 11 cm), with a 0.2 s time constant (`manip.grip_tool`), and it never slips. No finger has to go round anything. Things a hand can grip don't collide with arms or hands at all: the hand's hull knocked them 1-3 m otherwise. *Within grip limits* below counts the passes whose grip stayed under 35 N and 5 N m; nothing enforces those limits, and a wipe's or a one-edge pillow's grip mostly doesn't stay under them.
- **The sheet is pinched** within 20 cm of the hand, with no limit on what it takes.
- **True state.** The player and the policy both read exact positions. No vision anywhere in this loop.
- **A spring holds the standing robot** (`house.hold_at`), up to 60 N and 20 N m at the pelvis, unless `spring_off`. See [Realism](#realism) for what it costs to take it away.
- **Rigid things.** Laundry and pillow are boxes. Crumbs are discs. Only the sheet is cloth.
- **One apartment, narrow starts.** Seeds vary things by 3-8 cm, the robot by 3-7 cm and 9 degrees, and a bin or basket by 6-10 cm. The worlds from real plans below are the only other layouts it has seen, and only in evaluation.
- **Arms yield on one route only.** The Safari route sets `mirror.arms_yield`: past 18 degrees of pelvis tilt the arms give way, so a blocked arm stops levering the robot over. These runs leave it off. Recordings say which in `meta.json`. It isn't in the state or the action, since the action is the wrist target before it.
- **The player isn't a person.** It is a script with tremor, drift and a set pace. Real people are slower, more varied and sometimes wrong, and BC does worse on that, by a margin nobody has measured here yet.

## Before any of this reaches a real robot

None of the following has been shown here. All of it would have to be true:

1. A grasp that real fingers make, in place of the weld. `grip_limits` makes the weld slip and let go beyond the Dex5's and the wrist's ratings, but it is still a weld that a hand within 6 cm turns on. No contact grasp with friction was tried here: making the Dex5's fingers close round a sponge or a pillow's edge stably is its own piece of work.
2. A policy on what the robot can sense: cameras and joints, not true positions of everything. Every number here has true state in it. Reading a crumb's position off a camera at this accuracy is its own project.
3. Physics that has been checked against the robot: friction, sponge and cloth, the arm's tracking and the balance policy's behaviour under load, measured on hardware and matched. `dyn_rand` now varies friction, mass, size, motor strength and latency by guessed amounts. Nothing has measured how far the robot is from the sim, so nothing says those ranges cover it.
4. No spring at the pelvis: `spring_off` does it, and the robot stands. It gets pushed off its stand when it presses on things, and something, a person or the policy, has to bring it back. Whether the real G1 is pushed the same 15 cm by the same press is unmeasured.
5. Real people's data: this is a script's, and BC usually does worse on people's.
6. A far wider test: kitchens it didn't train in, things it hasn't seen, moved furniture, and pass rates well above these: 60-90 % in a sim means a dropped or knocked thing several times out of ten.
7. A safe way to run it, through the bridge, its limits and its stop. Nothing here sends a command anywhere. These policies are for a simulated G1; this repo's real robot is an R1 AIR, which has 5-joint arms and is shorter, so these tasks' heights don't suit it, and no R1 version was built.
