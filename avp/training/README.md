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

## What this does not show

These are the assumptions the numbers below rest on. They are in the sim, in both the scripted player and the policy:

- **The pinch is a constraint.** A closed hand whose grasp point is within 6 cm of a thing welds to it (`scene.GRIP_REACH`; `house.py`'s is 11 cm), with a 0.2 s time constant (`manip.grip_tool`), and it never slips. No finger has to go round anything. Things a hand can grip don't collide with arms or hands at all: the hand's hull knocked them 1-3 m otherwise. *Within grip limits* below counts the passes whose grip stayed under 35 N and 5 N m; nothing enforces those limits, and a wipe's or a one-edge pillow's grip mostly doesn't stay under them.
- **The sheet is pinched** within 20 cm of the hand, with no limit on what it takes.
- **True state.** The player and the policy both read exact positions. No vision anywhere in this loop.
- **A spring holds the standing robot** (`house.hold_at`), up to 60 N and 20 N m at the pelvis. A real robot has no such thing.
- **Rigid things.** Laundry and pillow are boxes. Crumbs are discs. Only the sheet is cloth.
- **One apartment, narrow starts.** Seeds vary things by 3-8 cm, the robot by 3-7 cm and 9 degrees, and a bin or basket by 6-10 cm. The worlds from real plans below are the only other layouts it has seen, and only in evaluation.
- **Arms yield on one route only.** The Safari route sets `mirror.arms_yield`: past 18 degrees of pelvis tilt the arms give way, so a blocked arm stops levering the robot over. These runs leave it off. Recordings say which in `meta.json`. It isn't in the state or the action, since the action is the wrist target before it.
- **The player isn't a person.** It is a script with tremor, drift and a set pace. Real people are slower, more varied and sometimes wrong, and BC does worse on that, by a margin nobody has measured here yet.

## Before any of this reaches a real robot

None of the following has been shown here. All of it would have to be true:

1. A grasp that real fingers make, in place of the weld: contact or a measured grip model, with slip, and the grip within the Dex5's and the wrist's limits on every task. Today it isn't on the pillow, the wipe or half the laundry.
2. A policy on what the robot can sense: cameras and joints, not true positions of everything. Every number here has true state in it. Reading a crumb's position off a camera at this accuracy is its own project.
3. Physics that has been checked against the robot: friction, sponge and cloth, the arm's tracking and the balance policy's behaviour under load, measured on hardware and matched, with randomized dynamics in training. None of that is randomized now.
4. No spring at the pelvis. `hold_at` holds the standing robot here; the real one has to stand by itself with its arms out, pushing on a counter.
5. Real people's data: this is a script's, and BC usually does worse on people's.
6. A far wider test: kitchens it didn't train in, things it hasn't seen, moved furniture, and pass rates well above these: 60-90 % in a sim means a dropped or knocked thing several times out of ten.
7. A safe way to run it, through the bridge, its limits and its stop. Nothing here sends a command anywhere. These policies are for a simulated G1; this repo's real robot is an R1 AIR, which has 5-joint arms and is shorter, so these tasks' heights don't suit it, and no R1 version was built.
