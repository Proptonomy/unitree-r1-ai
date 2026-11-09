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

## What this does not show

These are the assumptions the numbers below rest on. They are in the sim, in both the scripted player and the policy:

- **The pinch is a constraint.** A closed hand within 11 cm of a thing welds to it (`house.GRIP_REACH`, `manip.grip_tool`), with a 0.2 s time constant, and it never slips. The hand doesn't have to reach round anything: the median grip closes a gap of several centimetres. A thing in the hand doesn't collide with that hand. The table's *within grip limits* column counts the passes whose grip stayed under 35 N and 5 N m; nothing enforces those limits.
- **The sheet is pinched** within 20 cm of the hand, with no limit on what it takes.
- **True state.** The player and the policy both read exact positions. No vision anywhere in this loop.
- **A spring holds the standing robot** (`house.hold_at`), up to 60 N and 20 N m at the pelvis. A real robot has no such thing.
- **Rigid things.** Laundry and pillow are boxes. Crumbs are discs. Only the sheet is cloth.
- **One apartment.** Seeds vary starts by a few centimetres. It is not a policy that has seen a kitchen it doesn't know.
- **Arms yield on one route only.** The Safari route sets `mirror.arms_yield`: past 18 degrees of pelvis tilt the arms give way, so a blocked arm stops levering the robot over. These runs leave it off. Recordings say which in `meta.json`. It isn't in the state or the action, since the action is the wrist target before it.
- **The player isn't a person.** It is a script with tremor, drift and a set pace. Real people are slower, more varied and sometimes wrong, and BC does worse on that, by a margin nobody has measured here yet.
