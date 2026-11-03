# Household simulation: a humanoid changing a bed, cleaning floors and the kitchen (plan and status, 2026-11-02)

The goal, as given: *simulate a humanoid robot changing bed sheets, duvet cover, pillow cases; using a real physics
simulator and the manufacturer's SDK, to establish how a humanoid robot will function in a real apartment, walking
around changing bed sheets, cleaning floor, kitchen.* Robots: Unitree R1 with hands, Unitree G1 with hands, maybe
others. Where to find robots, models and assets: docs/humanoid-sim-resources.md.
How professionals strip a bed (pillow out of its case, duvet out of its cover, sheet off, linen to the basket), the success criteria and robot recipes: docs/bed-stripping-research.md.
What a housekeeper's two hands and ten fingers do to take a pillowcase off and put one on (tracked from video: grips, apertures, hand separation, timings; a LeRobot-style human-motion dataset) and two-hand Dex5 recipes: docs/pillowcase-hands.md.
Recording people doing it in the simulation (a browser game: two hands over the bed with keyboard/trackpad, gamepad or webcam; duvet cover on and off; every attempt saved, replayed exactly and exported as LeRobot v2.1): [teleop-game.md](teleop-game.md).

## Status, night of 2026-11-03 (updated by the overnight session)

**Runs.** 1,000 simulations through the backend between 01:00 and 07:34 (907 on this Mac, 93 on the 4070 PC), plus
27 local test runs; the loop keeps adding about 3.5 a minute. The feedback loop (`sim/household/autoloop.py`, below) ran all night: <!--runs-->959 simulations rated by the loop as of 07:24 (866 on this Mac, 93 on the 4070 PC), plus the runs before the loop and the manual tests<!--/runs-->. Live view:
http://127.0.0.1:8790/?follow=latest on this Mac (the loop panel shows runs, passes, falls and the best run per task).

**The 4070 PC** (Njål's, `ssh gpu4070` over Tailscale) ran workers from 01:20 to about 02:40 (93 runs). Then it
restarted (at 04:00 it showed the Windows lock screen through RustDesk) and came back on Tailscale, but **sshd did not
start again**, so no workers since. To fix, on the PC in an administrator PowerShell:
`Set-Service sshd -StartupType Automatic; Start-Service sshd` (and log in once if Windows wants it). The loop probes it
with one run every 5 minutes and fills its 16 slots again as soon as ssh answers. Its link is relayed (DERP, London), so
workers stream thinned frames and scenes by hash.

**Stripping redefined (09:30, the user):** "strip the bed" now means both pillows out of their old cases, both duvets
out of their old covers, the sheet off, and the old linen in the laundry basket, not on the floor. The overnight
strip_bed passes below only took the sheet off (the R1 left it beside the basket): by the new definition nothing
passed yet. First results: holding the pillow through its case and side-stepping toward the foot brings it out
(bench 3-4 strokes; R1 100 -> 56 % in 5; a G1 uncase trial passed); duvets come out of their covers only slowly on
the robots (R1 100 -> 84 % in 8 pulls; the hand's grip slips; bench: one 1.8 m pull with the cover held empties it).

**What works** (passes both the measured checks and the vision judge):
- take the old sheet off the mattress (the old strip_bed): R1 every run, G1 about half;
- walk the apartment on its own head camera + lidar map, every room and back (`autonav`): both robots;
- **a full clean on its own sensors** (`autoclean`: find the way to the bedroom on the lidar + camera map, strip the
  bed, find the way to the kitchen, wipe the worktop, walk back): the R1's first run did all of it, sheet fully off
  the bed, 55 % of the worktop wiped, back at the start, no fall, 159 s of simulation (its contacts were the knees
  against the kitchen cabinet while wiping and the basket's rim). The G1 could not reach the sheet from where its
  navigation stopped and then fell in its first run; a later G1 run did everything but wiped 33.5 % of the
  worktop against the 35 % bar; both robots are in the loop;
- (earlier: wipe the kitchen counter, G1 53 %, R1 38 % of the worktop.)

**Passes since the last physics fixes (04:40-07:22), per task and robot:** strip_bed G1 19/22, R1 15/21;
autoclean R1 14/20 (G1 0/4, best 0.87); autonav R1 23/35, G1 8/37 (the loop is trying navigation settings, some
too wide for the bathroom door); duvet trial R1 2/47 (best G1 0.71); pillow trial R1 1/46; sheet trial 0/86.
G1 falls in that window: 37 of 200 G1 runs; R1: 8 of 245.

**Not yet passing as whole tasks:** duvet covers, pillowcases, the fresh bottom sheet. Skill trials (one item, about a
minute each) pass now and then: a G1 put pillow 2 fully into its case in one stroke (51 -> 94 %), the R1 reaches 96 %
of the pillow-trial score; the pillows do not yet get from the foot to the head of the bed. Best measured so far: <!--best-->duvet_cover:r1 score 0.3662 ([run](http://127.0.0.1:8790/?run=20261103-043341-502-duvet_cover-r1)); duvet_trial:g1 score 0.7133 ([run](http://127.0.0.1:8790/?run=20261103-070537-966-duvet_trial-g1)); duvet_trial:r1 score 1.0 ([run](http://127.0.0.1:8790/?run=20261103-064813-913-duvet_trial-r1)); pillowcase:g1 score -0.3045 ([run](http://127.0.0.1:8790/?run=20261103-044849-557-pillowcase-g1)); pillowcase:r1 score 0.3436 ([run](http://127.0.0.1:8790/?run=20261103-060254-775-pillowcase-r1)); pillow_trial:g1 score 0.5769 ([run](http://127.0.0.1:8790/?run=20261103-070537-967-pillow_trial-g1)); pillow_trial:r1 score 1.0 ([run](http://127.0.0.1:8790/?run=20261103-043849-518-pillow_trial-r1)); make_bed:r1 score -0.0706 ([run](http://127.0.0.1:8790/?run=20261103-045725-585-make_bed-r1)); sheet_trial:g1 score -0.008 ([run](http://127.0.0.1:8790/?run=20261103-064607-903-sheet_trial-g1)); sheet_trial:r1 score 0.0 ([run](http://127.0.0.1:8790/?run=20261103-044116-527-sheet_trial-r1)) (runs since the last physics fixes at 04:40; score: progress from the start toward the bar, 0..1, halved for a fall)<!--/best-->.

**What the night found** (each measured; details in the sections below):
- Start states were built in a side simulation without the bed frame, headboard and wall; in the real scene the draped
  covers started inside them and the contact forces flung both duvets 0.3-0.5 m and off the bed with no robot near.
  Fixed (VERSION 20): still after 5 s.
- Friction: a cover slides over its duvet more easily than the duvet slides on the bed. With one friction (0.8) every
  pull dragged the duvet along; covers now 0.35 with contact priority, the mattress's 0.9 wins for anything on it.
- Walking dead zones: the G1 does not move below 0.2 (forward and sideways), the R1 below 0.3 forward / 0.35 sideways.
  Short moves never arrived and sat out a 40 s timeout (50 s per stroke position); now about 4 s.
- With bodiless hands the cover goes from 49 % to 100 % in 4 strokes of 0.22-0.35 m. On the robot the fistful was
  mostly the hem hanging down the bed's side, which sprang back on release; gripping only cover lying on the mattress
  gave the first gains on the robot (G1 duvet 48 -> 65 % in 6 strokes).
- Pillowcase: pulling the whole opening past the pillow's bare end, pillow held: 48 -> 94 % (bench); stopping 4 cm short
  stalled at 80 %.
- A scoring bug: the duvet trial's check had no separate start value and was measured against itself, so every
  duvet trial scored 0 until 03:34 (the optimiser had nothing to climb). Scores are now signed: below 0 means the
  run left things worse than it found them.
- G1 falls (about two runs in three before 04:30, 3 in 10 after; the R1 0 in 19): fixed-time reaches swung a hand
  0.5 m in 0.2 s and tipped the body; the arms swung back fast after letting go; the waist bent to 0.25 rad with the
  arms out tipped it 10-16 deg before it stepped; an overloaded grip let go at once and the robot, leaning into the
  pull, fell. Now: hands at most 0.5 m/s on average, arms back min-jerk at most 0.8 rad/s, G1 waist pitch <= 0.15,
  carried strokes wait until the body is upright, overloaded grips slide instead of letting go.

## What is realistic

| Job | Physics needed | Reachable in simulation now? |
|---|---|---|
| Walk the apartment, through doors, to the bed, the kitchen | rigid bodies, a walking policy | yes: Unitree's own policies run in MuJoCo |
| Strip a flat sheet / duvet off the bed (grab a corner, pull, drop in a basket) | cloth, a pinch grasp | yes, with a simplified grasp (below) |
| Spread a new flat sheet over the mattress | cloth on a box, two-handed pull | likely, two arms, scripted |
| Fitted sheet over the corners | cloth stretched under tension over corners | hard: needs elastic cloth and precise bimanual moves |
| Duvet into its cover, pillow into its case | cloth inside cloth, self-collision, in-hand regrasps | **not with today's open simulators and controllers**: a research problem. Documented as a negative, with what fails |
| Wipe a counter, mop or vacuum a floor | contact force on a surface, "dirt" as particles | yes: a wiping tool held at a set force, dirt removed where it passes |
| Load a dishwasher, put away dishes | rigid grasping | yes for simple shapes |

"Establish how the robot will function" is answered just as well by a measured negative ("the R1's arm reaches 0.6 m
from the hip, so it cannot reach the far side of a 1.6 m bed without walking around it") as by a demo.

**The grasp is simplified.** Pinching cloth between fingers is unstable in every real-time simulator. Here a closed
hand near cloth attaches the nearest cloth vertices to the fingertip (a weld turned on and off), the same trick the
cloth-manipulation papers use. Everything else (the cloth's weight and drape, the robot's balance while it pulls,
reach, joint limits, torque) is physical.

## The setup

- **Simulator:** MuJoCo 3.17 on this Mac (`flexcomp` cloth). If cloth plus a humanoid runs much slower than real
  time here, Unitree's Isaac Lab sim (`unitree_sim_isaaclab`, G1 with Dex3 hands) on a rented GPU is the next step.
- **Manufacturer software:** Unitree's MuJoCo models (`unitree_mujoco`), Unitree's walking policies (`unitree_rl_lab`
  for the G1, Unitree's R1 packs and our `tools/wbc` policy for the R1), and Unitree's SDK (`unitree_sdk2py`) over
  the simulator's DDS bridge, so the task code talks to the simulated robot the way it would talk to a real one.
- **Robots:** G1 (29 joints) with its three-finger hands; R1 (Unitree's full model, 7-joint arms, no hands in
  Unitree's model): we fit it with the G1's hands, which is the "R1 with hands" Unitree sells as an option.
- **Apartment:** a bedroom (1.6 m double bed, bedside table, laundry basket), a doorway, a kitchen counter with a sink,
  floor dirt. Furniture shapes from NVIDIA SimReady where the licence allows (CC-BY-4.0).

## Ladder (each step a commit)

| Step | Done when | Status |
|---|---|---|
| 1. Resources | docs/humanoid-sim-resources.md | done 2026-11-02 |
| 2. Apartment scene | bedroom, bathroom, hall, kitchen-dining, living room in MuJoCo | done: 9.6 x 7 m apartment furnished with 40 NVIDIA SimReady models (sim/household/simready.py, all CC-BY-4.0); bed, dining table, textiles are boxes and cloth (none in SimReady) |
| 3. G1 walks in it | Unitree's G1 policy walks to the bed in MuJoCo | done: 0.48 m/s at command 0.5, 0.92 at 1.0, sideways 0.32 at 0.3; turning needs the wider command (below) |
| 4. Hands | G1 with hands; R1 with hands fitted | done: G1 (Menagerie, three-finger hands); R1 EDU with the G1's hands on Unitree's 816 arm-SDK net (section below) |
| 5. Cloth | a sheet on the mattress; steps per second measured at several cloth sizes | done (table below): limp cloth, local Mac, no GPU needed |
| 6. Strip the bed | the robot walks to the bed, grabs a sheet corner, pulls it off, drops it in the basket, without falling | done for both robots (2026-11-02): from the hall into the bedroom, pinch the sheet's foot end, walk back 2 m, the sheet comes fully off the mattress, side-step to the basket, let go. Only the held end lands in the basket (about 1 % of the sheet) |
| 7. Make the bed | a new flat sheet spread with two hands | |
| 8. Kitchen and floor | wipe a counter, clean floor dirt | counter done, floor not yet: G1 wipes 53 % of the worktop and moves 5 of 12 crumbs off it (2 into the sink); R1 38 %, no crumbs; neither falls |
| 9. Through the SDK | the same task driven over DDS with `unitree_sdk2py` | |
| 10. Duvet cover, pillowcase | attempt; record what fails | |

## Run it and watch it

```bash
scripts/household.sh setup          # once: models, Unitree's policies, the venv
scripts/household.sh                # web app, http://127.0.0.1:8790: task, robot and settings; Run; watch in 3D
scripts/household.sh drive          # drive the G1 yourself in a MuJoCo window: arrow keys walk and turn, Home/End arms
```

Each run is a worker process (`sim/household/worker.py`) that streams the scene and its movements as JSON lines; the
backend (`server.py`) stores them and relays them to the browser, which draws the robots, furniture and cloth in 3D
(three.js) live, and replays any earlier run at any speed. No video is recorded. Without video the simulation is
much faster: the kitchen task ran 46.6 simulated seconds in 6.3 s (7.4x real time); the bed task with cloth runs at
about 1-2x. A worker on another machine can post its lines to the same backend (`/api/runs/<id>/ingest`).

### The feedback loop, on two machines (2026-11-03)

```bash
cd sim/household
.venv/bin/python server.py &                     # the backend, http://127.0.0.1:8790/?follow=latest
.venv/bin/python autoloop.py --local 5 --host gpu4070=12 \
    --arms duvet_cover:g1,duvet_cover:r1,pillowcase:g1,pillowcase:r1,make_bed:g1,make_bed:r1,strip_bed:g1,strip_bed:r1
```

- **Workers anywhere.** A run with `"host": "gpu4070"` starts `worker.py` on that machine over ssh (`out/hosts.json`,
  not committed: ssh name, folder, python, environment) and its JSON lines come back through the ssh pipe; the
  backend writes the still frames it sends and rates the run itself. The second machine is a Windows 11 PC with an RTX
  4070 and a 14-core i5, reached over Tailscale; `autoloop.py` copies the task code there whenever it changes.
- **The reviewer.** Every run is rated by the backend (`judge.py`): the measured checks against the bars give
  pass/fail and a score 0..1 (each check's progress toward its bar, halved for a fall); the vision judge (a fresh
  Claude instance that sees only two still frames of the bed) is asked only when the measured checks pass, and a run
  passes only when both agree. Old linen is grey and fresh linen blue, as in the reference images, so the judge can
  tell a sheet from the mattress.
- **The feedback.** `autoloop.py` keeps every worker slot busy. Per task and robot it samples the next run's task
  parameters (each task's `PARAMS`: default and range, including the choice of method) from the best-scoring runs so
  far: the defaults first, a quarter of the runs random, the rest a mutation of one of the five best. Results go to
  `out/loop/results.jsonl`, the summary to `out/loop/state.json`, which the web app shows (runs, passes, falls, best
  score with a link to the run, the score of every run as a line, the most common failures). With `?follow=latest`
  the page switches to each new run as it starts.

**Making runs cheaper** (each measured on the M1 Max unless noted):

| change | effect |
|---|---|
| props the task does not touch fixed in place (57 free bodies: plates, chairs, kettle) | 2230 -> 1730 contacts, 20 % less time per step |
| the made bed's bottom sheet as a visual layer for the cover and case tasks (it was cloth doing nothing) | 750 fewer contacts; 2 s of simulation in 2.1 s instead of 5.35 s |
| furnish only the room the task needs (the bedroom for bed tasks) | 2050 -> 260 geoms; build 20 s -> 6 s (57 s on the PC); scene sent to the browser 6 -> 1.9 MB |
| SimReady collision meshes as their convex hulls, visual meshes decimated to 4000 faces (cached) | model 1 GB -> 0.4 GB, about 2 GB less memory per worker |
| runs start in the room (`"start": "room"`) | skips 30-40 s of walking in from the hall |
| onnxruntime on one thread | a G1 worker used about 3 cores for a tiny policy net |
| Windows: power throttling off for python (`powercfg /powerthrottling disable /path ...`) | workers started from the ssh service ran 3x slower (EcoQoS) |
| frames thinned in a buffer when the link is slow; scenes sent by hash | remote workers were blocked on a full pipe over a relayed link |

The physics itself (MuJoCo's C solver, about 90 % of the time) is not something a Rust rewrite would speed up; what
helped is giving it less to do. The GPU versions (MJX, MuJoCo Warp) batch thousands of copies of one model, which
suits training a policy rather than these scripted runs. Both are now measured: see the next section.

## GPU and CPU benchmark (2026-11-03)

All on the 4070 PC (i5-13600KF, 6 P + 8 E cores, 20 threads; RTX 4070 12 GB) while the feedback loop's workers ran.
`sim/household/perf_bench.py` runs a task's own code with the arguments worker.py gives it (bedroom only, start in
the room), with MuJoCo's stage timers (`set_mjcb_time`) and the Python side timed, and saves every cloth vertex at
5 s so an option can be compared with the baseline. `sim/household/gpu_bench.py` loads the same compiled model
(`perf_bench.py <task> --export`) in MuJoCo Warp. Physics agreement is judged against a **chaos floor**: the same
run with 1e-4 m/s noise on the start velocities. An option whose cloth moves further from the baseline than that
floor has changed the physics, not just the rounding.

**Where the time goes** (G1, 30 iterations, 4 ms step; shares of `mj_step`):

| scene | ms per step (PC idle / busy) | solver | narrowphase collision | building constraints | rest | Python outside `mj_step` |
|---|---|---|---|---|---|---|
| duvet_trial (4 cloths, nv 799, ~600 contacts) | 5.1 / 6.4-7.3 | 53 % | 29 % | 13 % | 5 % | 3 % |
| pillow_trial (2 cases, nv 517, ~470 contacts) | 2.0 / 2.9 | 68 % | 13 % | 13 % | 6 % | 4-5 % |
| strip_bed (sheet, nv 1117, ~1370 contacts) | 5.2 / 5.7-12 | 73 % | 10 % | 13 % | 4 % | 3 % |
| duvet_trial, R1 (busy PC only) | 3.1-4.0 | 45 % | 35 % | - | - | 4 % |

- In duvet_trial and pillow_trial the CG solver **uses all 30 iterations** on every island at nearly every step
  (88.6 of 90 and 75.6 of 75.6 per step), so it never stops early on tolerance. strip_bed's 35 islands average 4
  iterations: most are small and settled.
- Python outside `mj_step`: policy (observation + ONNX) 1-2 %, PD law about 1 %, arm IK under 1 %, the browser stream
  (frame + JSON) about 1 %. Broadphase, kinematics and inertia are under 3 % together.
- With the loop busy, the same run is up to 2.3x slower (shared hyperthreads, E cores). The stage shares above hold
  either way.
- The PC's load was sampled 192 times during the benchmark: **mean 51 %**, under 20 % a quarter of the time, 80 %
  or more a quarter of the time. The "16 workers" leave about half the machine idle on average.

**Cheap CPU options** (ms per step against the baseline in the same round; cloth distance from the baseline at 5 s
against the chaos floor):

| option | speed | physics |
|---|---|---|
| `mju_threadpool(d, 4)` (MuJoCo's own threads; islands solved in parallel) | duvet -38 %, pillow -34 to -38 %, R1 duvet -21 to -28 %, strip_bed -2 % (one big island) | **bit-identical** (0.0 cm everywhere). The pool sleeps rather than spins: pillow_trial used 1.15 / 1.57 / 1.75 CPU-seconds per wall-second with 0 / 2 / 4 threads, i.e. 10-16 % more CPU in total for a 20-37 % shorter run |
| 2 or 8 threads | 2: -20 to -33 %; 8: no better than 4 | identical |
| solver iterations 15 | -20 to -50 % | changed: duvet 8-21 cm (floor 1-8), pillow case 45 cm (floor 5.5), sheet 3.5 cm (floor 0.2) |
| solver iterations 10 | -45 to -75 % | broken: cloth 0.6-2.4 m off, pelvis 45 cm |
| timestep 5 ms (4 physics steps per policy step) | 20 % fewer steps (pillow_trial: +15 % simulated time per second) | changed: duvet 8-18 cm, pillow case 36 cm |
| 15 iterations + 5 ms | pillow_trial 2.1x faster | changed: pillow case 1.4 m off |
| pyramidal cone | none | duvet_trial ended at 0.08 s (the task's fall/instability stop); others changed |
| noslip 3 iterations | up to 2x slower (pillow_trial) | changed |
| islands off | about 5 % (pillow_trial) | changed |
| sleeping (`mjENBL_SLEEP`) | -17 to +8 %, within the load noise (strip_bed: 35 islands -> 5, same time) | identical |
| Newton solver | 3-12x slower (converges in 12-25 iterations, but each is far dearer) | changed |
| libccd narrowphase (`mjDSBL_NATIVECCD`) | inconsistent | changed (duvet 9-21 cm) |

The one free speed-up is MuJoCo's thread pool. The exact change (sim.py, after `self.d = mujoco.MjData(self.m)`):

```python
import os   # at the top of sim.py

if (n := int(os.environ.get("R1AI_MJ_THREADS", "0"))) > 0:
    mujoco.mju_threadpool(self.d, n)   # islands solved in parallel; results bit-identical (perf_bench.py)
```

It speeds up one run, not a full machine: on a saturated machine the extra 10-16 % CPU lowers runs per hour. Use 2
threads per worker where cores are idle (the PC is idle about half
the time, see above), and check the loop's runs per hour before and after. Fewer iterations or a 5 ms step change the
cloth more than the chaos floor does. They would have to be tested on task outcomes (the loop's own scores, about ten
runs each), not on speed.

**GPU (MuJoCo Warp 3.17 + NVIDIA Warp 1.19, native Windows, own venv in C:/r1ai/gpu).** pip wheels, CUDA 13.
`put_model` accepts every scene: flex cloth, flex equality constraints, cloth-cloth contact, contact priority, mesh
collision and implicitfast all load. Kernels compile once (a few minutes for the cloth scenes), then come from a cache. MJX would need JAX with CUDA,
which has no native Windows wheels (WSL2 only), so it was not tried.

| scene | 1 world | best batch (12 GB) | the PC's CPU, all cores | agreement with CPU after 0.2 s (cloth, mean) |
|---|---|---|---|---|
| duvet_trial | 220 steps/s (0.9x real time) | 256 worlds: 32-43x real time (512 out of memory with `njmax` at 1.5x the start's 4468 rows; the most used was 1240, so a tighter `njmax` fits more, but world-steps/s was already flat from 64 to 256) | about 10-16x (16 workers at 0.6-1x) | 6-9 cm vs floor 0.7-0.9; 2-3.5 cm with the contact cap raised |
| pillow_trial | 250 steps/s | 256-512 worlds: 50-54x | about 20-30x | case 7 cm vs floor 1.9 |
| strip_bed | 86-131 steps/s | 64+ worlds: 4x (flex contact buffer overflows, contacts dropped) | about 11x | sheet 2.4 cm vs floor 0.3, with contacts dropped (the overflow already at 1 world; `naconmax` in `put_data` not raised) |
| robot alone in the bedroom (no cloth) | 280-370 steps/s | 2048 worlds: **710x real time** (177 000 steps/s) | about 170x (3000 steps/s per core) | **identical** (0.0 cm; a static-pose test, the pelvis moved 2 cm under constant controls) |

Why the cloth differs: MuJoCo Warp keeps at most 50 contacts per (cloth, geom) pair. A farthest-point filter picks
which ones. CPU MuJoCo keeps them all: cover-duvet 360 contacts on CPU, 50 on GPU; cover-bed 251 vs 45; sheet-pillow
116 vs 22. Raising the cap in a patched copy (`MJ_MAXCONPAIR` in the flex path only) brings cover-duvet to 181. Agreement
improves to 3-4x the floor, but the cloth-bed contacts stay at 45 and speed does not change.

So for the household tasks the GPU would be at most 2-3x the PC's CPU, and the cloth would behave differently. Even
that needs every run of a batch to share one model and step in lockstep, with the walking policy, IK, pinch and task
script batched on the GPU too. Today each run is a Python script with its own branches. The GPU pays off for the
robot without cloth, where results match exactly and it is 4x the whole CPU at 2048 worlds: training or evaluating
walking and arm policies, and the walk-in parts.

**Rust:** not worth it. 93-97 % of a run's wall time is inside MuJoCo's C (`mj_step`). Everything Python does adds
3-7 %: the policy, PD, IK, pinch checks and stream encoding. The largest single item, the ONNX policy, is already
native code. If stream encoding ever matters, orjson would cover it.

**Recommendation:** keep the cloth tasks on CPU MuJoCo. Turn on the thread pool with 2 threads per worker, and fill
the PC's idle half (more workers, or the thread pool). Use the GPU for robot-only work (policy training and
evaluation) and not for cloth. The solver iteration count is the one big knob left (the solver is 53-73 % of the time
and always at its cap). Try `solver_iters` 20 as a loop arm against 30, judged on task scores.

GPU cloth simulators surveyed (MuJoCo Warp contact cap, Newton VBD, Isaac, Genesis, IPC) and tested on the 4070: [gpu-cloth-research.md](gpu-cloth-research.md).
Isaac Sim 6.2 as a second engine (Unitree H2 + SharpaWave hands, pillow_off / pillow_on, `engine: isaac`): [isaac-sim.md](isaac-sim.md).

## Standard method for cloth benches (2026-11-03)

Cloth benches without the walking robot (the pillow bench first, later duvet and sheet benches) run **batched on the
4070's GPU** in MuJoCo Warp, and their results are confirmed on CPU MuJoCo. Both run the same exported model:
`export_bench.py` writes it from `pillow_bench.Bench`, `batch_bench.py` runs the bench's verbs over 256-1024 worlds
with one parameter set per world, and `--cpu-check` reruns some of those worlds on CPU next to CPU's own chaos floor.
Commands, sizing and the acceptance rule are in [sim/household/gpu_cloth/README.md](../sim/household/gpu_cloth/README.md).
The GPU ranks and screens; a setting that drives a decision is confirmed on CPU. Stock MuJoCo Warp's cloth contact is
softer than CPU's (one contact per point instead of 4-5 duplicates) and passed strokes CPU fails, so the GPU runs with
`--dup 4`, calibrated against CPU by `calibrate_dup.py`. Full tasks with the robot stay on CPU MuJoCo (thread pool, the
loop's workers).

## Results (2026-11-02, furnished apartment)

| task | robot | outcome | simulated / wall time |
|---|---|---|---|
| strip the bed | G1 + hands (Unitree rl_lab velocity net) | sheet fully off the mattress (6 % left after the pull, 0 % at the end), 1 % in the basket, no fall | 47.5 s / 56 s |
| strip the bed | R1 EDU + hands (Unitree 816 arm-SDK net) | sheet fully off (12 % after the pull, 0 % at the end), 1 % in the basket, no fall | 59.6 s / 72 s |
| wipe the counter | G1 | 53 % of the worktop wiped, crumbs 12 → 7 on it (2 in the sink, 3 pushed off), no fall | 152 s / 72 s |
| wipe the counter | R1 | 38 % wiped, no crumb moved off, no fall | 153 s / 59 s |

Four runs in parallel on an M1 Max. "In the basket" counts cloth points inside it: only the end the robot holds lands
there; gathering the whole sheet is the next step.

What it took (each a measured failure first, all in sim/household): pull without lifting (lifting the pinched end
tipped the G1 onto the bed); straighten the waist before walking (a held bend pitched it over); a 20 N slip limit on
the pinch, and standing still before letting go (a sudden slip while leaning back threw it over backwards); never
turn with the sheet in hand (it wraps round the legs; the G1 tripped): side-step instead; keep the elbow over the
counter edge (else it catches and the hand never arrives); hold the sponge by a ball joint, not rigidly; a 60 g
sponge (SimReady's 20 g went numerically unstable on the hold); stop on any MuJoCo instability warning (MuJoCo resets
the state silently, which once teleported the robot to the room's corner).

## Own sensors and autonomous navigation (2026-11-03)

`sim/household/sensors.py` gives the robot a head camera and a lidar from its own pose in MuJoCo;
`sim/household/autonav.py` (task `autonav` in the web app and the loop) walks the whole apartment on them: from the
hall to the bedroom, bathroom, kitchen + dining and living room, and back to the start.

**Sensors.** Both see the world only (the robot's geoms are moved out of the cast/render's groups for that moment).

| | G1 | R1 |
|---|---|---|
| camera | RealSense D435 as in Unitree's g1_29dof URDF (`d435_joint`: head front, 48 deg down), 87 x 58 deg pinhole, 320 x 186, RGB + depth | the head camera as `src/r1ai/simworld/render.py` models it: 1.05 m up, 20 deg down, 146 deg equidistant fisheye, 320 x 180, RGB + depth (rendered pinhole and remapped; pixels beyond 78 deg off axis are black) |
| lidar | Livox MID-360 at the URDF's `mid360_joint` (1.25 m up), modelled upside down so it sees -52..+7 deg; 6 rings x 180 azimuths (2 deg, shifted each scan), 2 cm range noise | **hypothetical**: our R1 AIR has no lidar (docs/robot.md: the connector is empty); the same MID-360 on top of the head (1.23 m) |
| rates (sim time) | lidar 10 Hz, camera 2 Hz | same |

Cost on the M1 Max: a 1080-ray scan 3 ms (`mj_multiRay` on the collision geoms), camera RGB + depth 25-30 ms (the
first render is slow, about 0.7 s), a plan 12 ms. With the sensors on, a run goes about 2.5-3x real time while 30 other
workers share the machine (without cloth the walking alone is about 7x). To the browser goes one `{"type":"sensor"}`
line a second: pose, 360 lidar returns, the camera as a 320 px JPEG, and every 5 s the map as a PNG (about 1 MB per
90 s run; the scene line is 8 MB). The web app shows the camera and the map in a corner of the 3D view and the lidar
returns as red points.

**Navigation.** Only the sensors and odometry: a 5 cm log-odds grid (a return 0.08-1.9 m above the floor is an
obstacle; the part of a ray below 0.3 m clears the cells under it, since anything the robot could hit there would
have stopped it; camera depth adds the near floor the head lidar cannot see), A* over it with obstacles grown by
0.3 m and a cost for passing closer than 0.6 m (paths keep to the middle of doors), unknown cells allowed at 1.5x
cost, planned again every 0.5 s and when a scan shows something in front. Each room is given as one point in world
coordinates ("go to the bedroom"); walls, doors and furniture are not. The robot walks with velocity commands to
Unitree's policy like `Sim.walk_to`, aiming 0.45 m along the path, turning on the spot above 0.6 rad of heading
error, and backs out of tight spots (the bathroom) instead of turning there. Odometry is the sim's exact base pose:
a real robot would need lidar odometry (FAST-LIO or similar on the MID-360). Ground truth is used only to measure.

| robot | rooms reached | back at start | collisions | sim / wall time | walked | closest pelvis-obstacle | map: floor seen free / free cells wrong |
|---|---|---|---|---|---|---|---|
| G1 | 4 / 4 | yes | 0 | 90 s / 29-40 s | 31 m | 0.25 m | 88 % / 3.9 % |
| R1 | 4 / 4 | yes | 0 | 76 s / 26 s | 27 m | 0.29 m | 87 % / 3.8 % |

Both pass the run's checks (every room, back at the start, no contact with anything but the floor, no fall); the R1
also passes with the living room before the kitchen (74 s). Runs are deterministic (seeded lidar jitter,
deterministic physics), so one pass is reproducible but says nothing about how robust it is; that is what the
loop's PARAMS sampling is for. Where it is marginal: the G1 turns slowly (0.26 rad/s at the largest turn command
with a forward creep, 0.08 m drift in 3 s; 0.28 m without the creep) where the R1 turns at 0.79 rad/s, so the
0.8 m bathroom door and the bathroom itself (0.85 m between the washer and the vanity) are tight for it: the G1
with the bathroom first, or with obstacles grown by 0.35 m, brushes the door jamb or the vanity (1-4 contacts of a
few ticks each); so did changes that shortened the aim point or treated slow turns as progress. The R1's 816 net
does not walk backwards at -0.25 m/s (0.03 m in 2 s; 0.19 m/s at -0.35), so backing out uses -0.35. The scene has
no ceiling, so the camera sees black above the walls.

## Duvet cover and pillowcases (2026-11-02/03, in progress)

**Done when** (the bar for "changing the bed"): the sheet covers at least 80 % of the mattress, at least 90 % of the
duvet's length is inside its cover, at least 90 % of each pillow is inside its case, the duvet and both pillows lie on
the bed, and the robot does not fall; on both robots.

**The cloth.** A cover or a case is a bag (`sim/household/bags.py`): two cloth layers sharing their vertices along
three edges, open at the fourth; the duvet is a cloth grid inside it (cloth-on-cloth contact works in MuJoCo 3.17:
about 1,500 contacts between duvet and cover), pillows are rigid boxes. A 9 x 11 cover grid with an 8 x 10 duvet runs
at 0.7x real time on its own; everything together with a robot at about 0.2-0.4x.

**The method, measured with bodiless "hands" first** (pin a point of cloth to a moving target). *These rows were
measured on rubber cloth* (before linen VERSION 21 the cloth's edge constraints were off, and a cover stretched 20-35 %
under a pull): the "duvet moved 7.5 cm" results came from the hem stretching while the bottom layer under the duvet
barely moved. On inextensible cloth the duvet lies on the cover's bottom layer (no contact with the mattress), so a
pull on both layers carries a free duvet along: one hand must hold the duvet. The test since VERSION 23 is that held
pull (2026-11-03, sim/teleop/cloth_bench.py; see "Cover grid" below).

| what | result |
|---|---|
| pull the whole opening of a started cover (both layers) 0.3 m a stroke | 42 % -> 100 % in 4 strokes, duvet moved 7.5 cm (rubber cloth; on VERSION 22 the duvet moves 0.24-0.30 m per stroke with the cover and inside stays 0.56) |
| two narrow grips (two points on the top layer) | nothing: the rest of the opening stays |
| the two corners | nothing: they spring back |
| two hand-wide grips of both layers, hands +-0.3 m | 42 % -> 100 % in 7 strokes, no pin needed (rubber cloth) |
| from one side of the bed only | stalls at 45 %: the sides have to take turns |
| from the sides, grips 5 and 25 cm in from the edge, sides taking turns | 42 % -> 100 % in 8 strokes |
| robot-style grips (the points within 0.35 m of a hand, at most 10), the sheet underneath, 0.4 m strokes | 42 % -> 88 % in 8, 91 % in 12; peak pull 12 N per hand |
| pillowcase, pillow held, whole opening | 37 % -> 100 % in 3 strokes |
| pillowcase, pillow free | about 90 %, wobbling; the case slides along with the pillow |
| pillowcase, one hand per stroke on one half of the opening, halves taking turns | 95-99 % in 5-6 strokes |
| pillow lifted upright by its bare end | fails: the pillow comes straight out of the case, which stays on the bed |

**Cover grid (linen VERSION 23, 2026-11-03).** With inextensible edges (VERSION 21+, EDGE_SOLREF 0.008 in 22) the
5-point cover grid clamped the duvet: bags.bag_points puts the side seams at mid-height and the first inner column
(21.5 cm in) at +-gap, so over the duvet's long edges the top layer was ~1 cm up where the duvet's and the cover's radii
need 2.8 cm. The cover squeezed the duvet with 150 N (the duvet weighs 8.8 N), the fully-on cover tented to 1.05 m
(duvet top 0.92 m; flat is 0.61), and a pull with the duvet held slid at the fist's 40 N. Measured in the teleop scene
(sim/teleop/cloth_bench.py, settle 10 s with nothing held; the whole opening pulled 0.3 m x 5):

| variant | fully-on cover after 10 s: duvet top / cover peak | squeeze | pull, duvet held: inside per stroke |
|---|---|---|---|
| 5 points across (VERSION 22) | 0.92 / 1.05 m | 150 N | 0.61 0.63 0.50 0.0 0.0 (peak 68 N) |
| cover friction 0.1 / 0.05 | 0.71 / 0.66 m | | start states already slide off while preparing (0.49 / 0.27) |
| duvet 0.66 m wide | 0.76 / 0.91 m | | |
| 7 points across | 0.69-0.72 / 0.76 m | | |
| **9 points across (VERSION 23)** | **0.634 / 0.681 m, still** | **53 N** | **0.62 0.72 0.76** 0.65 0.54 (~25 N) |
| edges off | blows up (cover peak 39 m) | | |

Free (nothing holding the duvet) every variant carries the duvet along. 9 points costs about twice the cover's contacts
(169 vertices, was 85). The held pull's late drop is the cover's closed end pulled past the held duvet's head end:
cloth-on-cloth penetration under a kinematic hold, a known limitation.

**Nordic duvet (linen VERSION 24, 2026-11-03).** `linen.NORDIC`: a 1.40 x 2.00 m, 1.1 kg duvet, 8 cm thick and soft
(priority 2 so its soft contact applies against the cover), in a 1.45 x 2.05 m, 0.65 kg cover with a 7 cm layer
gap, 13 x 11 grid. It settles flat in its cover, and a scripted player with honest grips puts the cover on (0.41 -> 0.92
in 10 strokes), but it runs about 3.5x slower than the 0.74 m duvet. Used by the teleop game (docs/teleop-game.md, "The
cloth"); the robots' scenes keep `linen.S` (its XML is unchanged by VERSION 24; only the cache keys changed).

**On the robot, what went wrong first and what it took** (each measured):
- Start states. A started cover/case is made by running the job backwards in a small side simulation and cached
  (`sim/household/linen.py`). Dragging a case's opening back while lifting it scrunched the case on top of the pillow;
  holding only the duvet's foot let the cover drag its head end into a 30 cm pile; letting the bunched cover go at once
  made it spring back and tent the duvet. Fixes: drag level, hold the whole duvet, let the bunch settle before saving.
- Cloth on cloth on cloth: with the sheet in contact with the duvet stack, the stack curled up and crept off the bed by
  itself. The sheet is kept out of contact with the duvet, cover and cases (it still touches the mattress, the robot
  and rigid things).
- A grip is a fist: a hand takes the points within 0.35 m on the cover's 22 cm grid (2-3 per layer) and holds them as
  one, released above 60 N for the hand (a two-finger pinch: 20 N per point). Measured pulls needed under 12 N.
- Sweeping the arms only lifted a flap of the cover that fell back; holding and side-stepping is how the real G1 makes
  its long pulls (80 % of them sideways along the bed: docs/unitree-bed-dataset.md), so the robot side-steps.
- **The arms and hands pass through cloth** (they still collide with furniture, rigid objects and the robot's body):
  sweeping over the bed while reaching, they shoved the bunched cover and the cases out of place before every grip, and
  strokes that worked in the bench did nothing on the robot. This is the second simplification, next to the pinch.
- Carrying a pillow at arm's length, or with both hands welded to it, tipped the G1 over: pillows are slid up the bed
  instead, held by one hand from the side.

## What we measured (2026-11-02)

**Cloth speed** (M1 Max, a 1.6 x 2.0 m sheet on the bed, the G1 standing next to it):

| cloth model | solver | grid | speed |
|---|---|---|---|
| with bending stiffness (needs the `discrete` integrator) | Newton | 14 x 12 | 0.22x real time |
| with bending stiffness | Newton | 20 x 17 | 0.04x |
| limp (edge constraints only), no robot | Newton | 20 x 17 | 0.24x |
| limp, no robot | CG, sparse | 14 x 12 / 20 x 17 | 1.75x / 0.8x |
| limp, with the G1, the default | CG, sparse | 16 x 18 | about 0.6-0.7x |

Bed sheets are limp, so the limp model is the default. A rented GPU is not needed for this; it would be for many
cloths at once (MuJoCo's GPU version, or Isaac Lab).

**Driving Unitree's G1 policy with our own arms** (`unitree_rl_lab` velocity v0, 29 joints, all of them commanded
by the network):

- **The policy must be shown its own arm targets.** It sees every joint; when the arms are where *we* put them, it is
  outside its training and starts stepping: 0.41 m of drift while one arm reached for a sponge. Feeding it its own arm
  targets for the overridden joints (the arms' real weight still reaches it through the body) cut that to 1 cm, hand
  within 2.4 cm (`g1.py`, `mask_override`).
- **Arm gains:** the policy's own arm gains (kp 40, kd 10) sag 0.2-0.4 rad under gravity. With Unitree's arm-SDK style
  gains (kp 80, kd 2) plus gravity feed-forward the joints track within 0.04 rad.
- **Turning:** the deploy config clips the turn command to 0.2 rad/s, where this network hardly turns (0.018 rad/s).
  It turns from about 0.5: 0.8 with a 0.1 m/s creep gives 0.24 rad/s with 0.1 m drift in 3 s; 1.2 gives 0.58 rad/s
  but drifts 1 m. With this the kitchen route took 16 s instead of 40 s.
- **Reaching through furniture pushes the robot away.** A straight hand path from the hip to a point on a counter or a
  mattress goes through the edge; the arm then shoves the robot back (1.2 m). Hands now go up, across, then down.
- **Bending the waist with the arms out tips it over.** A 0.5 rad forward bend to reach the sheet hanging below the
  mattress tipped the G1 onto the bed. The waist is limited to 0.25 rad under an arm override; the sheet is taken on
  top of the mattress (0.55 m), where the hands hang anyway.
- **Counter height:** a 0.9 m counter is at the 1.32 m G1's chest. Its right hand cannot reach more than about
  0.3 m across its body at that height (errors of 0.3-0.7 m), so wiping a counter means short strokes and stepping
  sideways, as a short person would. Same finding for the R1 (about the same height).
- **R1 EDU:** Unitree's default walking net (811) falls as soon as the arms are taken over; the arm-SDK net (816)
  carries both arms reaching forward while walking (section below).

## R1 (EDU) with hands

`sim/household/r1.py` (`R1`, `r1_spec()`): Unitree's R1 EDU model (`R1_C++.xml`, 24 joints, as vendored in
`sim/mujoco-web`) with the G1's three-finger hands fixed to the end of each `*_wrist_roll_link` (the R1 EDU has no
hands in Unitree's model and only a wrist roll; the hand body is named `*_wrist_yaw_link` so `manip.py`'s grasp
sites, pinch and tool welds work unchanged). Unitree's R1 firmware policies run in Python as
`sim/mujoco-web/src/core/drivers/r1_fw.ts` runs them (packs read from the zips in `~/.cache/r1ai/policy-packs/r1-all`,
nothing committed): 10-frame history, firmware stick shaping and slew, turn/run nets, motor-space ankle damping.

Measured 2026-11-02 on a flat floor (MuJoCo 3.17, 2 ms; the 816 rows repeat within 0.01-0.02 m/s at the apartment's
4 ms CG settings), steady speed over the last half of each phase. "Arms forward" overrides both arms to reach
forward at hip height, as at a bed:

| | 811 AmpLocomotion (EDU default, full-body net) | 816 ArmSdkLocomotion, shipping net (1.0.2.154), fed a command | 816 from 1.0.2.223 (policy_32.5k) |
|---|---|---|---|
| stand 3 s | 0.73 m | 0.73 m | 0.73 m |
| forward, half stick | 0.38 m/s (browser sim / bench: 0.35) | 0.20 m/s (cmd 0.25) | 0.00 (cmd 0.25: dead zone, browser sim 0.02) |
| forward, full stick | 0.88 m/s (bench 0.71; the browser sim notes 10-20 % too fast at speed) | 0.52 m/s (cmd 0.5) | 0.53 m/s (browser sim 0.49) |
| turn, full stick | 2.48 rad/s (turn net, cmd 2.5) | 0.81 rad/s (cmd 0.8) | 0.80 rad/s |
| sidestep, full stick | 0.52 m/s (cmd 0.6) | 0.36 m/s (cmd 0.4) | 0.36 m/s |
| arms forward, standing | **falls at once** | stands | stands |
| arms forward, walking half / full | falls | 0.30 / 0.54 m/s | 0.19 / 0.53 m/s |

811 is a whole-body net: it drives the arms itself, and overriding them topples it. The 816 nets drive only the legs
and waist (14 actions) and leave the arms to an arm-SDK client, so they are the ones for manipulation; `R1` defaults
to the shipping 816 net fed a command (`policy="816_154", feed_cmd=True`). **That is a simulation-only setting:** on
the shipping firmware 816 forces the walking command to 0 (docs/community-firmware-and-sim.md), so on a real R1 EDU
the arms can be driven while it stands, not while it walks, until the firmware changes. Hand mass: about 0.78 kg per
hand (the G1's), not something these nets were trained with; 816 carried it without trouble.

## Five-finger hands: Unitree Dex5-1 (2026-11-03, option, not the default)

![Dex5-1 on the G1 and the R1, open and closed; red: the grasp site](img/household-dex5-hands.png)

`Sim(hands="five")` (worker setting `"hands": "five"`, default `"dex3"`) swaps the three-finger Dex3 for Unitree's
**Dex5-1** on both robots (`sim/household/dex5.py`). The model is Unitree's own URDF (`unitree_ros`,
`robots/dexterous_hand_description/dex5_1`, BSD-3); `fetch.sh` fetches it into the cache and nothing is committed.
Each hand has 20 joints, all PD-driven (on the real hand 16 are motor-driven and 4 are coupled), and weighs 1.0 kg,
the same as Unitree's spec sheet. That is 0.45 kg more at each G1 wrist than the Dex3. The hand is fixed at the
wrist flange where the Dex3 palm sat. The grasp site sits where the thumb tip meets the index and middle fingertips
in the closed pose: 0.157 m along the hand and 0.08 m toward the palm. Hand bodies are named
`<side>_hand_<finger>_<k>_link`, so they pass through cloth like the Dex3 did.

Measured with one run each (`start: room`, default task parameters), five fingers vs Dex3:

| | G1 five | G1 Dex3 | R1 five | R1 Dex3 |
|---|---|---|---|---|
| stand 5 s: max tilt | 1.0 deg | 1.7 deg | 1.6 deg | 1.4 deg |
| walk 1 m and back: max tilt | 18.7 deg | 8.4 deg | 5.6 deg | 6.0 deg |
| strip_bed: sheet on the bed at the end | **fell** at 30 s (lifting the sheet held in both hands) | 0 %, no fall | 0 %, no fall | 0 %, no fall |
| pillow_trial: case 2 inside (start) | 0.17 (0.52) | 0.20 (0.51) | 0.00 (0.42) | 0.86 (0.51) |
| pillow_trial: case 1 inside (start) | 0.60 (0.61) | 0.00 (0.61) | 0.60 (0.61) | 0.59 (0.61) |

The five-finger hands change what happens in the tasks. With the Dex5, both G1 hands pinched the sheet, where the
Dex3 pinched with only one (1 + 1 vertices vs 0 + 1). With both hands loaded and the heavier hands, the lift that
follows the pull tipped the G1 past the balance reflex. On the R1 with the Dex3, the pillow slipped out of the hand at
each stroke (5 "tool slipped" events), and case 2 still ended 86 % on. With the Dex5 the pillow held and the case
pinches caught 3 to 6 vertices, but case 2 came off. The task parameters were tuned with the Dex3, so the default stays
`dex3` until the loop has tuned them for five fingers. Remote workers need the Dex5 files in their cache (run
`fetch.sh` there) before they run with `hands: five`.

## Single-pillow scenes (pillow_off, pillow_on), 2026-11-03

`sim/household/pillow_scenes.py`, worker tasks `pillow_off` and `pillow_on`: a small 1.0 x 2.0 m bed, one pillow, the
robot starting square to it at the bed's long side (from the foot the far end of the pillow was out of the R1's reach,
and walking up stopped 0.19 m short).

- **Measure:** `inside()` is the share of the pillow's length the case encloses (cloth both above and below, in the
  pillow's own frame). The old along-the-bed measure (`bags.covered`) read 97 % for a pillow on the floor beside the
  case and 4 % for a case turned 90 degrees still wrapped round the pillow.
- **pillow_off works with five-finger hands** (R1, `hands: five`): the left hand grips both layers of the case 12 cm in
  from the closed end and draws it toward the head, the right holds the pillow and draws it toward the foot; the case
  is off in 3 strokes, the pillow stays on the bed (run 20261103-122620-219, all checks pass). Pulling the opening
  (the first method) only pushes the case further on. Fragile: 4 of 9 nearby settings pass; the failures drag the
  pillow off the bed or the case rides along with the pillow. dex3 hands: not yet.
- **pillow_on does not work yet:** the hand at the opening catches 0-3 points of the top layer, so the case is pushed
  along instead of opened.
