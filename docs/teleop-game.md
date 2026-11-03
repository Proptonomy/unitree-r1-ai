# Teleop game: duvet cover demonstrations by hand (2026-11-03)

A small game for recording demonstrations of (1) putting a duvet cover **on** a duvet and (2) taking it **off**. You
steer two hands over the bed in the browser, with the keyboard and mouse or trackpad, a gamepad, or the webcam. The
physics runs natively on the Mac and is the household simulation's own duvet and cover, so every episode happens in
the physics the robots are tested in. Scripted strokes and YouTube video were not enough, so this records people
doing the job.

## Run it

```bash
sim/household/.venv/bin/python sim/teleop/server.py          # then open http://127.0.0.1:8797/
```

`--port` picks another port, `--open` opens the browser, and `--edges off` runs the cloth without its edge
constraints (see [Known problem](#known-problem-the-cover-will-not-slide-over-the-duvet)). Ports in use elsewhere:
8790 (household server), 5190/5196, 8765/8766.

An episode starts frozen at its start state and begins on your first input (a hand moves or grips). It then runs in
real time. When the Mac can't keep up it runs in slow motion, and the page shows the speed. Enter saves the episode
and starts the next one (the next seed), ⌫ discards it and restarts from the same start, R resets.

## Controls

| Input | What it does |
|---|---|
| mouse / trackpad | moves the selected hand(s) over the bed, following the cursor in the hand's own horizontal plane |
| scroll, W / S | hand up / down |
| arrows | move the hand, relative to the camera |
| Q / E · Z / C | turn the hand (yaw) · tilt the palm (roll) |
| click, Space | grip / let go: the cover if any of it is within 14 cm of the fingers, otherwise the duvet |
| Shift + click / Space | grip the duvet only, through the cover (to hold it while the other hand pulls the cover) |
| 1 · 2 · 3, Tab | select the left · right · both hands |
| right-drag, V | orbit the camera · next view (foot, side, top); + / − or a trackpad pinch zooms |
| R · Enter · ⌫ · T | reset · save · discard · switch task |
| gamepad | left stick moves the left hand, right stick the right hand. LT / RT grip (hold X while pulling = duvet only). Hold LB / RB to make that stick move its hand up/down and turn it. Y resets, Start saves, Back discards, B changes the view |
| webcam | Choose *webcam* as the source and allow the camera. Move a hand to move it, pinch thumb and index to grip. A fist lifts the hand (clutch): it stops following, and opening the hand picks up again from where it is, like lifting a mouse. Alternatively, choose "hold X to follow" as the clutch. *reach* scales the motion; *swap* exchanges the hands |

On the page: a grip indicator per hand (orange when it holds cloth, saying what it holds: the cover's opening, the
cover, the duvet), the live score with its goal mark, the episode timer, the speed, and the input latency. In the 3D
view, a dot marks each hand's grasp point, a dashed line drops it to the bed, and a ghost dot shows where you are
steering it.

## How it works

`sim/teleop/scene.py` holds the physics. It is `linen._side_model("cover")`: the mattress, frame, headboard and wall,
duvet 1 and its cover (the same flex cloth, contacts and frictions as the robots' scenes). On top of it, two mocap
"wrists" (`<side>_wrist_yaw_link`, the frame manip.py and dex5.py use) are placed directly. Each wrist has one box
for the palm (10 x 8.5 x 2.4 cm), so an open hand can press and flatten the cloth. A closed hand's palm does not
touch the cloth (see the measurement below). The fingers are not simulated: they are drawn (Dex5-1 meshes,
`dex5.hand_pose` between open and pinch) from a second, kinematics-only model. Cloth is held as on the robots, with
`manip.Pinch`:

- near the cover's opening, a grip takes both layers over a hand's width (radius 0.22 m, up to 6 points). This is
  what moved the cover in duvet_cover.py's bench; one layer alone only stretched a patch;
- elsewhere on the cover it takes the nearest points (0.14 m, up to 4);
- on the duvet, duvet_cover's hold (0.25 m, up to 4).

A grip that wide is a fist: it slides past 40 N for the hand (`manip.FIST_N`).

The game runs in ticks of exactly 1/30 s of simulated time (8 or 9 steps of the 4 ms timestep). Each tick takes
one action: per hand a target wrist pose and a grip. The target is limited (1.5 m/s, 6 rad/s, the palm 1.2 cm above
the mattress) by a pure function of the state and the action. Each action is rounded before the physics sees it.
So re-running the recorded actions reproduces the episode exactly: MuJoCo on the CPU is deterministic.

`sim/teleop/server.py` steps that physics in a thread and serves the page and one WebSocket on the same port. The page
(`sim/teleop/web/index.html`, three.js 0.160 with the household viewer's renderer) sends actions at up to 60 Hz; the
latest action wins.

**Start states.**
- cover_on: `linen.prepare("cover")`, the cover started over the duvet's head end with its opening about 55 % of the
  way along.
- cover_off: the cover fully on, as the side model builds it, settled 10 s (cached in `~/.cache/r1ai/household/teleop`).
- A seed above 0 moves the whole stack by up to 6 cm and 4 degrees.

**Score.**
- `inside`: the cover's share of the duvet's length. This is `linen.inside` (`bags.covered`), the measure behind
  judge.py's `duvet*_inside` bars.
- `on_bed`: the duvet's share on the mattress (`strip_bed.on_bed`).
- Success: inside ≥ 0.9 (on) or ≤ 0.1 (off), with the duvet ≥ 80 % on the bed. The page announces it, and the
  episode records when it first happened.

## Data

Each saved episode is `sim/household/data/teleop/<task>/<episode_id>/` (gitignored; about 1 MB per 10 s):

- `episode.jsonl`: one row per tick (30 Hz), with:
  - `k`, `t`;
  - `action` (per hand `pos`, `quat` w x y z, `grip` 0/1, `mode` auto/duvet; exactly what was applied);
  - `wrist` (the pose after the limits);
  - `held` (pinched points per hand) and `grip_kind`;
  - `score`;
  - `duvet` and `cover` (every vertex, x y z, 0.1 mm);
  - `src` (keyboard / gamepad / webcam / script);
  - for the webcam, `input` with the 21 hand landmarks per hand (image coordinates), the pinch ratio, fist and clutch.
    No video is stored or sent anywhere: MediaPipe runs in the page.
- `meta.json`: task, seed, start state, `edges`, versions (teleop, linen, MuJoCo), the limits and grip radii, start
  and end score, success and its first time, the input sources, `tags`.

```bash
sim/household/.venv/bin/python sim/teleop/replay.py --all              # re-run every episode, check it reproduces
sim/household/.venv/bin/python sim/teleop/export_lerobot.py            # LeRobot v2.1 -> sim/household/data/teleop/lerobot
```

`replay.py` reports the largest deviation of the wrists and of every cloth vertex over the whole episode, the first
row that diverges, and whether the score reproduces. An episode recorded on another `linen.VERSION` or MuJoCo is
flagged (`versions_changed`) and is not expected to match.

`export_lerobot.py` writes the layout tools/video_collect uses for the human pillowcase data:
`data/chunk-000/episode_NNNNNN.parquet` and `meta/info.json`, `episodes.jsonl`, `tasks.jsonl`, `episodes_stats.jsonl`.
- `action` (18): both commanded wrist poses, both grips, both grip modes.
- `observation.state` (20): both applied wrist poses, pinches, inside, on_bed, success, input source.
- `observation.cloth` (375): duvet then cover vertices.

`--task`, `--success-only` filter; episodes tagged `pipeline_test` are left out unless `--include-tests`. The full
wrist poses and timing are there so episodes can later be retargeted to the R1 / G1 / H2 arms (IK as in
sim/household/sim.py reach) and replayed on the GPU bench for augmentation.

`sim/teleop/smoke.py <task>` is a scripted player over the same WebSocket (pipeline check, tagged `pipeline_test`).

## Measured (2026-11-03, this Mac, other simulations running, load average 20-30)

| What | Result |
|---|---|
| physics with both hands and palm contacts | 1.5-1.9x real time (`scene.py --speed`: cover_on 1.53x / 346 contacts, cover_off 1.88x / 230; earlier at lower load 1.80x / 1.85x). The game itself runs at 1.0x |
| input latency, keyboard to the frame that shows it | median 44-45 ms (93 ms under heavier load) |
| replay | every episode so far reproduces: largest deviation 0.05 mm (the rounding of the record), same score. Before actions were rounded ahead of the physics, replays diverged after 0.5 s (1e-6 m differences grew to 0.36 m) |
| palm contact while gripping | with the palm pressing while a hand held cloth, a hand holding the duvet through the cover pinned the cover too, and a pull on the opening slid at 40 N (opening moved 2-7 cm of a 38 cm pull). So a closed hand's palm does not touch the cloth |
| gamepad | tested with a synthetic standard-mapping pad (stick moves the hand, trigger grips and releases with hysteresis); not yet with a real pad |
| webcam | MediaPipe tasks-vision 0.10.14 and its hand model load in Chrome. The landmark-to-hand mapping, pinch grip and fist clutch were tested with synthetic landmarks. **Not yet tried with a real camera**: the page asks for camera permission, which the user has to grant |
| LeRobot export | parquet and meta written and read back with pyarrow (shapes, timestamps, episode index). Not loaded with the `lerobot` library (not installed here; current LeRobot reads v3.0 and converts v2.1) |

The first two episodes (one per task) were recorded by Claude through the page with keyboard events. They are
**pipeline tests, not demonstrations**, and are tagged `pipeline_test`:
- cover_on: both hands took the opening's hem and pulled 0.38 m twice. The duvet came along, the score stayed
  0.56, and the duvet ended 60 % on the bed.
- cover_off: one hand held the duvet. The other hand closed on nothing: it was aimed at the top of the settled cover
  and missed.

Both replay exactly.

## Known problem: the cover will not slide over the duvet

With the cloth's edge constraints on (linen VERSION 21 and later, as the robots' scenes run), a pulled cover drags
its duvet along. docs/household-sim.md's bench stroke pins the whole opening (both layers) and pulls 0.3 m a stroke,
recorded there as 42 → 100 % in 4 strokes. In this scene on VERSION 22:

| edge constraints | 5 strokes of 0.3 m |
|---|---|
| on (default) | opening and duvet both move ~0.29 m per stroke; inside stays 0.56; the duvet slides off the foot (on_bed 1.0 → 0.2) |
| off (`--edges off`) | 0.56 → 0.71 → 0.85 → 0.97 → 1.0; the duvet moves 2-7 cm per stroke |

Holding the duvet with the other hand doesn't help with edges on: the pulling fist slides at 40 N, and with the limit
raised to 200 N the opening still moved only 2-7 cm of a 38 cm pull. The fully-on cover also doesn't lie flat: left
free, the duvet buckles up inside it (duvet top 0.61 → 0.92 m over 10 s).

A likely cause, untested: the 5-point cover grid puts its side seams at mid-height, so at the duvet's edges the
cover leaves ~1 cm where the duvet and cover radii need 2.8 cm, and inextensible edges clamp the duvet. Until that
is fixed, cover_on with edges on is very hard. `--edges off` plays like the documented bench, and every episode
records which physics it used (`edges`, linen VERSION).
