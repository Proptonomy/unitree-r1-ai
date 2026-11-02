# How Unitree's real G1 makes a bed (kinematic replay of the WBT datasets)

Unitree published whole-body teleoperated recordings of a real G1 with BrainCo hands making beds
([UnifoLM WBT collection](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset), Apache-2.0,
listed in [household-datasets.md](household-datasets.md)). This page replays their joint states in our MuJoCo G1 and
measures how the robot actually does it, to set the parameters of our scripted bed skills
([household-sim.md](household-sim.md), [bedmaking-research.md](bedmaking-research.md)).

Data used (downloaded anonymously into `~/.cache/r1ai/household/datasets/<name>/`, nothing in the repo):

| Dataset | Task string | Episodes in the repo | Replayed here | What the robot does (head camera, checked by eye) |
|---|---|---|---|---|
| `G1_WBT_Brainco_Make_The_Bed` | "Make the bed neatly" | 300 | **260** (episodes 0-259, `data/chunk-000/file-000.parquet`) | Hotel room. A duvet lies on the bed with one corner folded back. The robot stands at the long side, side-steps toward the head end, pinches the duvet edge and pulls it back along the bed until it lies flat, then steps back |
| `G1_WBT_Brainco_Make_Bed` | "Make the bed" | 200 | 39 (first 40, one 2 s episode dropped) | Stands at the foot of the bed, takes the duvet's edge in both hands and pulls it straight sideways |
| `G1_WBT_Brainco_Tidy_The_Bed` | "Making the bed." | 200 | 40 | Office-style room, higher bed: walks round the bed and straightens the duvet at several places |
| `G1_WBT_Brainco_Pick_Cloth_On_Bed_And_Put_In_Laundry` | "Pick up bed clothes into laundry basket." | 200 | 40 | Same room: picks two pieces of clothing off the bed, carries them to a basket |

Videos were not downloaded; head-camera frames of Make_The_Bed episodes 0, 1 and 220 and of episode 0 of the other
three were read over HTTP range requests (ffmpeg, 1 fps) only to name the phases.

## What the data holds

LeRobot v3.0, 30 fps, one parquet row per frame. The fields used here:

| Field | Size | Meaning (verified below) |
|---|---|---|
| `observation.state.lower_body` | 15 | legs + waist, exactly `g1.MOTORS[0:15]` |
| `observation.state.left_arm`, `right_arm` | 7 each | `g1.MOTORS[15:22]`, `[22:29]` (see the mapping note) |
| `observation.state.hand_state` | 12 | BrainCo, 0 = open, 1 = closed: `[0:6]` left, `[6:12]` right, each thumb_oc, thumb_lat, index, middle, ring, little. `left_fig6d`/`right_fig6d` are `1 - hand_state` |
| `observation.state.state_base_pose` | 7 | pelvis pose from odometry: x, y, z (height above the floor, 0.786 m standing), quaternion x, y, z, w |
| `observation.state.state_base_rot` | 6 | gravity in the pelvis frame + angular velocity (consistent with the quaternion to 3e-8) |
| `observation.state.*_ee_pose_gripper_base` / `_torso` | 6 | hand pose in the pelvis / torso frame (x, y, z, extrinsic xyz roll-pitch-yaw) |
| `observation.state.state_torso` | 6 | torso_link pose in the pelvis frame |
| `action.base_command` | 4 | vx, vy, angle_z, height. Its ranges equal the measured yaw rate and pelvis height, so it is treated as a recorded echo, not as the operator's command; walking is measured from `state_base_pose` |

The `_left_leg`/`_right_leg` and `waist_state_joint` fields repeat `lower_body` exactly.

### Joint mapping (checked by forward kinematics)

`info.json` names the arm columns `shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_yaw, wrist_roll,
wrist_pitch`. **That label is wrong for the wrist.** Setting the columns into our Menagerie model in the SDK order
`shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw` reproduces the dataset's own
`*_ee_pose_gripper_base` with zero rotation error and a constant offset of exactly [0.11, 0, 0] m in the
`wrist_yaw_link` frame; the order implied by the names leaves offsets that wander by 3-14 cm and 0.06-0.27 rad. Over
all 260 + 3 x 40 replayed episodes the residual of the SDK order is at most 6 mm. So:

```
lower_body[0:15] -> MOTORS[0:15]   (legs, waist_yaw, waist_roll, waist_pitch; torso pose error 0)
left_arm[0:7]    -> MOTORS[15:22]  (left_shoulder_pitch ... left_wrist_roll, left_wrist_pitch, left_wrist_yaw)
right_arm[0:7]   -> MOTORS[22:29]
```

The dataset's own hand point ("gripper") is 0.11 m along `wrist_yaw_link` x; ours (`manip.py` `GRASP_OFFSET`) is
0.15 m. All numbers below use our 0.15 m point.

### Method

Each frame: the 29 joints go into `g1.g1_spec()` with the pelvis fixed upright at the origin, `mj_kinematics`, grasp
point = `wrist_yaw_link` + 0.15 m along its x (pelvis frame). That point is then rotated by the pelvis quaternion and
moved by the odometry position to get it in the room (heights above the floor). Derived signals:

- **Pinch:** mean closure of thumb_oc, index and middle (thumb_lat sits near 0.8 all the time and is ignored), closed
  above 0.3, open below 0.15, held at least 0.3 s. At a pinch the hand closes only to about 0.58 (p10-p90 0.51-0.64).
- **Stroke:** grasp-point displacement from pinch to release, in the room (world) frame, so steps taken while holding
  count; the pelvis-frame displacement (what the arm alone did) is reported beside it.
- **Walking:** pelvis horizontal speed (0.3 s smoothing) above 0.1 m/s for at least 0.5 s, gaps under 0.3 s merged.
  A **relocation** is a walking bout that covers more than 0.2 m (shorter bouts are foot shuffles).
- **Two-handed:** arm active = joint speed of its 7 joints above 0.3 rad/s; also a pinch counts as two-handed when the
  other hand is pinching for more than half of it.
- **Phases** per frame: `walk` (walking, no pinch), `drag` (walking while pinching), `pull` (pinching, feet still),
  `reach` (arms active, no pinch), `idle`; runs under 0.4 s are absorbed.
- **Heading frame:** gravity-aligned, origin at the pelvis, x along the pelvis heading; used for reach and stroke
  direction so the pelvis tilt does not distort them.

Scripts were kept outside the repo (one-off analysis); the inputs above and this method reproduce them.

## Measured numbers

p10 / p50 / p90 unless noted. MTB = Make_The_Bed (260 episodes, 588 pinches), MB = Make_Bed (39, 122),
TTB = Tidy_The_Bed (40, 274), PC = Pick_Cloth (40, 94).

| Quantity | MTB | MB | TTB | PC |
|---|---|---|---|---|
| Episode length (s) | 15.6 / **21.8** / 33.6 | 16.9 / 18.7 / 24.2 | 38.4 / 52.7 / 59.3 | 21.7 / 32.1 / 41.5 |
| Pinches per episode | 1 / **2** / 3 | 3 / 3 / 4 | 6 / 6.5 / 9 | 2 / 2 / 3 |
| Pinch hold (s) | 1.9 / **4.3** / 6.9 | 3.7 / 5.4 / 9.6 | 1.0 / 1.8 / 4.0 | 3.2 / 14.5 / 21.3 (carrying) |
| **Stroke, world (m)** | 0.16 / **0.38** / 0.91 | 0.18 / 0.77 / 0.98 | 0.14 / 0.33 / 0.60 | 0.34 / 2.0 / 2.7 |
| Stroke, horizontal, feet still (m) | 0.07 / **0.23** / 0.60 | 0.05 / 0.18 / 0.74 | 0.09 / 0.29 / 0.55 | — |
| Stroke, horizontal, stepping while holding (m) | 0.17 / **0.73** / 1.02 | 0.74 / 0.85 / 1.02 | 0.14 / 0.44 / 0.72 | 1.6 / 2.1 / 2.7 |
| Stroke, pelvis frame = arm alone (m) | 0.14 / **0.28** / 0.45 | 0.14 / 0.29 / 0.39 | 0.11 / 0.30 / 0.60 | 0.10 / 0.24 / 0.39 |
| Pinches held while stepping (> 30 % of the hold) | 36 % | 59 % | 20 % | 82 % |
| Stroke direction: along the bed edge (sideways) / toward the body | 80 % / 19 % | 97 % / 2 % | 41 % / 58 % | — |
| Lift of the hand during a hold (m) | 0.04 / 0.15 / 0.26 | 0.07 / 0.13 / 0.17 | — | — |
| Hand speed during a hold, p90 within the hold (m/s) | 0.19 / 0.33 / 0.54 | 0.19 / 0.47 / 0.63 | — | — |
| **Pinch height above the floor (m)** | 0.44 / **0.51** / 0.65 | 0.49 / 0.56 / 0.62 | 0.70 / 0.75 / 0.85 | 0.68 / 0.71 / 0.76 |
| Pinch point below the pelvis, vertical (m) | 0.11 / **0.22** / 0.28 | 0.13 / 0.18 / 0.25 | -0.08 / 0.02 / 0.08 | 0.01 / 0.07 / 0.10 |
| Pinch point forward of the pelvis, horizontal (m) | 0.30 / **0.41** / 0.53 | 0.41 / 0.45 / 0.50 | 0.29 / 0.42 / 0.64 | 0.41 / 0.56 / 0.66 |
| Pinch point out to the side of its own hip (m) | 0.00 / 0.23 / 0.39 | 0.12 / 0.17 / 0.23 | 0.07 / 0.23 / 0.39 | 0.11 / 0.27 / 0.41 |
| **Waist pitch at the pinch (rad)** | 0.29 / **0.49** / 0.52 | 0.36 / 0.43 / 0.50 | 0.07 / 0.22 / 0.41 | 0.11 / 0.32 / 0.45 |
| Pelvis pitch at the pinch (rad, hips) | 0.08 / **0.29** / 0.46 | 0.29 / 0.33 / 0.41 | -0.01 / 0.14 / 0.43 | 0.06 / 0.31 / 0.45 |
| Pelvis height at the pinch (m; 0.786 standing) | 0.69 / **0.74** / 0.77 | 0.73 / 0.74 / 0.75 | 0.76 / 0.77 / 0.78 | 0.77 / 0.78 / 0.78 |
| Waist pitch, all frames, p5 / p50 / p95, max | 0.01 / 0.29 / 0.52, 0.53 | 0.26 / 0.43 / 0.51, 0.54 | 0.03 / 0.17 / 0.39, 0.56 | 0.05 / 0.18 / 0.39, 0.52 |
| Time with waist pitch > 0.25 rad | **53 %** | 95 % | 24 % | 25 % |
| Waist yaw p5 / p50 / p95, max abs (rad) | -0.10 / 0.05 / 0.24, 0.71 | -0.18 / -0.04 / 0.02, 0.29 | -0.25 / -0.04 / 0.18, 0.49 | -0.25 / -0.01 / 0.19, 0.42 |
| Waist roll p5 / p95 (rad) | -0.16 / 0.17 | -0.10 / 0.06 | -0.12 / 0.16 | -0.19 / 0.09 |
| Torso forward lean in the room (pelvis + waist), p5 / p50 / p95, max (rad) | 0.01 / 0.38 / 0.94, 1.36 | 0.40 / 0.72 / 0.91, 1.07 | 0.04 / 0.18 / 0.66, 0.98 | 0.00 / 0.18 / 0.70, 1.17 |
| Pelvis height, all frames, p1 / p10 / p50 / p90 (m) | 0.66 / 0.72 / 0.77 / 0.79 | 0.71 / 0.73 / 0.75 / 0.78 | 0.76 / 0.77 / 0.78 / 0.79 | 0.76 / 0.77 / 0.78 / 0.79 |
| Two-handed pinches | 11 % | 64 % | 15 % | 88 % |
| Both pinching, share of time | 5 % | 31 % | 3 % | 38 % |
| Both arms active, share of arm-active time | 52 % | 62 % | 59 % | 58 % |
| Episodes using: both hands / right only / left only | 177 / 72 / 11 | 39 / 0 / 0 | 40 / 0 / 0 | 40 / 0 / 0 |
| **Relocations (> 0.2 m) per episode** | 1 / **2** / 4 (mean 2.1) | 2 / 3 / 3 (mean 2.6) | 5 / 7 / 9 (mean 7.1) | 3 / 5 / 7 (mean 4.9) |
| Walking bouts incl. shuffles per episode | 2 / 4 / 7 | 2 / 4 / 4 | 6 / 9 / 11 | 3 / 5 / 8 |
| Walking bout length (s) / distance (m) | 0.6 / 1.1 / 4.1 s; 0.08 / 0.19 / 1.06 m | 0.6 / 0.9 / 2.8; 0.08 / 0.34 / 0.81 | 0.7 / 1.9 / 5.0; 0.11 / 0.47 / 1.70 | 0.9 / 1.8 / 4.4; 0.18 / 0.46 / 1.66 |
| Walking, share of time | 35 % | 23 % | 44 % | 42 % |
| Path walked per episode (m) | 1.5 / 2.2 / 3.8 | 1.6 / 1.8 / 2.0 | 6.2 / 7.6 / 9.1 | 3.9 / 4.9 / 6.1 |
| Heading change per episode (rad) | 0.02 / 0.07 / 0.17 | 0.01 / 0.05 / 0.13 | 0.70 / 1.03 / 1.61 | 0.43 / 1.09 / 1.78 |
| Start to first pinch (s) | 5.3 / **6.9** / 10.2 | 2.3 / 2.6 / 4.2 | 4.8 / 6.9 / 10.9 | 4.5 / 5.9 / 9.5 |
| Last release to end (s) | 2.0 / 4.7 / 7.8 | 3.3 / 3.5 / 3.9 | 2.2 / 2.9 / 3.8 | 0.3 / 0.5 / 0.8 |

Grasp point in the pelvis frame over all MTB frames (x forward, y left, z up; m):

| Hand | x | y | z | Height above the floor |
|---|---|---|---|---|
| left | 0.10 / 0.26 / 0.42 | 0.06 / 0.23 / 0.33 | -0.21 / -0.10 / -0.03 | 0.49 / 0.61 / 0.72 |
| right | 0.13 / 0.29 / 0.49 | -0.33 / -0.22 / -0.08 | -0.21 / -0.12 / -0.02 | 0.47 / 0.59 / 0.71 |

The p10 strokes (under 0.1 m) are mostly regrasps: the hand closes, misses or slips, and closes again within a
second.

![Make_The_Bed episode 220: phases, grasp-point heights, waist and pelvis pitch, base speed](img/unitree-bed-episode.png)

![Pinch positions relative to the pelvis, stroke vectors from pinch to release, stroke length standing vs stepping](img/unitree-bed-grasps.png)

## Phases

Named from the head camera (MTB episodes 0, 1, 220) and the per-frame labels above. MTB time shares: pull 29 %,
reach 27 %, walk 26 %, idle 10 %, drag 9 %.

1. **Start** (idle, about 0.5-1 s): standing at the long side of the bed, arms hanging.
2. **Approach** (walk, 0.6 / 1.6 / 5.1 s): side-steps along the bed toward the displaced corner or edge, usually one
   bout of 0.2-1 m.
3. **Lean and reach** (reach, 0.5 / 1.4 / 2.9 s): the waist pitches to about 0.5 rad (its joint limit is 0.52) and
   the hips tip the pelvis forward by another 0.2-0.3 rad while the knees bend the pelvis down 5 cm; the hand goes to
   the duvet edge and is already at pinch height 0.5 s before closing (it drops less than 1 cm in that last 0.5 s).
4. **Pinch and pull** (pull, 0.6 / 1.6 / 5.4 s per segment): the hand closes to about 0.6, lifts the cloth
   0.13-0.15 m and strokes 0.2-0.3 m, mostly sideways along the bed edge.
5. **Drag** (drag, 0.6 / 0.9 / 2.7 s): keeps the pinch while side-stepping, which turns the stroke into 0.7-1 m.
   Pull and drag alternate 1-3 times; in MTB the second hand joins the same edge for 11 % of pinches, in MB for 64 %.
6. **Release and smooth**: the hand opens at about the height it pinched; in some episodes the hands then press the
   duvet's hanging side down (episode 220: both hands to 0.37 m).
7. **Return** (walk, about 4.7 s after the last release in MTB): straightens up and steps back.

Typical MTB sequence: `idle > walk > reach > pull > drag > pull > reach > walk`. TTB repeats steps 2-6 at 3-4 places
round the bed (about 1 rad of turning per episode, done while walking; no turns on the spot).

## Parameters for our skills

Our sim ([household-sim.md](household-sim.md)): G1 pelvis 0.79 m, mattress top 0.55 m (0.24 m below the pelvis),
waist pitch capped at 0.25 rad under an arm override because a 0.5 rad bend with the arms out tipped the sim G1 onto
the bed.

| Parameter | Real G1 (MTB unless noted) | Our sim today | Suggestion |
|---|---|---|---|
| Pinch stroke, arm only (feet still) | 0.23 m horizontal (p90 0.60); pelvis-frame 0.28 m, p90 0.45 m | — | 0.25 m per stroke, never more than 0.45 m from the arm alone |
| Longer pulls | 0.73 m (p90 1.0) by side-stepping while holding; 36 % of pinches (MB 59 %) | the strip and make-bed tasks walk while holding | keep pulling by walking; step 0.2-0.3 m per bout with the hand fixed relative to the pelvis |
| Stroke direction | 80 % sideways along the bed edge, 19 % toward the body (MB 97 % sideways; TTB 58 % toward the body) | make_bed: walk up the side pulling a corner | the same: stand at the side, pull parallel to the edge |
| Lift during the hold | 0.13-0.15 m (p90 0.26) | — | lift 0.15 m after closing, lay the cloth back at pinch height |
| Hand speed while holding | p90 0.33 m/s (MB 0.47) | — | 0.3 m/s |
| Pinch height | 0.51 m above the floor (p10-p90 0.44-0.65), 0.22 m below the pelvis (p90 0.28) | mattress top 0.55 m = 0.24 m below the pelvis | our bed is in the real robot's range (MB 0.18, MTB 0.22 m below the pelvis); no change needed. The real mattress height is not in the data; the pinch heights bound it from above (p5 0.42 m MTB, 0.47 m MB), so the comparison is made relative to the pelvis |
| Final approach | hand at pinch height 0.5 s before closing; less than 1 cm of descent in that time | hands go up, across, then down | keep; slow the last 2-3 cm, close only once the hand has stopped |
| Forward reach at the pinch | 0.41 m horizontal (p10-p90 0.30-0.53) | R1 reach 0.39 m at the mattress edge (bedmaking-research.md) | target 0.40 m; past 0.5 m take a step instead |
| Lateral offset of the pinching hand | 0.23 m out from the body centre on its own side (p90 0.39) | — | pinch in front of the same-side shoulder, not across the body |
| Waist pitch | 0.49 rad at the pinch (p90 0.52 = joint limit); > 0.25 rad 53 % of the time (MB 95 %) | capped at 0.25 under arm override | the real robot needs about twice our cap. It also tips the pelvis 0.29 rad at the hips and lowers it 5 cm, which our velocity policy does not do. Total trunk lean in the room 0.38 rad typical, 0.94 rad p95 |
| Waist yaw / roll | yaw -0.10 to 0.24 (p5-p95), roll ±0.16 | — | small; yaw toward the pinching hand up to 0.25 rad |
| Hands | one hand per pinch (89 %); both arms move together half the active time; right hand used more (330 vs 258 pinches; 72 episodes right only) | — | one-handed corner pulls; two hands only for pulling a whole edge (MB) |
| Relocations | 2 per episode (p90 4) over 2.2 m of walking; MB 3; TTB 7 with ~1 rad of turning | strip_bed / make_bed: walk along each side | 2-3 per side of the bed |
| Episode / phase timing | 22 s per corner fix; first pinch at 6.9 s; reach 1.4 s; pull 1.6 s; drag 0.9 s; 4.7 s from the last release to the end | — | budget about 7 s to approach and reach, 4-5 s per pinch, 5 s to back off |

What this means for the 0.25 rad waist cap: Unitree's whole-body controller leans the G1 much further than our sim
allows (waist at its limit plus 0.3 rad of hip pitch), and it does so while the arms are out. Our sim G1 tipped at
0.5 rad because the walking policy keeps the pelvis upright and does not move the hips back; the real data says the
lean is reachable when the hips and knees take part. Until we have a policy that does that, the 0.25 rad cap and the
pinch on top of the mattress (0.24 m below the pelvis, inside the real robot's range) stay.

The file `sim/household/data/unitree_bed_strokes.json` holds 16 representative pinch-and-pull snippets at 10 Hz in the
pelvis frame (5 standing one-hand pulls and 4 pulls while stepping from MTB, 4 two-handed pulls from MB, 3 pulls
toward the body from TTB, each the closest to its group's median stroke), with the base motion, pelvis height and
pitch, waist joints and pinch flags. Frame numbers are `frame_index` within the episode.
