# From people making beds to the R1: mapping their poses onto the robot (2026-11-03)

[bedmaking-research.md](bedmaking-research.md) measured how four people on video strip and make beds. This page maps
those poses onto the R1 we simulate (`sim/household`: the R1 EDU model with the G1's hands, bed 1.6 x 2.0 m,
mattress 0.30-0.55 m on a frame 0.04 m proud of it) in two ways:

1. **Joint space:** every tracked frame through the repo's own retargeter (`r1ai.mimic.retarget`, the code behind
   `r1ai mimic` and the viewer's live arm copying). Output: `sim/household/data/bedmaking_r1_joints.json`.
2. **Task space:** the people's hand positions moved onto our bed, and a whole-body IK of the sim's R1 (free base,
   feet flat, centre of mass over the feet, no robot part inside the bed) that finds the first posture reaching them:
   stand, lean, crouch, kneel. Plus a reach map of the whole bed cross-section.

What Unitree's own G1 does at a bed (teleoperated, real robot) is in [unitree-bed-dataset.md](unitree-bed-dataset.md);
the controller that can crouch and lean is in [whole-body-control.md](whole-body-control.md) (`r1wbc_v1`: pelvis down
to 0.52 m, 0.4 rad lean). This page uses that envelope as the "can do" limit.

## What the R1 does instead of each human step

| Human step (videos) | What the R1 does (sim model, measured below) |
|---|---|
| Stage the clean set, one trip | Same. Carrying with both arms forward while walking needs the arm-SDK walking net or `r1wbc` (whole-body-control.md) |
| Strip: pillowcases off, duvet out of its cover, bottom sheet pulled toward you (S1-S3, A1) | **Standing, upright.** All sampled hand positions of stripping were reachable standing (S2, S3: 100 %), pelvis 0.74 m, 0.35-0.39 m back from the edge. Both hands reach only 0.20-0.35 m in over the mattress top (standing to leaning to crouched), so grab the cloth at its edge or corner and pull it toward the body; walk along the side for more, as the real G1 does (0.73 m strokes by stepping while holding) |
| Bundle the dirty linen, carry it out once (S4) | Same; one carry |
| Open the bottom sheet on the centre line, flick it out (M1, J2) | **Hold the edge high and flick; never place by hand in the middle.** Holding an edge at 1.0-1.2 m works standing (F_high 100 %). Of the people's own flick and throw hand positions, 33-88 % are reachable standing, 8-21 % more crouched, 4-42 % not at all (J2 reaches 0.6 m into the bed). The middle of a 1.6 m bed (0.4-0.8 m in) is out of reach in every posture from either side (C_half, C_mid: 0 %): the sheet has to land there by being thrown or pulled from its edges |
| Spread each top layer before tucking (J4-J6, A7) | Same, from both long sides: 42 % standing, 12 % leaning, 21 % crouched, 25 % unreachable (J4) |
| Tuck along the side into the mattress (M2, J7, A5, A8) | **Lean or crouch, as the short attendant kneels.** Into the mattress side 0.40-0.50 m up: standing 67 %, lean (up to 0.3 rad) 17 %, crouch 17 %. The people's own tuck hand positions (M2, J7): standing 42 / 75 %, lean 17 / 8 %, crouch to 0.63-0.57 m 29 / 0 %, kneel 0 / 4 %, unreachable 12 / 12 % |
| Tuck under the mattress (the real hotel tuck, 0.31-0.35 m up) | **Crouch to a 0.63 m pelvis and lean 0.4 rad** (100 % of samples, nothing less worked): at `r1wbc_v1`'s lean limit (0.4 rad), with the crouch mid-range. Kneeling on one knee also reaches it with the pelvis at 0.39 m and an upright trunk, but no controller exists for kneeling |
| Mitered corners, all four (J3, J7) | The same postures at each corner; plan a relocation per corner (the people made 5-7 per tucking lap, the real G1 2-3 per side) |
| Duvet into its cover | The fast inside-out shake needs the hands 1.5 m up (bedmaking-research.md); the R1's both-hand edge hold tops out at 1.2-1.3 m. The roll (burrito) is done flat on the bed, but the roll's axis spans the duvet's width (1.35-1.6 m) and every point along it gets pushed; the R1 reaches 0.35 m in with both hands from either side, so the middle of the roll is out of reach whichever way it is rolled (a single duvet too, and from the foot: the bed is 2 m long). Not solved here |
| Pillowcases (M5, J9, A10) | Hands together in front of the chest: the R1's shoulder roll stops 0.23 rad short of bringing them in (retarget at the limit 52-62 % of the frames, hand error p90 up to 0.19 m). Needs in-hand regrasps the sim does not have; leave last |

## 1. Joint space: the human arm poses copied onto the R1

Every tracked frame of all 4 videos went through `retarget()` (MediaPipe world landmarks, direction matching of the
upper arm and forearm, 4 arm joints per side + waist yaw, the streaming IK branch). Per phase:

| Measure | Typical phase (p50 over phases) | Worst phases |
|---|---|---|
| Direction error, upper arm + forearm | 2.4 deg | 13.5 deg (W3, 9 frames), 8.1 deg (W2: arms inside a duvet cover), 6 deg (M1, M4) |
| Hand position error vs. the human's wrist scaled to the R1's 0.42 m arm (from the shoulder, torso frame) | 0.036 m (p90 0.061 m) | p90 0.25 m (M1 flick), 0.19 m (J9 pillowcase), 0.13 m (W4 shake) |
| Frames with a joint at its soft limit | 43 % | 83 % (W2), 79 % (R2), 74 % (A5) |
| Frames the bridge's self-collision filter (`kinematics.clearance`) would refuse | 3 % | 22 % (M3, duvet into cover), 33 % (W3) |

Of the joints at a limit, nearly all are **shoulder roll at its inward stop** (left 29 % of all 8 720 frames, right
19 %; every other joint under 1 %). People work with their hands in front of the body and close together (holding a
sheet's middle, a pillow, a fold); the R1's shoulder roll stops at -0.23 rad (13 deg) inward, so its hands meet only
by swinging the shoulder yaw and elbow instead. Direction matching still lands the hand within 3-4 cm in most frames.

`sim/household/data/bedmaking_r1_joints.json` (139 KB): 10 Hz R1 joint targets (`left/right_shoulder_pitch`,
`shoulder_roll`, `shoulder_yaw`, `elbow`, `waist_yaw`, radians) for 11 phases: PAN & BROOM S1-S4 (strip), M1 (open
and spread), M2 (tuck standing); A J A4 (spread), A5 and A8 (tuck kneeling); TESDA J2 (throw open), J7 (tuck all
layers). Arms only: the legs, waist roll, body height and lean are not in it. Use it as arm targets on top of a
posture from section 2, and note that the same arm angles from a kneeling person put the R1's hands in a different
place unless the R1 is low too.

## 2. Task space: where the hands must go on our bed, and in which posture

**Method** (`r1_feasibility.py`): the sim's R1 model (`r1.r1_spec(hands=True)` with `manip`'s grasp sites, so the
grasp point is the sim's) with the mattress and frame as boxes. Whole-body damped least squares over the free base
and every body joint (fingers excluded), tasks: both grasp points on their targets, soles flat on the floor (feet
0.17 m apart, side by side), centre of mass over the middle of the support, pelvis height and pitch within the
posture's band, no robot part other than the hand inside the bed (the forearm's end may press 3 cm into the soft
mattress), knees and pelvis behind the edge. The robot's x and y are free: it may stand wherever is best. A posture
**works** when both grasp points are within 3 cm, the centre of mass is at least 2 cm inside the support polygon,
nothing but the hands is more than 1 cm in the bed, and the joints are in range. Postures, tried in order:

| Posture | Pelvis height | Pelvis pitch | Who can do it today |
|---|---|---|---|
| stand | 0.70-0.80 m | <= 0.10 rad | any walking policy |
| lean | >= 0.68 m | <= 0.40 rad | `r1wbc_v1` |
| crouch 0.63 / 0.57 / 0.53 | 0.60-0.66 / 0.55-0.60 / 0.52-0.55 m | <= 0.40 rad | `r1wbc_v1` (crouches to 0.52 m) |
| kneel | right knee and toes on the floor, left foot flat | <= 0.40 rad | nobody (no controller, knee contact untested) |

**Targets.** The people's wrists per frame, in their pelvis frame, moved onto our bed with two assumptions: their
pelvis was 0.15 m behind the bed edge, and their "forward" was across the bed (so only phases where they face the bed
are used); height = wrist above their pelvis + their measured mattress offset (0.18 m PAN & BROOM, 0.19 m TESDA).
24 frames per phase. Plus synthetic targets for what the videos cannot show (12 each).

| Targets | Hands, height p10/p50/p90 (m) | Into the bed p10/p50/p90 (m) | stand | lean | crouch 0.63 | 0.57 | kneel | none |
|---|---|---|---|---|---|---|---|---|
| S2 strip: duvet out of its cover | 0.73 / 0.86 / 0.97 | -0.12 / 0.04 / 0.17 | 100 % | | | | | |
| S3 strip: bottom sheet pulled off | 0.75 / 0.82 / 0.98 | -0.07 / 0.04 / 0.09 | 100 % | | | | | |
| M1 sheet opened and spread | 0.63 / 0.82 / 1.00 | -0.03 / 0.15 / 0.30 | 88 % | | 8 % | | | 4 % |
| M2 sheet tucked, standing bent | 0.52 / 0.60 / 0.69 | 0.19 / 0.28 / 0.40 | 42 % | 17 % | 25 % | 4 % | | 12 % |
| J2 bottom sheet thrown open | 0.58 / 0.80 / 1.24 | 0.05 / 0.33 / 0.60 | 33 % | 4 % | 21 % | | | 42 % |
| J4 top sheet spread (flicks) | 0.61 / 0.86 / 1.30 | 0.14 / 0.30 / 0.44 | 42 % | 12 % | 21 % | | | 25 % |
| J7 all layers tucked, mitered corners | 0.58 / 0.73 / 0.82 | -0.06 / 0.12 / 0.42 | 75 % | 8 % | | | 4 % | 12 % |
| tuck into the mattress side (synthetic) | 0.41 / 0.46 / 0.50 | 0.01 / 0.03 / 0.04 | 67 % | 17 % | 17 % | | | |
| tuck under the mattress, gap at 0.31-0.35 m (synthetic) | 0.32 / 0.33 / 0.35 | 0.01 / 0.04 / 0.06 | | | **100 %** | | | |
| smooth 0.4-0.6 m in, on top (synthetic) | 0.58 | 0.42 / 0.48 / 0.58 | | | | | | **100 %** |
| smooth the middle, 0.7-0.8 m in (synthetic) | 0.58 | 0.71 / 0.74 / 0.78 | | | | | | **100 %** |
| hold an edge up for a flick, 1.0-1.2 m (synthetic) | 1.03 / 1.11 / 1.16 | 0.04 / 0.13 / 0.23 | 100 % | | | | | |

When the tuck under the mattress works it is always at the posture band's limit: pelvis 0.63-0.65 m, pitch 0.40 rad,
0.26-0.28 m back from the edge. Unreachable people's targets fail on reach first (they are 0.4-0.6 m into the bed).

![R1 reach map](img/bedmaking-r1-reach-map.png)

*The first posture that puts the R1's grasp point at each point of the bed's cross-section (5 cm cells), both hands
holding an edge 0.4 m wide (left) and one hand (right), with the people's hand positions moved onto our bed. IK can
stop in a local minimum, so single cells can show a harder posture than their neighbours.*

Read from the map:

- **On the mattress top, both hands reach 0.20-0.25 m in standing, 0.30 m leaning, 0.35 m crouched, and never 0.40 m
  or more.** One hand reaches 0.45-0.52 m in with the other arm swung back as a counterweight (in some cells the
  solver found that only leaning or crouched). The people's tuck and spread hands (M2, J7) sit at 0.2-0.6 m in: the inner half of that is out of
  the R1's reach.
- **The mattress side (0.40-0.55 m) is reachable standing**; the gap under the mattress (0.30-0.35 m) needs the
  crouch; below the frame top (0.25 m) needs the deepest crouch.
- **Upwards, both hands go to 1.2-1.3 m within 0.2-0.3 m of the edge**: enough to hold a sheet's edge for a flick, not
  enough for the inside-out duvet shake (1.5 m).

![R1 postures](img/bedmaking-r1-postures.png)

*Solved postures, side view (left side dark, right grey, grasp points red, centre of mass blue). The kneel needs no
lean: the pelvis drops to 0.39 m and the trunk stays upright, the attendant's way; the crouch gets there by bending
0.4 rad at the hips.*

## Kneeling: possible on paper, not yet on the robot

- **Joint ranges allow it, just.** The solved kneel (figure, under-mattress tuck) has the back knee at 2.32 rad (limit
  2.43), the back ankle at its limit (-0.87 rad, toes on the floor), the front hip at -1.84 rad and the front knee at
  2.12 rad: a deep kneel at the edge of the ranges. Its support polygon (front foot, back knee, back toes) is 0.051 m^2
  against 0.034 m^2 for two feet 0.17 m apart, half as large again, so it is the stabler pose for pushing cloth.
- **What is missing.** No controller: nothing in this repo kneels, and `r1wbc_v1` was trained for crouching on two
  feet only (whether any Unitree policy, e.g. a fall-recovery, passes through kneeling poses was not checked).
  The knee contact is on the shin's collision mesh; whether the R1's knee shell takes the robot's 30 kg on a hard
  floor is unknown. Getting down and up again is a dynamic move nobody has trained for the R1.
- **For our bed it is not needed**: the crouch-and-lean reaches the under-mattress tuck. Kneeling would buy margin
  (an upright trunk, a lower pelvis, a bigger support polygon) and is what a short person chooses; it becomes
  necessary for lower beds or a taller robot (bedmaking-research.md, robot size).

## Research: how others get from human video to a humanoid

- **Whole-body retargeting from video.** GMR, General Motion Retargeting
  ([arXiv 2510.02252](https://arxiv.org/abs/2510.02252), ICRA 2026; [code](https://github.com/apx103/gmr)): human
  motion (SMPL-X, BVH, and monocular video through GVHMR) to the G1 and other robots, removing foot sliding and
  self-penetration that PHC and ProtoMotions leave; policies trained on it with BeyondMimic tracked better. Our
  `retarget()` matches arm directions only; GMR is the route to legs and crouching from these videos (the R1 would
  need its model added).
- **Learning context from phone videos.** VideoMimic ([arXiv 2505.03729](https://arxiv.org/abs/2505.03729), UC
  Berkeley): reconstructs the person *and the scene* from one monocular video, retargets, and trains one policy on a
  real G1 that climbs stairs and sits on chairs and benches, conditioned on the environment. The same pipeline on
  bed-making videos (person + bed) is how "walk up, crouch, tuck" could be learned rather than scripted.
- **Kneeling and knee contact.** No humanoid kneel-and-manipulate controller turned up in this search. DLR's TORO
  balances with knee contacts in confined spaces
  ([DLR video, IROS 2017](https://www.dlr.de/en/rm/media/videos/multi-contact-balancing-of-humanoid-robots-in-confined-spaces-utilizing-knee-contacts)):
  extra contacts enlarge the support polygon, the argument above.
- **Robots making beds and spreading cloth.** Learned bed making on a Toyota HSR with DART imitation learning reached
  96 % sheet coverage on a half-scale bed ([Laskey et al.](https://astro.paperswithcode.com/paper/learning-robust-bed-making-using-deep));
  a single-arm mobile manipulator spreads large cloth by moving its base because the arm cannot reach the whole sheet
  ([arXiv 2308.10401](https://arxiv.org/abs/2308.10401)), the R1's problem too; FlingBot unfolds cloth with dynamic
  flings ([arXiv 2105.03655](https://arxiv.org/abs/2105.03655)), the robot version of the flick; bimanual cloth
  benchmarks (spreading a tablecloth) in Garcia-Camacho et al., RA-L 2020; simulated blanket manipulation around a
  person in bed transferred to a real robot ([arXiv 2109.04930](https://arxiv.org/abs/2109.04930)).

## Limits of this mapping

- Kinematics and statics only: no cloth forces, no dynamics, no torque check. Pulling a tucked sheet loads the arms
  and moves the centre of mass.
- Hands are points (no hand orientation, no finger contact).
- The people's targets carry the two mapping assumptions above (pelvis 0.15 m from the edge, forward = across the
  bed); points that land inside the mattress in the reach map come from those assumptions.
- The posture bands are `r1wbc_v1`'s trained range in simulation, not measured on the robot.
- IK local minima: a posture is reported only if the solver found it, so the shares are lower bounds, and the bias
  runs toward harder postures: when the standing solve stops in a local minimum, the target is counted under lean or
  crouch (the one-hand reach map at 0.60 m shows stand at 0.45-0.50 m in but lean/crouch at 0.30-0.40 m). The
  "stand" shares are understated and the "lean/crouch" shares overstated by such cells.

Reproduce (scripts outside the repo, `~/projects/bedmaking-videos/scripts/`): `retarget_videos.py` (repo `.venv`,
`python -I`) for section 1; `r1_feasibility.py`, `reach_map.py` and `robot_figs.py` (their own venv with MuJoCo
3.17, numpy, scipy, matplotlib, onnxruntime, pyyaml; they import `sim/household/r1.py` and `manip.py`) for section 2.
