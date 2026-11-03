# How people change a bed efficiently, measured from video (2026-11-02, updated 2026-11-03)

Question: *how do professionals change bed sheets quickly, and what does that mean for a 1.3 m humanoid (G1, R1)
changing a 1.6 x 2.0 m bed with a 0.55 m mattress top in our MuJoCo sim (docs/household-sim.md)?*

Method: written sources on hotel and hospital bed-making, 17 candidate videos screened by contact sheet, MediaPipe
Pose (the same Pose Landmarker as `r1ai.mimic`) run on the three best, each video cut into phases by eye, and the
skeletons measured per phase. Added 2026-11-03: a full hotel-room clean by a short room attendant (about 1.4 m),
who tucks kneeling, and the bed-relevant size of five Unitree humanoids from their MuJoCo models. The wrist paths of the best video's stripping and sheet-spreading phases are exported
for the sim: `sim/household/data/bedmaking_wrists.json`. Videos and scripts are kept outside the repo
(`~/projects/bedmaking-videos/`; never committed).

The poses mapped onto the R1 (retargeted joints, the postures that reach the same hand positions on our bed, a reach
map): [bedmaking-robot-mapping.md](bedmaking-robot-mapping.md).

## What the written sources say

- **One bed in 2-5 minutes.** An experienced room attendant makes a bed "in under five minutes, start to finish"
  ([Lodging Magazine, W. D. Frye, coauthor of AH&LEI's *Managing Housekeeping Operations*](https://lodgingmagazine.com/how-to-make-a-bed-in-five-minutes/)).
  The PAN & BROOM tutorial (below) gives "2-4 minutes for 1 bed" as the speed goal, with 18-30 rooms per attendant per day.
- **Efficiency is fewer moves, not faster hands.** "The trick to bed-making efficiency is to reduce movement around
  the bed and to minimize unnecessary movements" (Lodging). Stage the clean set next to the bed (chair, bedside table,
  the other bed) so there is one trip to the cart, never put linen or pillows on the floor.
- **Order (Lodging):** pillowcases off, pillows aside; pull duvet, top sheet, coverlet to the foot and check for
  guest items; gather the bottom sheet by its corners into a sack, into the soiled bag. Then, from **one side**,
  lay bottom sheet, top sheet, blanket/duvet, coverlet in order; tuck the top layers together at the foot; pull taut
  from one side, fold the head down ~15 cm, repeat on the other side; **tuck all layers at once** with hospital
  (mitered) corners while going round the bed once; pillows last.
- **Duvet cover, timed** ([Which?](https://www.which.co.uk/news/article/whats-the-fastest-way-to-put-on-a-duvet-cover-aebkH9N6Iobu),
  five volunteers, one practice run each): inside-out (hands in the cover's far corners, grab the duvet's corners,
  flip) 1:23 average, fastest; "ghost" (cover over your head) 1:47; "all-in" 1:57; **roll/burrito** 3:02, slowest
  but the least physical effort.
- **Bodies:** Ohio State's Lumbar Motion Monitor studies of hotel housekeepers list bed-making's components
  (lifting the mattress at head and foot, tucking linen, sheets, duvet, pillowcases on/off); most room-cleaning
  tasks rated moderate low-back risk, whole job 73-79 % "high-risk group" probability
  ([OSU summary for Cal/OSHA](https://www.dir.ca.gov/dosh/doshreg/Housekeeper_OSU_LMM_Summaries.pdf)).
  Fitted sheets plus a mattress-lift tool cut some muscle loads on luxury beds
  ([PREMUS 2016, NIOSH](https://stacks.cdc.gov/view/cdc/226195/cdc_226195_DS1.pdf)). Lifting the mattress corner
  to tuck is the heavy part; a robot can skip it with a fitted sheet or tuck between topper and mattress.

## Candidate videos

Screened from YouTube searches ("hotel housekeeping make bed", "bed making contest", "burrito duvet", "hospital
corners", "unoccupied bed"), each with a 16-frame contact sheet. "Good for tracking" = fixed camera, whole body
and bed in view, one person, few cuts.

| Video | Channel, length | Technique | Camera | Good for tracking? |
|---|---|---|---|---|
| [HOTEL BEDMAKING TUTORIAL incl. actual speed](https://www.youtube.com/watch?v=35Xl9i8DdhY) | PAN & BROOM, 13:25 | full change of a hotel twin: strip, sheet, reach-in duvet cover, pillow, bedspread; real-speed demo at 9:09-11:52 | fixed, frontal across the bed, whole body above the bed; some close-ups | **yes, used (primary)** |
| [Standard Bed Making (3 sheets in under 5 minutes), TESDA NC2](https://www.youtube.com/watch?v=j590aOk1yvQ) | Enrico Martin, 4:12 | triple sheeting, mitered corners, all layers tucked together; one continuous take | fixed at the foot corner, legs behind the bed | **yes, used** |
| [The best way to put on a duvet cover](https://www.youtube.com/watch?v=FzbpdAawx4Y) | Which?, 4:16 | inside-out and roll (burrito), with the timed averages | mostly wide, edited, some close-ups | **yes, used** (the only clean roll demo) |
| [Making an Unoccupied Bed](https://www.youtube.com/watch?v=K0c9fSd46JA) | Open RN (CC-BY 4.0), 8:42 | hospital bed: strip, bottom sheets, mitered corners | wide shots alternate with close-ups | good runner-up; hospital bed |
| [1 winner making bed contest](https://www.youtube.com/watch?v=lMNjj2Iz6A8) | Housekeeping Pemula, 8:40 | competition double bed, very fast | handheld from the crowd, many people in frame | no (multi-person, occlusion) |
| [Bed Making Championship](https://www.youtube.com/watch?v=SMwTQ1JtQH0) | Ozzy Man Reviews, 3:07 | competition, flick-spread of sheet and duvet | edited, commentary, cuts | no |
| [Hospitality Techniques Masterclass Ep. 5](https://www.youtube.com/watch?v=G3dIEdDi0uM) | The Hotel Show, 4:34 | 5-star hotel bed, one attendant | cuts between angles and close-ups | partly |
| [Housekeeping L3: Making the bed](https://www.youtube.com/watch?v=YhiShK-9RY4) | RP E-Learning, 18:55 | king bed with bed skirt, mattress lift | fixed wide plus close-ups | partly |
| [Hotel Room Cleaning Sequence](https://www.youtube.com/watch?v=ggZ8QxMN8Uw) | A J, 10:18 | whole room in 35 captioned steps; a short attendant who tucks kneeling | cinematic, moving camera, cuts, close-ups | **used (2026-11-03)** for technique and posture, not for timing |
| [Fastest Korean Style: Half Fold](https://www.youtube.com/watch?v=2jRDCnVxDKw) / [Squid](https://www.youtube.com/watch?v=Q3ESbU5I4BQ) | Bulldog's H/K, 1:18 / 3:47 | fast duvet methods | handheld, close | no |
| [Burrito roll trick](https://www.youtube.com/watch?v=92Tax138jx0) | Kelsey Hayward, 3:57 | roll method on a king | fixed, body often out of frame | partly |
| [Vancouver Airport Marriott: the perfect bed](https://www.youtube.com/watch?v=9GwYj0UA1h8) | Marriott, 3:43 | hotel bed, hospital corners | handheld, cuts | no |
| [Traditional bed making, TESDA](https://www.youtube.com/watch?v=LGzAyKrtdGQ) | Charlie Sevilla, 6:56 | triple sheet, 9 steps | close, captions | no |
| [Unoccupied Bed Making Procedure](https://www.youtube.com/watch?v=CWEIWlqueBY) | Nursing Skills, 5:47 | hospital bed | fixed wide, old SD | partly |
| [Room attendant speed, arrival room](https://www.youtube.com/watch?v=6ScLIYS2WzU) | Lisna Channel, 13:28 | whole room, real time | handheld vlog | no |

## What the tracking measured

MediaPipe Pose Landmarker (full) on every 2nd frame (12.5-15 Hz), 33 landmarks per frame; a person was found in
81 % (primary), 92 % (TESDA) and 76 % (Which?) of the samples. Measures come from the world landmarks (metres,
hip-centred). The cameras are fixed and roughly level, so world "down" is taken as gravity.

- **Heights** are wrist minus pelvis (measured). Above-floor values add an estimated standing pelvis height of
  0.85-0.87 m (1.84 x the measured shoulder-to-hip length, from body proportions), because the feet are hidden
  behind the bed in nearly every frame.
- **Mattress top**, measured in the image where the person stands upright at the bed's long side (rows of
  mattress top and pelvis, scaled by the torso's pixel length): **0.18 m below the pelvis** in the primary video
  (t = 25 s) and **0.19 m** in the TESDA video (t = 214 s), so about 0.67-0.69 m above the floor. Not measured in the
  Which? video (she stands well behind the bed edge).
- **Reach** = horizontal distance pelvis to the farther wrist (p90 given, not max; depth is the noisiest axis).
- **Both hands** = share of the time a wrist moves (> 0.3 m/s relative to the pelvis) that both do.
- **Bending** = trunk lean from vertical (shoulder midpoint over pelvis). The shoulder-hip-knee angle was computed
  too but is not reported: the knees are behind the bed and MediaPipe guesses them.
- **Walks** = bouts of at least 0.6 s with the pelvis moving more than 0.8 torso lengths per second, shot cuts
  excluded. Not meaningful for the edited Which? video.

![Skeletons](img/bedmaking-poses.png)

*Primary video, each phase at 20/50/80 % of its time, front view, drawn from the tracked world landmarks on a blank
background (legs below the mattress line are the model's guess).*

![Timeline](img/bedmaking-timeline.png)

*Wrist heights and trunk lean over the real-speed demo (top) and the continuous TESDA take (bottom), phases shaded.*

### Phases

Wrist heights are relative to the pelvis (negative = below). Lean in degrees from vertical.

**PAN & BROOM** (twin hotel bed; S = stripping at tutorial pace with captions, M = the real-speed demonstration)

| Phase | What | Video time, s | Duration, s | Wrist vs pelvis p10 / p50 / p90, m | Wrist vs mattress top p10 / p50, m | Reach p50 / p90, m | Both hands | Lean p50 / p90 | Time bent > 45 deg | Walks |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 | pillowcases off, pillows aside | 72-82 | 10 | -0.05 / +0.04 / +0.21 | +0.13 / +0.22 | 0.28 / 0.42 | 57 % | 27 / 37 | 0 % | 0 |
| S2 | duvet out of its cover (3-4 pulls), duvet folded aside | 82-106 | 24 | +0.01 / +0.13 / +0.30 | +0.19 / +0.31 | 0.38 / 0.69 | 63 % | 20 / 35 | 3 % | 1 |
| S3 | bottom sheet pulled off toward her | 106-116 | 10 | -0.10 / +0.07 / +0.22 | +0.08 / +0.25 | 0.42 / 0.51 | 57 % | 17 / 44 | 8 % | 0 |
| S4 | dirty linen bundled, carried out in one trip | 116-131 | 15 | +0.02 / +0.09 / +0.17 | +0.20 / +0.27 | 0.34 / 0.42 | 41 % | 17 / 30 | 0 % | 1 |
| M1 | bottom sheet unfolded on the centre line, opened with both hands | 549-561 | 12 | -0.11 / +0.11 / +0.35 | +0.07 / +0.29 | 0.54 / 0.70 | 65 % | 25 / 48 | 18 % | 0 |
| M2 | sheet tucked: head corners, along the side, foot corners | 561-611 | 50 | -0.22 / -0.10 / +0.01 | -0.04 / +0.08 | 0.51 / 0.68 | 52 % | 54 / 65 | 72 % | 5 |
| M3 | duvet into cover: hands in the cover's corners, grab the duvet's, lift, shake | 612-645 | 33 | +0.06 / +0.20 / +0.33 | +0.24 / +0.38 | 0.25 / 0.50 | 69 % | 26 / 40 | 5 % | 1 |
| M4 | duvet laid out, straightened, top folded | 645-671 | 26 | -0.21 / -0.06 / +0.13 | -0.03 / +0.12 | 0.48 / 0.69 | 60 % | 47 / 60 | 53 % | 2 |
| M5 | pillow into case, placed | 672-690 | 18 | -0.15 / +0.01 / +0.24 | +0.03 / +0.19 | 0.45 / 0.55 | 73 % | 30 / 53 | 25 % | 1 |
| M6 | bedspread over both beds | 692-712 | 20 | -0.06 / +0.02 / +0.17 | +0.12 / +0.20 | 0.36 / 0.55 | 46 % | 11 / 47 | 12 % | 1 |

Stripping took 59 s at teaching pace; the real-speed make (M1-M6) took 163 s for one twin bed.

**TESDA assessment** (single bed on a box spring, triple sheeting, one continuous 252 s take)

| Phase | What | Video time, s | Duration, s | Wrist vs pelvis p10 / p50 / p90, m | Reach p50 / p90, m | Both hands | Lean p50 / p90 | Time bent > 45 deg | Walks |
|---|---|---|---|---|---|---|---|---|---|
| J1 | walk in with the linen | 0-8 | 8 | -0.06 / +0.06 / +0.17 | 0.32 / 0.62 | 55 % | 18 / 49 | 20 % | 0 |
| J2 | bottom sheet thrown open over the bed | 8-15 | 7 | -0.13 / +0.06 / +0.50 | 0.73 / 0.81 | 81 % | 41 / 58 | 30 % | 0 |
| J3 | bottom sheet: mitered corners and side tucks, all four corners | 15-57 | 42 | -0.06 / +0.06 / +0.21 | 0.36 / 0.51 | 66 % | 31 / 59 | 26 % | 1 |
| J4 | second sheet spread (flicked out) | 57-82 | 25 | -0.14 / +0.17 / +0.52 | 0.51 / 0.72 | 77 % | 30 / 59 | 26 % | 0 |
| J5 | blanket spread | 82-102 | 20 | -0.18 / +0.02 / +0.52 | 0.61 / 0.75 | 65 % | 43 / 66 | 46 % | 0 |
| J6 | third sheet spread over the blanket | 102-128 | 26 | -0.17 / -0.05 / +0.45 | 0.58 / 0.74 | 69 % | 50 / 70 | 59 % | 0 |
| J7 | all layers tucked together at foot and sides, mitered corners | 128-198 | 70 | -0.13 / +0.00 / +0.18 | 0.37 / 0.61 | 66 % | 40 / 70 | 43 % | 7 |
| J8 | bedspread laid | 198-215 | 17 | -0.09 / +0.03 / +0.38 | 0.34 / 0.63 | 74 % | 22 / 68 | 29 % | 3 |
| J9 | pillow into case, placed | 215-232 | 17 | -0.10 / +0.09 / +0.28 | 0.36 / 0.56 | 63 % | 17 / 59 | 17 % | 1 |
| J10 | bedspread folded over the pillow, smoothed | 232-252 | 20 | -0.31 / -0.08 / +0.09 | 0.51 / 0.75 | 66 % | 60 / 84 | 80 % | 2 |

**Which? duvet cover** (edited video, so durations are the edit's, not timed; the timed averages are above)

| Phase | What | Wrist vs pelvis p10 / p50 / p90, m | Reach p50 / p90, m | Both hands | Lean p50 / p90 | Time bent > 45 deg | Tracked |
|---|---|---|---|---|---|---|---|
| W2 | inside-out: arms into the cover's two far corners | +0.09 / +0.24 / +0.43 | 0.28 / 0.50 | 74 % | 20 / 36 | 4 % | 56 % |
| W3 | grip the duvet's near corners through the cover | -0.03 / +0.19 / +0.40 | 0.32 / 0.38 | 63 % | 28 / 36 | 4 % | 90 % |
| W4 | arms up, shake the cover down over the duvet | +0.09 / +0.29 / **+0.67** | 0.37 / 0.55 | 85 % | 27 / 59 | 27 % | 89 % |
| W5 | pull the cover over the rest, straighten | -0.09 / +0.08 / +0.27 | 0.39 / 0.52 | 63 % | 25 / 44 | 6 % | 97 % |
| R1 | roll: cover inside out flat, duvet on top, corners aligned | -0.32 / -0.07 / +0.29 | 0.43 / 0.57 | 65 % | 46 / 69 | 50 % | 44 % |
| R2 | roll both together, head to foot | -0.53 / -0.21 / -0.08 | 0.45 / 0.55 | 54 % | 60 / (unreliable) | 84 % | 56 % |
| R3 | flip the cover's opening over the roll's ends | -0.27 / -0.10 / +0.07 | 0.47 / 0.60 | 62 % | 56 / 88 | 78 % | 60 % |
| R4 | unroll the other way | -0.21 / -0.09 / +0.02 | 0.49 / 0.61 | 50 % | 49 / 66 | 58 % | 98 % |
| R5 | shake out | -0.18 / -0.10 / +0.05 | 0.41 / 0.53 | 62 % | 38 / 62 | 41 % | 95 % |

**A J: hotel room clean, short room attendant** (cinematic edit, so durations are the edit's; tracked 74 %; her
legs are rarely visible, so "kneeling" is marked by eye from the frames, and above-floor heights are not given)

| Phase | What | Video time, s | Wrist vs pelvis p10 / p50 / p90, m | Reach p50 / p90, m | Both hands | Lean p50 / p90 | Time bent > 45 deg |
|---|---|---|---|---|---|---|---|
| A1 | step 8: strip all dirty linen | 102-117 | -0.03 / +0.13 / +0.29 | 0.36 / 0.49 | 65 % | 19 / 32 | 5 % |
| A4 | step 19: bottom sheet unfolded, flicked open, spread | 252-271 | -0.03 / +0.09 / +0.34 | 0.39 / 0.52 | 64 % | 24 / 42 | 6 % |
| A5 | **kneeling**: bottom sheet tucked and mitered at the corners | 271-298 | -0.02 / +0.10 / +0.19 | 0.39 / 0.60 | 46 % | 25 / 52 | 13 % |
| A6 | top sheet laid; a corner tucked kneeling (308-317) | 298-321 | -0.04 / +0.14 / +0.26 | 0.43 / 0.60 | 52 % | 24 / 50 | 16 % |
| A7 | blanket and top sheet spread and aligned, standing | 321-345 | -0.10 / -0.02 / +0.13 | 0.49 / 0.62 | 56 % | 35 / 62 | 42 % |
| A8 | **kneeling**: all layers tucked along the side and corners | 345-388 | -0.01 / +0.09 / +0.21 | 0.41 / 0.55 | 39 % | 27 / 40 | 8 % |
| A9 | **kneeling**: step 20, "tighten the bed" | 388-400 | +0.04 / +0.21 / +0.30 | 0.34 / 0.54 | 40 % | 11 / 28 | 0 % |
| A10 | step 21: pillowcases | 400-422 | -0.11 / +0.09 / +0.39 | 0.42 / 0.64 | 77 % | 33 / 95 | 40 % |

She spends about 80 s of the roughly 160 s of bed-making footage (239-400 s) on one or both knees: every tuck,
every corner and the final tightening. Kneeling, her trunk leans 25-27 deg (median) and is past 45 deg only 8-13 %
of the time, with the hands at or above her pelvis (+0.09-0.10 m), against 40-54 deg and 43-72 % for the two
taller people who tucked standing and bent (M2, J7), whose hands were 0.0-0.1 m below the pelvis. Kneeling drops
the pelvis to the mattress edge instead of bending the back down to it.

Her height: in the doorway frame (241 s) she spans 132 px from bun to shoes, and the kitchenette counter beside her,
at about the same distance from the camera, is 86 px above the floor. If the counter is a standard 0.90 m, she is
about 1.4 m tall (1.3-1.45 m for a 0.85-0.92 m counter, allowing for her bun and slight stoop): consistent with "not taller than 150 cm". The bed is a
box-spring twin with a mattress protector, triple-sheeted (sheet, blanket, sheet; no duvet cover).

The room's order (35 captioned steps, 618 s edit): knock, lights, curtains and windows open; caddy into the bathroom,
vacuum by the window; **pre-spray toilet, basin and shower first so the chemicals work while the bed is done**; strip
all linen into a bag, bathroom linen too, bag by the door; rubbish and recycling bagged and out, bin relined; count
the clean sheets; make the bed (steps 19-22: bed, tighten, pillowcases, pillows); put on PPE; clean the bathroom
"working from high to low, in to out" (shower, vanity, toilet), new bathroom linen and toilet paper, floor last;
vacuum "from the furthest point away from the door, backwards to the door", nozzle for corners and edges; check
fixtures, close windows, air freshener, lights off, close the door. Each bag is carried out once and the clean set is brought in once.

![Reach](img/bedmaking-reach.png)

*Primary video, wrists seen from above relative to the pelvis (forward = across the bed), with the R1's hand
reach: 0.51 m from the pelvis axis with the hand at pelvis height, any direction (sampled over the arm's soft joint
limits with `r1ai.kinematics.keypoints`, waist straight, no step).*

## What an efficient human does

1. **Stage the clean set beside the bed** (other bed, chair), one trip to the cart, nothing on the floor.
2. **Strip in one pass from one side**: pillowcases off (10 s); duvet pulled out of its cover with 3-4 long pulls
   while standing still (24 s), duvet folded and set aside; bottom sheet pulled toward you by the far corners (10 s);
   all dirty linen bundled into one sheet and carried out once (15 s). Hands work 0.1-0.3 m above the mattress top,
   trunk mostly upright (lean p50 17-27 deg). About 1 minute.
3. **Lay the bottom sheet on the bed's centre line and open it with a two-handed flick** (7-12 s): the widest
   reach of the job (p90 0.70-0.81 m from the pelvis) and the most two-handed (65-81 %).
4. **Spread every top layer before tucking any** (sheet, blanket, sheet: 20-26 s each, flicked out from one side,
   wrists up to 0.5 m above the pelvis at the flick).
5. **Tuck in one lap of the bed**: head corners, side, foot corners, mitered; tuck all layers at once. This is the
   longest and most bent phase: 50-70 s, trunk lean 40-54 deg median (65-70 deg p90), bent over 45 deg for
   43-72 % of the time, hands at or just below the mattress top (p10 0.04-0.22 m below the pelvis), 5-7 walking bouts.
6. **Duvet cover by the reach-in / inside-out method** (33 s in the real-speed demo; 1:23 average for Which?'s
   volunteers): hands into the cover's far corners, grab the duvet's corners through it, lift and shake. Hands
   reach 0.3-0.7 m above the pelvis, close together (0.28 m apart), trunk upright.
7. **Pillows** 17-18 s each video; **bedspread and smoothing** about 20 s.
8. **A short person kneels to tuck.** The ~1.4 m attendant does every tuck and corner on her knees with her back
   nearly upright (lean 25-27 deg median) and her hands at pelvis height, instead of bending over (40-54 deg) as the
   taller people did.
9. **Around the bed, plan the room:** pre-spray the bathroom before the bed so the chemicals dwell; one bag of linen
   and one of rubbish, each carried once; clean high to low and in to out; vacuum last, backwards to the door.

Real-speed totals: one twin bed made in 163 s (PAN & BROOM); triple-sheeted single bed in 252 s (TESDA). Both
people walked round the bed in short hops (10 walking bouts for the real-speed make, 14 for the TESDA bed), never
reaching across it.

## What this means for a 1.3 m humanoid

- **Height is not the problem; reach is.** For these people the mattress top was 0.18-0.19 m below the pelvis
  (0.67-0.69 m above the floor). The R1's pelvis is 0.72 m above its feet (`r1ai.kinematics.keypoints` at zero
  pose), so our 0.55 m mattress top is 0.17 m below it: the robot works at the same height relative to its pelvis
  as a human at a hotel bed. Hands at about pelvis height for stripping and spreading; no deep bend for anything on
  top of the mattress.
- **The robot reaches less than half as far as the humans did.** The humans' p90 reach was 0.68-0.81 m from the
  pelvis (with up to 50-60 deg of trunk lean), on single beds 0.9 m wide. The R1's hand reaches 0.51 m from the
  pelvis axis at pelvis height in any direction, 0.39 m straight forward, and 0.39 m (0.27 m forward) with the hand
  0.1-0.3 m below the pelvis, i.e. at the mattress edge (repo kinematics, `_HAND_OFFSET` 0.08 m beyond the wrist,
  waist straight, no step). The sim's R1 carries the G1's hand, whose grasp point (manip.py) sits 0.21 m beyond the
  wrist roll joint: that point reaches 0.53 m (0.43 m forward) at mattress height (table below). A 1.6 m bed's
  centre line is 0.8 m from the edge. So: work from the bed's edge with the hands near it, walk round (both long
  sides for every layer, all four corners for tucking), and move cloth to the hands by pulling rather than reaching
  out to it. Budget at least the humans' 5-7 relocations per tucking lap, likely more.
- **Strip by pulling toward the body, not by lifting.** S2-S3 are pulls toward the pelvis at mattress-top height
  with both hands; the sim's current strip (pinch the foot end and walk backwards, docs/household-sim.md) matches
  this. The human gathers all linen into one bundle and makes one trip: grasp-and-gather is the useful skill, not
  more trips to the basket.
- **Tucking is where humans bend 50-65 deg; the robot cannot. Copy the short attendant: go down, not over.** In our
  sim the waist bend is limited to 0.25 rad (14 deg) under an arm override, because a 0.5 rad bend tipped the G1
  over; the R1 model's waist pitch is locked. The ~1.4 m attendant tucks kneeling with the trunk at 25 deg and her
  hands at pelvis height. So: squat or kneel with the trunk upright (a 0.2 m squat brings the R1's pelvis from 0.74 m
  to the mattress top), or avoid the low tuck (topper-and-mattress tuck as in the PAN & BROOM hotel, fitted sheet). The humans' hands went down to about 0.1 m below the mattress top at the edge (p10 0.04-0.12 m); for our bed
  that is about 0.45 m above the floor, 0.27 m below the R1's pelvis, with the body upright.
- **Spreading is a two-handed flick with hands 0.5-0.8 m apart** (M1 hand separation p50 0.77 m), wrists rising
  0.35-0.5 m above the pelvis at the flick. A slower alternative for the robot: unfold on the centre line and pull
  each half open toward the edge, which needs only planar two-handed pulls at mattress height.
- **Duvet cover: use the roll (burrito), not the inside-out shake.** The fast inside-out method needs the wrists
  0.67 m above the pelvis (p90), about 1.5 m above the floor, to shake a 2 m cover down; a 1.3 m robot's shoulders
  are near 1.0 m, so a cover held up by its corners would still drag on the bed and floor. The roll is done flat on the bed with hands 0.1-0.2 m below the pelvis (it is the bent-over method
  for a human: lean 60 deg median, 84 % of the time bent, because a 0.65 m bed is low for them), which suits a short
  robot whose pelvis is near mattress height. It needs the whole flat bed, a long two-handed roll walked along the
  bed's length (2 m), and a flip of the cover's opening over each end of the roll: the hard cloth-in-cloth step.
- **Pillowcases** need in-hand regrasps (holding the case open while pushing the pillow in): leave last, as in
  docs/household-sim.md.

## Robot size: shorter or taller?

Measured from the MuJoCo models (Unitree's `unitree_mujoco` for G1, H1, H1-2, H2; the R1 from `sim/mujoco-web`):
height and pelvis height from the geometry at the zero pose, then 40 000 random arm poses within the joint ranges,
legs straight. The grasp point is the sim's (`manip.py`: 0.15 m along the wrist_yaw_link of a G1 hand; the R1's
G1 hand is mounted 0.06 m along its wrist_roll_link); the handless H1-2 and H2 are given the same hand, the H1 ends
in a ball whose tip is used. "At mattress height" = grasp point 0.45-0.65 m above the floor.

| Robot | Height | Pelvis | Our mattress top vs pelvis | Lowest grasp point | Reach at mattress height (forward) | Reach at pelvis height | Highest grasp point |
|---|---|---|---|---|---|---|---|
| R1 | 1.23 m | 0.74 m | -0.19 m | 0.46 m | 0.53 m (0.43) | 0.64 m | 1.54 m |
| G1 | 1.32 m | 0.79 m | -0.24 m | 0.57 m; 0.54 m at full waist bend | 0.39 m (0.25); 0.48 m (0.43) at full waist bend | 0.61-0.67 m | 1.62 m |
| H1 | 1.80 m | 1.04 m | -0.49 m | 0.83 m | out of reach | 0.75 m | 2.15 m |
| H1-2 | 1.79 m | 1.03 m | -0.48 m | 0.76 m | out of reach | 0.82 m | 2.17 m |
| H2 | 1.84 m | 1.04 m | -0.49 m | 0.89 m; 0.83 m at full waist bend | out of reach | 0.67-0.80 m | 2.16 m |
| people in the videos | ~1.4-1.7 m | ~0.75-0.9 m | -0.18 to -0.19 m (hotel beds) | | | wrist p90 0.68-0.81 m, leaning | |

- **A 1.8 m robot reaches like a person** (0.75-0.82 m at pelvis height, against 0.6 m for the G1 and R1) and could
  do the fast inside-out duvet shake (hands to 2.1 m), but **cannot get its hand down to our 0.55 m mattress
  standing**, even with the H2's full waist bend: everything on the bed, and the tuck at about 0.45 m, needs a squat
  of 0.3-0.45 m or kneeling. Our mattress is 0.49 m below its pelvis; for the people it was 0.18 m. It would be
  making a futon. A 1.8 m robot suits a bed raised to about 0.85 m (hospital or care bed).
- **The short attendant is the better model for our robots than the taller people.** A ~1.4 m person makes a
  hotel bed quickly by walking round it and kneeling for the low work; the 1.2-1.3 m R1 and G1 have our mattress
  0.19-0.24 m below the pelvis, as the people did, so the remaining gaps are reach (more relocations) and getting
  down for the tuck without bending the waist (squat or kneel).
- For 0.65-0.7 m hotel beds the matching robot would be about 1.5-1.6 m tall; none of the Unitree models here is.

## Wrist trajectories for the sim

`sim/household/data/bedmaking_wrists.json` (119 KB): PAN & BROOM phases S1-S4 (strip) and M1-M2 (spread and tuck
the bottom sheet), 10 Hz, left and right wrist and the shoulder midpoint in the body frame at the pelvis (x forward,
y left, z up, metres; same axes as `r1ai.mimic.retarget.torso_frame`), plus trunk lean. The header has the source
URL, video time and frame range per phase, the human's arm length (0.47 m), standing pelvis height (0.87 m, est.)
and the mattress top (0.18 m below the pelvis). Scale positions by robot arm length / 0.47 before replaying them as
arm targets. Caveats: the strip phases are at teaching pace; forward (x, toward the camera) is the noisiest axis;
the person also walks during M2 (5 relocations), which the pelvis-relative paths do not include.

Reproduce: `~/projects/bedmaking-videos/scripts/` (`track.py` runs the repo's `PoseTracker` on a video; `analyze.py`
writes the tables, these figures and the JSON; `captions.py` collects a video's burned-in step captions;
`robots_reach.py`, run with `sim/household/.venv`, measures the robot table). Downloaded videos are untrusted data and run only with `python -I`.
