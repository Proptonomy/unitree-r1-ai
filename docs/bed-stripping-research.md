# Stripping a bed: how professionals take the old linen off, what "done" means, and recipes for our robots (2026-11-03)

The simulator's strip task is being redefined as: both pillows out of their old cases, both duvets out of their old
covers (Nordic single duvets, covers open on the short end, toward the foot), the bottom sheet off the mattress, and all
old linen in the laundry basket, none on the floor. This doc answers four questions for that task: how professionals do
each removal (grip points, pull direction, one or two hands, walking), what hotel and hospital standards count as a
stripped bed, which open datasets show linen removal, and what our 1.2-1.3 m robots should do, step by step, with a
measurable success check for each step.

It builds on, and does not repeat:
- [bedmaking-research.md](bedmaking-research.md): PAN & BROOM's strip phases S1-S4 tracked (pillowcases off 10 s,
  duvet out of its cover in 3-4 pulls 24 s, sheet pulled off 10 s, one bundle 15 s), robot reach versus bed height.
- [hotel-linen-research.md](hotel-linen-research.md): nine hotel videos tracked with pose and hand landmarks, time per
  checklist step (pillowcase off 6.5 s at real speed, cover off 67 s at teaching pace, sheet off 34-58 s), body metrics
  per phase, a robot primitive table, and the human-motion datasets (Nymeria, Ego4D, Charades, EgoDex).
- [household-datasets.md](household-datasets.md), [unitree-bed-dataset.md](unitree-bed-dataset.md): robot datasets,
  Unitree's G1 bed-making data replayed.
- [household-sim.md](household-sim.md) "Duvet cover and pillowcases": the bodiless-hand bench for putting covers and
  cases on, which this doc reuses in reverse.

## Short answer

- **Pillow out of its case: hold one, pull the other along the pillow's axis, or let gravity do it.** Three methods
  seen: (1) pillow held horizontally at chest height, one hand pinching the case's closed-end corner, the other on the
  pillow at the opening; the hands move apart 0.35-0.45 m in about 0.5 s and the pillow drops onto the bed (RP
  E-Learning); (2) pillow held upright by its end through the opening, the case peeled down in 4-5 short strokes of
  0.13-0.17 m, then pulled clear (Tower Project); (3) pillow lifted by the case and shaken so it falls out (Crew Hotel
  TV). 6-12 s per pillow. The sim already measured the gravity version by accident: a pillow lifted upright by its bare
  end "comes straight out of the case, which stays on the bed" (household-sim.md). That is the removal recipe.
- **Duvet out of its cover: open the closure, take the duvet by its end through the opening, pull it out toward you
  and upward, leave the cover on the bed.** Seen in RP E-Learning and Crew Hotel TV: 2-4 pulls, each 0.35-0.7 m, back
  toward the body and up (wrist rising 0.15-0.55 m), both hands moving together, standing still. The Nordic alternative
  (NSS HK, single duvet) holds the duvet up by the opening end and shakes the cover down, wrists up to 0.78 m above the
  pelvis: out of a 1.3 m robot's range with a 2 m cover. One trainer (NSS HK) says to pull covers off **inside out**,
  because the next fitting starts from an inside-out cover; our robots fit covers flat, so this does not matter for them.
- **Bottom sheet: untuck all round first, then gather the corners to the centre and roll it inward; no shaking.**
  Pulling tucked linen is hard, so it is released all round before pulling (Housekeeping Pemula; hospital SOP).
- **Where things go:** dirty linen straight into the hamper or bag at the bed, rolled inward, never on the floor; pillows
  and duvets on a clean surface (chair, table, or the side of the bed you will make from), never the floor; the duvet
  itself stays in the room. One bundle, one trip.
- **Done means:** all linen and covers off, linen in the bag, mattress and protector checked (stained, torn or damaged
  protector also off), guest belongings found and logged, nothing on the floor. The sim checks are in "Success
  criteria" below.
- **Datasets: nobody has released data of linen coming off a bed**, in LeRobot format or any other, robot or human.
  The nearest robot removals are Unitree's `G1_WBT_*_Pick_Cloth_On_Bed_And_Put_In_Laundry` (clothes off a bed into a
  basket) and AgiBot World task 460 (a pillowcase off a clothesline into a basket).
- **For our robots:** cases off by lifting each pillow by its opening end (the case stays on the bed), covers off by
  pulling the duvet out through the opening up-and-back while side-stepping backwards, the sheet by the existing
  pull-and-walk-back skill, then each item to the basket. In our sim the sheet does not collide with the duvets, covers
  or cases, so the human "one bundle in the sheet" does not work there: carry items separately, or enable that contact
  for the strip task.

## Videos

Screened from 10 YouTube searches aimed at stripping ("how to strip a bed housekeeping", "remove pillowcase
housekeeping", "strip bed linen hotel training", "fastest way to remove duvet cover", ...), plus the hotel videos already
downloaded for hotel-linen-research.md. Times are video seconds. "By eye" = read from frames 1-2 s apart; nothing here
was measured from a single frame.

| Video | Channel, length | Pace, camera | What the hands do |
|---|---|---|---|
| [How to Remove Used Bed Linen in a Hotel Room](https://www.youtube.com/watch?v=PvKRTILUHt8) | RP E-Learning, 7:52 | teaching, narrated, fixed wide with cutaways; also tracked in hotel-linen-research.md | **Cover:** 183-186 opens the cover's closure, holding the opening end at waist height; 189-204 at the bed's long side by the opening, both hands into the opening, take the duvet's end and pull it out toward her and up in 2-3 pulls, the cover left lying on the bed; 210-212 duvet lifted and flicked over; 214-221 folded on the bed; 224-252 empty cover picked up, folded. **Cases:** 262-274 per pillow: picks it up, holds it upright against her body, fingers into the opening, tilts it level, one hand pinches the case's closed-end corner, the other holds the pillow at the opening, hands move apart, the pillow drops onto the bed, the case is folded ("Remember to fold even linens to be washed", 285-290). Four pillows: ~12 s each for the removal itself at teaching pace (21 s each with picking up and stacking, hotel-linen-research.md R2). Sheets 342-400: pulled off, gathered. |
| [Step by step stripping bed](https://www.youtube.com/watch?v=nnu9fMSIa24) | Crew Hotel TV, 3:10 | near real time, handheld, many cuts | 38-62 pillows: lifts each by the case and shakes it so the pillow falls out onto the bed (5-8 s each, by eye). 70-78 opens the cover at the foot corner, takes the duvet inside; 82-94 pulls the duvet out toward himself, cover left in a heap; 98-104 lifts the duvet high and shakes it; 107-114 folds it on the bed; 120 puts it on the window ledge; 128-156 bottom sheet gathered, bundle out. About 2 min (38-156 s) for two pillows, one duvet and the sheet. |
| [Housekeeping Training video - Stripping the room](https://www.youtube.com/watch?v=WlW8S2Vnvv4) | NSS HK, 9:41 | real time, handheld (Nordic serviced apartment, single beds, single duvets) | Captions: "when you're removing the bed sheets always pull the blanket covers inside out" (143-151), "because when we are putting them later on they should be inside out" (340-346), "blankets and pillows put on the same side where you are ... then you don't need to run around the bed" (352-364), lost and found "written down, which room number and which date" (189-210), pillow and duvet may go in the bathtub "but check first that there's no water" (388-393). 336-350: one cover off a single duvet in ~14 s: lifts the duvet by the opening end, shakes it up and down three times until the cover drops away, folds the duvet in her arms, puts it in the wardrobe (352). |
| [Stripping a pillowcase - hotel @ home](https://www.youtube.com/watch?v=1UIWzRsYg3Y) | Tower Project (job coach), 1:16 | fixed camera, whole body, teaching | 6-19: "go to the hole at the top of the pillow ... remove it from the pillow case, taking our time, pulling it down": pillow upright, opening at the top; one hand holds the pillow's top end through the opening, the other grips the case lower down and pulls it down in short strokes, then the hands separate and the pillow is out. ~10 s. |
| [How to stripping bed sheet](https://www.youtube.com/watch?v=G1R_63jO7E0) | Hotel Education, 1:35 | captioned procedure | The steps, as captioned: secure all items on the bed; pull the mattress; remove all linens still attached; remove the inner (duvet) from the duvet cover; wrap all linen to be changed; put the dirty linen in the linen hamper. |
| [Housekeeping supervisor tips: proper stripping of hotel bed linen](https://www.youtube.com/watch?v=RUd1HDvqBv8) | Ser Jayson (5-star hotel housekeeping supervisor, Doha; 18 years), 3:21 | talking head with captions | "Important point no. 1: check the bed linen for guest items" (a phone in the sheets, 55 s); "Important point no. 3: pillows and duvet must place on the top of chair or table" (96 s). At 85 s a stained sheet is shown tied in a knot (point 2 not read). |
| [Step-by-Step Bed Stripping](https://www.youtube.com/watch?v=IyBvka5NmrM) | Housekeeping Pemula, 7:49 | teaching, Indonesian (auto-translated captions) | Separate used from unused items; take the linen off one piece at a time to check for guest belongings ("the guest's belongings can be carried over in the sheet and thrown in the laundry"); "release the locks first" (untuck all round), "if you don't, it's hard to pull"; check whether the linen is soiled. |
| [Stripping bed linen](https://www.youtube.com/watch?v=DXFXDSSjiSs) | Novi Yonardy, 1:58 | handheld, two attendants | Two people, one per long side of a king bed: cases off, duvet out of its cover with one at each side (14-37), all linen gathered. |

Downloaded at ≤ 480p into `~/projects/bedmaking-videos/strip/videos/` (outside the repo), contact sheets in `strip/sheets/`.
Also screened, not used: a hospital "Unoccupied Bed Stripping" (no longer downloadable), TESDA NC II bed-stripping
tutorials (Janine & Beyond; the duvet one is tracked in hotel-linen-research.md), and pillowcase how-tos that only fit cases.

## What the hands do, measured

Pose and hand landmarks (MediaPipe, `hotel/scripts/track2.py`) on the windows below; strokes from
`strip/scripts/strokes.py`: a stroke is a run of ≥ 0.25 s in which a wrist moves faster than 0.35 m/s relative to the
pelvis. Body frame at the pelvis: x forward, y left, z up. RP E-Learning reuses hotel-linen-research.md's tracking; Tower
Project and NSS HK were tracked for this doc (every frame).

| Clip | What | Tracked | Wrist height vs pelvis p10 / p50 / p90 | Hand separation p50 (p90) | Reach p50 / p90 | Trunk lean p50 |
|---|---|---|---|---|---|---|
| RP E-Learning 186-206 s | duvet pulled out of its cover | 64 % (cutaways) | -0.01 / +0.12 / +0.27 m | 0.31 (0.59) m | 0.32 / 0.52 m | 18 deg |
| RP E-Learning 206-225 s | duvet flicked and folded on the bed | 75 % | -0.10 / +0.05 / +0.25 m | 0.36 (0.78) m | 0.46 / 0.62 m | 31 deg |
| RP E-Learning 262-275 s | one pillow out of its case, in the air | 97 % | +0.01 / +0.10 / +0.28 m | 0.36 (0.60) m | 0.36 / 0.44 m | 15 deg |
| Tower Project 5-20 s | one pillow out of its case, upright, peeled down | 100 % | -0.01 / +0.13 / +0.24 m | 0.30 (0.63) m | 0.33 / 0.46 m | 11 deg |
| NSS HK 336-352 s | cover shaken off a single duvet, held up (handheld camera, so "up" is approximate) | 99 % | +0.03 / +0.24 / **+0.59** m | 0.25 (0.64) m | 0.31 / 0.53 m | 13 deg |

The strokes that do the work:
- **Duvet out (RP E-Learning):** the long strokes go back toward the body and up, with both hands moving the same way:
  201.0-201.7 s left hand (-0.30, -0.29, +0.34) m, 0.53 m, right hand 201.5-201.7 s (-0.39, -0.09, +0.56) m; 203.1-204.0 s
  right hand (-0.51, -0.09, +0.15) m, left (-0.24, 0, +0.03). Peak speed 0.8-1.9 m/s. Between pulls the hands drop back
  0.2-0.4 m to re-grip. She does not walk (hotel-linen-research.md: 0-1 walking bouts in the whole cover-off phase).
  Strokes crossing a camera cut (187.9-188.3 s) are left out.
- **Pillow out (RP E-Learning):** the hands are 0.42 m apart and move apart to 0.78 m in 0.4 s (272.3-272.7 s), then
  0.85 m; the pillow falls out at about 273-274 s (a camera cut at 273.2 s ends the clean view). One hand moves along the pillow's axis; the other holds still.
- **Pillow out (Tower Project):** four short downward peels of 0.13-0.17 m with the case hand (8.5, 10.8 s), then both
  hands rising together 0.14-0.15 m (15.4-17.1 s) as the case slides off; the last separation, 0.31 to 0.63 m at 17.8 s,
  coincides with a jump the cut detector flags (15.4, threshold 15), so treat it as approximate.
- **Shake-out (NSS HK):** vertical strokes of 0.4-0.8 m (e.g. 342.6-343.9 s up 0.55 m to +0.78 m above the pelvis,
  343.9-344.7 s down 0.81 m; 347.0-347.7 s down 0.59 m; 348.3-348.6 s up 0.54-0.63 m with both hands), peak speeds 3-6 m/s.
  Three cycles, about 1 s each.

**What this means for the robot.** Pulling the duvet out and taking a pillow out happen at +0.0 to +0.3 m above the
pelvis, 0.3-0.5 m from it, with strokes of 0.35-0.7 m: inside the R1's and G1's envelope once the strokes are cut to the
arm's ~0.45 m (bedmaking-research.md: the R1's grasp point reaches 0.53 m at mattress height, 0.64 m at pelvis height).
The shake-out needs the hands 0.6-0.8 m above the pelvis and 3-6 m/s: for an R1 that is about 1.4-1.5 m above the floor,
at the top of its reach (1.54 m), with a 2 m cover still trailing on the bed. The robot recipes below are therefore
pull-based, and the slow speeds also match the hygiene rule that soiled linen is not shaken.

## Success criteria: what the standards say

| Source | What it requires |
|---|---|
| [Southern Health-Santé Sud, Manitoba: *Stripping / Bed Making*](https://staffnet.southernhealth.ca/wp-content/uploads/Stripping-Bed-Making.pdf) (ORG.1910.PR.038, 2021, environmental services) | "Loosen bedding all the way around starting at far upper corner. Remove pillow cases and place on the bed. Place pillows on a clean surface. With linen loosened, gather linen from each corner to center of the bed. Put gathered linen in a soiled hamper. Linen should not be shaken." Then "make sure mattress is well positioned on bed" before making. |
| [SQA unit PPL1HK1 (HL2Y 04) *Collect Linen and Make Beds*](https://www.sqa.org.uk/sqa/files_ccc/HL2Y_04_PPL1HK1_Collect_Linen_and_Make_Beds.docx) (UK room-attendant qualification; observed by an assessor) | PC 7 "Strip all linen and bed covering from the beds"; PC 8 "Handle and store soiled linen and bed coverings correctly"; PC 9 "Prepare the bed ready for making"; PC 10 "Check the bed base, bed head, linen and bed coverings are clean and not damaged"; PC 13 "Deal with customers' personal property according to your organisation's procedures". Knowledge: why soiled linen is kept separate from clean, how to spot bedbugs, how to report damage. |
| [setupmyhotel.com housekeeping SOP, bed making](https://setupmyhotel.com/train-my-hotel-staff/how-to-define-sop-in-hotels/housekeeping-sop/245-bed-making.html) (hotel SOP template) | Remove all sheets and pillowcases and check the mattress and bedding for stains or damage; check the mattress protector, take it off if "stained, torn, or damaged"; stained or torn linen goes straight into the soiled-linen bag; report damage. |
| Hotel trainers in the videos above | Check the linen for guest items before it goes in the bag (Ser Jayson, Hotel Education, Housekeeping Pemula); log lost and found by room and date (NSS HK); pillows and duvet on a chair or table, not the floor (Ser Jayson), or on the side you will make the bed from (NSS HK); one bundle, carried out once (bedmaking-research.md, hotel-linen-research.md); the duvet stays in the room (RP E-Learning). |
| Healthcare laundry (CDC guidance as quoted in [UTMB policy](https://www.utmb.edu/policies_and_procedures/4229925)) | Soiled linen "handled as little as possible and with minimum agitation"; bagged at the point of use; not sorted or rinsed there. Floors are treated as contaminated, so linen never goes on them. |
| Bed bugs ([Ecolab training material](https://ecolab.com/pages/bed-bug-toolkit/training-tools), [Purdue hotel form](https://www.extension.entm.purdue.edu/bedbugs/pdf/Reporting_Form_Hotel.pdf)) | If signs are seen: bag the linen separately and seal it, check the mattress seams and frame, keep the room closed. |

The hotel videos shake linen (Crew Hotel TV, NSS HK); the hospital SOP and the laundry guidance forbid it. The robot follows
the SOP: it never shakes.

### The same criteria as simulator checks

Each one is a number the run summary can carry, in the style of `judge.py` CHECKS:

| # | Check | How to measure in the sim | Bar |
|---|---|---|---|
| 1 | each pillow out of its case | `bags.covered_axis(case, pillow)` = share of the pillow's length inside its case | ≤ 0.10 per pillow |
| 2 | each duvet out of its cover | `bags.covered(cover, duvet)` | ≤ 0.10 per duvet |
| 3 | bottom sheet off the mattress | `cloth_on_bed("sheet")` (exists; strip_bed bar) | ≤ 0.05 |
| 4 | mattress clear of old linen | `cloth_on_bed` for sheet, both covers, both cases | ≤ 0.05 each |
| 5 | old linen in the basket | `cloth_in_basket(name)` (exists for the sheet; generalise to covers and cases) | ≥ 0.90 each |
| 6 | no linen on the floor | per old-linen cloth, share of vertices below 0.05 m and outside the basket's footprint | ≤ 0.05 each |
| 7 | duvets and pillows kept, clean, off the floor | duvet and pillow centres above 0.3 m (on the bed or a chair) and not in the basket | all four |
| 8 | no shaking | peak speed of any held linen vertex while in a hand | < 2 m/s (humans shaking: 3-6 m/s) |
| 9 | did not fall | `fell` | False |
| 10 | trips to the basket (efficiency, not pass/fail) | count of releases at the basket | humans: 1 |
| 11 | guest item (optional scenario) | a small rigid object (a phone) under the duvet; it must end on the bedside table, not in the basket | not in basket |

Duvets and pillows on the bed (check 7) block the sheet (check 3) in reality; in our sim the sheet passes under them
because sheet-to-duvet contact is off. A chair or luggage rack within 1 m of the bed's foot, as the "clean surface" the
SOPs ask for, keeps the order honest: cases and covers off, pillows and duvets to the chair, then the sheet.

## Datasets

hotel-linen-research.md already searched Hugging Face for "duvet", "bedsheet", "bed sheet", "linen", "housekeeping",
"blanket" and "bed" and covered the human datasets (Nymeria's housekeeping script, the only mocap of real linen work; Ego4D
narrations; Charades; EgoDex). This search added 40 more terms (bed, sheet, duvet, pillow, pillowcase, linen, blanket,
quilt, comforter, bedding, laundry, towel, cloth, fold, make_bed, make_the_bed, the_bed, on_bed, strip, unfold, flatten,
fabric, garment, quilt_cover, the_sheet, the_pillow, laundry_basket, strip_bed, unmake, tidy_bed, spread, fold_blanket,
bed_linen, ...) via `https://huggingface.co/api/datasets?search=`, and listed every dataset of RoboCOIN (810),
BAAI-DataCube (649), unitreerobotics (205), lerobot (192), nvidia (350), LeRobot-worldwide-hackathon (190) and others,
filtered for bed, quilt, duvet, pillow, sheet, linen, blanket, towel, cloth, laundry, fold, comforter, cushion. New
relative to the existing docs, each checked against `meta/info.json` and the task strings:

| Dataset | Robot | Task as recorded | Size | Format | Licence | Linen removal? |
|---|---|---|---|---|---|---|
| [RoboCOIN/R1_Lite_make_the_bed](https://huggingface.co/datasets/RoboCOIN/R1_Lite_make_the_bed) | **Galaxea R1 Lite** (not Unitree R1), two-finger grippers | make the bed; atomic actions grasp, pick, place, pull | 100 ep, 240,837 frames (2.2 h at 30 fps), 6.4 GB | LeRobot v2.1 "extended" + per-frame annotations (end-effector direction, velocity, gripper activity) | Apache-2.0, gated (agree to cite) | no |
| [RoboCOIN/R1_Lite_put_the_pillow_on_the_bed](https://huggingface.co/datasets/RoboCOIN/R1_Lite_put_the_pillow_on_the_bed) | Galaxea R1 Lite | put the pillow on the bed | 48 ep, 53,484 frames, 1.8 GB | as above | Apache-2.0, gated | no |
| [BAAI-DataCube/AgiBotWorld-Beta_G1_task_537_make_the_bed](https://huggingface.co/datasets/BAAI-DataCube/AgiBotWorld-Beta_G1_task_537_make_the_bed) | AgiBot G1 (`a2d`), grippers | "Make the bed: the bed is laid out in front of the robot, with pillows and stuffed toys randomly placed on it, and the corner of the blanket is turned over" (tidying, not changing) | 751 ep, 1,919,631 frames, 66 GB | LeRobot v3.0, 8 cameras | no licence tag; gate: research and academic use only, no commercial use | no |
| [BAAI-DataCube/task_460 Remove the pillowcase from the clothesline...](https://huggingface.co/datasets/BAAI-DataCube/task_460_Remove_the_pillowcase_from_the_clothesline_and_place_it_in_the_basket) | AgiBot G1 (`a2d`) | "Remove the pillowcase from the clothesline and place it in the basket" | 913 ep, 1,407,009 frames, 50 GB | LeRobot v3.0 | as above | a case off a line into a basket; no pillow |
| [unitreerobotics/G1_WBT_Brainco_Adjust_Sickbed](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Adjust_Sickbed) | G1 + BrainCo | "raise the hospital bed" | 200 ep, 159,874 frames, 8.8 GB | LeRobot v3.0 WBT | Apache-2.0 | no (bed mechanism only) |
| `unitreerobotics/G1_WBT_{Brainco,Inspire}_Pick_Up_Multiple_Cushions` ([BrainCo](https://huggingface.co/datasets/unitreerobotics/G1_WBT_Brainco_Pick_Up_Multiple_Cushions)) | G1 + BrainCo / Inspire | "Pick up all the scattered cushions and arrange them neatly on the sofa" | BrainCo 400 ep, 425,554 frames, 18.9 GB | LeRobot v3.0 WBT | Apache-2.0 | no; whole-body carrying of soft pillow-sized objects |
| [naavox/bedroom-laundry-Aug16](https://huggingface.co/datasets/naavox/bedroom-laundry-Aug16) (+ aug5, aug7-2) | `stringman` (robot type as recorded) | "put laundry in the hamper" | 33 ep, 24,280 frames, 1.6 GB | LeRobot v3.0 | Apache-2.0 | no; floor clothes into a hamper |
| [lt-s/AMD_hackathon2025_lift_blanket](https://huggingface.co/datasets/lt-s/AMD_hackathon2025_lift_blanket), `..._drape_blanket`, `..._place_blanket*`, `..._fold_blanket` | two SO-101 arms | "Grab the red loop and gently lift the blanket up, then fold it in thirds and place it at the doll's feet" | 50 ep each, ~18K frames, 0.46 GB | LeRobot v3.0 | Apache-2.0 | toy-scale blanket lift-off |
| [kiteml/so101_blanket_extend](https://huggingface.co/datasets/kiteml/so101_blanket_extend), [tsp12/cloth_spreading_1](https://huggingface.co/datasets/tsp12/cloth_spreading_1), [yaoxianze/dual_fold_blanket_v4_lerobotv21](https://huggingface.co/datasets/yaoxianze/dual_fold_blanket_v4_lerobotv21) | SO-101; not named (8-dim state, 3 cameras); ARX | spread or fold a small blanket on a table | 10 / 76 / 40 ep | LeRobot v3.0 / v2.1 / v2.1 | Apache-2.0 / none / none | no |
| [Bodies Uncovered](https://arxiv.org/abs/2109.04930) ([code](https://github.com/RCHI-Lab/bodies-uncovered)), [RoBE](https://arxiv.org/abs/2304.04822) | simulated cloth over a person in a hospital bed; real Stretch RE1 | pull a blanket back to uncover a target body part | sim-generated; code only | PyBullet (Assistive Gym) | see repo | partial: a blanket pulled back off a bed, one pick-and-place |

**Verdict.** No open dataset, LeRobot or otherwise, shows a pillow coming out of its case, a duvet out of its cover, or a
bottom sheet coming off a mattress, by a robot. On the human side only Nymeria's housekeeping sequences (mocap, no
fingers, CC BY-NC) and Ego4D's narrations (video, nouns "pillow case", "duvet", "bedsheet"; licence agreement) may contain
it (hotel-linen-research.md). The closest robot data for the "into the basket" half is Unitree's
`G1_WBT_{Brainco,Inspire}_Pick_Cloth_On_Bed_And_Put_In_Laundry` (200 episodes each, Apache-2.0; household-datasets.md):
reach, carry and drop of cloth from a bed into a basket on a real G1. Use the videos above, and the sim bench, for the
removal itself.

## Recipes for our robots

The robots: R1 and G1, 1.2-1.3 m, pelvis 0.72-0.79 m, mattress top 0.55 m; grasp point reaches about 0.45 m at mattress
height (0.53 m for the R1's G1 hand); they side-step and walk backwards while holding cloth; a grip is a fistful (cloth
points within 0.35 m of the hand, released above 60 N per hand); pillows are held with a weld. The bed: 1.6 x 2.0 m, two
single duvets side by side (0.74 x 1.85 m) in covers (0.86 x 2.02 m) open toward the foot, two pillows (0.44 x 0.70 x
0.12 m) in cases (0.54 x 0.80 m) at the head, the old flat sheet hanging 0.25 m over the sides and foot; the basket
(0.5 x 0.36 x 0.34 m) by the bedroom door, about 2.4 m from the foot of the bed.

Before spending robot runs, each recipe should first pass the bodiless-hand bench (pin cloth points to moving targets),
as the fitting methods did; the bars there are checks 1-2 above.

### 1. Pillowcases off (2 x, target 15-30 s each)

The human method that fits the robot is the one the sim already showed: hold the pillow, let the case stay on the bed.
1. Start at the bed's long side next to the pillow, facing the bed, pelvis 0.25-0.3 m from the mattress edge. If the
   pillow's opening end is more than 0.45 m in, slide the pillow to the edge first with one hand from the side (the
   existing pillow move), so its opening end is within 0.35 m of the edge.
2. Weld one hand to the pillow at its opening end, 0.05-0.10 m in from the pillow's end (inside the case's mouth; the
   case is 0.10 m longer than the pillow).
3. Pull the pillow out along its own axis, away from the case's closed end, and up: 0.3-0.4 m per stroke, rising
   0.15-0.25 m (the human pull-out strokes rise 0.15-0.55 m). The case is held back by its weight and its friction on the
   duvet or mattress. Two strokes, with a step back between them, cover the 0.70 m pillow; check after each stroke.
4. If the case slides along with the pillow (measured with a free pillow), pin the case's closed end with the other hand:
   a fistful of both layers at the closed end, held still on the bed, as the RP E-Learning attendant pinches the closed
   corner. The hands then move apart 0.35-0.45 m per stroke, the human number.
5. Put the pillow on the chair or the bed's far half (not the floor); leave the case on the bed for step 4.

Measure: `covered_axis(case, pillow)` before and after each stroke; done at ≤ 0.10. Peak pull on the case (from the pin)
should stay well under 60 N.

### 2. Duvets out of their covers (2 x, target 60-90 s each)

Reverse of the fitting: the fitting pulled the cover's opening toward the head over a duvet that stayed. For removal the
duvet must come out of the opening while the cover stays, so the robot pulls the **duvet**, not the cover (pulling the
cover's opening toward the foot drags the duvet with it through the closed end).
1. Start at the foot of the bed, on duvet k's centre line (x = bed centre ± 0.44 m), facing the head, pelvis 0.3 m from
   the foot edge.
2. Grip the duvet's foot end through the opening with both hands, a hand's width (0.3 m) either side of the centre line,
   0.05-0.15 m in from the duvet's end. The grip must take duvet points only, not the cover's (in the sim: a fist
   restricted to the duvet's vertices; on a real hand: fingers inside the opening).
3. Pull back and up: hands from the mattress top to 0.25-0.35 m above it while walking backwards 0.3-0.4 m per stroke,
   pausing after each stroke (the human strokes: 0.35-0.7 m, back 0.3-0.5 m and up 0.15-0.55 m, both hands together,
   ~1 s). Lifting the duvet's end lets the cover's top layer slide back off it instead of being dragged; the bottom layer
   is held by its friction on the sheet.
4. Repeat 4-5 strokes for the 1.85 m duvet (about 1.6 m of travel; the cover is on fully at the start). After the second
   stroke the duvet's end hangs past the foot of the bed; keep it at mattress-top height or above so it does not reach
   the floor (check 6 applies to old linen; the duvet must stay clean too, check 7).
5. If the cover comes along (its closed end leaves the head by more than 0.2 m), stop and pin it: put the duvet's end
   down on the bed, walk round to the bed's side near the head, fist-grip the cover's outer closed corner and drag it
   0.3 m back toward the head; then return to the foot and continue. Bench this: whether the cover needs pinning at all
   is the first thing to measure.
6. With the duvet out, fold it in half on the bed's near half (two-handed, hands at the duvet's corners, as RP E-Learning
   and Crew Hotel TV do) and carry it to the chair, or leave it folded on the bed's head end if there is no chair. Never
   on the floor.

Measure: `bags.covered(cover, duvet)` after each stroke (done at ≤ 0.10), the cover's closed-end displacement (≤ 0.2 m),
duvet vertices below 0.3 m (none).

Not recommended: the Nordic shake-out (hands to 1.4-1.5 m and 3-6 m/s, a 2 m cover trailing) and reaching inside the cover
to its far corners to turn it inside out (an arm 2 m into cloth without vision). The inside-out habit is for the next
fitting; our robots fit covers flat (corner to corner, hotel-linen-research.md).

### 3. Bottom sheet off (target 30-60 s)

The existing skill (strip_bed.py: grip the hanging foot end with both hands, walk backwards, side-step to the basket) meets
`sheet_on_bed_end ≤ 0.05`. Two changes follow the SOPs:
- Loosen first if the sheet is tucked: walk the sheet's edge round the bed pulling the hanging part out 0.1-0.2 m at each
  corner and mid-side (the hospital SOP starts at the far upper corner); our untucked flat sheet skips this.
- Gather rather than drag on the floor: as the sheet comes off the foot, lift the hands to 0.3 m above the mattress top and
  keep walking backwards until the head end leaves the mattress, so the sheet hangs in a bundle from the hands instead of
  sliding over the floor; then side-step to the basket.

### 4. Into the basket, nothing on the floor

Humans gather everything into the bottom sheet and carry one bundle. In our sim the sheet does not collide with the
covers and cases, so a bundle falls apart. Two options:
- Carry the covers and cases separately before the sheet: each case is one fist; each cover is gripped at its opening (both
  layers, hands 0.3 m apart) and gathered by walking backwards off the foot like the sheet. Five trips of about 2.4 m. Lift
  the cloth to at least 0.3 m above the floor while carrying (check 6).
- Or turn sheet-to-cover/case contact on for the strip task only (the reason it is off, the stack creeping off the bed,
  does not apply once everything is being removed), drop the two cases and two covers onto the sheet's foot half, then pull
  the sheet off as in step 3: one trip, as people do.

Release over the basket: hands above its footprint (0.5 x 0.36 m) and at least 0.1 m above the rim (rim 0.34 m), then let
go. Measure checks 5 and 6 after a 2 s settle.

### Order and time budget

Cases (pillows to the chair) → covers (duvets to the chair) → sheet → basket. Humans at real speed: about 1-2 minutes for
the whole strip (PAN & BROOM 59 s at teaching pace for a twin; Crew Hotel TV ~2 min for two pillows, one duvet and a
sheet, with cuts). A robot target of 5 minutes of simulated time is generous; trips to the basket are the cheapest place to save.

## Reproduce

`~/projects/bedmaking-videos/strip/` (outside the repo): `search.txt` (YouTube searches), `videos/` (yt-dlp ≤ 480p; untrusted,
run only with `python -I`), `sheets/` (contact sheets and frame montages, `frames.py`), `out/` (`tower.npz`, `nss.npz` from
`../hotel/scripts/track2.py`), `scripts/strokes.py <npz> <label> <t0> <t1>` (the stroke tables above; RP E-Learning from
`../hotel/out/PvKRTILUHt8.npz`), `scripts/hfinfo.py <repo ids>` (Hugging Face card, `meta/info.json` and tasks),
`hf_search.txt`, `hf2.txt`, `orgs.txt` (the Hugging Face searches and organisation listings).
