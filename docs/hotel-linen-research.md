# How hotel housekeepers change bed linen, measured from video (2026-11-03)

Question: *how do professional hotel housekeepers do the six-step linen change, and how fast?* The six steps:
(1) covers off 2 duvets, (2) cases off 2 pillows, (3) bottom sheet off, (4) fresh bottom sheet on, (5) fresh covers on the
2 duvets, (6) fresh cases on the 2 pillows. Covers and cases open on the short end. And: *which motions can a 1.3 m humanoid
copy?* (G1 or R1, reach about 0.4-0.55 m at mattress height, our sim bed: 1.6 x 2.0 m with the mattress top at 0.55 m.)

This builds on [bedmaking-research.md](bedmaking-research.md), which tracked three home and hotel bed-making videos (stripping a
twin bed, triple sheeting, the inside-out and roll duvet methods). This doc adds what that one lacks: removing duvet covers and
pillowcases, two single duvets on one double bed, and the methods hotels train for putting a cover on. Our robot bed-stripping
work is in [bed-stripping-research.md](bed-stripping-research.md) (written in parallel by another agent).

Data: `sim/household/data/hotel_linen_human.json` (42 KB). It holds every phase below with its metrics, the time per checklist
step from each video, 13 wrist-stroke snippets at 10 Hz, and the rules and frames used. Videos and scripts stay outside the repo
in `~/projects/bedmaking-videos/hotel/`: `track2.py` (pose + hands), `analyze_hotel.py` (all numbers and figures), `mattress.py`.

## Short answer

- **No open dataset has tracked human motion of people changing hotel linen.** The closest is Meta's
  **Nymeria**: full-body XSens mocap, wristbands and narrations, with a "Housekeeping" script that includes making beds,
  fitted sheets, pillowcases and duvets. It has no finger tracking and is licensed CC BY-NC. Kinetics-700 has 954 "making the
  bed" clips (10 s each, video only). Every bed-making dataset on Hugging Face shows a robot, not a person.
- **Time per bed, measured.** Times per item, from the videos below:
  - pillowcase off: 6.5 s at real speed
  - pillowcase on: 18.5-27 s
  - duvet cover on: 31-47 s per duvet for trained housekeepers
  - bottom sheet on a double bed: 70 s at real speed
  - bottom sheet off: 40-58 s
  - duvet cover off: 67 s at teaching pace; nobody showed this at real speed

  For the six-step checklist with 2 duvets and 2 pillows that adds up to roughly **5-7.5 minutes** of hand work. Walking out,
  checking the bed and smoothing add 1-2 minutes. Trade sources say an experienced attendant makes a bed in under 5 minutes
  (see bedmaking-research.md).
- **The hands mostly work just above pelvis height, close to the body.** Median wrist height is 0 to +0.15 m relative to the
  pelvis. Median reach is 0.37-0.46 m and p90 is 0.51-0.69 m.

  Cloth is handled in strokes of about 0.3-0.4 m (p50) and 0.5-0.6 m (p90). A stroke is one grasp, move and release, about
  0.8-1 s long. Trained people make roughly 40-120 strokes a minute with both hands together.

  Two moves leave this band:
  - Fitting a sheet: trunk bent 60-64 deg, 77-84 % of the time past 45 deg, hands at the mattress edge.
  - Shaking a cover down: wrists +0.31 m (median) and +0.45 m (p90) above the pelvis.
- **For a short robot, the corner-to-corner duvet method (Premier Inn) is the one to copy.** The duvet lies flat. The robot pulls
  each corner of the cover over the duvet's matching corner, one side at a time, hands near pelvis height (p50 +0.11 m), trunk
  fairly upright (26 deg). The inside-out shake and the standing shimmy need the cover lifted high, and a 1.3 m robot cannot
  lift it high enough for it to hang clear of the bed.

## Datasets with human bed or linen motion

The subagent checked each source on its project page, paper, HF card or a small metadata file on 2026-11-03. Nothing over 200 MB
was downloaded.

| Dataset | What it holds | Bed / linen content | Format | Licence | Size (total / bed part) | Access | How to get our metrics |
|---|---|---|---|---|---|---|---|
| [Nymeria](https://huggingface.co/datasets/projectaria/Nymeria) ([paper](https://arxiv.org/abs/2406.09905)) | 1,100 sequences, ~300 h (340 h summed from `dataset_metadata.json`). Full-body XSens mocap at 240 Hz, Aria glasses, 2 wristbands, an observer's Aria, timestamped narrations (~5 s actions) | Script S10 Housekeeping (79 sequences, 24.3 h) lists "making bed"; S11 Laundry is 28 sequences, 8.7 h. Narrations were read for 111 sequences: 982 bed/linen segments (68.7 min, rough upper bound). They include fitted-sheet corners, pillow into case, duvet spreading | XSens `.mvnx`/`.npz`, Momentum body, `.vrs`, CSV narrations | CC BY-NC 4.0 | ~80 TB / ≤ 33 h (S10 + S11) | Open: signed URLs from the Nymeria explorer | Wrist heights and walking from mocap, scaled by each person's height (in the metadata). Grasps only from narration text ("with both hands"). No fingers |
| [Ego4D](https://ego4d-data.org/docs/data/annotations-schemas/) | 3,900 h egocentric video, narrations | No bed-making scenario. "Cleaning / laundry" is 1,065 videos, 423.7 h. Nouns include blanket/bedsheet/duvet, pillow, pillow case. In the small action subset: blanket/sheet/duvet 46 actions in 12 videos, pillow 74 in 9 | MP4 + JSON | Ego4D licence (non-commercial) | 3,900 h / unknown (the 1.1 GB `narration.json` not searched) | Licence agreement | Narration timestamps. 3D hands only via [ego4d-hand-mano](https://huggingface.co/datasets/EgoHandWM/ego4d-hand-mano) (a second approval) |
| [Kinetics-700-2020](https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv) | 10 s YouTube clips | "making the bed": 907 train + 47 val clips (≈ 2.65 h); folding clothes 845 + 49 | CSV of YouTube ids | annotations unknown; videos under YouTube terms | / 954 clips | Open; some videos gone | Video only; run our pose tracker |
| [Charades / Charades-Ego](https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades.zip) | Scripted home clips, 9,848 / 7,860 videos | No bed-making class. "Tidying up a blanket" 198 / 260, "Holding a pillow" 501 / 584, "Putting a pillow somewhere" 229 / 402 | MP4 + CSV | AI2 non-commercial | blanket tidying ≈ 0.7-0.9 h | Open | Action times only; no pose |
| [Home Action Genome](https://arxiv.org/abs/2105.05226) | 25.4 h, 75 activities, ego + third-person, 12 sensor types | "make bed" is an example activity label; count unknown | video + sensors | repo MIT; data terms not stated | 25.4 h / unknown | Repo instructions | Video only |
| [EgoDex](https://huggingface.co/datasets/griffinlabs/EgoDex-LeRobot-v3.0) (Apple) | Vision Pro video with full 3D hand and finger pose, 76 joints, 30 fps | **None** of the 118 tasks. Closest: `basic_fold`, `fold_stack_unstack_unfold_cloths` (1,618 episodes, at a table) | HDF5 + MP4; LeRobot v3 port | CC BY-NC-ND 4.0 | 578 GB / 31 GB folding | Open | Finger poses on cloth at a table: grip types, not bed work |
| ETRI-Activity3D | Kinect RGB-D + skeleton, 112,620 samples, 55 classes | "spreading / folding bedding" (seen only in a search snippet; site unreachable) | RGB-D + skeleton | unknown | unknown | ETRI request | Body skeleton |
| Ego-Exo4D, Aria Everyday Activities, HumanML3D, HOI4D, ARCTIC, TACO, OakInk2, DexCap, H2O/OmniH2O, HumanoidBench, HD-EPIC, EgoExoLearn, ADT, HOT3D, Motion-X, BABEL, UniHSI, TRUMANS, CIRCLE, PROX, Open X-Embodiment | Hand-object, kitchen, tabletop, sport, scene mocap or robot data | **No bed or linen** content found (OakInk2's 627 task texts checked; HumanML3D: 2 of 29,232 texts mention a blanket shake) | various | mostly non-commercial or not stated | — | — | — |

Robot data with bed tasks, useful only as timing baselines:
- **AgiBot World task 537 "make the bed"**: 751 episodes, 17.8 h, ~85 s each; LeRobot v3, 66 GB; research-only gate.
- **AgiBot task 460**: pillowcase off a clothesline, 914 episodes.
- **Galaxea Open-World `Make_The_Bed`**: R1-Lite robot, ≈ 25 GB; CC BY-NC-SA.
- **RoboCOIN `R1_Lite_make_the_bed`**: Apache-2.0, gated, 6.4 GB.
- **Unitree `G1_WBT_*_Make_Bed`**: see [household-datasets.md](household-datasets.md) and [unitree-bed-dataset.md](unitree-bed-dataset.md).

Hugging Face dataset searches on 2026-11-03:
- "duvet", "bedsheet", "bed sheet" and "duvet_cover": no datasets.
- "pillowcase": only the AgiBot robot set.
- "linen": 2 hits, both unrelated.
- "housekeeping": 2 hits. One is [HousekeepingOps-3D](https://huggingface.co/datasets/madokalif/housekeepingops-3d-bench),
  an AI2-THOR multi-agent planning benchmark with no motion data.
- "blanket": 31 hits, all small-arm robot sets (`lt-s/AMD_hackathon_*_blanket`, `yaoxianze/dual_fold_blanket*`, SO-100/101),
  or unrelated.
- "bed": BEDLAM body-shape data, bedroom images and genomics `.bed` files; no bed-making.

**Licence:** every human dataset above is non-commercial. Only the Unitree, RoboCOIN and Humanoid Everyday robot sets are
Apache-2.0.

**Use first:** Nymeria S10/S11 body motion and narrations, ≤ 107 sequences. It is the only source with mocap of real linen work.
Next is Ego4D narrations, searched for bed lines, with the MANO hands added if we need fingers.

## Videos

Screened: 28 YouTube videos from 24 searches (English, German, Swedish, Danish/Norwegian), each with a 20-frame contact sheet.
Tracked: the 9 below (all ≤ 480p, in `~/projects/bedmaking-videos/hotel/videos/`).

| Video | Who, bed | Pace, camera | Checklist steps | Pose found |
|---|---|---|---|---|
| [How to Remove Used Bed Linen in a Hotel Room](https://www.youtube.com/watch?v=PvKRTILUHt8) (RP E-Learning, 7:52) | room-attendant trainer, double bed, 1 duvet, 4 pillows, gloves | teaching, narrated; fixed wide camera with some cutaways | **1, 2, 3** (the only clean exo view of covers and cases coming off) | 73 % |
| [Professional housekeeping in 6.15 minutes](https://www.youtube.com/watch?v=dqhsllkLM0I) (UFO Daily, 6:15) | hotel room; the channel calls it "professional housekeeping" (worker not named); double bed, triple-sheeted duvet insert, 2 pillows | **real speed, one take**; camera at the foot, head often out of frame | 2, 3, 4, 6 (+ duvet between sheets) | 43 % (timings only) |
| [Duvet Bed Setup with Bed Stripping, TESDA NC II](https://www.youtube.com/watch?v=0JLIbVC78jk) (Janine & Beyond, 10:30) | housekeeping trainee at a college, double bed, 1 duvet, 2 pillows | real time, one continuous take, fixed | all 6, slowly | 76 % |
| [Johannesbad-Hotels: Bettenmachen wie ein Profi](https://www.youtube.com/watch?v=UXVqAaslJs0) (3:21) | Hausdame (head housekeeper) Margit Roßmeier, Johannesbad Thermalhotel Ludwig Thoma, Bad Füssing; German hotel double bed: **2 mattresses, 2 single duvets**, 2 pillows | teaching, edited with close-ups | 4 (×2), 5 (×2), 6 (×2) | 82 % |
| Prevent (Swedish work-environment body): [Underlakan](https://www.youtube.com/watch?v=S2Pel2KIKdM), [Lägg i påslakan](https://www.youtube.com/watch?v=KINtLwv--lE), [Lägg ut kuddar](https://www.youtube.com/watch?v=eJL5VSCsEns) | hotel room attendant, single bed | ergonomics instruction, edited, mostly wide | 4, 5, 6 | 58-70 % |
| Premier Inn Life Skills Academy: [shimmy](https://www.youtube.com/watch?v=qDIXWUyoTJE), [corner to corner](https://www.youtube.com/watch?v=Mciu08bfWb8) | Premier Inn housekeeper, double bed | captioned instruction, fixed wide | 5 (two methods) | 63-73 % |

Screened, not tracked:
- [Hotel Bed Making, Scandinavian Method](https://www.youtube.com/watch?v=UxCL4GnLwUE): close-ups only.
- [Bed Making Competition](https://www.youtube.com/watch?v=k01O948eGbE): triple sheeting, no duvet cover. It has an on-screen clock.
- [DUVET BED MAKE UP NC II](https://www.youtube.com/watch?v=XdyRM18ClCI): students in a classroom.
- [Room Attendant](https://www.youtube.com/watch?v=W6wdtJKAKPI): many cuts.
- [Daily Mail housekeeper tips](https://www.youtube.com/watch?v=3QZUZXC1nUQ): talking head.
- [Sprout Labs bedmaking](https://www.youtube.com/watch?v=U3tc2erTnRk): triple sheet and blanket, no duvet. A good fixed camera if we ever need blankets.
- Prevent ["Dra ut säng"](https://www.youtube.com/watch?v=j5kYt2ySXcQ) / ["Skjut in säng"](https://www.youtube.com/watch?v=YgfWioHRPEU): the attendant pulls the bed away from the wall with a strap before making it, so she can work both sides. That is a useful idea for a robot too.

Hotel practice the videos show:
- Covers and cases come off in the room; the duvet stays (RP E-Learning: "we are not going to take this duvet to the laundry").
- Dirty linen is gathered into one bundle and carried out in one trip.
- The German and Scandinavian double bed is two mattresses with one fitted sheet and one duvet each, so steps 4 and 5 are
  done twice on a 0.8-0.9 m wide unit. That halves the reach problem.
- Pillows get their cases on in the air, standing at the bedside table (Prevent) or beside the bed, not on the mattress.

## Method

- **Pose:** MediaPipe Pose Landmarker (full) through the repo's `r1ai.mimic.run.PoseTracker`, as in bedmaking-research.md.
  Every 2nd frame for the long videos and every frame for the clips under 1 minute; 25-30 Hz video.
- **Hands:** MediaPipe Hand Landmarker on a 224 px crop centred just past each tracked wrist. A hand was found in only 15-40 % of
  samples, because gloves and cloth cover it. The closure measure (fingertip-to-wrist over wrist-to-knuckle < 1.35) read 0.4-0.6
  in every phase, so it does not tell phases apart. **Grasp counts therefore use wrist strokes, not hand closure.**
- **Strokes (grasp proxy):**
  - The wrist path relative to the pelvis is smoothed over 0.6 s, then cut at speed minima (lowest within ±0.5 s).
  - A stroke is a cut piece with peak speed ≥ 0.5 m/s and straight-line length ≥ 0.15 m. Each minimum is a grasp, a release or
    a turnaround. Counts are both hands together.
  - Counts depend on the parameters: settings half as strict give about 3× the count, settings twice as strict about 0.5×.
    Stroke lengths move by only ±0.05 m across those settings, so **trust the lengths, and use the counts only to compare
    phases**.
- **Heights and frames** are the same as bedmaking-research.md:
  - Wrist heights are relative to the pelvis, in a body frame with x forward, y left, z up; gravity is taken from fixed, level
    cameras.
  - Mattress top relative to the pelvis was measured in an image of the person standing upright beside the bed, using the
    torso's pixel scale:
    - **0.18 m** below the pelvis (Johannesbad);
    - **≈ 0.15 m** to the top of the made bed (Premier Inn);
    - **0.33-0.40 m** for the low trainee bed (0JLI).
  - Our R1's pelvis is 0.72 m and the sim mattress top 0.55 m, so it works **0.17 m** below the pelvis: the same as these
    hotel beds.
- **Walks** are bouts of the pelvis moving faster than 0.8 torso lengths per second for at least 0.6 s.
- **Caveats:**
  - Depth (forward) is the noisiest axis.
  - Lean p90 values over 90 deg are tracking errors while kneeling or crouching, or with the legs hidden.
  - Mattress-relative heights assume a standing pelvis, so they are wrong while crouching (T7).
  - Edited videos make durations a lower bound for the shown work, but they also skip nothing visible.

![Poses](img/hotel-linen-poses.png)

*Skeletons at 20/50/80 % of each phase (light to dark), front view, pelvis-centred; blue dashed = mattress top where measured.*

![Timeline](img/hotel-linen-timeline.png)

*Phases coloured by checklist step. The trainee (0JLI) spends 162 s on the bottom sheet and 108 s on the cover. The
professionals spend 35-70 s and 31-47 s.*

## Time per checklist step

Seconds per item: per duvet, per pillow or per sheet. Real speed means one continuous take at working pace.

| Step | Real speed, professional | Professional, teaching or edited | Trainee, real time | Earlier measures (bedmaking-research.md) |
|---|---|---|---|---|
| 1 duvet cover off | — (dqhs and 0JLI take the duvet off in its cover, inside one bundle) | **67** (RP E-Learning R1, narrated; includes folding the duvet aside) | — | PAN & BROOM: duvet out of its cover in 3-4 pulls, 24 s |
| 2 pillowcase off | **6.5** (dqhs D1, 2 pillows in 13 s) | 21 (R2, 4 pillows in 84 s) | 13 (T3) | PAN & BROOM 10 s for the pillows |
| 3 bottom sheet off | dqhs strips duvet + both sheets in **34 s** (D2) | 58 (R3, top + bottom sheet) | 40 (T4) | PAN & BROOM 10 s |
| 4 bottom sheet on | **70** (double, flat sheet: 20 lay + 50 tuck) | **35.5** per fitted single mattress (G1 29, G2 42); 50 (V1, single) | 162 (T6 + T7) | 62 (twin, flat), 49 (TESDA single) |
| 5 duvet cover on | (dqhs: duvet between sheets, 89) | **31** per duvet (G3 25, G4 37, inside-out); 35 (V2 inside-out); 47 shimmy (P1); 34 corner to corner (C1); all include tucking the foot | 108 (T8 + T9) | 33 (PAN & BROOM reach-in); Which? volunteers 83 inside-out, 182 roll |
| 6 pillowcase on | **27** (dqhs D9, incl. placing) | 19 (G5), 18.5 (V4) | 18.5 (T11) | 17-18 |

**The six-step checklist for one double bed with 2 duvets, 2 pillows and 1 sheet:**
- 2 covers off: 2 × 67 s at teaching pace. This is likely about half that at real speed, judging by PAN & BROOM's 24 s.
- 2 cases off: 13-42 s.
- Sheet off: 34-58 s.
- Sheet on: 70 s (two fitted singles: 71 s).
- 2 covers on: 62-94 s.
- 2 cases on: 37-54 s.

**Total ≈ 5-7.5 min.** "Other" adds about 2 min (check the bed, carry out, smooth, tuck the top). In dqhs that was 128 s;
in RP E-Learning, 42 s.

## Body metrics per phase

Wrist heights are relative to the pelvis (+ = above), p10 / p50 / p90 in metres. "vs mattress" is the p50 wrist height above
the mattress top. Strokes are both hands, with the rate per tracked minute in brackets. dqhs is left out: its pose was found
in only 16-57 % of samples, often without a head.

| Phase | Step | What | s | Wrist vs pelvis | vs mattress | Reach p50 / p90 | Both hands | Lean p50 / p90 | Bent > 45° | Walks | Strokes (/min) | Stroke length p50 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 1 | duvet cover pulled off the duvet, duvet folded aside | 67 | -0.09 / +0.09 / +0.24 | | 0.37 / 0.57 | 54 % | 26 / 62 | 20 % | 0 | 54 (73) | 0.37 / 0.55 |
| R2 | 2 | cases pulled off 4 pillows, pillows stacked | 84 | -0.03 / +0.10 / +0.24 | | 0.38 / 0.52 | 52 % | 21 / 37 | 5 % | 1 | 57 (43) | 0.32 / 0.47 |
| T3 | 2 | cases off 2 pillows (trainee, at the head end) | 26 | -0.09 / +0.15 / +0.43 | | 0.46 / 0.53 | 67 % | 82 / 88 | 64 % | 0 | 32 (85) | 0.34 / 0.63 |
| R3 | 3 | top and bottom sheet pulled off, gathered | 58 | -0.17 / +0.05 / +0.26 | | 0.37 / 0.51 | 67 % | 34 / 66 | 30 % | 0 | 59 (93) | 0.39 / 0.62 |
| T4 | 3 | bottom sheet pulled off (trainee) | 40 | -0.17 / +0.02 / +0.22 | | 0.37 / 0.54 | 69 % | 33 / 76 | 31 % | 6 | 43 (96) | 0.33 / 0.66 |
| G1 | 4 | fitted sheet on mattress 1 | 29 | -0.31 / -0.14 / +0.04 | +0.04 | 0.53 / 0.69 | 75 % | 59 / (104) | 77 % | 3 | 26 (79) | 0.40 / 0.94 |
| G2 | 4 | fitted sheet on mattress 2 | 42 | -0.37 / -0.15 / +0.05 | +0.03 | 0.46 / 0.64 | 66 % | 64 / (108) | 84 % | 1 | 45 (82) | 0.37 / 0.68 |
| V1 | 4 | flat bottom sheet laid, opened, tucked (kneels at the foot) | 50 | -0.25 / -0.02 / +0.20 | | 0.38 / 0.58 | 52 % | 32 / 61 | 30 % | 3 | 23 (46) | 0.35 / 0.63 |
| T6 | 4 | bottom sheet laid out and opened (trainee) | 50 | -0.26 / -0.08 / +0.17 | +0.28 | 0.43 / 0.71 | 67 % | 52 / 79 | 67 % | 2 | 40 (127) | 0.40 / 0.78 |
| T7 | 4 | mitred corners and side tucks all round, crouching (trainee) | 112 | -0.13 / +0.12 / +0.26 | (crouching) | 0.40 / 0.56 | 61 % | 37 / 76 | 37 % | 8 | 81 (65) | 0.31 / 0.52 |
| G3 | 5 | duvet 1 into its cover: hands in the cover's corners, grab, shake | 25 | -0.13 / +0.08 / +0.37 | +0.26 | 0.42 / 0.55 | 71 % | 34 / 55 | 23 % | 0 | 26 (119) | 0.38 / 0.60 |
| G4 | 5 | duvet 2 into its cover, both laid | 37 | -0.19 / +0.06 / +0.28 | +0.24 | 0.40 / 0.69 | 73 % | 36 / 74 | 44 % | 3 | 46 (94) | 0.34 / 0.54 |
| V2 | 5 | inside-out standing: hands in cover corners, grab duvet corners, lift and shake | 35 | +0.01 / **+0.31 / +0.45** | | 0.28 / 0.43 | 59 % | 9 / 33 | 5 % | 0 | 19 (47) | 0.33 / 0.44 |
| P1 | 5 | shimmy: cover's inside corners to the duvet's top corners, shimmy the cover down, pull sides, tuck foot | 47 | -0.01 / +0.14 / +0.42 | +0.29 | 0.37 / 0.54 | 74 % | 15 / 40 | 7 % | **7** | 65 (96) | 0.33 / 0.58 |
| C1 | 5 | corner to corner on the flat duvet, one side then the other, tuck foot | 34 | -0.08 / +0.11 / +0.42 | +0.26 | 0.36 / 0.57 | 84 % | 26 / 58 | 22 % | 2 | 43 (115) | 0.30 / 0.53 |
| T9 | 5 | duvet worked into the cover (trainee, struggling) | 78 | -0.18 / -0.01 / +0.21 | +0.35 | 0.48 / 0.69 | 65 % | 60 / 98 | 71 % | 0 | 81 (108) | 0.43 / 0.82 |
| G5 | 6 | 2 pillows into cases, placed | 38 | -0.10 / +0.05 / +0.21 | +0.23 | 0.39 / 0.65 | 67 % | 36 / 56 | 34 % | 0 | 32 (59) | 0.33 / 0.51 |
| V4 | 6 | 2 pillows into cases at the bedside table, placed | 37 | -0.11 / +0.04 / +0.21 | | 0.34 / 0.46 | 56 % | 28 / 42 | 4 % | 0 | 18 (39) | 0.30 / 0.44 |
| T11 | 6 | 2 pillows into cases, placed (trainee) | 37 | -0.47 / +0.00 / +0.18 | | 0.43 / 0.61 | 72 % | 36 / (136) | 32 % | 1 | 46 (96) | 0.55 / 0.93 |

The JSON has every phase, including the "other" phases, plus hand separation, active share, stroke durations (p50 0.8-1.0 s
everywhere), pull-toward-body share and hand detection.

The pull share is about 0.5 everywhere, so with this depth noise the tracker cannot tell pulls toward the body from pushes away.
Forward/back strokes are a guess from the video, not a measurement.

What stands out:
- **Stripping (R1-R3) is upright, close and two-handed.** Wrists stay within -0.17 to +0.26 m of the pelvis. Median reach is
  0.37 m and lean 21-34 deg. The attendant almost never walks while taking a cover or case off (0-1 bouts): she brings the cloth to herself.
- **Fitting sheets is the bent-over work.** G1/G2: hands at the mattress top (+0.03 m above it at p50), trunk 59-64 deg,
  77-84 % of the time past 45 deg, widest reach (p90 0.64-0.69 m) and the longest strokes (p90 up to 0.94 m). The person
  reaches under the mattress corner.
- **Duvet cover methods differ in arm height, not in time.** All four trained methods take 25-47 s per duvet:
  - Standing inside-out (V2): wrists **+0.31 m median, +0.45 m p90** above the pelvis, the person upright (9 deg).
  - Shimmy (P1): +0.14 median but +0.42 p90, and 7 walking bouts along the bed.
  - Corner to corner (C1): +0.11 median, 2 walks.
  - Inside-out on the bed (G3/G4): +0.06-0.08 median, +0.28-0.37 p90.
- **Pillowcase on is done in the air at pelvis height** (wrists +0.04-0.05 p50), close (reach 0.34-0.39 m), with short strokes
  (0.30-0.33 m), at 18.5-19 s per pillow.
- **Trainee vs professional:** the trainee needs 2.3× the time for the sheet, 3.5× for the cover and the same for pillowcases.
  Her extra time goes into bent-over work: 67-71 % of the time past 45 deg in T6/T9, against 23-44 % for G3/G4.

## Skills a robot needs, in order

Robot reference, from bedmaking-research.md and the repo kinematics:
- R1 pelvis 0.72 m above the floor; sim mattress top 0.55 m, i.e. 0.17 m below the pelvis.
- Hand reach from the pelvis axis: 0.51 m at pelvis height in any direction, 0.39 m straight forward, 0.39 m with the hand
  0.1-0.3 m below the pelvis.
- Shoulders about 1.0 m above the floor.
- Waist bend under arm control limited to 0.25 rad (14 deg) in the sim.

Human lengths scale by about 0.8 for a 1.3 m robot. "Feasible" here means kinematically within reach and lean. Cloth
dexterity is a separate question.

Primitives, with the human numbers that size them:

| Primitive | Used in steps | Human numbers | Feasible for a 1.3 m humanoid? |
|---|---|---|---|
| **Pinch** a corner or hem (one layer, thumb-finger) | 1 (open end of the cover), 2 (closed end of the case), 5 (cover's inside corners, C1/P1), 6 (case opening) | hands at pelvis height ±0.1 m, reach p50 0.36-0.38 m | **Yes** kinematically. Needs fingers (Dex3/BrainCo/Inspire); our sim pinch exists (docs/household-sim.md) |
| **Fist grip of a gathered hem** (several layers, both layers of an opening) | 1, 3 (sheet edge, bundle), 5 (duvet corner through the cover) | R1/R3: 0.37-0.39 m strokes, 54-67 % two-handed | **Yes**: already in the sim (bags.py grips a fistful of both layers) |
| **Pull toward the body** | 1 (cover off the duvet), 3 (sheet off), 5 (cover over the duvet, C1) | stroke 0.30-0.39 m p50, 0.53-0.62 p90, ~1 s each; standing still in R1-R3 | **Yes** if strokes are cut to ≤ 0.4 m and the robot re-grips more often. The human's p90 is longer than the R1's arm |
| **Side-step while holding** | 3, 4, 5 (shimmy: 7 bouts in 47 s; tucking lap: 8 bouts) | 0-8 walking bouts per phase | **Yes**, needs whole-body control with hands loaded. More steps than the human, because reach is ~0.8× |
| **Hold the cloth's bottom edge pinned while pulling the top** (the duvet stays while its cover comes off) | 1, 3 | R1: the other hand or the bed's friction holds the duvet | **Yes** with a two-hand role split, or by pinning the duvet with the forearm |
| **Shake** (lift by two corners, flick) | 5 inside-out (V2, G3), 4 (open the sheet) | wrists +0.31 m p50, +0.45 m p90 above the pelvis (V2); hands 0.28-0.33 m apart | **Marginal.** Scaled: ~1.08 m hands, 0.5 m above the mattress, but a 2 m cover hangs on the bed. Use a flat method instead |
| **Insert hand into the cover to its far corners** | 5 inside-out (V2, G3/G4) | arm into the cover to the elbow or beyond (depth not measured); wrists near shoulder height while holding the cover up | **Hard**: a whole arm inside cloth, no vision. Corner to corner avoids it (pinch the corner from outside) |
| **Flip inside out** | 1 (cover often comes off inside out), 5 inside-out | done in the air above the pelvis | **Hard**; skip by leaving the removed cover as it comes off, and use corner to corner for fitting |
| **Roll** (burrito) | 5 roll method (bedmaking-research.md: wrists 0.07-0.21 m below the pelvis, lean 46-60 deg) | slowest for humans (182 s, Which?) | **Kinematically yes** for a short robot (hands at mattress height), but it needs the flip of the opening over the roll's ends |
| **Tuck / fit a sheet corner** | 4 | hands at the mattress top (+0.03 m), lean 59-64 deg, 77-84 % bent; p90 strokes 0.68-0.94 m | **No** with a 14 deg waist limit. A squat with an upright trunk, or a fitted sheet stretched from the top without lifting the corner, needs testing |
| **Pillow into its case** | 6 | in the air at pelvis height, reach 0.34-0.39 m, 18.5-19 s per pillow, short strokes 0.30-0.33 m | **Yes** kinematically; the hard part is holding the case open while pushing the pillow in (in-hand regrasp) |

**Order the robot should follow:**
1. Cases off, 2 × ~10 s target: pinch the closed end, shake or pull the pillow out.
2. Covers off, 2 duvets: fist-grip the open end and pull toward the body in ≤ 0.4 m strokes while pinning the duvet; set the
   duvet aside folded.
3. Sheet off: pull toward the body from each side, side-stepping, and gather everything into one bundle.
4. Sheet on: the weakest point. Use two 0.8 m fitted sheets (the German/Scandinavian two-mattress bed halves the reach) or a
   topper tuck.
5. Covers on by corner to corner on the flat duvet, one side at a time: pinch the cover's inside corner, put it on the duvet's
   corner, pull the cover over. Hands near pelvis height, 2 walks.
6. Cases on: hold the case open with one hand, push with the other, standing at the bedside table.

Steps 1-3 and 5 (corner to corner) look feasible. Step 6 is feasible but needs dexterity. Step 4 with corners needs a new
posture.

## Reproduce

`~/projects/bedmaking-videos/hotel/`: `videos/` (yt-dlp, ≤ 480p, untrusted; run only with `python -I`), `scripts/track2.py`
(pose + hands per video), `scripts/run_all.sh` (two lanes), `scripts/analyze_hotel.py . <repo>` (this doc's numbers, the two
figures and the JSON), `scripts/mattress.py` (mattress-line frames), `sheets/` (contact sheets used to label phases).
Phase boundaries are by eye from contact sheets at 1-7 s spacing; ±2 s.
