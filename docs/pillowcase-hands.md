# Pillowcases off and on with two five-finger hands: what a hotel housekeeper's hands do, measured (2026-11-03)

Source: [Professional housekeeping in 6.15 minutes](https://www.youtube.com/watch?v=dqhsllkLM0I) (UFO Daily, 6:15),
a hotel room attendant changing a bed at real speed in one take, camera fixed at the foot. Earlier screening judged it
"timings only, head often out of frame" ([hotel-linen-research.md](hotel-linen-research.md)); this pass looks at the
hands. Tracked with the new one-command collector [tools/video_collect](../tools/video_collect/README.md) (WiLoR 3D
hands + YOLOv8 pose on the RTX 4070), phase labels read off 5-10 fps frame sheets. The video is not in the repo; only
derived numbers and two small annotated sheets are.

Data:
- `sim/household/data/pillowcase_human.json`: 5 segments (2 x off, gathering the cases, 2 x on) with 27 labelled
  phases (what each hand does, grip, where), per-phase numbers (wrist heights, positions, separation, thumb-index
  aperture, finger bend per finger, grip shares, speeds), 10 Hz wrist paths and quaternions, 15 finger flexions and
  apertures per hand, 21 finger landmarks at 2 Hz, the case-hand aperture traces, provenance.
- `sim/household/data/pillowcase_lerobot/`: the same 5 segments as LeRobot v2.1 episodes (578 frames at 10 Hz):
  `observation.state` = per hand wrist position (3, bed frame), wrist quaternion (4), 15 finger flexions, aperture,
  21 keypoints relative to the wrist (63) = 172; `action` = the next step's wrist pose, flexions and aperture (46);
  `observation.valid` per hand (1 measured, 0.5 interpolated, 0 held). **Human motion, not robot data.**
- Frame: bed frame from the mattress corners (origin at the head end's near corner, x head to foot, z up, y across);
  the housekeeper works at the near side by the head. Wrist frame (both hands alike): x wrist to middle knuckle, z out
  of the palm, y = z x x. Flexion 0 = straight finger.

![put-on](img/pillowcase-on-hands.jpg)
*Both put-ons: the right hand folds the pillow and holds the fold, the left pinches the flat case's opening off the bed
and pulls it over. L/R are the person's (blue = left, red = right, white dots = fingertips).*
Sides: WiLoR's hand detector and the body pose agree at 323.4 and 345.6 s, and the same wrist (a red string bracelet)
is the tracker's right hand both when flattening the case (319.5 s) and when holding the folded pillow (345.6 s).

![off](img/pillowcase-off-hands.jpg)
*Both removals: the pillow is swung upright and the case comes off downward; the hands are mostly above the frame.*

## Short answer

1. **Put on (2.6-3.0 s for the case itself, 20-25 s per pillow in all).** The case lies flat on the bed. The right hand
   folds the pillow in half (pushes the far end over with a flat hand, index nearly straight, 0.6 rad, aperture 6 cm)
   and then holds the fold shut in a wrap (four fingers bent 2.5-2.7 rad over their three joints, "fist" in 67 % of
   frames), wrist 0.36-0.50 m above the mattress. The left hand goes to the case's opening on the bed (wrist 0.14-0.16
   m above the mattress, nearly still at 0.2 m/s), pinches **only the top layer** of the opening off the flat bed
   (pinch in 79-95 % of frames, thumb-index aperture 3.4-3.6 -> 1.5-1.6 cm in 0.3 s, held 0.4-0.5 s) and pulls it over
   the folded end; the pillow springs open inside. The hands are 0.52-0.56 m apart (0.75-0.8 pillow lengths) and the
   case hand is 0.2-0.36 m lower than the pillow hand while they do it. Then the pillow is held up by its top and
   shaken (5-6 s, the case slides down on its own weight), stood on its end on the bed while both hands straighten the
   corners at the top (5-9 s), laid flat, smoothed and placed at the headboard (3-6 s).
2. **Off (4.6-5.0 s per pillow).** The pillow is picked up by one end, swung upright and held at its open end; the
   other hand pulls the case down off the closed end and drops it (0.4 s), or the pillow is stood on its closed end
   on the bed and lifted out while the other hand pulls the case away. Never pulled along the bed. Both cases are then
   swept together and picked up in one fist (1.9 s). Hands above the frame: timings and roles, few numbers.
3. **Where five fingers clearly matter:** (a) picking up one cloth layer from a flat surface with the fingertips
   (thumb opposed to index and middle, ring and little curled away): a parallel gripper takes both layers or none;
   (b) holding a folded, springy pillow shut in a wrap while it is moved; (c) the flat open hand that presses the case
   flat and pushes the fold over, then turns into a grip without regrasping.
4. **What our sim skills miss** (detail in "Recipes" below): the current put-on drags the whole opening (both layers in
   one fist) along a pillow lying on the bed in up to 8 strokes from the foot; the person lifts one layer to open the
   mouth, moves the case over a pillow held off the bed in one 2.6-3 s motion, and lets gravity do the rest. The
   current removal holds the pillow through the case with one hand and side-steps; the person uses two hands with
   different jobs (one on the pillow at the open end, one on the case's closed end) and gravity (pillow vertical).

## Timeline (labels from the frames; L/R from the tracker)

| Segment | t (s) | Duration | Phases |
|---|---|---|---|
| pillow 1 off | 4.4-9.4 | 5.0 s | grab near end 0.4 s; swing upright 1.4 s; hands at the top 2.0 s; case pulled down 0.4 s; pillow set aside 0.8 s |
| pillow 2 off | 9.4-14.0 | 4.6 s | grab and swing up, other hand open underneath 0.7 s; stood on its closed end, hands at the top 2.1 s; lifted out, case pulled off 1.0 s; case tossed 0.8 s |
| gather | 14.0-15.9 | 1.9 s | both cases swept together, picked up in one fist |
| pillow 1 on | 317.4-342.8 | 25.4 s (case on: 322.0-324.6, 2.6 s) | case flicked onto the bed 1.5 s; flattened by both open hands 0.8 s; (fetch pillow); laid down 0.4 s; **fold** 0.8 s; **L pinches the opening, R holds the fold** 1.0 s; **opening pulled over** 0.8 s; lifted and shaken 6.2 s; stood on end, corners 5.2 s; laid flat and smoothed 3.0 s; placed at the headboard 3.2 s |
| pillow 2 on | 343.2-363.6 | 20.4 s (case on: 343.8-346.8, 3.0 s) | brought in 0.6 s; **fold** 1.0 s; **L opens the case, R holds the fold** 1.2 s; **pulled over** 0.8 s; lifted and shaken 5.0 s; stood on end, corners 8.6 s; placed and smoothed 3.0 s |

## The two-handed finger work, measured (put-on; numbers only where that hand was tracked)

| Phase | Left hand | Right hand | Between them |
|---|---|---|---|
| case flattened (319.0-319.8 s, both hands tracked 83 %) | on the case, wrist 0.15 m above the mattress, 0.5 m from the head end | on the case, 0.19 m up, 1.1 m from the head end | 0.62 m apart (0.9 pillow lengths) along the bed: one hand at each end of the case |
| fold (322.0-322.8 s, 343.8-344.8 s) | holds the near end (curled) | pushes the far end over: index almost straight (0.6 rad), aperture 6.1 cm (p90 9.8) | |
| L to the opening, R holds the fold (322.8-323.8 s, 344.8-346.0 s; both 47 % / 33 %) | wrist 0.14-0.16 m above the mattress, 0.2 m/s; pinch 95 % / 79 % of frames; aperture 2.2 cm (1.5-3.2) / 2.8 cm (2.1-3.8); fingers bent 1.6-1.9 rad (index), 2.0-2.3 (ring) | wrist 0.36 / 0.50 m above the mattress; wrap: four fingers 2.5-2.7 rad (on 1), fist 67 % | 0.56 m / 0.52 m apart (0.8 / 0.75 pillow lengths); L 0.21 / 0.36 m lower and 0.37 / 0.2 m nearer the head than R |
| opening pulled over (323.8-324.6 s, 346.0-346.8 s) | mostly hidden behind the pillow | 0.2-0.3 m above the mattress, curled / pinch | |
| stood on end, corners (330.8-336.0 s, 352.0-360.6 s) | above the frame | at the top end when seen: pinch 24-65 %, aperture 2.8-3.8 cm | |

Case-hand aperture at 10 Hz (thumb tip to index tip, cm, `events` in the JSON): pillow 1 `3.6 2.7 2.6 1.5 1.6 1.8 2.0
3.2 2.3` from 323.0 s: closes from 3.6 to 1.5 cm in 0.3 s, holds 1.5-2.0 for 0.4 s while it lifts, opens to 3.2 as it
changes to the pull. Pillow 2 `3.4 2.8 2.9 2.7 2.3 3.8 2.3 1.6 3.1 3.6 5.2` from 345.0 s: a first touch, a regrip at
345.5 (3.8), closed to 1.6 at 345.7, then opening to 5.2 cm as the edge is pulled over and released.

How good the numbers are: hand depth comes from the hand's own size (+-10-15 %, worst along the line of sight, which
here is roughly the bed's length); the bed's 2.0 m length is assumed and its width (1.19 m from the corners) is
uncertain; aperture and finger bends come from WiLoR's MANO fit, which leaves some curl even in flat hands (a hand
pressing cloth flat reads 1.1-1.3 rad per finger), so grip labels are useful as contrasts (pinch vs wrap vs pushing
with a straight index), not as absolute classes. The fold and pinch hands are seen well (both hands in 33-83 % of the
frames of those phases); while the pillow is lifted and shaken and during the removals the hands are above the frame
(0-7 %), so those phases are timings and roles only.

Tracking quality, whole video (11,245 frames): a hand box was found for the left hand in 50 % and the right in 76 % of
frames, both in 42 %; after removing false hands (static cloth folds and pillow corners read as hands, oversized boxes,
duplicates, depths out of the body's reach), the left hand is measured in 19 %, the right in 28 %, both in 9 %; in the
pillowcase segments 9 / 19 / 3 %, in the fold-and-pinch phases 33-83 % both. The earlier MediaPipe pipeline found
hands in 8-9 % of frames of this video (pose 43 %).

## Recipes for the sim's two Dex5-1 hands

The sim's pillows are rigid boxes (held by a weld) and cases are cloth (held by pinching vertices to the grasp site
between thumb and fingertips). A rigid pillow cannot be folded; the fold's job (a leading end narrower than the
opening) is done by entering the case edge-first instead. Coordinates below are relative to the pillow and the
mattress top; "pillow length" = the pillow's long side.

**Put on (target: one motion of about 3 s for the case, 15-25 s with lifting and placing):**
1. Case flat on the bed, opening toward the robot, pillow beside it. Both hands open (Dex5 `hand_pose(side, 0.0)`),
   palms down, one at each end of the case (0.6 m apart, about 0.9 pillow lengths), wrists 0.15-0.19 m above the
   mattress; press down 1-2 cm and move each 5 cm outward along the case (0.8 s) so it lies flat.
2. Right hand: weld the pillow at its near end, lift it 0.2-0.35 m (wrist 0.36-0.50 m above the mattress), turn it
   20-30 deg about its long axis so it will enter edge-first, hand closed in a wrap (Dex5 closed 1.0).
3. Left hand: from above, grasp site 1-2 cm above the case's opening edge, top layer only (pinch only the vertices of
   the upper layer within 3 cm of the grasp site, never both layers), wrist 0.14-0.16 m above the mattress; close from
   about 3.5 cm to 1.5 cm thumb-index (roughly Dex5 closed 0.6 -> 1.0) in 0.3 s; hold 0.4 s while lifting 5-10 cm to open the
   mouth. The hands are now about 0.55 m apart (0.8 pillow lengths), left 0.2-0.35 m lower.
4. Right hand moves the pillow's leading edge into the mouth; left hand pulls the opening over it along the pillow's
   axis toward the right hand, 0.3-0.5 m in 0.8 s, still pinched; release when it reaches the right hand.
5. Both hands to the open end, pillow vertical (open end up), shake: +-5 cm at 2-3 Hz for 5 s so the case slides down
   (amplitude not measured: above the frame). Then stand it on its closed end on the mattress and pinch-pull the two
   top corners of the case out (5-9 s), lay it flat, press with open hands, carry to the head.

**Off (target: 5 s per pillow):**
1. One hand (A): pinch or wrap the pillow at its open end through the case's loose edge (fingers on the pillow itself:
   weld the pillow, do not pin the case there); lift that end and swing the pillow upright, open end up, 0.3-0.5 m above
   the mattress.
2. The other hand (B): wrap the case's closed end from below (pinch the case vertices there, both layers) and pull
   straight down 0.6-0.8 m in about 0.4 s; the case comes off over the closed end; release it onto the bed. Variant
   when the pillow is heavy: stand it on its closed end on the bed, B holds the case at the bottom, A lifts the pillow
   out upward.
3. Put the bare pillow aside; at the end sweep the cases together with an open hand and pick them up with a full wrap.

**Compared with the current skills** (`sim/household/pillowcase.py`, `sim/household/strip_bed.py`):
- put-on `case_one` pulls the whole opening (both layers in one fist, up to 10 vertices within 0.3 m) toward the robot
  along a pillow lying on the bed, holding the pillow's bare end against the bed, in up to 8 strokes from the foot.
  The person opens the mouth by lifting one layer, holds the pillow off the bed (no bed friction on case or pillow),
  covers it in one 0.8 s pull with the hands 0.55 m apart, and finishes with gravity (shake) and the corners. Worth
  trying: top-layer-only pinch, pillow lifted 0.2-0.35 m, one long pull along the pillow axis, a vertical shake.
- removal holds the pillow through its case from the side and side-steps toward the foot (one hand; the "two_hand"
  option holds the opening and pulls the pillow by arm). The person never slides anything along the bed: the pillow
  goes vertical and the case is pulled down off its closed end by the second hand. Worth trying: weld the pillow at
  the open end, swing it vertical, pinch the closed end with the other hand and pull down.
- Neither skill uses gravity, and neither lifts the pillow; both treat the bed as the work surface. The person only
  uses the bed for the flat case (to pick the opening's top layer off it) and to stand the pillow on its end.

## Reproduce

```bash
.venv/bin/python tools/video_collect/collect.py "https://www.youtube.com/watch?v=dqhsllkLM0I" --res 720 \
    --bed "100,287;560,237;1240,335;520,500"          # download, track on gpu4070 (14 min), auto segments, sheets
.venv/bin/python tools/video_collect/pillowcase_human.py   # labels + numbers -> JSON, LeRobot export, docs/img sheets
```

Tracking speed on the RTX 4070 (720p, every frame, CUDA): 13.6 frames/s for the full pipeline (YOLOv8m pose, YOLO hand
detector at 1280 px, WiLoR on every hand box, background model), i.e. 11,245 frames in 14 min; WiLoR-mini alone with
its detector at 640 px runs at 55 frames/s and the pose at 68 frames/s. The 640 px detector finds far fewer hands here
(both hands boxed in 6 % of put-on frames; 25 % with the 1280 px detector plus the pose-wrist boxes).
