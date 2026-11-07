# Human demonstrations: how a person puts a pillowcase on

Recorded with `tools/demo_recorder` (the Mac's camera across the bed, an iPhone held at the chest looking down: the
robot's view). The first take, `20261104/004436-case_on`, has three take-offs and three put-ons of a cotton case on a
stiff foam pillow (close to the sim's rigid box). It is split into six episodes with `tools/demo_recorder/split.py`;
the three put-ons are labelled from the phone's frames by Claude at 2 Hz (`episodes/0N-case_on/labels_vlm.json`:
phases, and per hand at keyframes its state, image position and what it grips). The data stays on the Mac
(`sim/household/data/human_demos/`, gitignored).

## Why the frames were labelled by a model

The hands spend the decisive moments inside the case or under its edge. At the 16 labelled keyframes where a hand is
inside the case, MediaPipe had that hand 4 times; on the phone overall it found hands in 7-55 % of frames per episode
(the Mac's side view: 80-92 %). A model reading the frames places an occluded hand from its forearm, the bulge in
the fabric and the moving pillow corner, and says what it holds. The positions are coarse (about 0.1 of the image).

The offline tracker (`tools/video_collect/track_hands.py`, WiLoR on the 4070; `<cam>.wilor.npz` per episode) finds a
hand in 98-100 % of the Mac's frames and 55-94 % of the phone's (both hands: 8-44 %). Checked against the labels at
the 16 inside-the-case keyframes: where the fingers are just under the case edge it agrees to 0.02-0.05 of the image
(5 of 6); with the hand fully inside it misses it (3) or reports something 0.13-0.33 away, once the other hand. Two
labels were wrong the other way (a hand marked inside that was visible at the mouth) and are corrected. So the
labels carry what the hand holds and where it is when hidden, the tracker the finger detail when it can see it.

## What the person does (all three put-ons)

| Phase | Seconds (02 / 04 / 06) | Hands |
|---|---|---|
| spread the case | 4 / 3.5 / 1 | flick it so air opens it; lay it flat with the mouth at the pillow's end |
| open the mouth | 1.5 / 1 / 2 | one hand lifts the **top layer only** at the mouth (in 04 the other holds the bottom layer down) |
| insert the end | 2.5 / 3 / 2 | the other hand slides the pillow's end in, fingers going **under the top layer with the pillow corner** |
| work it on, lying flat | 3 / 3.5+3 / 4 | one hand keeps the mouth edge; the other **reaches inside the case** to the pillow and pushes or pulls it (2-4 times per episode) |
| pinch and pull | 3 / 1.7+2.3 / 2.5 | both hands **pinch the case edge together with the pillow corner through it** and pull the case up the pillow |
| lift and shake | in the above | the pillow lifted in the case and shaken, so its weight carries it in |
| upright and drop | 6 / 3.5 / 3.4 | the pillow stood on its end, both hands hold the mouth's edges at the top; the pillow slides down into the case |
| lay flat and tidy | 9 / 2.7 / 2.8 | corners squared, the mouth's corner tucked |

Total 25-35 s. Three things the scripted bots never do:

1. **The opening hand holds the top layer only** and the other layer stays on the bed (the fix the teleop game's
   `top` grip mode was made for). The bot that held both layers pushed the pillow under the case.
2. **The pushing hand goes inside the case**, to the pillow's corner, instead of pushing from outside. Inside, it
   grips pillow and case edge together, so a pull moves the case over the pillow instead of the pillow out of it.
3. **Gravity does the last third**: the pillow upright, the case's mouth held open at the top, and it drops in. The
   bots only ever slide the pillow along the mattress.

For the robot this means a grip that holds a pillow corner *through* the case (in the sim: weld the pillow and pin
the case points around the hand at once) and a stage with the pillow lifted off the bed.

## YouTube put-ons (analysed 2026-11-07; videos not in the repo, `~/projects/bedmaking-videos/<id>/`)

Four short how-to videos, read off frame sheets (20 frames each):

| Video | Method |
|---|---|
| AMXcY-TLuNE "How to put on a pillowcase the easy way" (100 s) | the case gathered, its closed end put over the pillow's end on the bed; the pillow lifted by that end, the case slides down over it; the mouth tugged, the pillow laid down and flattened |
| mV_LghqhtWg "How to Put on a Pillowcase" (Carol Fitzgerald, 108 s) | the case turned inside out over the arm, the hands in its corners take the pillow's corners through it, flip; the pillow held upright, the case shaken and pulled down over it |
| UgBDZJU8GHs "Quick and easy way ... put on and remove" (hotel housekeeping, 228 s) | "chop the middle": the pillow folded in half, the folded pillow put in the case, it springs open; the case lifted by its top corners and shaken down |
| EIfJFXNmdyo "Changing the pillow cases & tucking the ends" (70 s) | the pillow stood upright, the case pulled down over it; laid down, the loose end tucked |

**Nobody slides a pillow along the bed into a flat case**, which is all our scripted G1 put-ons did (and none raised
the coverage). Every method either lifts the pillow (upright or tilted) so gravity and a tug take the case down over
it, or makes the pillow narrower than the mouth (folding: needs a soft pillow, not the foam one). The user's own
put-ons end the same way ("upright_drop"). For the robot this is the take-off in reverse, and the take-off works:
`on_mode: liftdrop` (`sim/household/pillow_scenes.py`).

### Arm motion, pose-tracked (2026-11-07)

The four videos tracked with `tools/video_collect/collect.py` on the PC (YOLOv8-pose body + WiLoR hands, ~17 fps;
the videos and hand files stay in `~/projects/bedmaking-videos/`, never the repo). `tools/video_collect/arm_targets.py`
measures the put-on phases, labelled from the contact sheets. Lengths: in torso units (shoulder to hip = 0.50 m)
where the body is in view, else from the hand's own size (first-person AMXcY, UgBD; +-30 %). Heights are the wrist
relative to the shoulders (negative = below).

| Phase (video, s) | Both hands seen | Hand spacing p10/p50/p90 | Wrist height | Strokes (up/down per hand) | Stroke size, speed | L-R coupling |
|---|---|---|---|---|---|---|
| upright pull, 1st pillow (EIf 6-17) | 97 % | 0.06/0.22/0.54 m | -0.48..-0.04 m | 4-6 / 5-7 | 0.17-0.38 m | +0.13 |
| upright pull, 2nd pillow (EIf 21-33) | 99 % | 0.44/0.52/0.60 m | -0.44..-0.12 m | 12-14 / 13-14 in 12 s | 0.12-0.16 m, 0.8 m/s | **+0.49, lag 0** |
| upright shake (mV 77-90) | 72 % | 0.30/0.55/1.11 m | -0.46..+0.20 m | 13-15 / 10-17 in 13 s | up 0.12-0.28, down 0.19-0.20 m, 1.0-1.2 m/s | +0.18 |
| corner flip (mV 64-77) | 24 % | 0.15/0.46/1.13 m | -0.49..+0.29 m | 6-8 / 7-8 | 0.2-0.4 m | +0.17 |
| lift by covered end (AMXcY 14-30, 67-76) | 6-18 % | 0.25-0.39 m (median) | (camera) | 4-6 / 5-7 per hand | 0.11-0.19 m, 0.5-1.2 m/s | none |
| case shaken by its top corners (UgBD 49-66) | 21 % | 0.22/0.43/0.92 m | (camera) | 9-11 / 11-12 in 17 s | 0.15-0.20 m, 0.9-1.6 m/s | none |
| lay down and tuck (EIf 36-54, AMXcY 76-92) | 15-98 % | 0.17-0.32 m | -0.48..-0.16 m | 5-12 / 4-10 | 0.11-0.15 m | none |

Grips (WiLoR thumb-to-index gap): pinches (< 3 cm) are 34-56 % of the seen frames while holding the case's mouth or
covered end (AMXcY lift: right hand 56 %, gap 2.8 cm), 11-21 % in the upright shake (the hand round the pillow's
corner through the case, gap 4-6 cm).

What this says for the arm controller:

1. **The decisive move is a repeated tug, both hands together.** In the clearest view (EIf, 2nd pillow) the hands
   are 0.5 m apart (the pillow's width: one at each side of the mouth), at chest height (0.1-0.45 m below the
   shoulders), and move up and down in phase (correlation +0.5, no lag): about 13 strokes of 12-16 cm in 12 s,
   i.e. ~1.1 Hz, 0.4 s a stroke, ~0.8 m/s. The upright shake is the same rhythm with bigger down strokes (~0.2 m).
2. Our G1 shake was +-3 cm at ~3 Hz (0.15 s a stroke): a fifth of the size at three times the rate. `ld_shake_amp`,
   `ld_shake_up_s`, `ld_shake_down_s` (`pillow_scenes.py`) now set it; the human preset is 0.07 m / 0.4 s / 0.4 s.
3. The pillow is held high: the humans' wrists are at chest height with the pillow standing on its end, its bottom
   at or above the mattress. The G1, crouched 0.38 m from the bed, raises the held end only 0.21 m. Reach, not the
   shake, is the gap that remains.
4. Lifting by the covered end (AMXcY) is slow (0.5 m/s) and in 0.1-0.2 m strokes with re-grips, as the 10 cm rule.
