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
