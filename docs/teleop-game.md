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

`--port` picks another port and `--open` opens the browser. `--threads` sets MuJoCo's thread pool (default 2, or
`R1AI_MJ_THREADS`). `--edges off` runs the cloth without its edge constraints: that is rubber cloth, kept only as a
labelled option, not for demonstrations. Ports in use elsewhere: 8790 (household server), 5190/5196, 8765/8766.

**The page (sim/teleop/app, Vite + TypeScript + three.js).** For development, run it with hot reload so UI edits
land without restarting the physics:

```bash
cd sim/teleop/app && npm install && npm run dev       # http://127.0.0.1:5197/ (forwards /ws and /api to :8797)
npm run build                                         # app/dist, which server.py serves at :8797/ when present
```

It uses the R1 viewer's design tokens and fonts (app/src/tokens.css is a copy of web/src/styles/tokens.css). On
screen: a top bar (task, REC, speed, latency, input, keyboard mode, your name), a card per hand (what it holds, its
height, who drives it, a claim button), the action points with a hint for the current step, a session panel, the
controls for the active input (bottom left; L hides it, ? shows all), and the score with its goal. A new tab only
watches until you touch one of its controls, so it never overrides an episode driven from another tab; a reload
mid-episode keeps the hands where they were. Keyboard + trackpad drive both hands at once by default (the keyboard
one hand, the trackpad the other; H swaps, M switches to one hand at a time). A Switch Pro controller works through
the standard (positional) mapping; the help shows its letters when one is connected.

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
| click, Space | grip / let go what the hand can reach: the cover's opening (its edge, alone), the cover, the bare duvet; over a covered spot, the cover and the duvet right under it together (a fist on a covered duvet holds both) |
| Shift + click / Space | grip the duvet first: where it is bare (past the cover's opening, outside it) or from inside the cover; over a covered spot this too takes the cover and the duvet together |
| 1 · 2 · 3, Tab | select the left · right · both hands |
| right-drag, V | orbit the camera · next view (foot, side, top); + / − or a trackpad pinch zooms |
| R · Enter · ⌫ · T | reset · save · discard · switch task |
| gamepad | left stick moves the left hand, right stick the right hand. LT / RT grip (hold X while pulling = duvet only). Hold LB / RB to make that stick move its hand up/down and turn it. Y resets, Start saves, Back discards, B changes the view |
| webcam | Choose *webcam* as the source and allow the camera. It works like a trackpad, relative: move your hand left/right to move it left/right over the bed; up/down in the picture to move it forward/back (moving down pulls it back); hold H and up/down changes the height (W/S work too). Pinch thumb and index to grip. A fist lifts the hand: it stops following, so you can re-centre and keep going. A hand that drops out of view stops and resumes without a jump. Alternatively, choose "hold X to follow" as the clutch. *reach* scales the motion, *swap* exchanges the hands, and *depth* adds a small, heavily smoothed forward/back from the hand's apparent size (too weak to be a main axis) |

On the page: a grip indicator per hand (orange when it holds cloth, saying which grip it became: the cover's opening,
the cover, the duvet, or cover + duvet under it), the live score with its goal mark, the episode timer, the speed, and the input latency. In the 3D
view, a dot marks each hand's grasp point, a dashed line drops it to the bed, and a ghost dot shows where you are
steering it.

## Two players

Two people can play one hand each, from two browsers on the same server. Each page claims a hand, and both see the
same scene live. A claimed hand takes actions only from its player; an unclaimed hand from anyone (the latest action
wins, as for one player). Each row records who drove each hand and with which input (`ops`), and meta.json lists
the operators per hand. A player who leaves frees their hand.

For a player on another machine, start the server with `--lan`. It then also listens on this Mac's LAN and Tailscale
addresses and prints a join link per address, with a random token (`http://<ip>:8797/?token=...`). Without the token
a remote browser gets 403; the first page load sets a cookie, so the WebSocket needs nothing more. Localhost never
needs a token, and without `--lan` the server listens on localhost only. Measured on localhost: two players, each
action to the frame that shows it, median 45 ms, p90 52 ms (the same as one player). A remote player adds their
network round trip on top; not measured yet.

## The pillow tasks (warm-up)

`case_off` (take the pillow out of its case), `case_on` (put the case on the pillow) and `case_on_started` (finish
putting the case on, the pillow's end already in) come first when T cycles, before the duvet tasks. They use `CaseScene` (sim/teleop/scene.py):
- One rigid pillow (0.7 x 0.44 x 0.12 m, 0.6 kg) and its case (linen.S: 0.54 x 0.80 m, 6 x 8 grid, the robots'
  pillowcase), centred on the bed, on the same mattress, frame and wall.
- case_off starts with the case fully on, settled 3 s.
- case_on starts with the case lying flat 0.15 m beyond the pillow's head-ward end, its opening toward the pillow
  (the pillow_on layout).
- case_on_started starts with the case already over the pillow's head-ward end: inside 0.42, about 28 % of the
  pillow's length (see below). It's a curriculum step for demonstrations and the bot; case_on stays the full task.
- Score: `bags.enclosed`, the share of the pillow's length the case encloses, in the pillow's own frame. Success:
  at least 0.9 (on), at most 0.1 (off), with the pillow on the mattress.

Grips follow the same line-of-sight rule:
- `hem`: the case's opening edge, taken alone.
- `case`: case points with no pillow under them.
- `stack`: case points over the pillow, taken from outside. The pillow comes along, welded. The case is held only by
  friction: it slides out from under the hand past 12 N (`STACK_SLIP_N`), as when a person holds the pillow through
  its case and pulls the case off.
- `pillow`: the pillow, welded to the hand (`manip.grip_tool`). Only where the fingers reach it: bare, or from inside
  the opening.

One hand holds the pillow rigidly (a weld). With both hands on it, each hand holds it at a pivot (a connect at its
grasp point), so moving one hand round the other turns the pillow. Two rigid holds disagreed as soon as the hands
moved apart from a rigid motion, fought and slid: swinging one hand 45 degrees round the other turned the pillow 0
degrees at 74 N. With pivots it turns 43.8 degrees at 3 N, a two-handed lift raises it with the hands, and when one
hand lets go the other holds it rigidly again (it doesn't drop). A weld slides past 60 N (`PILLOW_SLIP_N`): two hands welded to the pillow and moving apart once pulled 4.5 kN. A hand
that presses harder than 40 N (`PRESS_MAX`) gives a little: a pillow sinking into the mattress otherwise let the
depth limit ratchet down to 1,660 N. On the rigid pillow the reading still spikes to 100-330 N, because the contact is
stiff, but nothing moves.

In frames and rows, `hands[side].cover_points` counts case points and `duvet_points` is 1 while the pillow is held.
Rows record `case` (the case's vertices) and `pillow` (its pose, x y z + quaternion) instead of `duvet` / `cover`.
`export_lerobot.py --kind case` exports the pillow tasks (`observation.cloth`: case vertices, then the pillow's
pose); one export holds one kind. When T moves between the pillow and duvet tasks, the server sends a new `scene`
message (with `kind`: "case" or "cover").

The checklist:
- case_off: `hold_case_end`, `reach_in` (a palm between the case's layers), `take_pillow`, `pull_out` (the case's
  share down 0.3), `uncovered`, `save`.
- case_on and case_on_started: `take_opening`, `open_mouth`, `pull_over` (up 0.3), `covered`, `save`.

Known: a scripted honest case_off has not won yet. One hand held the case's closed end, the other the pillow
through the case (a stack), and the hands moved apart. The case stayed on (1.0): it moved with the pillow, the
holding fist sliding at its limit, and lowering the case's friction to 0.5 or 0.35 changed nothing. A palm-down hand
can't reach the pillow inside the opening either: the case fits the pillow snugly, and the game has no wrist pitch.

## Grip modes (2026-11-03)

An action's `mode` is `auto` (the default), `duvet` (inner first: the duvet or pillow if the fingers reach it bare,
else the stack), or `top`.
- **`top`** pinches the opening's top layer only (`hem_top`; for the case the same, from bags.bag_points' top grid),
  still under line of sight, so the bottom layer stays on the bed. Nothing else is taken: no opening in reach means
  no grip.
- **`auto` at the opening** takes every layer the fingers reach, as the cover_on wins were played: it is unchanged.
- **Measured, case_on:** a top-only lift of the case's opening by 0.12 m opens a 12 cm gap at the hem, with the bottom
  layer under it still on the bed. `auto` takes points of both layers (3 + 3 from the side), and both come up (no gap).

**Pitched hands.** The page has no wrist pitch, but the protocol takes any quaternion. A hand pitched fingers-down
works with the press limit and the palm/finger boxes (every box corner is checked).
- The pillow also counts as in reach when the open hand's straight fingertips (the far end of the finger box) are
  within 3 cm of it, with a clear line from the palm to them and on to the pillow. A hand coming at it fingers first
  touches it with them before closing.
- Measured in case_off, with the fingertips 1 cm short of the pillow's end in the opening: a pillow grip at pitch 0,
  30, 45, 60 and 75 degrees.
- Pulling the pillow out with the other hand holding the case's closed end did not get it out: that hand holds 2 case
  points, slides at its 40 N limit, and the case bunches along with the pillow (inside stays 1.0). The case grips the
  pillow tightly (friction 0.8, 5 cm per side), like the duvet cover before its roomier fit.

## The pillow's case for the game (2026-11-03)

The pillow tasks use `scene.CASE_SPEC`: linen.S's case at friction 0.5 instead of linen.CASE_FRICTION's 0.8 (real
cotton on pillow ticking is ~0.4-0.6). The robots' linen.S is untouched, and meta.json records `case_friction`.
Measured with `sim/teleop/case_bench.py`:
- **Holding hand (left):** the case's closed end, from above, 3 cm past the seam: a case grip on 2 top-layer points.
- **Pulling hand (right):** fingers pitched 45 degrees down into the opening, fingertips 1 cm short of the pillow's
  end, which gives a pillow grip.

| case friction | the right pulls 0.4 m, left holds | both move apart 0.35 m each | apart 0.45 m each |
|---|---|---|---|
| 0.8 (linen) | inside 1.0 (the case's end came 0.31 m with the pillow) | 0.58 | 0.25 |
| **0.5 (the game)** | 0.83 | 0.33 | **0.0, pillow on the bed: win** |
| 0.4 | | 0.25 | 0.0: win |
| 0.35 | 0.58 | 0.17 | 0.0: win |
| 0.5, case 0.60 m wide | 0.92 | | |

- The holding hand works at its 40 N fist limit throughout (peaks 33-40 N).
- Holding the closed end level from the head side welded the pillow instead, and 2.5 cm in from the seam took a stack.
  Both fought the other hand at 80-100 N.
- With mode `top`, a 0.12 m lift of case_on's opening gives a 12 cm mouth with the bottom layer flat (it rises at most
  1 mm), at every friction tried.

## case_on by stuffing: not won yet (2026-11-03)

`case_bench.py --stuff` plays the user's method at the game's case (friction 0.5):
- **Opening hand (left):** pinches the opening's top layer (mode `top`) and holds it at `--mouth` over the bed.
- **Pillow hand (right), each stroke:** takes the bare pillow on top, 6 cm in from its foot-ward end (a pillow grip).
  It raises it by `--lift` and tilts its entering end up by `--tilt`, then pushes `--push` m into the mouth while the
  left draws the case `--draw` m back. Then it lets go, and the left optionally re-takes the opening (`--regrip`).

No variant won in 8-10 strokes:

| mouth | push | draw | tilt | lift | re-grip | inside per stroke (best) |
|---|---|---|---|---|---|---|
| 0.16 | 0.25 | | | | | 0.08, then 0 |
| 0.16 | 0.25 | | 3 | | | up to 0.33 (left lost the opening after 5) |
| 0.20 | 0.25 | 0.10 | 3 | | | up to 0.42 (left lost it after 3) |
| 0.16 / 0.20 | 0.25 | | 8 / 12 | | | 0: the pillow climbs onto the case (z 0.68-0.76) |
| 0.16 | 0.25 | | | 0.04 | | up to 0.25 |
| 0.16 | 0 | 0.25 | 8 | 0.04 | | 0.08, then 0 (left lost it after 2) |
| **0.20** | **0.25** | **0.10** | **3** | | **yes** | **0.17, 0.42, 0.42, 0.33, ..., 0.5, 0.58 (10 strokes, still rising)** |
| 0.20 | 0.25 | | 3 | | yes | up to 0.42 |
| 0.20 | 0.20 | 0.10 | 8 | 0.04 | yes | up to 0.25 |

**Longer, and the lift-pull method.**
- **The best stuffing variant over 20 strokes:** it plateaus at 0.58-0.67, stroke by stroke 0.17, 0.42, 0.42, 0.33,
  0.33, 0.33, 0.5, 0.5, 0.5, 0.58, 0.58, 0.58, 0.5, 0.67, 0.67, 0.67, 0.67, 0.58, 0.58, 0.58.
- **Lift-pull (`case_bench.py --liftpull`, pillow_scenes._lift_pull's method).** Each stroke the right hand takes the
  bare pillow 10 cm from its entering end and turns it about its far bottom edge, so the entering end rises
  `--raise` while the far end stays on the bed. The left pinches the opening's top layer (or, from `--both-after`,
  both layers at the opening's corner beside the pillow), lifts it to `--mouth`, carries it over the raised end and
  draws the case `--lp-pull` back along the pillow. Both let go and the pillow is set down.

| mouth | raise | draw | both layers from | best inside (8 strokes) |
|---|---|---|---|---|
| 0.35 | 0.06 | 0.35 | | 0.08 |
| 0.35 | 0.08 | 0.40 | | 0.25 |
| 0.35 | 0.06 | 0.35 | stroke 1 | 0 (the bottom layer is drawn back over the pillow with the top) |
| 0.15 | 0.08 | 0.30-0.35 | | 0.25 |
| 0.20 | 0.08 | 0.35 | | 0.25 |
| **0.20** | **0.08** | **0.35** | **stroke 1** | **0.5** |
| 0.25 | 0.10 | 0.35 | stroke 1 | 0.25 |

The bottom layer goes wherever the top layer takes it. Drawn back, its hem moves 0.1-0.4 m a stroke with the top
layer instead of sliding under the raised end. A high mouth (0.35) lifts the bottom layer's corners with the top
layer through the side seams, so the whole case lands on top of the pillow.

**Two-phase pin, big raise, friction and grid (lift-pull options `--pin`, `--pin-hold`; `--case-nx`, `--friction`).**
- **Pin:** draw until the mouth is just past the raised end, set the pillow down onto the bottom layer, then draw 0.3 m
  more.
  - With nothing holding the pillow in that second phase, the case drags it along and off the bed's foot after 2-3
    strokes (0.1-0.5 m a stroke).
  - With the other hand holding it at its far end (`--pin-hold`), at most 0.25 in 8 strokes.
- **Large raise, low mouth, short draw** (12 or 15 cm, 0.15 m mouth, 0.2 m draw, left on the corner from stroke 0):
  at most 0.25.
- **The opening hand's limit.** It peaks at 37-40 N every stroke, the fist's limit, so it slides. The opening stalls
  10-20 cm onto the pillow's entering end.
- **Case friction 0.35** doesn't change that (33-40 N peaks; the pin stroke at most 0.25, stuffing 0.42).
- **An 11-point case grid** (6 across now; the side seams at mid-height leave ~3.5 cm over the pillow's edge where
  6.6 cm is needed, as the 5-point cover did on the duvet):
  - It eases the clamp: case_off still wins with the holding hand at 24 N instead of 39 N, and the top-only lift
    still keeps the bottom flat.
  - case_on stays at 0.25-0.5 (pin-hold 0.25, lift-pull 0.5, stuffing 0.42).
  - The game's case is unchanged.

**Scoop, and the pillow in the air (`--scoop`, `--air`).**
- **Scoop:** the right hand raises the pillow's entering end; the left takes the opening by both layers and slides
  the case low along the bed until its bottom layer is under the raised end. The pillow is set down on it. Then the
  pillow is held at its far end and only the top layer is drawn.
  - The scoop works: the bottom layer ends under the pillow and stays (its hem moves 0.01-0.03 m in later strokes),
    and inside jumps to 0.33-0.5.
  - Then the top layer moves only ~0.01 m a stroke, the opening hand at its 40 N limit. The two layers are sewn
    together at the sides, so with the bottom pinned under the pillow the top can't go further. The case has to
    slide on as a whole, and the pillow's weight on the bottom layer stops that.
  - Best: 0.58 (raise 0.12, scoop height 0.03, 0.25 m under the raised end, mouth 0.15, draw 0.3).
- **Scoop, then lift and pull with both layers (`--scoop --scoop-lift`):** after the scoop, each stroke the right hand
  lifts the pillow's entering end again by `--scoop-lift` (turning it about its far bottom edge) so it stops pressing
  the bottom layer, while the left takes the opening's corner by both layers (mode auto, from the side, `--corner-dx`
  0.30 m out from the middle) and draws it 0.25-0.3 m. Both let go every stroke and the lift is redone.
  Raise 0.12, scoop height 0.03, 0.25 m in, mouth 0.16, 8 strokes:

  | lift per stroke | draw | inside per stroke | the opening hand |
  |---|---|---|---|
  | 0.06 | 0.25 | 0.5 x 8 | 64-149 N: its auto grip takes the pillow |
  | 0.09 | 0.25 | 0.5, 0.5, 0.5, 0.5, 0.42, 0.42, 0.42, 0.42 | 62-85 N (the pillow) |
  | 0.09 (corner 0.30) | 0.25 | 0.5 x 8 | 36-40 N, then 74-76 N (the pillow) |
  | 0.12 | 0.3 | 0.5 x 4, 0.42, 0.42, 0.5, 0.5 | 81-86 N, then 40 N |
  | 0.12 (corner 0.30) | 0.3 | 0.5 x 5, 0.42, 0.5, 0.5 | 38-40 N: the fist's limit, it slides |

  No gain over the scoop's 0.5. With the entering end lifted, the case still doesn't slide on: the opening hand
  either slides at its 40 N limit or, when the corner lies near the pillow, its auto grip takes the pillow instead.
- **Air:** the right hand holds the bare pillow at its far end, lifted level 0.12-0.18 m off the bed; the left takes
  the opening (both layers or the top only) at the pillow's height and draws the case over it.
  - Worse: inside 0-0.17. Held one-handed at its end, the pillow sags (0.72 -> 0.63 m over 8 strokes). The opening
    hand's auto grip often takes the pillow instead, and that fight reaches 73-93 N. The case slides along the bed
    instead of going over.

What blocks it:
- **The bottom layer slides ahead.** The case's bottom layer is light (0.12 kg) and nothing holds it, so the pillow's
  entering end pushes its hem along the bed: the bottom hem moved 0.05-0.24 m per stroke, close to the pillow's own
  travel. Tilting the pillow's front up more than about 5 degrees makes it climb onto the case instead.
- **The top-only hold doesn't last.** The pillow drags the top layer along, and the hold slides at the fist's 40 N
  limit; past 0.5 m the points are let go. Re-taking it every stroke fixes that.

## case_on_started: the started case (2026-11-03)

A curriculum step before the full case_on, as linen's started cases are for the robots. The start
(`CaseScene._started_state`, cached like the others): case_off's state (the case fully on), every case point pinned
to one hand and drawn `STARTED_DRAG` = 0.55 m toward the head over 2 s with the pillow held still, let go, settled
2 s. The pillow's head-ward end is in the mouth: inside 0.42, the hem at y 5.59 with the pillow's end at 5.78
(~28 % by length). Seeds move the whole stack, as for the other tasks. Steps, score and success (inside >= 0.9, the
pillow on the bed) are case_on's.

`case_bench.py --task case_on_started` plays the scripted honest methods on it. Stuffing wins:

| method | settings | inside per stroke | result |
|---|---|---|---|
| **stuffing, re-grip** | **mouth 0.25, push 0.3, draw 0.15, tilt 3** | **0.83, 1.0** | **success in 2 strokes (9.3 s)** |
| stuffing, re-grip | mouth 0.2, push 0.2, draw 0.15, tilt 3 | 0.67, 0.58, 0.67, 0.67, 0.92 | success in 5 |
| stuffing, re-grip | mouth 0.16, push 0.15, draw 0.1, tilt 3 | 0.42, 0.67, 0.75, 0.67, 0.67, 0.67, 0.67, 0.92 | success in 8 |
| stuffing, re-grip | mouth 0.2, push 0.25, draw 0.1, tilt 3 | 0.58, 0.75, 0.83, then 0.5-0.75 | best 0.83 in 10 |
| stuffing, re-grip | mouth 0.2, push 0.25, draw 0.1, no tilt | 0.58-0.83, then 0 | lost (the pillow went past) |
| lift and pull, both layers (no scoop) | lift 0.12, draw 0.3 | 0.42, 0.42, 0.5, 0.5, 0.58, 0.83, 0.83, 0.83 | best 0.83 in 8 |
| lift and pull, both layers (no scoop) | lift 0.08, draw 0.25 | 0.58, 0.67, 0.67, then 0.5-0.58 | best 0.67 |
| top layer drawn, pillow held | mouth 0.15, draw 0.3 | 0.42 x 8 | no gain (40 N, slides) |
| lift-pull (pillow_scenes) | mouth 0.2, raise 0.08 | 0.42, then 0-0.33 | worse |

The winning stroke, from the start state:
1. **Left (the opening):** from above (0.12 m over it, 0.10 on a re-grip, then down to 2.5 cm), pinch the opening's
   top layer near the pillow's middle in mode `top`, and lift it to 0.25 m over the mattress's top.
2. **Right (the pillow):** from 0.12 m above, come down to 1 cm under the pillow's top, 6 cm in from its foot-ward
   end and 8 cm off its centre line, in mode `duvet` (a pillow grip). Tilt the wrist 3 degrees about world x (0.4 s)
   so the entering end rises.
3. **Together:** the right pushes 0.3 m toward the head while the left draws 0.15 m toward the foot (min-jerk, 1.5 s).
4. The right lets go, turns palm down again and lifts 0.15 m; the left lets go and re-takes the top layer at the
   opening's new place (step 1). Repeat.

`python sim/teleop/case_bench.py --task case_on_started --stuff --regrip --strokes 10 --mouth 0.25 --push 0.3 --draw 0.15 --tilt 3`

Why it wins here and not on case_on: the bottom layer already lies under the pillow's end, so the push no longer
shoves its hem along the bed, and the pillow's weight holds it while the top layer is drawn back.

## The robot's pillow tasks (2026-11-04, scene VERSION 10)

The pillow tasks now play as the robot would: the human demonstrations' pillow and case (`linen.FOAM`: a rounded
memory-foam pillow, ~32 x 50 x 11 cm, 0.9 kg, soft to a pressing hand; a fine, self-colliding 40 x 60 cm case it can't
pass through), and hands held to a standing **G1's reach** (`scene.ROBOT`: at the bed's long side facing across it,
pelvis 0.79 m, shoulders 0.29 m above and 0.20 m apart, 0.39 m shoulder to wrist, bending up to 45 deg). The robot can
**side-step** along the bed (`action["robot"] = {"dy": m}`, at most 0.40 m, 0.25 m/s). Success also needs the
**area** score (cells over the pillow with case above and below, >= 0.8 on), since the slice score passed a case
pulled sideways. The page shows a reach meter per hand.

| task | what | best so far |
|---|---|---|
| `case_off` | take the case off | **4/4** on the PC (bot `case_off_lift`: the closed end lifted in 10 cm steps, the pillow slides out by its own weight, the user's method) |
| `case_on` | put the case on (it lies past the pillow's end) | bot `case_on_strokes`: 10 cm strokes, the pillow carried level, the opening and the carry measured each stroke; 4 of 6 starts locally, the PC sweep 20261104-0519 compares variants |
| `case_swap` | old case off, new case on, one episode | **succeeds locally in 54 s** (videos `sim/household/data/teleop/videos/case_swap-local4-*.mp4`); on the PC not yet with the fixed bot |

Tools: `localbot.py` (a strategy in-process, `--watch` prints the layers after every step, `--record` writes an
episode), `render_episode.py` (an episode to an mp4: robot, side or top view), `sweep.py` (several variants side by side
on the PC, one MuJoCo thread per server). The night's log, with every batch and what it taught:
[teleop-trials/night-20261104.md](teleop-trials/night-20261104.md).

## Every episode is kept

An episode that has started is written to disk however it ends, so attempts can be analysed. `meta.json`
`end_reason` says how it ended, and it is also a tag:
- `saved`: Enter;
- `discarded`: Backspace, with at least 1 s of play;
- `abandoned`: a reset, a task switch, or everyone leaving mid-episode, with at least 1 s of play.

A server that is stopped (Ctrl-C or SIGTERM, e.g. a restart) first writes the running episode as `abandoned` (tag
`server_restart`, meta.json `end_detail: "server restart"`, at least 1 s of play) and tells the pages. A restart once
lost a person's episode.

Only `saved` episodes count in the session stats. The export leaves the others out unless `--include-unsaved`. A save
message may carry a `note` (a JSON object up to 4 KB, e.g. a bot's strategy and settings), stored in meta.json.

A second server instance (e.g. a bot on `--port 8799`) can keep its own folder with `--data <dir>`, and tag every
episode with `--tag bot` (repeatable). `export_lerobot.py --data <dir>` exports that folder.

## Watching (remote or a second tab)

- **Compression.** The WebSocket uses permessage-deflate. A duvet-task frame goes from 9.0 KB of JSON to 3.3 KB on
  the wire (2.7x) for 0.42 ms of server CPU per frame per client (2 clients at 30 Hz: about 2.5 % of a core).
- **Watcher frame rate.** While someone holds a hand, a page that holds none is a watcher and gets frames at
  `--watch-hz` (default 30, so all frames; e.g. 10 for a relayed link). Players keep every frame.
- **Watcher commands.** While someone holds a hand, a watcher's reset, save, discard or task switch is ignored, and it
  gets the status "ignored: <name> is playing". A viewer's reset once cut a bot's run short.

## Server protocol (for the page)

One WebSocket on :8797 (the page uses `/ws`). `GET /api/state` returns the current status as JSON. `GET /` serves
`sim/teleop/app/dist` if it has been built (`npm run build`), else `sim/teleop/web`.

- **page → server**
  - `action`: `{seq, src, hands: {left|right: {pos [x,y,z], quat [w,x,y,z], grip 0|1, mode "auto"|"duvet"}}, input?}`.
    The server rounds and checks every number.
  - `reset`: `{task?, seed?}`; `save`: `{tags?}`; `discard`.
  - `hello`: `{name}`; `claim`: `{hands: ["left"] | ["right"] | ["left", "right"] | []}`.
- **server → page**
  - `welcome`: `{client, name, lan}`.
  - `scene`: once, on connect.
  - `status`: `{text, task, seed, id, running, home, edges, grip_rule, claims: {side: {client, name} | null}, session,
    tasks? (on connect), saved? (after a save)}`.
  - `frame`, 30 Hz:
    - `{t, b, f, score: {inside, on_bed, success}, held, grip_kind, wrists, rtf, ack, acks: {client: seq}, rec}`;
    - `hands: {side: {holding: ""|"hem"|"cover"|"duvet"|"stack", cover_points, duvet_points, grip, height, grip_force,
      press_force, grip_limit}}`, where `height` is the grasp point's height above the mattress top in m, `grip_force`
      what the held cloth pulls on the hand (N), `press_force` the hand's contact force on anything (N), and
      `grip_limit` where the grip starts to slide (N, null when nothing is held). Rows record
      `forces: {side: {grip, press}}`;
    - `steps: [{id, label, done}]` and `step`, the index of the first step not done.
  - `session` (in `status`): episodes saved today per task (`saved`, `success`, `minutes`, `success_rate`), a
    `total`, and the count of `pipeline_tests`.

The checklist (`scene.STEPS`) ticks itself from the sim. A step stays done once done, except the score steps, which
follow the live score.

- **cover_on**
  - `hold_duvet`: a hand holds the duvet alone;
  - `take_opening`: a hand holds the opening;
  - `open_mouth`: the opening is 5 cm taller than at the start;
  - `pull_along`: the cover's share has gained 0.15;
  - `covered`: the success rule holds;
  - `save`.
- **cover_off**
  - `hold_duvet`;
  - `take_closed_end`: cover points in the last 3 grid rows are held;
  - `pull_off`: the share has dropped 0.3;
  - `uncovered`;
  - `save`.

Each row records the current step (`step`).

## How it works

`sim/teleop/scene.py` holds the physics. It is `linen._side_model("cover")`: the mattress, frame, headboard and wall,
duvet 1 and its cover (the same flex cloth, contacts and frictions as the robots' scenes; since linen VERSION 23 the
cover has 9 grid points across, see docs/household-sim.md "Cover grid"). On top of it, two mocap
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

**Hand collision.** An open hand is a palm box plus a box for the straight fingers ahead of it (9 cm), and both touch
the duvet and the cover. Neither can be pressed more than 5 mm past the first cloth surface under it, open or
closed. A closed hand holds through the pinch, and its palm and fingers stop colliding: pressing while it held
pinned the cover. The finger box cost about 15-20 % speed (VERSION 23 cloth: cover_on 1.31 -> 1.11x).

**Grips are only what a hand can reach** (`scene.GRIP_RULE = "line_of_sight_v2"`). A cloth point counts when the
straight line from the palm's centre to it crosses no other cloth. The line may also start at the fingertips, when
nothing lies between the palm and them. The opening's edge always counts from the fingertips, since fingers curl
round an edge. So the duvet can be taken alone only where it is
bare, or from inside the cover; a closed hand on a covered spot takes the cover points there and the duvet points right
under them together (`stack`), so they can't slide past each other at that hand. The palm is the viewpoint because it
stays outside the cloth: an open palm touches the cloth, and it can't be pressed more than 5 mm past the first cloth
surface under it (the grasp point, 8 cm under a palm-down hand, is inside the stack whenever the palm rests on it). The
grip kind is recorded per row (`grip_kind`: hem, cover, duvet, stack). The first rule (`through_cloth_v1`, until
2026-11-03 15:50) let Shift hold the duvet through a cover that stayed free to slide, which no hand can do: those
episodes are marked in meta.json, kept on disk, and left out of the export unless `--include-old-grips`.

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
- `meta.json`: task, seed, start state, `grip_rule`, versions (teleop, linen, MuJoCo), `cloth` (linen VERSION, edges on/off, edge
  time constant and friction per cloth, grids, sizes, gap), `threads`, the limits and grip radii, start and end score,
  success and its first time, the input sources, `tags`.

```bash
sim/household/.venv/bin/python sim/teleop/replay.py --all              # re-run every episode, check it reproduces
sim/household/.venv/bin/python sim/teleop/export_lerobot.py            # LeRobot v2.1 -> sim/household/data/teleop/lerobot
```

`replay.py` reports the largest deviation of the wrists and of every cloth vertex over the whole episode, the first
row that diverges, and whether the score reproduces. It replays with the recorded thread count by default; the result
is the same with 0 threads (measured). An episode recorded on another `linen.VERSION` or MuJoCo is
flagged (`versions_changed`) and is not expected to match.

`export_lerobot.py` writes the layout tools/video_collect uses for the human pillowcase data:
`data/chunk-000/episode_NNNNNN.parquet` and `meta/info.json`, `episodes.jsonl`, `tasks.jsonl`, `episodes_stats.jsonl`.
- `action` (18): both commanded wrist poses, both grips, both grip modes.
- `observation.state` (20): both applied wrist poses, pinches, inside, on_bed, success, input source.
- `observation.cloth` (375): duvet then cover vertices.

`--task`, `--success-only` filter; episodes tagged `pipeline_test` are left out unless `--include-tests`, and episodes
under an old grip rule unless `--include-old-grips`. The full
wrist poses and timing are there so episodes can later be retargeted to the R1 / G1 / H2 arms (IK as in
sim/household/sim.py reach) and replayed on the GPU bench for augmentation.

`sim/teleop/smoke.py <task>` is a scripted player over the same WebSocket (pipeline check, tagged `pipeline_test`).

## Measured (2026-11-03, this Mac, other simulations running, load average 12-25)

| What | Result |
|---|---|
| physics with both hands and palm contacts, linen VERSION 23 (9-point cover) | 0 threads: cover_on 1.11x, cover_off 0.96x real time (496 / 613 contacts); 2 threads (the default): 1.25x / 1.09x; 4 threads: 1.29x / 1.12x. With the line-of-sight grips and the palm's surface limit: 1.31x / 1.03x (2 threads, load 28): no measurable cost. The game plays at 1.0x and falls back to slow motion when the Mac can't keep up; the page shows the speed. (VERSION 22, 5-point cover: 1.5-1.9x) |
| input latency, keyboard to the frame that shows it | median 44-45 ms (93 ms under heavier load) |
| replay | every episode so far reproduces: largest deviation 0.05 mm (the rounding of the record), same score, with 2 threads and with 0. Before actions were rounded ahead of the physics, replays diverged after 0.5 s (1e-6 m differences grew to 0.36 m) |
| palm contact while gripping | with the palm pressing while a hand held cloth, a hand holding the duvet through the cover pinned the cover too, and a pull on the opening slid at 40 N (opening moved 2-7 cm of a 38 cm pull). So a closed hand's palm does not touch the cloth |
| gamepad | tested with a synthetic standard-mapping pad (stick moves the hand, trigger grips and releases with hysteresis); not yet with a real pad |
| webcam | MediaPipe tasks-vision 0.10.14 and its hand model load in Chrome. The landmark-to-hand mapping, pinch grip and fist clutch were tested with synthetic landmarks. **Not yet tried with a real camera**: the page asks for camera permission, which the user has to grant |
| LeRobot export | parquet and meta written and read back with pyarrow (shapes, timestamps, episode index). Not loaded with the `lerobot` library (not installed here; current LeRobot reads v3.0 and converts v2.1) |

The test episodes on VERSION 23 (one per task, from `smoke.py`, tagged `pipeline_test`) are **pipeline tests, not
demonstrations**; both replay exactly. (The first two, recorded by Claude through the page with keyboard events on
VERSION 22, were deleted: they can't replay on the new cloth.)

## The cloth (linen VERSION 24, 2026-11-03)

The game uses `linen.NORDIC`, a Nordic single duvet and its cover at real sizes and weights, centred on the 1.6 x 2.0 m
bed. The robots' scenes keep `linen.S` (two 0.74 m duvets side by side); its XML is unchanged.

| | size | mass | grid | flex | contact |
|---|---|---|---|---|---|
| duvet (`duvet1`) | 1.40 x 2.00 m | 1.1 kg | 5 x 9 | radius 0.04 m, so 8 cm thick | soft: solref 0.04, solimp (0.2, 0.95, 0.04); priority 2, friction 0.35 |
| cover (`cover1`) | 1.60 x 2.10 m | 0.65 kg | 13 x 11 | radius 0.008 m, layer gap 0.07 m | friction 0.35 (bags) |
| mattress (`support`) | 1.6 x 2.0 m | | | | friction 0.4 (`Spec.support_friction`; linen.S keeps 0.9) |

The duvet scene's solver runs 20 iterations (the side model's default is 30; `--iterations` overrides it, and
meta.json records it). Why each setting:
- **Duvet contact priority.** MuJoCo takes a contact's parameters from the higher-priority side, so the duvet's softness
  never applied against the cover (priority 1) until the duvet got priority 2 and the cover's friction.
- **Cover size, duvet grid, mattress friction:** gpucloth's measured fit (sim/household/gpu_cloth/README.md,
  duvet_pull). A real cover is roomy around an 8 cm duvet, and a cotton sheet is ~0.4.

Measured with `sim/teleop/cloth_bench.py`. "Honest" is a scripted player using the game's grips:

| variant | fully-on cover after 10 s: duvet top / cover peak (flat ~0.64) | squeeze at rest | honest cover_on |
|---|---|---|---|
| stiff duvet contact (as the robots' duvet) | 0.887 / 0.947 (humped) | | stuck near 0.5 |
| v24 as first committed (cover 1.45 x 2.05, duvet 7 x 11, mattress 0.9) | 0.667 / 0.738 | 43 N | 0.41 -> 0.92 in 10 strokes |
| **now: cover 1.60 x 2.10, duvet 5 x 9, mattress 0.4, 20 iterations** | **0.604 / 0.664, still** | **18 N** | **0.40 -> 0.92 in 8 strokes** |
| same, 30 iterations | 0.604 / 0.664 | 18 N | 0.40 -> 0.91 in 18 strokes |
| same, 15 iterations | 0.604 / 0.664 | 18 N | stalls at 0.65-0.77 over 22 strokes |
| same, 10 iterations | 0.602 / 0.665 (vmax 0.5: not still) | 18 N | stalls at ~0.7 |
| coarser cover 9 x 9 (first fit) | 0.783 / 0.812 | | 0.46 -> 0.55 in 12 |

The honest player (`cloth_bench.honest`, `--hold head`):
- **Holding hand (left):** once, at the start, it presses on the covered duvet 0.25 m from its head end, 0.28 m left
  of centre. The palm goes 1 cm into the first surface under it, approaching from 0.15 m above. It grips: a stack
  (cover + duvet together, which keeps the closed end on the duvet's head), and holds it all episode.
- **Pulling hand (right), each stroke:**
  - Takes the opening's edge at 0.28 m right of centre on even strokes and 0.17 m left of it on odd ones, so the
    opening's two sides take turns.
  - Approaches from the foot side: to (0, -0.20, +0.06) m from the edge in 0.5 s, (0, -0.08, +0.01) in 0.4 s,
    (0, +0.02, 0) in 0.3 s.
  - Grips: the hem, the edge alone.
  - Pulls 0.30 m toward the foot, rising 0.04 m, in 1.2 s (min-jerk), lets go, and lifts 0.15 m.
- Both hands stay palm down, fingers toward the head.

Lifting the opening's edge in cover_off (one hand, 3 hem points) opens a mouth over the duvet's end: 2.5 cm at a
0.2 m lift, 12 cm at 0.3 m. The duvet's end rises only 2 cm (on VERSION 23 it came up 26-29 cm with the hem).

Bending stiffness (flexcomp elasticity, `elastic2d="bend"`) needs `integrator="discrete"`; every household scene
runs `implicitfast`, so the duvet has none.

**Speed.** Measured back to back with 2 threads, at load 30-100 (other simulations running):

| cloth | cover_on | cover_off | contacts |
|---|---|---|---|
| VERSION 23 (0.74 m duvet) | 1.28x | 0.90x | 430-670 |
| v24 as first committed | 0.27x | 0.24x | 1,640-2,350 |
| now, 30 iterations | 0.31-0.35x | 0.15-0.26x | 1,690-2,620 |
| **now, 20 iterations** | **0.36x** | **0.28x** | 1,670-2,610 |
| now, 15 iterations | 0.55x | 0.36x | (does not win) |

So the duvet tasks run in slow motion on this Mac (the page shows the speed). The pillow tasks run faster than real
time.

## Known limitations

- **How cover_on is won (scripted, VERSION 24).** The duvet lies on the cover's bottom layer, not on the mattress, so
  pulling the opening carries a free duvet along; it has to be held. What worked: one hand presses on the covered
  head end and grips (a stack grip: cover and duvet together), and keeps holding; the other takes the opening's edge
  from the foot side (it pinches the edge alone) and pulls it 0.3 m toward the foot, the two sides of the opening
  taking turns. 0.41 -> 0.92 in 10 strokes. Holding the duvet from inside the opening (now possible: the mouth has
  room for a palm) stalled near 0.6.
- **On VERSION 23 (0.74 m duvet, 4 cm thick) a palm could not get in through the opening, and honest grips did not
  win** (scripted: 0.49 -> 0.53). The VERSION 24 cover leaves 4.4 cm over the duvet at the mouth.
- **A held pull goes ~3 strokes, then the cover can slide back.** Measured with the whole duvet held still and the whole
  opening pulled 0.3 m a stroke: inside 0.48 -> 0.62 -> 0.72 -> 0.76, then 0.65 and 0.54, because the cover's closed
  end gets pulled past the duvet's head end. That is cloth passing through cloth under a hold that cannot give
  (penetration under a kinematic hold), not something a real duvet allows. Re-grip and shorten strokes as you near the
  end; don't haul the cover past the duvet's head.
- **The grip is a fist with a 40 N limit** (`manip.FIST_N`): pulling harder slides the cloth through the hand.
- **Slow motion.** The Nordic cloth runs at about 0.3-0.4x real time on this Mac (see "The cloth").
- **History.** On linen VERSION 21-22 (5 points across) the cover clamped the duvet's edges: it tented to 1.05 m and a
  held pull slid at 40 N. VERSION 23's 9-point cover grid fixed that (docs/household-sim.md, "Cover grid"); VERSION 24
  moved the game to the Nordic duvet. Episodes record their linen VERSION; replay flags a mismatch.
