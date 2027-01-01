# Research: finding the way with one camera

Desk research and small offline tests done on 2026-12-31, while [`tools/autonomy`](../tools/autonomy/README.md) was being built. "Opened" means the page or the paper text
was read. "Not verified" means it was only seen in a search result, or it is a judgement. "Measured" means computed from film and a pose log our robot recorded itself.
Nothing in here was tested on the moving robot. Section 6 says what is in the code by now. The day's results are in [autonomy-learnings.md](autonomy-learnings.md).

## Round 1

### 0. What I measured in our own film

Source: 1,872 pictures the robot took while walking, about 7 minutes and 36 m of leg path, with the pose log of the same time.

**0.1 The picture delay is not constant.** I compared how much each picture changed with how fast the legs' pose log was turning, in 5 s windows, and took the delay that fitted best (correlation above 0.75).

| Share of 218 turning windows | Delay |
|---|---|
| 5 % | -0.1 s |
| 25 % | 0.20 s |
| 50 % | 0.30 s |
| 75 % | 0.55 s |
| 90 % | 1.43 s |
| 95 % | 1.70 s |

- 56 of 218 windows were later than 0.5 s. They come in episodes that last several seconds, at 1.2 to 1.85 s.
- Second sign, by another route: in 40 of 416 steps where the body moved, the picture hardly changed. The longest such stretch was 1.3 s.
- Limits of this: the windows overlap, so it is some eight to ten late episodes, not 56 independent ones. A constant clock difference between the two computers is included, so trust the spread more than the exact middle. The method can lock on to a neighbouring turn.
- Why nobody noticed: `look.py` on the robot sent the bytes without a time. The laptop dated the file when it arrived, and `free.py` only checked that the file was younger than 1.5 s, so a late picture looked fresh. Both are changed since: the robot stamps every picture.
- What it costs: `flow.mjs` put every picture where the body was 270 ms earlier. At 45 degrees a second, a picture that is 1.3 s late lands about 45 degrees wrong on the map. At 0.4 m/s it lands 0.4 m wrong.
- Cause not known: it can be the Wi-Fi, the ssh pipe or the robot's own video service. A time stamp on the robot can tell which.

**0.2 The body's tilt differs a lot from place to place, and the code used a fixed number.**

- Tilt in the pose log: 5 % 1.0, 25 % 2.5, middle 4.4, 75 % 6.3, 95 % 8.7 degrees.
- `free.py --serve` calls `look(im)` with the default lean of 5, and `floorAt` in `sight.mjs` uses 3. `slam.py` uses the real lean, and since then `ground.py` does too.
- `tip()` in `body.py` gives the total tilt without direction, so leaning to the side is read as leaning forwards. The pose lines now carry both directions.
- Effect on a floor distance when the code assumes 5 degrees (computed, camera height 1.115 m):

| Real lean | "1 m" is really | "2 m" is really | "3 m" is really |
|---|---|---|---|
| 1 | 1.15 | 2.38 | 3.79 |
| 3 | 1.07 | 2.18 | 3.35 |
| 5 | 1.00 | 2.00 | 3.00 |
| 8 | 0.90 | 1.77 | 2.58 |

So a lean of 2 to 3 degrees less than assumed is enough to give "12 % short" at 2 m. I have not shown that this is the cause.
Later the same day the real tilt gave no clear gain on 5 walks, and a calibration found the lens, the camera tilt and the leg distance right ([learnings](autonomy-learnings.md#calibration)).

**0.3 The tilt can also be read from the picture.** On 12 different standing pictures I fitted the floor plane in the output of the metric model we already have (formula in 1.3). Six had a clear floor (more than 60 % of the points agreed). In those six the tilt from the picture rose with the tilt felt by the body, with a constant offset of 5.1 degrees and a spread of 2.0 degrees. Two of the other six gave nonsense (58 and 62 degrees), so the floor share must be checked. The offset may be the model's own error, or the camera mount. Only a tape settles it.

**0.4 The metric model's metres are not metres.** In the same six pictures it put the camera 2.57 m above the floor (spread 0.26) instead of 1.115 m. The numbers are useful only after scaling by the floor, and the scale moves about 10 % from picture to picture.

**0.5 What did not work.** I tried to fit camera tilt and height from tracked floor points against leg distance. Only 18 pairs were usable and the answer ran to the edge of the search range. I read nothing out of it. The late pictures are the likely reason, so stamping comes first.

### 1. Distance I can trust

**1.1 A floor spot, with the real tilt.** This needs no model and no milliseconds.

    pixel (u,v):  x = u-640, y = v-360, r = hypot(x,y), t = r/502.3           (equidistant lens)
    ray in camera:  c = ( sin t * x/r , sin t * y/r , cos t )                 right, down, forward
    ray in body:    b = tilt c down by the mount angle (17.16 + beta)
    ray, level:     w = Rpitch * Rroll * b      pitch and roll with sign, from the IMU quaternion, yaw left out,
                                                 taken at the picture's own time stamp
    floor spot:     only if w points down:  P = hc * w / (-w_up)
    camera height:  hc = height of the pelvis above the lowest sole corner (feet.py corners() already has it)
                         + the camera's place above the pelvis, tilted the same way

`beta` and the camera's place come from a tape: five marks at 1.0, 1.5, 2.0, 2.5 and 3.0 m, six standing poses, least squares over beta and hc.

**1.2 An honest error bar for it.**

    sigma_r^2 = ((r^2 + h^2)/h)^2 * (sigma_tilt^2 + (sigma_px/502)^2)  +  (r/h * sigma_h)^2  +  (v * sigma_t)^2

| Distance | 1 degree of tilt | A pointing error of 50 px |
|---|---|---|
| 1 m | 0.04 m | 0.20 m |
| 2 m | 0.08 m | 0.47 m |
| 3 m | 0.16 m | 0.92 m |

The mind points 50 to 240 px wrong. It can give a direction, never a distance. Take the direction from the mind and the distance from the map, the floor edge or the crossing of two directions (the `Goal` class already does the last one).

To make the bar honest: collect at least 40 cases of |said - true| / sigma, take the value that 90 % stay under, and multiply every sigma by it. Truth is free: a floor spot said to be 2.4 m away must be 1.6 m away after the legs have walked 0.8 m. Tape is better for the first ten.

**1.3 Scale and tilt from any true-depth model, per picture.** For a flat (pinhole) view with X = (u-cx)/f and Y = (v-cy)/f, the floor is a plane in 1/depth:

    fit on floor pixels:   1/z_model = c0*X + c1*Y + c2          (RANSAC, then least squares)
    floor normal           n = c/|c|
    camera height          1/|c|   in the model's metres
    scale                  k = hc * |c| ,   z_metres = k * z_model
    tilt of the view       atan2(c2, c1) ,  sideways tilt  atan2(c0, hypot(c1,c2))

- `free.py` already fits this plane with the second model (`c2`) but uses only one of the three numbers.
- The first model (relative, sharper) has an unknown offset, so its tilt cannot be read. It needs the real lean put in: `look(im, lean=real)`.
- Accept a picture only when the floor share is above 0.6 and the tilt is within 4 degrees of the IMU. Otherwise keep the last scale and widen the bar.

**1.4 Filter for the scale.** One number, in logarithm: x = ln k. Each picture: P += 0.02^2; R = (0.10 / floor share)^2; K = P/(P+R); skip when |ln k_new - x| > 3*sqrt(P+R); x += K*(ln k_new - x); P *= (1-K). The bar on every distance from the depth model is then r*sqrt(P + 0.05^2). The 0.05 is a start value to be replaced by 1.2.

**1.5 Parallax from walking (motion stereo).** Two pictures at least 0.15 m apart, points followed with Lucas-Kanade as in `evals/measure_eyes.py`, rays made level as in 1.1, baseline t from the legs, rotation from the gyro between the two time stamps:

    range from the first place:   s0 = |t x d1| / |d0 x d1|
    error:                        sigma = s0^2 * sigma_angle / (b * sin(angle between walking direction and point))

| b = 0.3 m, 1 px | 5 degrees off straight ahead | 20 degrees | 40 degrees |
|---|---|---|---|
| point at 1.5 m | 0.17 m | 0.04 m | 0.02 m |
| point at 2 m | 0.31 m | 0.08 m | 0.04 m |
| point at 3 m | 0.69 m | 0.17 m | 0.09 m |

It is good exactly where I touched things, at my sides, and useless straight ahead. It also works on edges of furniture, which the floor formula cannot do. One degree of wrong rotation is 9 px, so it fails with badly timed pictures. Do 0.1 first.

**1.6 Joining them.** Weight each estimate by 1/sigma^2. When two disagree by more than 2.5 sigma, do not average: use the nearer one for not bumping, and look again.

**1.7 Depth models, checked today**

| Model | Metric | Takes the lens | Licence of weights | Speed I could find | Verdict |
|---|---|---|---|---|---|
| Depth Anything V2 Small, Core ML (Apple) | no | no | Apache-2.0 | 24.6 ms on M3 Max, 32.8 ms on M1 Max, Neural Engine ([opened](https://huggingface.co/apple/coreml-depth-anything-v2-small)) | Same model as now, moved off the GPU. Best speed gain for little work. |
| Depth Anything 3 Small / Base | no | no | Apache-2.0 | 46 / 93 ms on MPS, chip not named ([opened](https://pypi.org/project/awesome-depth-anything-3/)); Small 65.7 pictures/s on M4 Max GPU ([opened](https://huggingface.co/mlboydaisuke/Depth-Anything-3-CoreAI)) | Next to compare on our film. |
| DA3METRIC-LARGE | yes, metres = focal * output / 300 | focal only | Apache-2.0 ([opened](https://github.com/ByteDance-Seed/Depth-Anything-3)) | DA3-Large 265 ms on MPS (same benchmark page; it does not say it is the metric version) | Too slow while walking. Good as a judge for replayed film. |
| MoGe-2 (S, B, L) | yes | optional field of view | CC BY-NC-SA 4.0 ([opened](https://github.com/microsoft/MoGe)) | 60 ms for ViT-L on A100 or RTX 3090 | Gives floor normals. Not for commercial use. |
| MoGe-3 (August 2026) | yes | same | CC BY-NC-SA 4.0 | The readme says macOS is not supported | Out. |
| X-Lens (July 2026), 38.7M parameters | yes | yes, real fisheye | CC BY-NC 4.0, download asks for consent ([opened](https://huggingface.co/henryzhou998/X-Lens), [code](https://github.com/zhouhengamerica/XLens)) | 41 pictures/s, on an H100 (paper text, [2607.12993](https://arxiv.org/abs/2607.12993)) | The best match on paper: small, metric, fisheye. No Apple number. Try offline on film. |
| Depth Any Camera / UniDAC | yes | yes, fisheye | MIT for the code ([opened](https://github.com/yuliangguo/depth_any_camera)) | none given | Indoor weights exist. Backup for X-Lens. |
| MapAnything | yes | lens, poses and depth as input | Apache-2.0 version exists ([opened](https://github.com/facebookresearch/map-anything)) | not found | Takes our leg poses. For maps from film, not live. |
| UniDepth, UniK3D, Metric3D, Depth Pro | yes | some | repositories exist; licences partly non-standard | Depth Pro Core ML 4.8 s per picture (not verified) | Older or slower. Skipped. |

No depth model fixes 0.1 or 0.2. Do those first, then compare models.

**1.8 Other sensors on the R1 Air.** The maker's table lists a monocular camera for the Air and a binocular one for R1 and EDU, plus joint encoders and four microphones. It lists no lidar, no foot force and no range sensor for any of them ([opened](https://www.unitree.com/R1)). Not listed is not proof of absence. Worth a look on our side: whether the motor messages carry estimated torque, which would make a touch at the arm or foot measurable (not verified).

### 2. Walking without stopping

**2.1 The closest work to ours: RAC-Nav, 17.12.2026.** A slow language model gives waypoints and a 10 Hz guard checks every path. Opened: [paper](https://arxiv.org/abs/2612.28726), code [SII-ESILab/RAC-Nav](https://github.com/SII-ESILab/RAC-Nav), MIT licence.

- In simulation with people, arriving without the robot causing a contact rose from 6.3 % when it stops to think, to 32.8 % with buffered waypoints plus the guard.
- Their guard measures distance with a depth camera. We do not have one, so their numbers do not carry over. The structure does.
- What to take:
  - Up to 3 waypoints in room coordinates. Ask the mind again when the time left on the path is under (the 90th percentile of its thinking time + 1.0 s).
  - Order of choices on every tick: keep the path, another path, a simple arc, stand still.
  - After a stop, start again only when the way has opened by 0.2 m. That stops the flicker between go and stop.
  - A number that goes up at every stop. Older walk commands with a lower number are thrown away.

**2.2 A local planner that fits this body: arcs, not TEB or MPPI.** TEB and MPPI shape the speed finely. This body has only stand still, about 0.4 and about 0.55 m/s, so there is little to shape. Try 11 turning speeds times 2 walking speeds on the map, each as a curve of 1.5 s plus the stop.

    1. Where will I be when the command starts to act?   tau = 0.18 s
         a' = a + w*tau ;   x' = x + v*tau*cos(a + w*tau/2) ;   y' = y + v*tau*sin(a + w*tau/2)
    2. Walk each arc from (x', y', a'), then add the run-on of 0.25 m.
    3. Drop an arc if any point is nearer to a thing than  margin = 0.24 + 2*sigma_side
    4. Cost = distance left to the path + 0.3*(1/room at my side) + 0.2*change of side + 0.2*change of turning speed
    5. No arc left: stand still. Ask for a new path.

    sigma_side^2 = 0.03^2 (sway) + 0.025^2 (half a map square) + (0.10*side distance)^2 (scale) + (range * turning speed * sigma_t)^2

- With well-timed pictures sigma_side is about 0.05, so the margin is 0.34 m. With today's delay spread it is about 0.09, so 0.42 m. That agrees with touching things at 0.25 m. The sway and scale numbers are my estimates.
- A 64 cm door leaves 32 cm on each side, less than 0.34. Doors need their own rule: line up first, middle within 3 cm, walk straight, no steering.
- Distance to stop at 0.4 m/s: 0.52 m with a 0.3 s old picture, 0.92 m with a 1.3 s old one. The rule "older than 0.5 s means stop" follows from that.
- `flow` in `body.py` steers on the pose of now. Step 1 is the missing part.

**2.3 Vision-only walking models**

| Model | Weights | Fits us? |
|---|---|---|
| ViNT, NoMaD | MIT code, last change September 2024 ([repo](https://github.com/robodhruv/visualnav-transformer)) | Follows a chain of remembered pictures. Possible later for "same way as yesterday". |
| OmniVLA-edge | [weights](https://huggingface.co/NHirose/omnivla-edge) and [code](https://github.com/NHirose/OmniVLA), MIT | Takes words, a picture or a position as goal. The newest realistic try. No speed or size published. |
| NaVILA | Apache-2.0 ([repo](https://github.com/AnjieCheng/NaVILA)) | Words to short moves. Our hosted mind already does this part. |
| X-NavDP, NavDP | [repo](https://github.com/Sage-PhysicalAI/NavDP), no licence shown by GitHub, NavDP weights behind a form | RAC-Nav runs them as RGB-D planners. Out without a depth camera. |
| CityWalker | Apache-2.0 ([repo](https://github.com/ai4ce/CityWalker)) | Streets, not a home. |

None of them says how sure it is or how much room it leaves. They do not solve touching things, so they are not the first thing to try.

### 3. Among people

**3.1 What is measured**

- A humanoid (Pepper) passing at 0.35 m/s, 32 people: comfort rose from 4.12 of 7 at 50 cm to 6.65 at 110 cm. From about 90 cm there was no clear further gain. Being overtaken was less comfortable than being passed (4.55 against 5.51, with a wheeled vehicle). Faster was generally less comfortable. [Opened](https://www.frontiersin.org/articles/10.3389/frobt.2022.915972). It refers to earlier work where passing behind someone's back was worse than in front or at the side.
- Coming up to people sitting together: preferred stop about 1.0 to 1.4 m from the person. From in front, or about 35 degrees off, was rated highest; from 70 degrees at the side lowest. The authors do not claim a firm preference for a side. [Opened](https://mdpi.com/2078-2489/11/3/147).
- RAC-Nav keeps 0.85 m between centres and never closes in by itself inside 0.75 m.

**3.2 Rules for a gathering** (the numbers from above, the combination is my judgement)

1. Pass people with 0.9 m or more between middles. Less room than that: stand still and let them pass.
2. Stop 1.2 m from a person or group. Come from where they can see me, at most 35 degrees off their front.
3. Never walk between two people who face each other, never overtake, never pass close behind a back.
4. Always 0.4 m/s, never big steps near people.
5. Stand still when someone is within 1.0 m in front of me, or when three or more people are within 2 m. Go again when there is 0.2 m more room than when I stopped.
6. Say or show where I am going before the first step, then wait about a second.
7. Picture older than 0.5 s: stand still.
8. `body.py` says itself that it is only to be used with nobody within arm's reach and someone in the room with the remote. That holds at a gathering as well.

**3.3 Following people from the wide camera**

- Keep what we have: Apple's person and face finder already runs on every picture. No new model is needed.
- Distance: the feet on the floor with 1.1 when they are in view. `find.swift` asks for upper bodies only, so feet are never in the box; turning that off gives the box down to the floor. When the feet are hidden, use face height 0.16 m as now, with a bar of about 15 %.
- One constant-speed Kalman filter per person in room coordinates. RAC-Nav's settings: speed noise 2.0 m/s^2, keep a lost person for 1.0 s, let the circle around them grow up to 0.5 m meanwhile. Walk only where the arc stays 0.85 m from every person's predicted place for the next 3.5 s.
- At 5 pictures a second a person at 1.2 m/s moves 0.24 m between pictures. That is enough to tell a dozen people apart when they stand, and not when they walk through each other. Then rule 5 applies.

**3.4 What guests like and dislike.** I found measured results for distance, direction and speed only. I found nothing I would trust about robots at private parties. Open for round 2.

### 4. Glass

- **L+GNet**, March 2026, plain colour pictures. Code Apache-2.0, weights on Google Drive, needs access to the DINOv3 weights ([opened](https://github.com/ojalar/lgnet)). Speed on an RTX 3090 at half precision: 21.2 pictures/s with the small backbone, 18.5 base, 14.2 large ([paper text](https://arxiv.org/abs/2603.03718)). No Apple number. I expect it to be slower than 5 pictures/s on the Mac, not verified. Use it on recorded film first.
- GlassFormer (radar and depth, September 2026) and the 2025 drone work (sensor fusion) need sensors we do not have.
- **Better today:** glass in a home does not move. Ask the mind about glass in the background while walking (`flow.mjs` does), put each answer on the map at the picture's own time and place, and keep it between trips. Then the 0.7 s is paid once per window. This needs the map to survive between trips, which it does not do yet.
- Keep the present rule that no clear answer counts as glass.

### 5. World models and harness, with hours of data

- **Own dynamics from logs: useful now.** Per direction: speed' = (gain * stick(t - delay) - speed) / T, with a dead zone below half stick. Four numbers each for walking and turning, fitted on the pose log. Put them into `flow.sim.mjs`, together with the measured delay spread from 0.1. The simulator used a constant 0.27 s and could not show the worst problem; it now has late bursts.
- **Replay with hindsight: the best use of recorded film.** Where I stood and what I touched later is the truth for what I said earlier. For every picture: the distance said to each floor spot, against the legs' distance when I got there. That gives one number per change without moving the robot.
- **Two clocks: right shape, already begun** in `flow.mjs`. Add from RAC-Nav the 90th percentile rule, the stop counter and the order of choices.
- **Learned world models that imagine video:** nothing I saw today is worth trying with hours of data. Judgement, not a search result. Open for round 2.

### 6. What is in the code now

| Section | What | Where |
|---|---|---|
| 0.1 | Time stamp on the robot, stand still when the picture is older than 0.5 s | `look.py`, `find.swift`, `flow.mjs` |
| 1.1 | Real tilt, forwards and sideways, from the moment of the picture | pose lines in `body.py`, `ground.py` |
| 9.1 | Half precision, 512x288 | `ground.py` |
| 9.3 | Broken-picture check | `torn()` in `eyes/picture.py` |
| 1.8 | A touch at the side, felt from the swing of the body and not from the motors | `body.py`, `flow.mjs` |
| 9.5 | Steps 1 to 4, 6 and 8, and a memory over time that differs from step 9 | `ground.py`, `map.mjs` |
| 3.3 | One track for each person in room coordinates, with simpler numbers than RAC-Nav's | `guests.mjs` |
| 11.3 | Only the simplest part: remember where I walked and go back along it | `trail.mjs` |

Not in the code: the error bar (1.2), the scale filter (1.4), parallax (1.5), arcs with a margin (2.2), place recognition (11), a softer lie-down (10.2), and every model that would need a download.

### 7. Order of tests

| # | Test | Time | Passes when |
|---|---|---|---|
| 1 | Time stamp on the robot, drop pictures older than 0.5 s | 30 min | delay known for every picture; no picture older than 0.5 s used |
| 2 | Real tilt with sign in every distance (1.1), then tape | 45 min | middle error under 5 % at 1 to 3 m, 90 % inside the bar |
| 3 | Arcs with delay and margin (2.2), first in `flow.sim.mjs` with the real delay spread | 60 min | 0 touches in 200 trips, standing time under 20 % |
| 4 | People rules and one filter per person | 45 min | with two helpers walking past: never under 0.85 m by its own motion |
| 5 | Parallax at the sides (1.5) | 60 min | side distance within 5 cm of tape at 0.3 to 1 m |

### 8. Open for round 2

- Cause of the late pictures.
- X-Lens and DA3 Small against the present model on our film: needs downloads, so a decision first.
- Speed of L+GNet on Apple silicon.
- What people like in a robot at a gathering.
- Learned world models, checked properly.
- Whether motor torque can feel a touch.
- GitHub search hit its hourly limit during the glass question, so that list may be incomplete.

## Round 2

Tests marked "own test" ran offline on film recorded earlier. The laptop was busy with other work (load above 20), so the times are rough and should be measured again.

### 9. Floor by segmentation

**9.1 No new model is needed to get near 50 ms.** Own test with the model already in use (UPerNet ConvNeXt-T), on the laptop's GPU, floor classes 3 and 28:

| Picture size | Full precision | Half precision | Floor pixels the same as full precision |
|---|---|---|---|
| 640x360 | 263 ms | 124 ms in one run, 1,826 ms in another, so not known | 99.99 % |
| 512x288 | 196 ms | 49 and 70 ms | 99.99 % |
| 384x224 | 138 ms | 64 and 35 ms | 99.99 % |

`ground.py` now uses half precision and 512x288.

**9.2 The floor edge is steady.** Own test: 14 still scenes with 4 pictures each, distance to the end of the floor in a 0.48 m wide strip, in several directions.

- Between pictures of one still scene the middle difference is 0.00 m and 90 % are within 0.15 m. 4 % of directions differ by more than 0.3 m.
- 512x288 is more than 0.3 m longer than 640x360 in 1 % of directions, 384x224 in 2 %.
- 384x224 starts to lose thin legs. At a stool it said 1.65 to 1.75 m where 640x360 said 1.40 to 1.45 m. That is why I suggest 512.
- This measures steadiness. Nobody has held a tape against these distances yet.
- The two worst scenes had a cause that can be seen: a broken picture (9.3) and a shiny patch on the floor in a doorway, which gave 0.8 m in one picture and 3.1 m in the next three.

**9.3 About 1.5 % of the pictures in the film are broken, and the first check caught none of them.** In 1,264 pictures spread over the film, 20 had a sharp brightness step. I looked at all 20, and 19 were broken: from some row down, the picture is black or has the wrong colours. The first check looked for green areas and found 0. The step always comes after a multiple of 16 rows. A check that finds them:

```python
r = im[:, ::4].astype(np.float32).mean(1); j = np.abs(np.diff(r, axis=0)).max(1)
e = j - np.array([np.median(j[max(0, i-6):i+7]) for i in range(len(j))])
broken = e[15::16].max() > 16
```

At a limit of 16 this marks 1.7 % of the pictures. The same step at the other rows appears in 0.3 %, and there are 15 times as many of those, so false alarms should be rare. In the one still scene with a broken picture the free distance fell from about 1.85 to 1.15 m. Bright breaks could also make it longer. Whether the live picture has the same fault as the film was not checked. The check above is in `eyes/picture.py` now.

**9.4 Models with a licence for company use**

| Model | Licence | Speed stated by the source | Remark |
|---|---|---|---|
| [Apple Core ML DETR-ResNet50](https://huggingface.co/apple/coreml-detr-semantic-segmentation) | Apache-2.0 | 29 ms on M3 Max, 43 ms on M1 Max, 448 px | Ready-made, 86 MB. Has floor, rug, door, mirror, window and person. Squeeze the wide picture, don't crop it |
| [EfficientViT-Seg](https://github.com/mit-han-lab/efficientvit), [weights](https://huggingface.co/han-cai/efficientvit-seg) | Apache-2.0 | B1 4.0 ms and L1 7.2 ms on Jetson Orin, ADE20K 512 px, 42.8 and 49.2 mIoU | No Apple figure. Needs their code and a conversion |
| EoMT large | MIT | not checked | 316M parameters, too big |
| NVIDIA SegFormer | "other" | not checked | Licence text not opened. Leave it alone |

Both of the first two need a download, so somebody has to decide that. Terms of the ADE20K pictures themselves: not verified.

**9.5 Recipe**

1. Floor = classes 3 and 28. Send in the whole wide picture.
2. Turn each pixel into metres with the lens formula, eye height 1.115 m and the real tilt.
3. In each direction only the nearest edge counts. What was not seen is not free.
4. Table tops and counters hang over their feet. Range = (1.115 - height of the top) / tan(angle down).
5. The tilt must belong to the moment the picture was taken. A default should never be used while walking. One degree wrong is about 4 % at 2 m.
6. If less than half of the nearest visible strip (0.65 to 0.8 m) is floor, say 0. This is what stops the sofa error.
7. Thin legs: a 3 cm leg at 2 m is about 4 pixels wide at 640 and will be lost. When a chair or table is in sight, treat the whole area under it as taken.
8. Glass, mirror and door classes (8, 14, 27, 58, 147) end the direction. Floor seen through them is not reachable floor.
9. Memory over time: keep a grid in room coordinates and add each picture at the pose it was taken from. Something blocked within 1 m counts at once. Further away it needs 2 of 3 pictures, and clearing needs 2 of the last 3. Leave out pictures that are older than 0.5 s, broken, or taken in a fast turn.

Let the depth model only shorten the distance. If the two disagree by more than 0.5 m within 1.5 m, stop and look again. Dark things and reflections mostly give "not floor", which costs a stop and no bump. The limits in steps 6 to 9 are my judgement and need trying in `flow.sim.mjs`.

**9.6 `measure_eyes.py`** fits one constant picture delay. The delay in film stamped on arrival is not constant, so its answer means nothing there. Use film with stamps from the robot.

### 10. Lying down and getting up

**10.1 Where the 4.7 s go.** Read from Unitree's own trajectory (rows 175 to 485, 50 per second):

| Time | What happens | Pelvis height |
|---|---|---|
| 0 to 1.2 s | Goes down into a crouch, up to 0.77 m/s | 0.74 to 0.30 m |
| 1.2 to 3.6 s | Almost still. No joint is faster than 1.6 rad/s | 0.30 to 0.18 m |
| 3.6 to 4.1 s | Sits back | 0.18 to 0.12 m |
| 4.1 to 4.6 s | Falls back: the trunk goes from 64 to 17 degrees at up to 113 degrees/s | 0.12 to 0.10 m |

A point 0.40 m above the pelvis then comes down at about 0.5 m/s. The file reaches "on its back" at the same time as the robot did, so the 4.3 g bump is most likely this last fall back. The angle at which the peak comes will show it.

**10.2 Proposed change**

1. Stretch the fall back from 0.5 to 1.0 s. Half the speed is a quarter of the energy.
2. Play the slow part (1.2 to 3.6 s) twice as fast. That saves 1.2 s, so the whole is about 4 s and softer.
3. Lower the stiffness and raise the damping in the hips and arms from about 0.15 s before contact. [Learn Weightlessness](https://arxiv.org/abs/2604.21351) does this on a G1: chosen joints go soft at contact and the surface carries the body.
4. Let the parts land in order: seat, lower back, shoulders. [Ukemi-SafeFall](https://arxiv.org/abs/2612.08058) trains a small robot to roll like that and scores it by peak force.

Unitree's network follows the trajectory, and nobody knows how it behaves at another speed. Try it in simulation first, with peak g as the score, if the simulator can run Unitree's own network and start from standing. A home-made file without a trained network is fine lying down, but it has no balance in the crouch. While other files are in the slot, the normal lie-down must not be used ([floor_motions](../tools/floor_motions/README.md)). None of this belongs in a room with guests.

**10.3 What others have**

| Work | Result | For us |
|---|---|---|
| [HumanUP](https://arxiv.org/abs/2502.12152) | G1 up in about 6 s, against 11 s for Unitree's own controller. 78 % success. Trained on one RTX 4090 or L40S | Code Apache-2.0, for G1 |
| [HoST](https://github.com/OpenRobotLab/HoST) | G1, H1 and Mini Pi stand up from several positions | MIT, no R1, no trained files linked |
| [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) | Unitree's own training code, Apache-2.0 | Has R1 for walking. Following a motion is listed for G1 only |

I found no released get-up or lie-down for the R1. Days: a retimed lie-down. A week or more, with a rented GPU: a trained get-up. Getting up in 1.0 s is already far quicker than any of these, so leave it. One thing to check: the same Unitree file has a getting-up part of about 4 s (rows 665 to 875), so 1.0 s may be only a part of it, or another file.

### 11. Many rooms

**11.1 Own test of place recognition**, with models already on the laptop. 91 pictures from 6 minutes of film, late stretches left out. The question was whether a picture finds one from the same place taken at least 45 s earlier. Same place = within 1.0 m and 30 degrees (23 cases, a blind guess is right 19 % of the time).

| Picture fingerprint | First guess right | In the best five | First guess off by (90 %) |
|---|---|---|---|
| Small grey picture | 57 % | 96 % | 5.8 m |
| Floor model's own features | 74 % | 87 % | 4.0 m |
| Depth model's own features, averaged | 65 % | 74 % | 3.6 m |
| Depth model's own features, VLAD with 32 groups | 78 % | 100 % | 1.7 m |

It is a small test in a few rooms, and leg drift is part of the error. The first guess alone is too weak to act on. The best five together with a second check is good enough to build on. VLAD here means: group the patch features into 32 kinds and add up the differences per kind.

**11.2 What others do**

- [Teach and repeat](https://github.com/QVPR/teach-repeat) (BSD-2-Clause) needs one camera and step counting only. It records a walk, then matches pictures along it and corrects the next goal. It is the closest to our case. Copy the idea, since the code is for ROS.
- [FFI-VTR](https://arxiv.org/abs/2510.09089) keeps pictures with the movement between them and no exact map of the whole house.
- [TANGO](https://arxiv.org/abs/2509.08699) ([code](https://github.com/podgorki/TANGO)) links places by the things in them and uses floor segmentation for the local path, at 5 Hz.
- [MegaLoc](https://github.com/gmberton/MegaLoc) (MIT) is a model made for place recognition. Try it if 11.1 is not enough. It is a download.

**11.3 One afternoon with one recorded walk**

1. Walk the robot through every room by remote, slowly, both ways through each door. Save pictures with their own time stamp, and the leg pose.
2. Make a place every 0.5 m or 25 degrees: picture, VLAD fingerprint, free width, glass in sight, pose.
3. Link each place to the next with the leg movement between them. Link places that match across time only when three in a row agree.
4. Let the language model name the places once, afterwards: kitchen, hall, sofa.
5. The fast follower is today's flow. Its goal is the place 1 to 1.5 m ahead. The floor check always wins over the map.
6. While walking, compare only with the 5 to 10 nearest places. Correct the pose when three pictures in a row agree.
7. After being switched off: stand still, turn in 6 steps of 60 degrees, compare each look with all places, and accept a place only if several looks point to the same area. If not, ask "which room am I in?".
8. The slow planner picks a place by name and gets the shortest path over the links. It is asked again only at arrival, when blocked twice, or when somebody speaks.

Passes when: from a random start in the recorded area it names the right room in 9 of 10 tries, and then walks through two doors without help.

### 12. At a gathering

Studies I opened. Most are small, and several are not from gatherings.

| Finding | Source |
|---|---|
| Groups interacted more than people alone, and newly formed groups more than those who came together. 346 people observed at a café. So stand where people gather | [Frontiers 2021](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2021.730399/full) |
| At a wedding with almost 200 guests a small robot got 4 of 5 for likeable and safe, and lower marks for human-like and intelligent. About a quarter answered | [Wedding study](https://isr.tecnico.ulisboa.pt/wp-content/uploads/2017/05/Wedding_Robotics__A_case_study-1.pdf) |
| Mistakes are entertaining at first. Of 43 robot errors in front of 49 people, 60 % drew a smile and 44 % drew help. Where errors came one after another, people lost interest in 46 % of the encounters, though many also stepped in to help (69 %, from about 13 encounters) | [Field study 2026](https://arxiv.org/html/2602.05010v1) |
| Long answers are the main fault. 21 of 25 people disliked the ordinary language model as wordy and too eager to help. Human small talk was rated 1.2 on a scale to 5 for wordiness, the models 4.5 | [Small talk study](https://arxiv.org/abs/2412.18023) |
| In a group, an average delay of 1.35 s already felt "sluggish" and "broke the rhythm" (30 people). Eyes, head and words pointing at the same person made it clear whose turn it was | [Group conversation](https://arxiv.org/abs/2503.15496) |
| One to one, people accepted up to 4 s and were less satisfied at 8 s. 94 people, watching videos | CHI 2020 late-breaking work, [doi 10.1145/3334480.3382792](https://doi.org/10.1145/3334480.3382792), read as PDF |
| A "hm" with a gesture while thinking was preferred over progress bars or nothing. 24 people, virtual figures | [Fillers](https://arxiv.org/abs/2508.11781) |
| Faster turn-taking with fewer interruptions was preferred. 39 people | [Turn-taking](https://arxiv.org/abs/2501.08946) |
| Looking at whoever speaks, with short glances away and nods, was judged more attentive in 55 of 60 clips. 21 judges | [Attentive listener](https://www.frontiersin.org/articles/10.3389/frobt.2021.555913) |
| What makes people want to talk again is that it was interesting, then that it felt natural. 68 people | [Re-engagement](https://arxiv.org/abs/2503.16449) |
| Regular users disliked repetition (29 % wished for less), and one asked for a way to make it shut up. 21 people | [Robo-Barista](https://arxiv.org/abs/2309.02942) |

Rules I would use. The first five follow from the studies, the rest are my judgement.

1. One sentence of at most about 15 words, then silence or one question. Never offer help twice.
2. Turn the whole body towards the speaker before answering. The joint list has no neck.
3. If the answer takes more than a second, say "hm" and make a small arm movement at once.
4. Never tell the same joke or greeting twice to the same group. Keep a list of what was said.
5. After a mistake, one light remark. After the second of the same kind, stop doing that thing for the evening.
6. Greet a group once, from about 1.5 m, and wait for an answer. No answer means stay silent and move on.
7. Speak only when somebody looks at it, says its name or has just spoken to it. Stay silent during speeches, toasts, music and talk between guests.
8. Leave after two silent pauses or when people turn to each other: one short line, turn, go. I opened no study on how a robot should leave.
9. "Quiet" and "stop" from anybody work at once.

### 13. Order of tests, round 2

| # | Test | Time | Passes when |
|---|---|---|---|
| 1 | Broken-picture check, half precision, 512x288 in `ground.py` | 20 min | under 80 ms for the floor model, and the 19 broken pictures refused |
| 2 | Tape against the floor edge at 0.8, 1.5 and 2.5 m, with sofa, table and chair | 30 min | within 10 cm up to 1.5 m, and 0 when the sofa is right in front |
| 3 | Memory over time (9.5, step 9), first in simulation | 60 min | no single picture changes the free distance by more than 0.3 m |
| 4 | Short answers, "hm", turn to the speaker | 30 min | first sound within 1 s, answers of at most 15 words |
| 5 | Places from one recorded walk | an afternoon | right room in 9 of 10 |
| 6 | Softer lie-down in simulation | a day | half the peak g, not slower than 4.7 s |

### 14. Not done

- Tape measurements, and a look at whether live pictures break the way the film does (9.3).
- The Core ML model and EfficientViT were not downloaded or tried.
- No study on leaving a conversation, and none on a walking robot at a private party.
- From round 1: cause of the late pictures, learned world models, touch from motor torque.
