# The simulator

`r1ai bridge --backend sim` starts a simulated robot behind the same bridge, MCP tools, viewer and AI
pilot as the real one. Two profiles (`--sim-profile`):

| Profile | What it is | Use it for |
|---|---|---|
| `r1air` (default) | Our R1 AIR as measured, in a venue (lobby + outdoor plaza), through its fisheye camera | Anything whose behaviour should carry over to the robot: driving, the pilot, vision prompts |
| `ideal` | The old perfect robot: exact kinematics, instant state, pinhole camera, 8 x 6 m room with coloured pillars | Unit tests (`SimRobot()`), `scripts/demo.py` |

```bash
uv run r1ai bridge                                   # r1air, random
uv run r1ai bridge --sim-seed 7 --sim-battery 30     # repeatable; start at 30 %
uv run r1ai bridge --sim-scene lobby                 # the lobby alone (default: venue = lobby + plaza)
uv run r1ai bridge --sim-scene my_lobby.json         # another scene (format below)
uv run r1ai bridge --sim-camera-clean                # camera without the real camera's artifacts (below)
```

`state()["pose"]` (and the MCP `look` summary) carries the simulator's true pose. `state()["odom"]` is the robot's own
estimate as the Wi-Fi backend reports it from `rt/lf/odommodestate` (~17 Hz, own frame, a few % scale error, slow yaw
drift, the odd short gap; a blocked robot's odometry stands still), so the memory map takes the same code path as on the robot.

## Behaviour (`backends/sim_r1air.py`, `R1AirProfile`)

The sim models the robot *behind the joystick*: `walk()` turns the command into remote-stick values with
the Wi-Fi backend's own `UnitreeR1WebRTC.sticks_for` (dead-zone lift, 0.25 s lead), and the simulated robot
reacts to those sticks. So a change to the bridge's calibration shows up in the sim as it would on the robot.

| What | Value | Source |
|---|---|---|
| Forward speed | 0.8 m/s at full stick (0.4 m/s at the 0.5 minimum) | docs/robot.md: 0.5 stick for 1 s walked ~0.3 m |
| Forward dead zone | stick < 0.5 doesn't walk | docs/robot.md: 0.3 didn't start, 0.5 did |
| Turn rate | 2.0 rad/s at full stick | docs/robot.md: 0.3 for 2.0 s turned 68° |
| Start-up | 0.15 s delay + 2 m/s², 6 rad/s² (≈0.25 s lost per command from standing) | 20° asked gave 11-13° before the lead; the sim gives 13° without it, 20° with it |
| Ramp-down | 2.7 m/s², 8 rad/s² | STOP early in a 2 s turn ended at -5.5° (sim: 1-10°) |
| Turn asymmetry | left x0.88, right x1.12 | a 30/-60/30 there-and-back ended at -15° (sim: -13° ± 6°) |
| Turn scatter | x N(1, 0.06) per command, ±1.5° kick, 0.8°/√s drift while walking | "turns are imprecise by about ±30%" (CLAUDE.md) |
| Forward scatter | x N(1, 0.05) clipped ±10 %, sideways drift 4 % of forward | lead's spec; a 0.3 m step lands at 0.33 ± 0.02 m |
| State stream | ~1 Hz (σ 0.15 s), 1 % chance of a 1.5-3 s gap; `connected` = packet < 2.5 s old | rt/lf/lowstate over Wi-Fi, `STATE_FRESH_S` |
| IMU | yaw = heading + slow bias drift + noise; roll/pitch sway while walking | |
| Video | 15 fps, ~150 ms latency, rendered in the background while someone watches | |
| Battery | 1 %/min standing, 2.5 %/min walking; below 5 % a walk is refused (code 3, "Battery under 5% ...", shown in the viewer); damp at 0 %. `POST /api/sim/charge` (sim only) refills it | drain rates are guesses; what the real AIR does when nearly empty is unknown, so the refusal is the sim's choice |
| Gestures | the AIR's list; 4-9 s each; `wave`/`face_wave` acknowledged only when finished, -2 after the 8 s ack timeout | webrtc.py `GESTURE_TIMEOUT`; durations guessed |
| Modes | walking only in `locomotion` (FSM 830 Loco20Dof). In another mode a walk is accepted (code 0) and ignored, as the stick stream is on the robot | docs/robot.md |
| Arms/head | `read_arm_q`/`write_arm_cmd` raise (no arm SDK on the AIR); `/api/head` answers 503 | docs/robot.md |
| Collisions | 0.25 m body; walls, furniture below 1.25 m and people stop it (`bumped`) | |

Untested guesses are marked as such above; replace them when we measure (battery, sideways, gesture timings).

## Camera (`simworld/render.py`)

Equidistant fisheye, 146° horizontal, 1280x720, 1.05 m high, 20° down (the URDF camera joint). Rendered as an
equirectangular panorama by column raycasting (exact for a world of vertical extrusions), then remapped to the
fisheye at 640x360 and upscaled. On top: glossy floor reflections (the panorama resampled at the mirrored
elevation) and downlight highlights, contact shadows, auto exposure with lag (mean-metered, keeping the
brightest 5 % below clipping), a soft highlight shoulder, vignetting, the robot's out-of-focus shoulders at the
edges, motion blur while turning, head bob and sway while walking, sensor noise.

Light is per region: the lobby 1x, the arcades 1.7x, the open plaza 3.2x with sun shadows (sun from 300°,
32° up), the sky 3.4x. So walking out through the door changes the scene brightness for the camera: the gain
goes from ~0.96 indoors to ~0.48 outside, falling gradually as the bright doorway fills the view, as a real
camera does. Facade glass is see-through and tinted blue (solar-control glass), so inside looking out shows the
real plaza. Walls are mipmapped so far facades blur instead of moiré.

Measured on an M1 Max (panorama at 0.85 of the fisheye's resolution): 66-86 ms per frame (12-15 fps)
in-process, depending on the view (the lobby with its reflections is the slowest).

### The real camera's look (`simworld/camera_fx.py`, on by default)

![real | sim before | sim after](img/sim-camera-artifacts.png)

Compared with real frames (the WebRTC session `~/.r1ai/sessions/20261030-163451`, the videohub grabs in
`tools/depth_bench/robot/run1|run2`, the lobby autowalk `autowalk-runs/20261024-171834`), the sim's frames were too
clean in five ways. `CameraFx` adds them after the sensor, so `video_frame()`, the JPEG stream and everything
that reads frames (obstacles, the 3D map, the pilot) see them. Measured after the bridge's JPEG, in still scenes:

| Artifact | Real | Sim clean | Sim now |
|---|---|---|---|
| Fine luma grain (high-pass std, flat areas) | 0.4-0.9 | 1.2-1.6 | 0.5-1.0 (the sensor's grain is 1.0 instead of 2.2) |
| Coarse colour noise (chroma std frame to frame) | 2.5-3.8 | 0.6-1.2 | 2.1-4.3 (Y/Cb/Cr noise at 1/4 resolution) |
| Blue shadows (B-G in the darker half) | +12..+14 | -13..+4 | +5..+21 |
| Violet band on the lens rim, top-left (and faint down the left edge) | every frame, ~(60, 28, 250) | none | blended in at the traced path |
| H.264 macroblocks (luma jump at 16 px boundaries / average) | 1.6 | 1.3-1.4 | 1.5-1.9 (smooth 16x16 blocks pulled halfway to their mean) |

Not added, as no real frame shows them yet: dropped or repeated frames, smearing or extra blur while moving (no
real frames recorded while walking). ~6 ms per frame on the Mac, deterministic with `--sim-seed` (its own
generator, so the sim's motion is the same with or without it). `--sim-camera-clean` (`R1AirSim(camera_clean=True)`,
`make_sim(..., camera_clean=True)`) leaves it all out, e.g. for depth and floor-plan benches.

## Scene (`simworld/scenes/venue.json` = `lobby.json` + `plaza.json`)

**Lobby** (indoors): 20 x 12 m plus a 12 m corridor: marble floor (1.2 x 0.6 m tiles), wood-panelled walls with a
stone base, a north glass facade with curtains and two open doors (x -6.2..-4.4 and 1.8..3.6 at y = 6), six
wood-clad pillars, exhibitor stands with roll-up banners and cloth-covered tables, high tables and stools,
chairs, screens, bags, bins; 11 standing people in groups and 3 walking loops.

**Plaza** (outdoors, north of the facade, 42 x 24 m), after the reference video of 2026-10-24: grey granite setts
in running rows, beige stone-clad arcade pillars with dark-blue signs, a bar and shop fronts with lit interiors
under 5 m arcades on both sides, upper floors overhanging the arcades, an office block to the north, hedges in
planters, a café terrace (white chairs, dark tables), bollards, bins; 7 standing people (a group of three at the
terrace, a pair, singles) and 3 walkers, one walking a small white dog on a leash. The dog trots ahead of its
holder; when the robot comes within 3.5 m of the holder it goes to sniff the robot and stops 0.6 m from it
(the holder waits) until it loses interest after ~12 s. It is an obstacle (0.22 m): the robot bumps and stops.

The format is plain JSON (`simworld/scene.py` documents it): `walls` (segments with an optional height band
`z`, or a `pattern` of materials repeated along a wall; `clear_glass` is see-through, `door_open` leaves a
doorway), `regions` (rectangles with a ceiling height or open sky, a floor and a light level; `default_region`
for the rest), `objects` (furniture macros: `pillar`, `stone_pillar`, `high_table`, `stool`, `chair`,
`cafe_table`, `cafe_chair`, `planter`, `bollard`, `banner`, `desk`, `screen`, `bag`, `bin`, or raw
`box`/`cylinder`), `people` (`pos` + `facing_deg`, or a walking `path`), `animals` (a `dog` with a `holder`),
`robot_start`, `sun`. Scenes can `include` others and `replace` walls by name. A reconstructed lobby can be
dropped in the same way. `/api/sim/world` returns the map: `room`, `pillars`, `door` as before, plus `walls`
(with `z`), `boxes`, `regions`, and live `people` and `animals`.

Outdoor colours (paving, stone, hedge, planter, bollard, shop glass, bar interior) can be sampled from empty
surfaces of a reference photo with `scripts/sim_outdoor_palette.py` into `~/.cache/r1ai/sim-assets/outdoor/`
(not in git); without it, built-in defaults are used. Nothing from the videos' people or dog is used.

## People

Generated full-body people who don't exist (`scripts/sim_people.py`: Gemini 2.5 Flash Image on Vertex,
~$0.039 per image; 12 indoor and 6 outdoor looks plus a dog, each front/back/side ≈ $2.20 once), keyed off a
green backdrop and cached in `~/.cache/r1ai/sim-assets/people/` (not in git). Without the cache a procedural figure is drawn (fine for tests,
much less convincing to vision models). Never put photos of real people there: the robot's frames show real
event attendees.

### People who wave

Two people wave at the robot: "waver" in the lobby (3.2 m in front of the default start) and "plaza_waver" just
outside the east facade door. When the robot is within 4 m and has them within 50° of its heading, they turn to it
and wave for 3-4 s, then not again for 15-25 s (`/api/sim/world` people[].waving). The hand alternates between two
frames at 2 Hz: the forearm 27° out from vertical and 27° in toward the head, the hand at the same height. Both frames come from one generated
raised-arm edit of the person's own photo, with the forearm and hand rotated about the elbow (found by MediaPipe),
because the image model can't be told a forearm angle reliably. Checked with MediaPipe Pose (`sim_validate.py
--waves`, and the wave-back rule from mimic/poses.py on a lite-model person crop). On the crop, from the robot's
start view (3.2 m, ~10° off centre) and straight on at 2-3 m: the forearm changes 60-70° between the frames, the
wrist-minus-elbow swing is 0.51-0.60 shoulder widths (the rule wants reversals of 0.3 or more), the wrist is
above the shoulder (0.20-0.43) and the forearm up (cos to vertical 0.50-0.69) in both frames. At 4 m the person is often too small for a pose.

## Does AI see it like the robot? (`scripts/sim_validate.py`)

Same code paths as the bridge: Jev with the pilot's own questions for "a person", Gemini auto analysis, and a
COCO person detector (MediaPipe EfficientDet-Lite2). Run 2026-10-24 on the committed visuals (about $0.02 of
API calls per run):

| Frame | Jev person visible | Jev person < 1.5 m | Jev path clear | Gemini people / nearest |
|---|---|---|---|---|
| sim, person at 0.7 m | 0.97 | 0.92 | 0.46 | 1 / 0.8 m |
| real, person at ~0.7 m ("blocked") | 0.99 | 0.95 | 0.27 | 5 / 0.5 m |
| sim, person at 1.0 m (two looks) | 0.97-0.98 | 0.82-0.84 | 0.29-0.47 | 1 / 1.5 m |
| sim, person at 1.5 m | 0.98 | 0.24 | 0.75 | 1 / 1.5 m |
| sim, person at 2 m (two looks) | 0.98 | 0.11-0.13 | 0.78-0.90 | 1 / 2.5-3.0 m |
| real, people ~1.5-3 m (pretest2) | 0.99 | 0.20 | 0.87 | 6 / 2.5 m |
| sim, person at 4 m (two looks) | 0.98 | 0.04-0.05 | 0.96-0.97 | 1 / 3.0-4.0 m |
| sim, nobody | 0.33 | 0.04 | 0.98 | 0 / - |
| real, nobody (autowalk step01) | 0.31 | 0.05 | 0.98 | 0 / - |
| sim lobby, 7 people visible, nearest 2.1 m | 0.99 | 0.14 | 0.69 | 5 / 2.5 m |
| sim lobby, 13 visible (several partly), nearest 2.6 m | 0.99 | 0.07 | 0.97 | 6 / 3.0 m |
| real lobby, ~12 people (robot_view) | 0.99 | 0.15 | 0.98 | 9 / 4.0 m |

The models vary between runs on the same image (Gemini's nearest person on the real pretest2 frame: 1.5 m in
one run, 2.5 m in the next; Jev's path clear moves by up to ~0.2), so compare patterns, not decimals.

The COCO detector is weak on these fisheye frames for real and sim alike (real: 1 of ~12 people found in
robot_view), and scores sim people lower (0.2-0.6 vs 0.45-0.8 on the real frames), so it is not a good gate.

The AI pilot (`engine jev`, goal "a person", person behind the robot's back) scanned four times, turned
to the person, walked eleven 0.4 m steps and then waited at 1.15 m (centre to centre) once Jev's
"person within 1.5 m" passed 0.5.

### Outdoors: the plaza and the dog (`sim_validate.py --outdoor`, 2026-10-24, ~$0.014)

No real robot-camera frames from the plaza exist yet; the "real" rows are phone frames from the reference video
(third person, a different camera), so they are only a loose check.

| Frame | Jev person visible | Jev person < 1.5 m | Jev path clear | Jev dog visible | Jev dog < 1 m | Gemini people / nearest |
|---|---|---|---|---|---|---|
| sim plaza, person at 1 m | 0.97 | 0.75 | 0.34 | 0.04 | 0.04 | 1 / 0.5 m |
| sim plaza, person at 2 m | 0.99 | 0.10 | 0.86 | 0.04 | 0.03 | 1 / 3.0 m |
| sim plaza, person at 4 m | 0.98 | 0.04 | 0.97 | 0.05 | 0.02 | 1 / 4.0 m |
| sim plaza, nobody | 0.14 | 0.03 | 0.98 | 0.05 | 0.04 | 0 / - |
| sim, dog at 0.7 m, holder at 2.6 m | 0.98 | 0.05 | 0.41 | 0.98 | 0.64 | 1 / 4.0 m |
| sim, dog at 2.0 m, holder at 3.7 m | 0.98 | 0.04 | 0.79 | 0.96 | 0.24 | 1 / 4.0 m |
| sim, dog alone at 0.7 m | 0.13 | 0.03 | 0.51 | 0.97 | 0.59 | 0 / - |
| real phone frame, people at ~4-8 m | 0.99 | 0.18 | 0.68 | 0.05 | 0.04 | 5 / 2.0 m |
| real phone frame, dog ~2 m from the camera | 0.96 | 0.18 | 0.83 | 0.98 | 0.17 | 1 / 1.5 m |
| real phone frame, dog ~1 m from the camera | 0.83 | 0.41 | 0.77 | 0.98 | 0.49 | 1 / 1.5 m |

What this says for the robot: the pilot's person rule ("person within 1.5 m") does not see a dog (0.03-0.05
with a dog at 0.7 m), and Gemini doesn't count it either. Only "path clear" reacts, and only around the pilot's
0.6 threshold (0.41-0.51). In a live sim run (pilot to "the glass doors", the dog 0.7 m in front) the pilot waited
once on "only 0.5 m clear", then turned and stepped around the dog; it never bumped it, but the dog was not what
stopped it. A dog check ("dog within 1 m", 0.59-0.64 at 0.7 m) would be needed to stop for dogs reliably.

Exposure through the door (`exposure_trace.tsv`): the camera gain falls from 0.96 inside to 0.48 outside,
gradually while the doorway fills the view, and has settled within ~0.2 s of crossing.

## Still unrealistic

- The world is vertical extrusions on a flat floor: no stairs, kerbs or ramps, no sloped or curved surfaces;
  overhangs only as wall bands (arcades) and table tops; chairs and stools are simple solids; nobody sits.
- People are flat billboards (no parallax across their body), with no walking animation, and side views
  may face the wrong way. They don't react to the robot except by waiting.
- Lighting is baked and simple: sun shadows fall on the ground only (not on walls or people), no shadows of
  people or the dog beyond a contact blob, reflections are an approximation, no bloom, no reflections in glass.
- Through the lobby's west and corridor windows (not the plaza facade) the outside is still a painted building.
- The dog is a billboard that slides (no walking legs); there is one dog and it never barks or jumps.
- No H.264 artefacts, no frame drops or Wi-Fi stalls in the video; the state stream has gaps, the video doesn't.
- No falls, no slipping, no pushing: a collision just stops the robot.
- Battery, sideways speed and gesture timings are guesses until measured.
