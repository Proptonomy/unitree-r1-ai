# unitree-r1-ai

Drive a **Unitree R1** humanoid from a laptop over Wi-Fi, and let **Claude Code or Codex** see through its head camera and walk it around.

Our robot is an **R1 AIR** (firmware v1.4.2). It has no developer computer and no SDK access, so everything runs on the laptop and talks to the robot over Wi-Fi the same way the Unitree phone app does. Robot details and what we measured: [docs/robot.md](docs/robot.md).

```
 laptop (macOS; everything runs here)                            robot (nothing installed)
┌──────────────────────────────────────────────────┐            ┌───────────────────────────┐
│ browser viewer ─┐                                │            │ Unitree's own services    │
│ Claude / Codex ─┼─ HTTP ─▶ r1ai bridge ──────────┼── Wi-Fi ──▶│ (same as the phone app):  │
│  (r1ai mcp)     │          speed caps, STOP,     │   WebRTC   │ camera, walking, gestures │
│ scripts, AI view┘          freshness checks      │            │                           │
└──────────────────────────────────────────────────┘            └───────────────────────────┘
```

Everything goes through one small HTTP **bridge** on the laptop. All safety limits live there, so it doesn't matter whether a person, a script or an AI sends the command.

![Unitree R1 AI Stack & Real-Time Walk-to-Object Flowchart](docs/img/architecture-flowchart.png)

> Editable PowerPoint deck: [`docs/Unitree-R1-AI-Architecture-Flowchart.pptx`](docs/Unitree-R1-AI-Architecture-Flowchart.pptx)

![The viewer on the simulator: the robot's fisheye camera with detected people, the AI view and pilot on the left, the map, gestures and STOP on the right](docs/img/viewer.jpg)

## What works on the R1 AIR over Wi-Fi

Tested on our robot on 2026-10-24 (`--backend webrtc`):

| Works | Doesn't (on the AIR over Wi-Fi) |
|---|---|
| Head camera, 1280x720 fisheye | Direct arm, waist or head control: the arm SDK is not on the AIR, and it has no waist or head motors. So no webcam mimic and no `look_direction` |
| Walking forward and turning, by emulating the remote's joystick (sideways is sent the same way but not measured yet) | Unitree's velocity command (`SET_VELOCITY` is refused with code 127) |
| Built-in arm gestures: `wave`, `face_wave`, `shake_hand`, `high_five`, `clap`, `hug`, `hands_up`, `right_hand_up` | Slow walking: forward has a dead zone, so the bridge never walks slower than about 0.4 m/s and shortens the time instead |
| Robot state (mode, tilt, joint angles), about once a second | Precise turns: open loop, expect ±30%. Opt in per move with `"check": true` on `/api/move`: the turn is measured with the IMU and corrected once (sim: worst 4.7° off over 12 turns instead of 23.5°), at the cost of waiting for IMU readings |
| Claude Code driving it through MCP, end to end | |

## Start the real robot (Wi-Fi, R1 AIR / PRO)

You need: a Mac, [uv](https://docs.astral.sh/uv/), the robot's Wi-Fi AES key, the remote, and an open area.

1. **Install** (once):
   ```bash
   git clone https://github.com/Proptonomy/unitree-r1-ai && cd unitree-r1-ai
   brew install portaudio        # needed by the Wi-Fi library
   uv sync --all-extras          # creates .venv with everything
   ```
2. **Save the robot's key** (once). It's a per-robot 32-character key; it goes in the macOS Keychain, never in the repo. How we got ours: [docs/robot.md](docs/robot.md#getting-the-aes-key).
   ```bash
   scripts/robot.sh save-key <32-hex-key>
   ```
3. **Connect:** close the Unitree app on every phone (the robot accepts one Wi-Fi client at a time), and put the laptop on the same network as the robot (we use a phone hotspot).
4. **Check and start:**
   ```bash
   scripts/robot.sh check        # robot reachable? key saved? port 8765 free?
   scripts/robot.sh start        # starts the bridge and opens the viewer
   ```
   `start` uses the last robot IP that worked (172.20.10.4 on our hotspot). Pass another one with `scripts/robot.sh start <ip>` or `UNITREE_ROBOT_IP`.
5. **Stand it up with the remote**: `L2 + UP` (standing, hold the shoulder handle), then `R2 + A` (walking mode). The bridge doesn't change modes unless started with `--allow-modes` (off in `scripts/robot.sh`); it only drives when the robot is already in walking mode.
6. **Try one step** in the viewer: tap W.

`scripts/robot.sh` is set up for our robot (serial and IP in the script) and is macOS only. For another R1:

```bash
export UNITREE_AES_128_KEY=<key>
uv run r1ai bridge --backend webrtc --robot-ip <robot IP>    # or --serial <serial> to find it on the Wi-Fi
```

**The physical remote always works**, whatever the laptop is doing. **Emergency stop: hold `L2 + B` for 5 s** (damping; the robot sinks to the ground). Don't drive with the remote and the laptop at the same time.

## The viewer

<http://127.0.0.1:5190>: the live camera fills the window, with the controls on top of it. It is a Vite + React app in
[`web/`](web/) in the Proptonomy design system (dark theme, Manrope, the same component rules); `scripts/robot.sh start`
and `sim` start it next to the bridge. Works on a phone too (`npm run dev -- --host`, with a bridge token): the video and
status on top, the pad and STOP at the thumbs. The HUD follows the teleop game's design: a glass top bar, a Robot card
with the controls legend (L hides it), Telemetry and Action points cards on the right, STOP at the bottom centre; see
[docs/viewer-hud.md](docs/viewer-hud.md).

![Click a detected person: the viewer gives its direction and rough distance, with Look at, Walk to, Describe, Remember and Follow](docs/img/objects.jpg)

- Hold **W/S** (forward/back), **A/D** (step sideways), **Q/E** (turn). Letting go stops. **Space = STOP.** **H** hides the overlays, **L** the controls legend.
- Keys never drive while you are typing in a text field.
- The AI view, the AI pilot (a goal field) and the sequence panel (see below) are part of the page.

### Objects

The viewer draws boxes around what it sees (COCO classes: people, dogs, chairs, bags, screens…), detected in the
browser with MediaPipe Tasks Vision (EfficientDet-Lite2 on the GPU, Lite0 on the CPU; Apache-2.0) in a background
worker, so detection never delays driving or STOP. Each frame is looked at twice, whole and with the centre (where the
robot is heading) at twice the resolution, because the fisheye makes people a few metres away too small for the
detector; that runs at about 10 frames a second. People and animals count from a low score (0.15 and 0.2). **O** or the
**Objects** button switches it off; its number is how many objects are in view. A person whose box is at least 45% of
the frame tall (about 3 m away on the fisheye), or a dog or cat about 1.5 m away, is drawn red as "close".

Click an object (or anything: the click outlines it with MediaPipe's interactive segmenter) for:

- **Look at**: one turn toward it (bearing from its position, assuming a ~146° horizontal field of view; approximate).
- **Walk to**: starts the AI pilot with a goal like "the chair slightly left of center".
- **Describe**: the fast Gemini model names and describes a crop around it (`POST /api/describe`).
- **Remember**: puts it on the memory map at its bearing and a rough distance (people from box height, else 2 m).
- **Follow** (boxes only): every 0.35 s it re-finds the object, turns toward it and walks while it is far and centred.
  When the object is close it stops and holds (turning only) until it moves away again. It ends, with a stop, when the
  object is lost for a second, someone else or an animal is close, detection stalls or the video freezes, after 60 s, and on STOP,
  space, Escape, any drive key, the pilot or a sequence starting, a hidden tab or the window losing focus.
  Thresholds: `bridge/static/vision-follow.js`.

**Skeletons** (**K**): stick figures on the two biggest people in view (MediaPipe Pose lite on a crop around each
person box; detection then runs at about 7 frames a second). **Wave back** (the hand button, off after every reload):
when someone in view waves at the robot, it plays its `wave` gesture, then waits 10 s. It reads a wave with the same
rule as `r1ai poses` (docs/robot.md) and never waves while the AI pilot, a sequence or Follow is running or a drive key
is held. Gestures only, never walking.

![Skeletons and Wave back on the simulator: a person waves, the viewer says "Someone waved: waving back." and the robot's body panel shows its arm up](docs/img/wave-back.jpg)

**Me**: your laptop webcam in a small picture-in-picture, with your skeleton, doing what `r1ai poses` does (hands up,
right hand up, wave, shake hand, clap, hug; held 0.8 s, then 8 s cooldown; lower your hands before the same gesture
fires again). The camera starts only when you press Me, and **Dry run** (on by default) shows what it would send
without sending. The rules are a JS port of `src/r1ai/mimic/poses.py` (`bridge/static/vision-poses.js`), tested
against the Python classifier's own answers (`tests/js/pose-fixtures.json`).

At events with bad internet, cache the library and models once (about 40 MB); the bridge serves them at `/vendor/`,
otherwise the viewer loads them from jsDelivr and Google's model bucket: `scripts/fetch_web_models.sh`
(into `~/.cache/r1ai/web`, or `R1AI_WEB_CACHE`).

## Drive it with Claude Code

1. Start the bridge (`scripts/robot.sh start`) and check in the viewer that the camera shows and the robot is in walking mode.
2. In this folder, run `claude`. It reads [`.mcp.json`](.mcp.json), which starts the `unitree-r1` MCP server with `uv`, and [CLAUDE.md](CLAUDE.md), which tells it how to drive safely. Approve the `unitree-r1` server when asked.
3. A good first prompt:
   > Call look and tell me what you see. Don't move yet.

   Then, for example: *"Turn about 30 degrees left, look again, and tell me if the path ahead is clear."*

The MCP server talks to `http://127.0.0.1:8765` by default, which is right when the bridge runs on the same laptop. For a bridge elsewhere: `R1AI_BRIDGE_URL=http://<host>:8765 R1AI_TOKEN=<token> claude`.

**Codex:** add to `~/.codex/config.toml`:

```toml
[mcp_servers.unitree-r1]
command = "uv"
args = ["run", "--project", "/path/to/unitree-r1-ai", "--extra", "mcp", "r1ai", "mcp"]
env = { R1AI_BRIDGE_URL = "http://127.0.0.1:8765" }
```

Tools the AI gets:

| Tool | What it does |
|---|---|
| `look(width)` | Camera image plus a one-line status |
| `move(forward_m, left_m, turn_deg)` | Relative move as one capped command, then a fresh image. Big requests are shortened, and the reply says what was actually done |
| `stop()` | Stops walking. If the robot doesn't confirm, the reply says so |
| `gesture(name)` | A built-in gesture; `get_state()` lists the ones this robot has |
| `get_state()` | Full state from the bridge |
| `look_direction(yaw_deg, pitch_deg)` | Turns only the head. **R1 EDU over the cable only**; on the AIR it returns an error |
| `set_mode(name)` | Only exists if `R1AI_ALLOW_MODES=1` is set. Off by default |

The AI is slow compared with the robot: every look-think-act step takes seconds. It works for "walk to the door in small steps", not for anything dynamic. There is no odometry, so the AI is told to check with the camera instead of trusting distances.

## Webcam poses → gestures

The AIR can't copy your arms (no arm joint control), but it can play its built-in gestures. `r1ai poses` watches you through the laptop webcam and plays the matching one: both hands up → `hands_up`, right hand up → `right_hand_up`, waving → `wave`, a hand held out forward → `shake_hand`, hands together in front of the chest → `clap`, arms spread wide → `hug`. It only ever sends `POST /api/gesture` (no walking, no arm streaming).

```bash
uv run r1ai poses --dry-run       # watch what it recognises; never sends
uv run r1ai poses --mirror        # starts paused: space = go live, m = mirror, q = quit
```

A pose must be held for 0.8 s, then nothing fires for 8 s while the robot plays it, and the same gesture repeats only after you lower both hands. Details and thresholds: [docs/robot.md](docs/robot.md#webcam-poses---gestures). Thresholds are tuned on a real webcam run; not yet tried against the real robot.

## AI view (Gemini on Vertex)

The viewer can send the current camera frame to Gemini and show a short read of the scene: people and how close they are, obstacles, how far ahead looks free, and one suggested move. It only advises; nothing in it moves the robot.

- **Analyze now** uses Gemini 3.8 Flash; **auto mode** (every 5 s) uses Gemini 3.1 Flash-Lite, which is faster and cheaper.
- Setup: the `ai` extra (included in `uv sync --all-extras`) and Google application-default credentials:
  ```bash
  gcloud auth application-default login
  ```
  The Google Cloud project is `R1AI_VERTEX_PROJECT`, else `GOOGLE_CLOUD_PROJECT`, else the quota project of your ADC login (ours is `proptonomy-agy`). Vertex bills that project.
- Frames, including any people in them, are sent to Vertex AI's `global` endpoint (and to OpenRouter when the AI pilot uses Jev).
- Distances are rough estimates through a fisheye lens.

## AI pilot (walk to a goal in words)

![Real-time Jev "Walk to" object demo in the simulator](docs/img/unitree-r1-jev-walk-to-object-sim.gif)

> Full-resolution MP4 recording (1440×810, 30 fps): [`docs/img/unitree-r1-jev-walk-to-object-sim.mp4`](docs/img/unitree-r1-jev-walk-to-object-sim.mp4)

![The AI pilot walking to "the glass entrance doors" on the simulator with the fast Jev engine: each step shows what the look said and the move the rules chose](docs/img/pilot.jpg)

Type a goal in the viewer's pilot field ("the glass door", "the red banner") and press Go, or post it:

```bash
curl -XPOST localhost:8765/api/pilot -H 'content-type: application/json' -d '{"goal": "the glass door"}'
curl localhost:8765/api/pilot        # progress and a log of every step
```

Unlike the AI view, **the pilot moves the robot**. Each step is one fresh look, then fixed rules decide the move, and the model cannot override them. Two engines look:

- **Jev** (default when the bridge has an OpenRouter key): TypeSafe's decision model via OpenRouter's `/api/alpha/decisions`. One request answers "is the goal visible", "where is it" (a box, turned into a bearing on the 146° fisheye), "reached", "person within 1.5 m" and "way ahead clear" as probabilities. Measured on the robot: **0.4-1.2 s per look, about $0.00004**. `scripts/robot.sh start` loads the key from `OPENROUTER_API_KEY`, the Keychain item `openrouter-api-key`, or the Proptonomy dev settings on this laptop (read at start, never written anywhere).
- **Gemini 3.8 Flash** (`"engine": "gemini"`): richer reasoning about the scene, 6-9 s per look.

`"a person"` is a useful goal: the robot scans until it sees someone, turns to face them, and walks toward them only while nobody is within 1.5 m. Optional fields: `"engine"`, `"scan": "left"|"right"` (first direction to look; afterwards it scans toward where the goal was last seen), `"max_steps"`, `"max_forward_m"` (0 = turn only).

The rules:

- a person within 1.5 m: no walking forward (only turning away or waiting);
- forward only when at least 1.0 m ahead looks clear, and never closer than 0.7 m to what is ahead;
- the step grows with the open space: 0.4 m normally, 0.8 m with about 2.5 m clear and nobody within 3 m, 1.5 m with 4 m or more clear and nobody within 3 m (on a real robot capped at 0.8 m until checked there; `--pilot-max-step`, see docs/robot.md). A step over 0.5 m goes out as several commands, and STOP ends it between them;
- never backwards; turns are 10-60°; if the goal isn't visible it scans 60° at a time;
- it ends when the goal is reached, at the step budget (default 15, at most 40) or forward budget (default 3 m, at most 5 m), on STOP, on any refused command, or after two failed looks in a row. With Gemini, one Vertex server error or an answer that doesn't parse is retried with Flash-Lite.

Every move goes through the same caps and checks as manual driving, and STOP (Space, the viewer's Stop, the MCP `stop` tool) ends the run. It won't start while a sequence runs, and the other way round. Same setup as the AI view.

## Tasks (several steps in one sentence)

Type a chain in the viewer's chat, e.g. **"Find the elevator and press the call button (light in circle means
success)"**. The bridge plans it as skills and runs them one after the other; the chat shows the plan and each step:

```
walk to the elevator → reach the elevator call button → press the elevator call button
  → check: the light ring around the elevator call button is lit
```

- **find / walk_to**: the AI pilot above (turn only / walk), with all its rules;
- **reach**: measures where the button is in 3D and walks to where the arm can press it (`src/r1ai/locate.py`): the
  wall from where the floor ends in the image (no depth model; monocular depth only as a fallback), the button where
  the camera ray to Jev's box meets that wall, measured twice: once from where the walk stopped, then head-on from 1 m
  out. Then an A* path to the spot in front of it, facing the wall, turns checked against the robot's pose;
- **press**: a custom arm motion aimed at that point (`src/r1ai/press.py`, installed on the robot through the rooted
  taught-motion path; Rooted must be on);
- **check**: a yes/no question to Jev about the camera image; if it fails right after a press, reach + press run once more;
- **gesture**, **photo**, **wait**.

Common phrasings are planned by rules (`src/r1ai/tasks.py`, no model call); anything else goes to the fast Gemini model,
and every plan is validated before a step runs. `POST /api/task` with `{"text": ...}` or `{"steps": [...]}`,
`GET /api/task` for progress, STOP ends it.

In the simulator (`framdrift_3etg`: an elevator with a call button whose ring lights only when the hand reaches it) the
sentence above succeeded in 4 of 4 runs (seeds 7-10, 60-77 s each, two of them on the automatic second press); the
head-on fix was within 2 cm of the true button. The pilot's walk ends in front of a goal on a wall (the obstacle in its
direction within 1.6 m is the goal itself). On the real AIR none of this is tested yet: reach and push force, the 6.2 cm
camera offset, and whether the floor edge is found on a real floor.

## Routines: dances and kung fu

The R1's firmware has its own routines (Dance 1-3, Twist, Kung fu, Jeet Kune Do in the Wi-Fi library's list).
Start the bridge with `--allow-performances` (and `--allow-modes` for the Stand still / Walk mode buttons), stand
the robot still, and the viewer's **Routines** panel starts them after a confirmation. Not tried on our robot yet,
never available to Claude, and STOP only asks the robot to stand still: keep the remote's L2 + B ready. Handstands,
cartwheels and custom choreography: the plan is in [docs/advanced-motions.md](docs/advanced-motions.md).

## Sequences

A sequence is a JSON list of steps that the bridge runs one after the other:

```json
[
  {"gesture": "wave"},
  {"wait": 1},
  {"move": {"turn_deg": 30}},
  {"move": {"forward_m": 0.3}},
  {"stop": true}
]
```

Examples are in [`sequences/`](sequences/). Load and run them from the viewer's sequence panel, or post them to the bridge:

```bash
curl -XPOST localhost:8765/api/sequence -H 'content-type: application/json' -d '{"steps": [{"gesture": "wave"}]}'
```

The whole sequence is checked before the first step runs (at most 100 steps; each wait at most 30 s). Every step goes through the normal limits, and a STOP from anywhere ends the sequence.

## Autowalk

`scripts/autowalk.py` is the older script version of the pilot, without a goal: it wanders on its own. Each step it looks, asks the AI view, then takes one small step that fixed rules allow. The model only advises; the rules decide:

- a fresh look before every move;
- a person within 1.5 m: no walking (turn away or wait);
- forward only when at least 1.0 m ahead looks clear, then 0.3 m at a time; turns are 35°;
- never backwards (the camera only looks forward);
- it stops at the step budget, the forward budget, the first refused command, a lost connection, a tilt, or two failed looks in a row.

```bash
uv run python scripts/autowalk.py --steps 12 --max-forward 2.0
```

Every step's frame and decision is saved in `autowalk-runs/`. Run it only with the remote in hand and space around the robot.

You can also select an object directly on the **Memory** or **Sim** map, then press **Walk to**.
This works in the small map and the enlarged view (**M**); the object dropdown provides keyboard selection.
Selecting alone never moves the robot. Walk to starts the existing AI pilot, which checks the camera
before each bounded move and uses the selected object's current map bearing and distance as hints.
STOP ends the run. Each run allows up to 5 m of forward travel; a longer route may need another run.
Resetting memory or changing map views clears the selected target.

## Finding its own way (experiment)

[`tools/autonomy`](tools/autonomy/README.md) walks the robot to a place you name, with nobody steering. It goes around the bridge over root SSH, so read its safety notes first.
On 2026-12-31 the stop-and-go version walked three trips between two rooms (up to 14.3 m) and touched something with its sides four times. The version that walks without stopping has only run in a simulator.
Mistakes, limits and ideas: [docs/autonomy-learnings.md](docs/autonomy-learnings.md). Papers and models we looked at: [docs/autonomy-research.md](docs/autonomy-research.md).

## 3D map

![The 3D map page on a recorded simulator walk: a rough point cloud from monocular depth, the path and the keyframe cameras](docs/img/map3d.jpg)

`http://127.0.0.1:8765/map3d` shows what the robot has walked through, from a recorded session's keyframes: a rough
live point cloud from monocular depth on the laptop (`uv sync --extra depth`), a metric one from MapAnything on a
RunPod GPU (`uv run python scripts/recon_session.py ~/.r1ai/sessions/<session>`, about $0.05 a run), the path,
landmarks and the keyframe cameras (click one to see its frame). Details, camera constants and measurements:
[docs/recon3d.md](docs/recon3d.md).

## Simulator (no robot needed)

![The simulator's map in the viewer (M, then Sim): the indoor lobby, the doors and the outdoor plaza, with people, a dog and the robot](docs/img/sim-map.jpg)

The easy way, in the background with the viewer opened (routines and mode buttons on):

```bash
scripts/robot.sh sim        # start; extra bridge options go after it, e.g. --sim-seed 1
scripts/robot.sh sim-stop   # stop (it checks that port 8765 is the simulator, never the robot)
```

By hand, in the foreground:

```bash
uv sync --all-extras
uv run r1ai bridge                          # simulated R1 AIR in a venue lobby at http://127.0.0.1:8765
uv run r1ai bridge --sim-seed 1             # the same randomness every run
uv run r1ai bridge --sim-profile ideal      # the old perfect robot in a small room with coloured pillars
uv run python scripts/sim_people.py         # once: AI-generated people for the camera (~$1.40 on Vertex; else drawn people)
```

The default profile, `r1air`, behaves like our robot as measured (forward dead zone, slow start-up, uneven
turns, state once a second, battery drain, slow gestures) and looks like its camera (146° fisheye, 20° down,
marble lobby with people), so code and AI that work here should work on the robot. Details, numbers and what
is still unrealistic: [docs/sim.md](docs/sim.md).

Household simulation (a humanoid stripping and making a bed, cleaning a kitchen, in MuJoCo with Unitree's models,
policies and SDK): [docs/household-sim.md](docs/household-sim.md). Where to find humanoids, news, rankings and
simulation-ready 3D assets: [docs/humanoid-sim-resources.md](docs/humanoid-sim-resources.md).

NVIDIA GEAR research and adoption plan (2026-11-11): [GR00T 2, ASPIRE, SimFoundry, Flora, hardware and Human-1M](docs/nvidia-gear-research.md).
Includes [robot skill discovery](docs/robot-skill-discovery.md), a [Vision Pro stereo/hand-data pipeline audit and real-apartment plan](docs/avp-linen-data-plan.md),
and [prioritized experiments](docs/nvidia-gear-experiments.md).

Claude Code works against the simulator the same way (start `claude` and try *"look around and walk to the person in the yellow sweater"*).
`uv run python scripts/demo.py` (finds a red object by colour) runs a scripted demo against `--sim-profile ideal`.

## R1 EDU: Ethernet cable and the Unitree SDK

Only relevant for an **R1 EDU**, which has the developer computer and arm SDK. This path is tested against the simulator and stubbed libraries, **not on a real robot** (ours is an AIR).

| | Wi-Fi (`--backend webrtc`) | Cable (`--backend unitree`) |
|---|---|---|
| Which R1 | AIR, PRO, EDU | EDU only |
| Head camera | yes | no (it is wired to the robot's own computer) |
| Gestures | the app's set (above) | wave, handshake |
| Direct arm/waist/head control (webcam mimic, `look_direction`) | no | yes |

**Cable setup on the laptop:**

1. Ethernet cable from the laptop to the robot. Give that port the manual address `192.168.123.222`, mask `255.255.255.0`. `ping 192.168.123.164` should answer.
2. Install Unitree's SDK into this project (builds CycloneDDS; tested on macOS): `bash scripts/setup_sdk_laptop.sh`
3. Start the bridge on that interface (the one with `192.168.123.222` in `ifconfig`, e.g. `en6`):
   ```bash
   uv run r1ai bridge --backend unitree --iface en6 --camera none
   ```
   If the state never shows "connected", set `CYCLONEDDS_HOME="$PWD/.deps/cyclonedds/install"`. If it's still not connected, macOS multicast on that adapter is the likely cause; a Linux machine on the same cable is the fallback.
4. With the robot hung in its gantry and someone holding the remote, check that the viewer's stick figure matches the real arm pose, then send one small head target and watch it ramp in slowly:
   ```bash
   curl -XPOST -H 'content-type: application/json' http://127.0.0.1:8765/api/head -d '{"yaw_deg": 15, "hold_s": 3}'
   ```
   Before using the mimic, do a crash test: with the arms held (`hold_s: 20`), `kill -9` the bridge and watch what the arms do. Ctrl-C hands them back cleanly; a crash leaves the last command with nothing after it.

**Webcam mimic** (needs the cable path): MediaPipe Pose on your webcam, inverse kinematics on the R1's arm geometry, and the bridge streams the arm, waist and (optionally) head targets with speed limits and a watchdog. Legs are never copied: the robot's own controller keeps balancing.

```bash
uv run r1ai mimic                 # starts paused: space = go live, m = mirror, q = quit
uv run r1ai mimic --dry-run       # just watch the tracking
```

`scripts/robot_check.sh` inspects an EDU's onboard computer (OS, SDK, network, camera) without changing anything. Running the bridge on that computer is no longer supported: it ships Python 3.8, and this project needs 3.11+.

## Safety design

- Speed caps: 0.3 m/s forward, 0.2 m/s sideways, 0.6 rad/s turning (flags on `r1ai bridge`). Each walk command lasts at most 2 s.
- **Over Wi-Fi** the bridge emulates the remote: it streams joystick messages at 20 Hz for the command's duration, then centres the sticks. A new command or STOP replaces the stream at once. If the laptop or Wi-Fi dies mid-step, the stream stops; that the robot then stops on its own, as with a remote out of range, is expected but not tested.
- **Forward dead zone (Wi-Fi):** the robot doesn't walk below half stick, so the bridge never sends less. Forward steps run at about 0.4 m/s, above the 0.3 m/s cap, and are shortened so the distance stays the same. Steps under about 0.3 m are unreliable.
- **STOP always wins:** walks that were waiting when a stop arrived are dropped, and so is any walk that waited more than 0.5 s behind another call. Gestures are sent outside the command lock, so STOP never waits behind one. If the robot doesn't confirm a stop, the API returns an error and the AI is told to use the e-stop.
- **Gestures are acknowledged late:** some (like `wave`) only confirm when they have finished. The bridge waits up to 8 s and then reports "unconfirmed" rather than "refused". Holding poses (`shake_hand`, `high_five`, `hug`) are released after 3 s.
- Walking and gestures are refused when body roll or pitch is over 0.6 rad, or when the robot state is stale. Over Wi-Fi the state arrives about once a second, so "fresh" means under 2.5 s.
- No continuous-move commands and no `zero_torque` anywhere. Mode changes are off unless the bridge has `--allow-modes`, and the MCP server only offers them with `R1AI_ALLOW_MODES=1`.
- NaN and Infinity are rejected everywhere (JSON allows them, and a NaN would slip past every `min`/`max` limit).
- Arm control (cable, EDU): targets stay 0.05 rad inside the URDF joint limits, waist ±0.6 rad, head ±69°/±29°; every joint is limited to 1.5 rad/s; a self-collision guard checks forearms against torso, head and each other on every 50 Hz step; control only takes over from joint readings under 0.5 s old, holds at most 30 s per request and hands back 2 s after the last one; `MotionSwitcher.ReleaseMode` is never called, so the balance controller stays on.
- Ctrl-C stops the robot (and hands the arms back) within about 3 s, even with viewers connected.
- Without `--token`, the bridge listens on localhost only unless you pass `--host`, and then it warns.

None of this replaces a person with the remote and an open area.

## Conventions

Robot frame: x forward, y left, z up. Positive turn = left. Joint signs follow the URDF: negative shoulder pitch raises the arm forward, positive roll on the left arm (negative on the right) lifts it sideways, **elbow 0 is a 90° bend** with the forearm pointing forward, and the arm is straight near +π/2. Head pitch positive = look down.

## Development

Python 3.11+ with uv.

```bash
uv sync --all-extras
uv run pytest -q              # 139 tests (2026-10-24): simulator, stubbed robot libraries, and a real MCP client
```

The viewer (`web/`, Vite + React + TypeScript + Tailwind): `cd web && npm install && npm run dev` serves it with hot reload on
:5190 against a running bridge (`R1AI_BRIDGE_URL`, default :8765). Nothing built is committed. `npm run build` writes
`web/dist`, which the bridge then also serves on its own port (a viewer without Node running).

CI runs the tests on Python 3.11 and 3.12 with the exact versions in `uv.lock`. After changing dependencies, run `uv lock` and commit `uv.lock`. Notes for coding agents: [AGENTS.md](AGENTS.md).

Layout: `src/r1ai/backends/{webrtc,unitree,sim}.py` (robot connections), `bridge/` (FastAPI; `static/` holds the built viewer and the vision scripts), `web/` (the viewer's source), `safety.py`, `mcp_server.py`, `vision.py` (AI view), `pilot.py` / `jev.py` (AI pilot), `sequence.py`, `joints.py` / `kinematics.py` / `arm_control.py` (R1 joint map, FK/IK, arm streaming), `mimic/`.

Joint indices, gains and geometry come from Unitree's BSD-3-Clause repositories; Wi-Fi uses [unitree_webrtc_connect](https://github.com/legion1581/unitree_webrtc_connect) (MIT). See [NOTICE](NOTICE).
