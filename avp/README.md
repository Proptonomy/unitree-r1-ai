# Vision Pro: demonstrations and teleoperation

Before scaling real-world collection, use the [2026-11-11 capture audit and data runbook](../docs/avp-linen-data-plan.md):
stereo/calibration ingest, tracking masks, source/robot separation, LeRobot v3 migration, and real-apartment splat/physics registration.
It distinguishes working code from untested headset paths and proposed adapters.

Implemented offline tooling: [capture preflight, native stereo/full-mask LeRobot v3 export and bounded simulation skill trials](../docs/robot-data-tools.md).

Research, measurements and sources: [docs/vision-pro.md](../docs/vision-pro.md). Nothing here commands a real robot unless
someone passes `--robot` to `r1_teleop.py` by hand.

**Showing guests the G1 sim from the headset: [DEMO.md](DEMO.md).**

**Walking through the simulator's apartment at full size, no Mac: [house_app/](house_app/README.md).**

**Nothing here has run on a real headset yet.** "Fake headset" below means the app's own Swift network and file code compiled for the
Mac (`app/fake_headset`) over a real socket. Everything that needs ARKit or RealityKit is compiled and signed, and has never run.

| What | Where | State (2026-11-08) |
|---|---|---|
| Record hands + head + 3D room mesh (`scene.ply` + `scene.json`) | `app/` (`AVPCapture`, `SceneRecorder.swift`) | builds and signs for the device; captures ARKit `SceneReconstructionProvider` semantic room mesh (`floor`, `bed`, `table`, `wall`, …) in the exact world frame of `tracks.avp` without needing an enterprise camera licence |
| Convert AVP room scan / take → MuJoCo world + 3DGS init | `splats/avp_scene_to_world.py` | converts `scene.ply` + `scene.json` into `world.json`, `scene.xml` colliders, `init.ply` Gaussians, and `T_world_from_capture.json` (plus `transforms_nerfstudio.json` when camera JSONL is present) |
| See the tracked joints + bones, live robot FPV camera, and teleop HUD | `app/AVPCaptureApp.swift`, `app/RobotFeed.swift` | hand skeleton + floating control HUD (`Drive Robot`, `Hold` / `Pad` / `Steps` walk modes, `STOP`) + peer-locked 15 fps robot camera view |
| Receive and record on the Mac | `mac/receiver.py`, `tools/demo_recorder` | run with the fake headset, commands lost on purpose |
| One Record button with the cameras | `tools/demo_recorder` | run with the same |
| Is this take any good? | `mac/take_report.py` | run on EgoDex and made-up takes; thresholds are starting points, **unset by real takes** |
| Retargeting and the dynamic G1 | `mac/retarget.py`, `mac/g1_live.py` | measured on EgoDex: 1.1 cm typical wrist error |
| G1 in your room, in the capture space | removed from the app 2026-11-09, after it worked on a real headset as a stick figure | `g1_live.py --live` and `xr_server.py --app` still send it, nothing draws it |
| G1 sim in the headset, nothing to install | `mac/xr_server.py`, [DEMO.md](DEMO.md) | run in Chrome with an emulated headset, with the socket refused too, and guests one after another; on EgoDex without its forearm, 2.6 cm worst take; **not yet in Safari on a headset** |
| Worlds, tasks and a laptop, on the Safari route | `mac/xr_server.py --world <id>`, `mac/xr_worlds.py`, `mac/xr_tasks.py`, `mac/web/`, [DEMO.md](DEMO.md) part 4 | on the Mac in Chrome, by keyboard and with an emulated headset; **not yet on a headset**. Worlds from real plans stay on the local network |
| G1 walks where you walk, in the apartment | `mac/walk.py`, `mac/xr_server.py --house` (`--no-walk` to turn off, `--walk` on the bare floor) | headless and with an emulated headset; **not yet on a headset**, flat ground only: it stops short of the stairs |
| R1's arms through the bridge | `mac/r1_teleop.py` | run on the simulator bridge with the fake headset, including tracking lost mid-run |
| Printed markers for the pillow's pose | `app/make_markers.py`, `app/markers_print.pdf` | in the app; **not yet on a headset** |
| Takes to a training dataset, with video | `mac/export_lerobot.py` | run on EgoDex and a video that is its own clock: 1.7 ms median, 5 ms worst from row to frame |
| Lossless copies back in their takes | `app/fetch_takes.sh`, `mac/merge_takes.py` | merge tested; **the fetch has never run** |
| Tracking Streamer without the App Store | `tracking_streamer/sideload.sh` | not built: stopped on the capped hotel Wi-Fi; try `sideload.sh check` on a fast line |

## First time, about 15 minutes

1. **Signing:** with an App Store Connect key in `~/.appstoreconnect/` (see `avp/app/build.sh`), skip the Xcode sign-in and test
   it with `TEAM=<team id> avp/app/build.sh signed`. `PLA Update available` means the team's Account Holder must accept the
   latest agreement at https://developer.apple.com/account first. Without a key: Xcode → Settings → Accounts → add your Apple ID
   and copy the team id shown there. A Proptonomy team member's account gets longer-lived builds and can later use the camera
   licence; any free Apple ID works for a week at a time.
2. **Pair the headset:** on the headset, Settings → General → Remote Devices. On the Mac: Xcode → Window → Devices and
   Simulators → pair. Same Wi-Fi for both. If it's not listed, a guest network may be blocking devices: use a phone hotspot.
3. **Developer Mode:** on the headset, Settings → Privacy & Security → Developer Mode → on. It restarts.
4. **Install:** `TEAM=<your team id> avp/app/build.sh`. A free account: on the headset, Settings → General → VPN & Device
   Management → trust your developer certificate, then build again.
5. **First test:** `uv run python avp/mac/receiver.py --record /tmp/first --seconds 120`. Open AVP Capture → Open capture space → allow
   hands. It starts recording when the headset connects and prints a report at the end. Then go through this list, each item being
   something no test here can show:

   | Do this | Look for |
   |---|---|
   | Hands in view, 30 s | Rate per hand in the report; `hand_age_ms` near zero (if it's seconds, ARKit's timestamps aren't the head's clock, and the report fails the take) |
   | One hand into a pillowcase | The joints turn red or vanish in the room; how long `longest_hidden_s` gets; whether ARKit invents a hand or admits it |
   | Close the capture space, open it again | Hands come back in the window's Hz line. Mid-take, the take should end and be saved |
   | Take the headset off for 20 s, put it back | Hands come back; the report warns of a clock jump if it slept. Apple documents none of this |
   | Hold a printed marker in view | `marker0` in the report: seen, its rate (reported as about 1 Hz) and its wobble |
   | A take from the Mac with Wi-Fi off and on | The Record page says NOT IN STEP, then recovers; `fetch_takes.sh` then brings the whole take back |
   | The G1: `g1_live.py --live` | Is it 1.1 m ahead, feet on the floor, your left its left? |

## Record a take

```bash
uv run python tools/demo_recorder/server.py     # open http://localhost:5442/
```

Put a phone on your chest or behind your shoulder (QR code on the page). The Vision Pro panel shows the headset when AVP Capture is
open with the space open, and how much of each hand it sees. Record starts both, and goes on asking until the headset confirms: a
lost packet can't leave a take without its lossless copy, and the panel says when they are out of step. Clap once; do the task. Each
take gets a verdict from `take_report.py` on the page. Afterwards, for the lossless copy from the headset: `avp/app/fetch_takes.sh`,
which also puts each one in its take's folder. Then see it on the robot:

```bash
sim/household/.venv/bin/python avp/mac/g1_live.py --tracks <take>/avp.tracks.avp --out /tmp/g1.mp4
```

Check a take: `uv run --no-project --with numpy python avp/mac/take_report.py <take>`. To a dataset (the headset's own tracking only,
unless told otherwise; takes the report fails and takes marked test or bad stay out, and are listed):

```bash
sim/household/.venv/bin/python avp/mac/export_lerobot.py <take> <take> ... --out sim/household/data/avp_lerobot --videos
```

`--videos` adds each camera, cut to the rows by the shared clock. On the headset without a Mac, Record works too: pick the task in the
window, then Good or Bad after the take. Those stay in `avp_device/`, with no cameras and no clock to the Mac.

Pillow's pose: print `app/markers_print.pdf` at 100 %, check 8 cm with a ruler, glue to the foam pillow or stiff card. They appear as
`marker0..3` in the tracks when ARKit sees them.

## Drive the G1 sim

```bash
uv pip install --python sim/household/.venv/bin/python -r avp/mac/requirements.txt    # once
sim/household/.venv/bin/python avp/mac/xr_server.py                                   # prints the address
```

In Safari on the headset: open the https address, accept the certificate warning once, Enter VR, allow hand tracking. The G1 stands
a metre ahead facing your way, your hands are orange dots. **Check if the room is hidden** (expected: WebXR on this headset is VR
only). If Safari won't open the WebSocket the page goes on over plain requests; the status line says which it's using. Headset off for
3 s and the robot starts over for the next person.

With `--house` (`avp/demo.sh`) the robot walks when you walk, by its walking policy, and stops at anything it would walk into. Neither
that nor the cleaner robot mesh has been tried on a real headset.

To see the G1 in your room: the stick figure in AVP Capture worked and was taken out on request; the native app in `avp/native/` is its replacement.

## Full remote control (arms + walk + robot FPV camera + STOP)

```bash
uv run r1ai bridge --backend sim --sim-profile ideal --port 8799 &
uv run python avp/mac/r1_teleop.py --tracks <take>/avp.tracks.avp    # replay a take
uv run python avp/mac/r1_teleop.py --live --bridge http://127.0.0.1:8799
```

`--live` starts the UDP receiver AND a peer-locked read-only HTTP relay (`FpvRelay`) so the Vision Pro displays the robot's head camera (`15 fps`) and live telemetry (`SIM` vs `REAL R1`, mode, battery %, tilt°) inside your room without exposing the bridge's `127.0.0.1` control port on Wi-Fi.

Nothing moves until you tap **Drive Robot** in AVP Capture (`ARMED`). Inside the floating HUD:
- **Walk modes:** `Hold` (arms only), `Pad` (bounded `0.45 s` directional steps on `↑ ↓ ← → ↶ ↷`), or `Steps` (walk naturally in your room; crouching `> 12 cm` to reach over a bed suppresses walking, and ARKit relocalisation jumps re-centre instead of stepping).
- **STOP:** tapping the red **STOP** button immediately fires `POST /api/stop` on the bridge and latches teleop off.
- **Tracking loss:** both hands or head lost for `1.0 s`, closing the capture space, or losing the Mac link disarms and releases the arms until you arm again.
- **Stock R1 AIR walk+arm arbitration (`--walk-arms-policy auto`):** in `sim` both walk and arms stream simultaneously; on `webrtc` (where stock R1 AIR FSM `831` zeroes walk sticks while `arm_sdk` weight = 1) it automatically pauses/releases arm streaming during each walk step so FSM `830` walks cleanly. On the R1 AIR itself, `src/r1ai/onrobot/arm_relay.py` auto-selects `unitree_dds_wrapper` on Python 3.8 with its `0.3 s` freeze / `1.0 s` release watchdog.

## Room scan to MuJoCo world (no enterprise camera licence required)

Every take (or a standalone **Save room scan** tap in AVP Capture) writes `scene.ply` and `scene.json` from ARKit's `SceneReconstructionProvider` in the same world frame as `tracks.avp`:

```bash
avp/app/fetch_takes.sh
uv run python avp/splats/avp_scene_to_world.py sim/household/data/human_demos/avp_device/<take> ~/.cache/r1ai/avp_worlds/<world_id>
```

This writes `world.json`, `scene.xml` (floor at `z = 0` + clustered `bed`, `table`, `wall`, `cabinet` colliders + clearance spawn), `init.ply` (3DGS init Gaussians), and `T_world_from_capture.json`.

## Test without a headset

```bash
uv run pytest tests/test_avp_wire.py tests/test_avp_r1.py tests/test_avp_live.py tests/test_avp_report.py tests/test_avp_fake_headset.py tests/test_demo_recorder_avp.py
sim/household/.venv/bin/python avp/tests/test_roundtrip.py
sim/household/.venv/bin/python avp/tests/test_export_video.py
sim/household/.venv/bin/python avp/tests/test_xr_server.py
sim/household/.venv/bin/python avp/tests/test_walk.py     # --all: every walk in every station, about 15 minutes
sim/household/.venv/bin/python avp/tests/test_worlds.py   # worlds, tasks, recordings, who may see a private world
sim/household/.venv/bin/python avp/tests/test_uplink.py   # a poor connection, through a speed-limited proxy
sim/household/.venv/bin/python avp/tests/test_world_stands.py   # the robot where each task in each world puts it: this Mac's worlds, about 4 minutes
uv run --no-project --with numpy python avp/mac/receiver.py --record /tmp/t --seconds 5 & avp/app/fake_headset/run.sh 8
```

The simulator (`xcodebuild -downloadPlatform visionOS`, 7.65 GB; stopped on the hotel Wi-Fi) adds only a look at the app's window with
synthetic hands, labelled as such in every packet: it has no hand tracking. `avp/app/build.sh sim`, then run it from Xcode.

## Camera on the headset

The capture app records per-eye rectification, full column-major calibration and
video completion/loss summaries for the [dataset preflight](../docs/robot-data-tools.md).
The separate Robot World app can now [play bounded skill recipes in mesh worlds](../docs/vision-pro-skill-playback.md).

Needs the enterprise licence: send [enterprise-request.md](enterprise-request.md) to the Account Holder. When approved, put the file
at `app/AVPCapture/Enterprise.license` and `AVP_CAMERA=1 TEAM=... avp/app/build.sh`: the app then records `cam_left.mov` and
`cam_right.mov` beside the tracks, frame times, intrinsics and extrinsics in `*.frames.jsonl`. Or a UVC camera through the Developer
Strap, no licence: it records `cam_usb.mov`. Both are written but have never run.
