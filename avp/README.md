# Vision Pro: demonstrations and teleoperation

Research, measurements and sources: [docs/vision-pro.md](../docs/vision-pro.md). Nothing here commands a real robot unless
someone passes `--robot` to `r1_teleop.py` by hand.

| What | Where | State (2026-11-08) |
|---|---|---|
| Record hands + head on the headset, room visible | `app/` (AVPCapture, visionOS app) | builds for the device SDK; network code run on the Mac; **not yet on a headset** |
| Receive and record on the Mac | `mac/receiver.py`, `tools/demo_recorder` | run with the app's own network code |
| One Record button with the cameras | `tools/demo_recorder` | run with the same |
| Retargeting and the dynamic G1 | `mac/retarget.py`, `mac/g1_live.py` | measured on EgoDex: 1.2 cm wrist error |
| G1 sim in the headset, nothing to install | `mac/xr_server.py` | run in Chrome with an emulated headset; **not yet in Safari on a headset** |
| R1's arms through the bridge | `mac/r1_teleop.py` | run on the simulator bridge only |
| Printed markers for the pillow's pose | `app/make_markers.py`, `app/markers_print.pdf` | in the app; **not yet on a headset** |
| Takes to a training dataset | `mac/export_lerobot.py` | run on EgoDex: exported joints match the scaled wrist to 2 mm median |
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
5. **First test:** `uv run python avp/mac/receiver.py`. Open AVP Capture → Open capture space → allow hands. The terminal shows
   hand and head rates and the round trip. **Tell me the numbers**: rate and dropouts are the things we could not measure.

## Record a take

```bash
uv run python tools/demo_recorder/server.py     # open http://localhost:5442/
```

Put a phone on your chest or behind your shoulder (QR code on the page). The Vision Pro panel shows the headset when AVP Capture is
open with the space open. Record starts both; clap once; do the task. Afterwards, for the lossless copy from the headset:
`avp/app/fetch_takes.sh`. Then see it on the robot:

```bash
sim/household/.venv/bin/python avp/mac/g1_live.py --tracks <take>/avp.tracks.avp --out /tmp/g1.mp4
```

To a dataset (the headset's own tracking only, unless told otherwise):

```bash
sim/household/.venv/bin/python avp/mac/export_lerobot.py <take> <take> ... --out sim/household/data/avp_lerobot
```

Pillow's pose: print `app/markers_print.pdf` at 100 %, check 8 cm with a ruler, glue to the foam pillow or stiff card. They appear as
`marker0..3` in the tracks when ARKit sees them.

## Drive the G1 sim

```bash
uv pip install --python sim/household/.venv/bin/python -r avp/mac/requirements.txt    # once
sim/household/.venv/bin/python avp/mac/xr_server.py                                   # prints the address
```

In Safari on the headset: open the https address, accept the certificate warning once, Enter VR, allow hand tracking. The G1 stands
a metre ahead facing your way, your hands are orange dots. **Check if the room is hidden** (expected: WebXR on this headset is VR
only). With AVP Capture streaming instead: `g1_live.py --live --out /tmp/g1.mp4`.

## The R1's arms, simulator

```bash
uv run r1ai bridge --backend sim --sim-profile ideal --port 8799 &
uv run python avp/mac/r1_teleop.py --tracks <take>/avp.tracks.avp    # or --live
```

## Test without a headset

```bash
uv run pytest tests/test_avp_wire.py tests/test_avp_r1.py
sim/household/.venv/bin/python avp/tests/test_roundtrip.py
uv run --no-project --with numpy python avp/mac/receiver.py --record /tmp/t --seconds 5 & avp/app/fake_headset/run.sh 8
```

The simulator (`xcodebuild -downloadPlatform visionOS`, 7.65 GB; stopped on the hotel Wi-Fi) adds only a look at the app's window with
synthetic hands, labelled as such in every packet: it has no hand tracking. `avp/app/build.sh sim`, then run it from Xcode.

## Camera on the headset

Needs the enterprise licence: send [enterprise-request.md](enterprise-request.md) to the Account Holder. When approved, put the file
at `app/AVPCapture/Enterprise.license` and `AVP_CAMERA=1 TEAM=... avp/app/build.sh`: the app then records `cam_left.mov` and
`cam_right.mov` beside the tracks, frame times, intrinsics and extrinsics in `*.frames.jsonl`. Or a UVC camera through the Developer
Strap, no licence: it records `cam_usb.mov`. Both are written but have never run.
