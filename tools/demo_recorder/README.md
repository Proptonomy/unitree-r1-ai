# demo_recorder: human demonstrations from the Mac's camera and phones

Records you doing the bed tasks (pillowcase and duvet cover, on and off) from several cameras at once, for the teleop
dataset. Each camera records full-quality video on its own device and runs hand + body pose (MediaPipe, the same hand
model as the teleop game's webcam input). The Mac starts and stops all of them together.

```bash
uv run python tools/demo_recorder/server.py      # prints the addresses
```

- **Mac**: open http://localhost:5442/. Start the Mac's camera in its tile, pick the task, press **Record** (or `R`),
  clap once, do the task, press **Stop**, then mark Success / Partial / Fail with an optional note.
- **Phones** (same Wi-Fi): scan the QR code on the Mac page (https://<Mac's LAN address>:5443/cam). The certificate is
  self-signed, so accept the warning once (Safari: *Show Details → visit this website*; Chrome: *Advanced → Proceed*),
  allow the camera, name the phone and pick its placement. Keep the page open and the screen on.

## Where the cameras go

1. **Robot view** (most important): behind and a little above your shoulder, ~1.6 m high, looking down at the bed at
   ~45°, standing at the bed's long side (where the robot stands in the sim).
2. **Side view**: across the bed, ~1 m away, 20–30 cm above the mattress, along the pillow: which layer each hand holds.
3. Optional top view.

## What a take saves

`sim/household/data/human_demos/<date>/<HHMMSS-task>/` (gitignored; videos never go in the repo):

| File | What |
|---|---|
| `meta.json` | task, start state, outcome, note, the cameras, start/stop in server time |
| `<cam>.mp4` (or `.webm`) | the camera's video, uploaded in 1 s pieces while recording |
| `<cam>.pose.jsonl` | one row per processed frame (~15 Hz): `t` (server ms), `hands` (`side`, `score`, 21 `lm` normalised image points, 21 `world` points in m), `body` (33 `lm` with visibility, `world`) |
| `<cam>.json` | device, resolution, codec, recording start/stop (server ms), `start_lag_ms`, clock offset and round trip |

All devices convert their timestamps to the server's clock (ping-measured; the round trip is shown per camera), so
the cameras line up to a few ms plus each device's recording start lag; the clap checks it. MediaPipe names hands as
in a mirror: from a camera facing you, its "Left" is your right hand.

For better tracking than the live MediaPipe pass, the videos can go through `tools/video_collect/track_hands.py`
(WiLoR on the 4070), which so far takes YouTube links via `collect.py`.
