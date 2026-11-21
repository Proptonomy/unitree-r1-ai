# R1 Depth: the robot's view in 3D, on the Vision Pro

What the Unitree R1 sees, in metres, standing in your room. Depth Pro 2 (Apple, Core ML) runs on the headset on the
robot's raw fisheye camera, live from the bridge or from a bundled 90 s office walk. The result is a textured surface,
life-size with the robot's floor on yours, or a 1:5 tabletop model with the robot marked.

- **Digital Crown = distance dial** (0.4-12 m). The slice at that distance glows cyan; beyond it dims (or hides).
  Turning the crown up also opens the robot's world wider around you: visionOS hands apps the crown only as the
  immersion amount of a progressive immersive space, so the dial rides on it. The panel's slider sets the same dial.
- **In the path:** anything in the robot's walking corridor (±35 cm, 15 cm-1.25 m above the floor) nearer than 0.8 m
  turns orange; the panel and a label in 3D give the distance to the nearest such thing.
- **Metres from the floor:** the camera's height (1.115 m) and pitch (17.16°) are known, so the visible floor scales
  the model's metres, as the live map does (gated at half the floor pixels within 15 %, smoothed; a frame without floor
  keeps the last scale).
- **Freeze**, and **Save scan** writes the frame as a coloured PLY in the floor frame (x right, y up, -z forward).
- Read-only: the app's only request to the robot is `GET /api/frame.jpg`. It never sends a command.

## Use

```bash
cd tools/depth_bench
.venv/bin/python avp_depth/prepare.py          # models, remap table, camera, the office-walk clip (none in git)
avp_depth/check.sh                             # the app's depth code on the Mac against Python's: must agree
TEAM=T47M9TK97G avp_depth/build.sh             # build, sign, install on the paired headset; never launches it
avp_depth/build.sh sim --open-space [--table]  # the same app in the visionOS simulator (CPU model, ~3 fps)
avp_depth/build.sh fetch                       # Documents (log.jsonl: crown readings, fps, errors; scans) -> out/avp_depth
```

On the headset, open **R1 Depth** from the home view. It starts on the recording; **Enter 3D** opens the space.

**Live robot:** the bridge must listen beyond localhost with a token, e.g. `r1ai bridge ... --host 0.0.0.0 --token
<secret>` (started by the person running the robot, not by a coding session). In the app pick *Robot, live*, enter
`http://<mac>.local:8765` and the token, and Connect. Both stay on the headset (UserDefaults).

**Models** (picker): S with the 4-frame window on the Neural Engine is the default (37 ms on the headset, leaves the
GPU to rendering); S single frame on the GPU is the lowest latency (12 ms) but flickers more; B with the window on the
GPU has the best walls (50 ms). Measured in `docs/depth-models.md`.

## Files

| | |
|---|---|
| `R1Depth/DepthCore.swift` | rectification, model input, metres, floor scaling, path distance: no UI, also built by `check.sh` |
| `R1Depth/Engine.swift` | sources (recording paced to its clock, bridge polling), per-frame processing, mesh and tint, PLY, log |
| `R1Depth/Renderer.swift` | one LowLevelMesh + LowLevelTexture rewritten per frame, floor rings, path lines, dial ring |
| `R1Depth/R1DepthApp.swift`, `PanelView.swift` | the window, the progressive immersive space, the crown |
| `prepare.py`, `check.sh`, `mac_check/` | bundled data; the Swift-vs-Python check |

Depth Pro 2's weights are under Apple's research licence (non-commercial); the recording shows people in the office:
both stay out of git and on our own devices.

## State (2026-11-21)

- `check.sh`: same floor pixels, scale 0.802 vs Python's 0.801, depth within 0.18 % median, wall error 3.4 vs 3.7 %.
- Simulator (the model on the CPU, ~3 fps): the window, the 3D space (life-size and tabletop with the robot's
  footprint), the dial and path labels and the path warning run; the crown handler fires on opening (amount 0.60 ->
  2.19 m). The live path ran against a stand-in bridge on a spare port serving a robot frame: right token (floor scale
  0.78, path 1.9 m to the 2.00 m wall), wrong token and 503 give their status text, and it sent only
  `GET /api/frame.jpg`. Simulator-only flags for this: `--open-space --hide-panel --table --lift --robot URL --token T`.
- **Not yet on the headset:** the crown turning, frame rate next to rendering, a real bridge over Wi-Fi. After the
  first session, `build.sh fetch` and read `out/avp_depth/log.jsonl` (`crown` lines say whether the crown arrived).
- Reinstalling kills the app if it is open on the headset: check that nobody is using it first.
