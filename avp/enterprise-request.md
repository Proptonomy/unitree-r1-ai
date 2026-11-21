# Vision Pro Enterprise API Request (Submitted 2026-11-21)

- **Status:** **Submitted** on 2026-11-21 by Mathias Haugsbø (Account Holder, `Proptonomy AS` — Team `T47M9TK97G`)
- **Apple Request ID:** **`ZCR5SX97HF`**
- **Portal form:** <https://developer.apple.com/contact/request/enterprise-apis-visionos/>
- **Licence type:** **For development only** (team-level across Proptonomy's registered test devices and visionOS apps)
- **Registered Bundle IDs in App Store Connect:**
  - `ai.proptonomy.avpcapture` (`Proptonomy AVP Capture` — ID `C42RM6XPZC`)
  - `ai.proptonomy.g1sim` (`Proptonomy Robot World` — ID `64R5DDT95P`)
  - `ai.proptonomy.g1house` (`Proptonomy G1 House` — ID `W72732898D`)

## Requested visionOS Enterprise Entitlements

1. **Main camera access** (`com.apple.developer.arkit.main-camera-access.allow`) — Computer Vision/ML + Camera capture to device (`cam_left.mov`, `cam_right.mov`, per-frame intrinsics/extrinsics in `*.frames.jsonl`)
2. **Camera Region** (`com.apple.developer.arkit.camera-region.allow`) — Stabilized close-up spatial crops for manipulation inspection
3. **Passthrough in screen capture** (`com.apple.developer.screen-capture.include-passthrough`) — Record and stream composited physical room + digital robot/hand HUD overlays
4. **Spatial barcode & QR code scanning** (`com.apple.developer.arkit.barcode-detection.allow`) — 3D spatial localization of calibration fiducials on props and robot docks
5. **Increased performance headroom** (`com.apple.developer.sustained-execution`) — Extra CPU/GPU headroom for simultaneous MuJoCo physics, 90 Hz stereo HEVC capture, and ARKit scene reconstruction
6. **Object tracking parameter adjustment** (`com.apple.developer.arkit.object-tracking-parameter-adjustment.allow`) — Tunable 6-DOF known-object tracking for robot end-effectors and props
7. **Follow Mode** (`com.apple.developer.window-follow-mode`) — Keep operator telemetry & capture HUD following across rooms
8. **Nearby Sharing for Enterprise** (`com.apple.developer.arkit.shared-coordinate-space.allow`) — Multi-device coordinate frame sync across test-room rigs

## Activation Steps Once Apple Approves `ZCR5SX97HF`

1. Open **Certificates, Identifiers & Profiles → Services → Enterprise APIs for visionOS** at <https://developer.apple.com/account/resources/services/list> and download `Enterprise.license`.
2. Place it at `avp/app/AVPCapture/Enterprise.license` (gitignored — keep out of git).
3. Rebuild and install onto the Vision Pro with camera + enterprise entitlements enabled:

```bash
AVP_CAMERA=1 avp/app/build.sh
```

`AVP Capture` will automatically report `"Main stereo cameras: licensed + 3D room mesh"` and record `cam_left.mov`, `cam_right.mov`, `cam_left.frames.jsonl`, `cam_right.frames.jsonl`, `scene.ply`, `scene.json`, and `tracks.avp` in every take.
