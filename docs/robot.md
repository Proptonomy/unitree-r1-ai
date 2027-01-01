# Our robot

| | |
|---|---|
| Model | Unitree **R1 AIR**, hardware v1.0 (not the EDU: no SDK / onboard developer computer; no waist or head motors) |
| Robot name (app) | `R1_04033` |
| Serial number | `E39N1000Q5UB1F0D` |
| Firmware | v1.4.2 (checked 2026-10-24; supported by unitree_webrtc_connect 2.2) |
| Remote binding ID | `35R528` (app → Peripheral; to re-pair: change the ID, hold SELECT 3 s, restart the remote) |
| Wi-Fi AES key | obtained 2026-10-24 from the app's traffic; stored in the macOS Keychain (service `unitree-r1-aes-key`, account = serial). Never commit it |
| Robot's own Wi-Fi (AP mode) | SSID `R1_04033_ys1EhQ4T`, password `NQM2ez3nNyfk` (from `/unitree/etc/wifi/ap/hostapd.conf`, 2026-11-03 20:22); the robot is `192.168.12.1` on it. **The app regenerates both whenever the robot's Wi-Fi mode is changed** (this morning it was `R1_04033_1BSHSQsL` / `iGyeFlaXotdR`): read hostapd.conf over SSH for the current pair. The AP (`wlan1`) runs alongside the office Wi-Fi (`wlan0`). Also in the macOS Keychain (service `unitree-r1-ap`, account = SSID) |
| Office Wi-Fi (auto-connect) | `Framdrift`, profile `/unitree/etc/wifi/wpa/wpa_Framdrift_*.conf` (saved by the app), `WIFI_MODE` = `STA`. `unitree-wifi-autoconnect.service` (`/usr/local/bin/r1-wifi-autoconnect.sh`, enabled) checks `wlan0` every 12 s and rejoins the last session, then any saved `wpa_*.conf`. DHCP gives `10.68.10.69` or `.70` (sometimes both) |
| IP on the hotspot | `172.20.10.3` / `172.20.10.4` (WebRTC port 9991 answers, auth mode `data2=3` = AES key required; `unitree-wifi-autoconnect.service` auto-connects on boot) |
| Weight | **`26.45 kg` measured without battery** (`26.68 kg` in `R1_AIR.urdf`); empty wheeled EPP foam case **`7.00 kg`** + **`0.38 kg`** loose inner foam insert (**`7.38 kg`** total case); charger **`0.84 kg`**; front chest plastic cover **`0.32 kg` (`320 g`)**; single complete arm **`3.00 kg` measured** (`2.96 kg` in `R1_AIR.urdf`); battery **`~1.6 kg`**. Robot + case with inner foam is **`33.83 kg`** — removing **one arm (`-3.00 kg`)** brings the packed case to **`30.83 kg`**, and removing **both arms (`-6.00 kg`)** brings it to **`27.83 kg`** (safely under the **`32.0 kg`** airline heavy-bag limit). Removing the arms only requires a **`T-10` Torx wrench**: the arm cable plugs into a **connector mounted directly on the shoulder/arm part itself** (not on the body/torso side), so **the front chest cover does NOT need to be removed** to disconnect an arm |
| Battery pack | Model **`BT2-72`** (`33.12 V` nominal, `37.8 V` charge limit, `6000 mAh`, `199 Wh`, `9INR19/66-2`, `93.9 × 90.3 × 159 mm`, ~1.6 kg). Top recessed sticker slot measures **`60 × 65 mm` (`6.0 × 6.5 cm`)** — printable 1:1 A4 label sheet and live HTML editor in [`docs/unitree-battery-labels-60x65mm-A4.pdf`](unitree-battery-labels-60x65mm-A4.pdf) and [`docs/unitree-battery-label-editor.html`](unitree-battery-label-editor.html) |
| Official Developer Docs | Complete mirror of `support.unitree.com/home/en/R1_developer/about_R1` (+ all 52 `R1_developer` pages, diagrams, M4 mounting hole CAD dimensions, joint table & video links) in [`docs/unitree-r1-developer.md`](unitree-r1-developer.md) |

## Start (one command)

```bash
scripts/robot.sh check                 # robot reachable? key saved? port free?
scripts/robot.sh save-key <32-hex-key> # once; stored in the macOS Keychain, not in the repo
scripts/robot.sh start                 # bridge on http://127.0.0.1:8765 + opens the viewer
```

Then `claude` in this folder drives it through the MCP tools (`.mcp.json`).
Tested 2026-10-24 on the real robot over the hotspot: connected with the key, state (mode, tilt, joints)
and the head camera (1280x720, fisheye) come through.

## Driving over Wi-Fi: what we measured (2026-10-24)

- The walking mode on the AIR is `Loco20Dof` (FSM 830). Stand it up with the remote first (L2+UP, R2+A).
- `SET_VELOCITY` is refused over Wi-Fi (code 127), so the bridge emulates the remote's joystick. On the robot itself, over DDS, it answers 127 too
  (2026-12-31); [`tools/onrobot_moves/`](../tools/onrobot_moves/README.md) sends the stick signals there and starts a turn or gesture in under 0.1 s.
  [`tools/autonomy/`](../tools/autonomy/README.md) uses that to walk to another room by itself; what we learned: [autonomy-learnings.md](autonomy-learnings.md).
- Turning: 30% stick for 2.0 s turned 68 deg against 69 planned. Short commands lose ~0.25 s to ramp-up.
- Forward: **30% stick does not start walking at all**; 50% for 1 s walked about 0.3 m. The bridge
  therefore never sends less than 50% forward stick, and shortens the time instead (minimum walking speed
  is about 0.4 m/s, slightly above the 0.3 m/s cap).
- STOP during a 2 s turn: stopped after -5.5 deg instead of -69 deg.
- Sideways: not measured yet.
- Joint state arrives about once a second over Wi-Fi, so "fresh" means under 2.5 s there.
- The arm SDK is not implemented on the AIR (GET_ARM_SDK_STATUS -> 3203): arms only via built-in gestures.

## What STOP does (the viewer's STOP, Space, gamepad B, the MCP `stop` tool: all `POST /api/stop`)

1. At once: centres the sticks, ends the AI pilot, a sequence (also in the middle of a gesture step), a task, a
   taught motion and the arm stream, drops walks still queued, and mid-routine asks the robot for Lock (stand still).
   The answer comes back right away; nothing below holds it.
2. Then, in the background (`r1ai.stop_restore`, on by default, `--no-restore-on-stop` turns it off), only what the
   bridge itself started since the last stop:
   - **arms to neutral**: the arm service's `Release` action (ARM_ACTION 99, what already ends a held handshake), if
     a gesture, taught motion or arm action it sent may still be playing (sent less than ~13 s, or its length, ago);
   - **back to the FSM a routine started from** (always Lock/stance: routines start only there). On the AIR the
     stop's own Lock in step 1 is that request; the restore sends no second one and checks for 3 s that the robot
     left the routine, and says so if it didn't (then use the remote's `L2 + B`).
3. It never stands the robot up or changes its mode from a state the bridge didn't cause: seated (SitDown still
   reports FSM 830 over WebRTC; the knees and hips tell), lying, damped, zero torque, tilted past `max_tilt`, no
   fresh state, or a starting FSM it doesn't know. Then STOP only stops.

`GET /api/state` → `stop_restore` says what the last STOP did: `arms`, `fsm`, `state` (`done`, `unconfirmed`,
`refused`, `failed`, `nothing to do`) and `reason` when it restored nothing.

**Not measured on the AIR yet:** whether `Release` cuts a gesture short or waits for it, whether Lock is accepted
in the middle of a routine (the remote's emergency stop is the way out if not), and `Release` while walking (the
bridge avoids it: only within a gesture's length of sending one).

## Before the AI pilot walks it: `scripts/robot.sh walk-check`

With the bridge running and the remote in hand, `scripts/robot.sh walk-check` goes through the numbers the
code still guesses at, one step at a time, each after Enter:

- what the robot reports about itself: its motion estimate and `range_obstacle`, if the AIR sends them;
- whether `range_obstacle` sees a person at 2 m and 1 m (nothing moves);
- one 0.5 m command, then three back to back (one 1.5 m pilot step): tape-measure both;
- 90 deg left and back, against the IMU;
- STOP mid-walk: how long until it stands still;
- the video delay: the camera films a clock on the laptop screen, so frame time and clock can be compared.
  The pilot waits `--pilot-settle` (0.5 s) after a move before it looks; raise it if the delay is longer.

Results go to `~/.r1ai/robot-checks/<time>/`. Not covered: a lost connection mid-walk (do it by hand, see
the script's last step).

**Pilot steps on the real robot are capped at 0.8 m** (on the sim 1.5 m). The 1.5 m step relies on how far the AI
says the floor is clear, and that was measured on the sim's camera only. Once real frames with a tape-measured
clear distance agree, allow it: `scripts/robot.sh start <ip> --pilot-max-step 1.5`. The pilot log records the
robot's own readings with every look (`sensors`), so they can be compared with what the AI said; nothing
decides on them yet.

## Webcam poses -> gestures

The AIR can't stream arm angles, so `r1ai mimic` doesn't work on it. `r1ai poses` instead watches you
through the laptop webcam and plays the robot's matching **built-in gesture**. It only ever sends
`POST /api/gesture`, with a name from the bridge's `/api/state` `gestures` list: no walking, no arm streaming.

```bash
scripts/robot.sh start                          # bridge on :8765 (robot standing, remote in hand)
uv run r1ai poses --dry-run                     # watch what it recognises; never sends
uv run r1ai poses                               # starts PAUSED: space = live, m = mirror, q = quit
uv run r1ai poses --camera clip.mov --no-window --dry-run   # a video file, headless (events are printed)
```

| Your pose (in your torso frame, so distance and hips out of view don't matter) | Gesture |
|---|---|
| Both wrists above your head (straight arms ~35° up or more), held still | `hands_up` |
| Right wrist above your head, left hand down, held still (`--mirror`: your **left** hand, as in a mirror). A hand resting on your head doesn't count | `right_hand_up` |
| A hand at shoulder height or above, forearm up, swinging side to side (two swings of ~10 cm+ within 1.5 s) | `wave` |
| One arm reaching forward at chest height, fairly straight, other hand down | `shake_hand` |
| Both hands coming together (or held together) well in front of the chest; crossed arms don't count | `clap` |
| Both arms spread wide at shoulder height | `hug` |

Not used: `high_five` (it differs from `right_hand_up` / `shake_hand` only by how far forward the hand is,
which one camera measures poorly) and `face_wave`. With the default copy mode a raised left hand alone does nothing.

Timing: a pose must be held for 0.8 s (`--hold`; a wave fires 0.4 s after the swinging is seen). After any
gesture nothing fires for 8 s (`--cooldown`, and never before the bridge has answered) while the robot plays it, and the same gesture fires again only
after you lower both hands (neutral) for 0.3 s. The preview shows the recognised pose, the hold bar, the
cooldown and the bridge's answer: `sent`, `unconfirmed` (sent, but the robot acknowledges some gestures only
when finished; normal) or `refused` with the reason (e.g. stale state or tilted robot).
Thresholds were tuned on a guided real-webcam run (2026-10-24, laptop camera, standing ~2 m away): every
gesture fired on its prompt, and arms down, hand on head, arms crossed, left hand up and touching the chin
fired nothing. Not yet tried against the real robot.

## Root SSH access & on-robot architecture (verified 2026-10-25)

SSH is enabled on the robot (`ssh root@172.20.10.3`, authenticated via `~/.ssh/id_ed25519.pub`).
System: `Linux Unitree 5.10.176-rt86+ #143 SMP PREEMPT_RT aarch64` on the main Rockchip RK3588 SoC.

### How the factory remote shortcut works (`vui_service` / `audio_detect.py`)
Pressing **L1 + L2 + Start** twice in a row on the remote makes `/unitree/module/vui_service/bin/vui_service` announce audio-test mode in Chinese and spawn `/unitree/module/vui_service/bin/audio_detect.py` (which listens on TCP port `8888`). `unishell.py` (`~/.r1ai/tools/unishell.py`) used that helper once to enable `ssh` (`PermitRootLogin yes`) and add our SSH public key. Afterward, `pkill -f audio_detect.py` stops the audio test and closes port 8888.

To keep `/unitree/var/data/deb_update/deb_update.sh` from resetting the root password on boot:
```bash
ssh root@172.20.10.3 "sed -i '/### RoboLegion: Enable SSH access on boot up/,+1d' /unitree/var/data/deb_update/deb_update.sh"
```

### Key services running on the R1 AIR (`/unitree/module/`)

| Service / Path | Role |
|---|---|
| `/unitree/module/ai_sport/bin/r1_controller` | Main whole-body & locomotion controller (`config/real_eth0.yaml`), logs state transitions to `/unitree/module/ai_sport/build/humanoid.INFO` |
| `/unitree/module/r1_arm_example/scripts/arm_server.py` | Upper-body arm action & teach-mode server (`r1.pub.ArmSdk()` at 100 Hz, Pinocchio gravity compensation with `assets/R1_AIR.urdf`) |
| `/unitree/module/audio_hub/audio_player/audio_player_service.py` | WAV library (`/unitree/data/audio_hub/audiolib/audiofiles/*.wav`), SQLite DB (`audioLib.db`), megaphone streaming (`megaphone.py`), and `rt/api/voice/request` playback |
| `/unitree/module/chat_go/service.py` | On-robot voice assistant (`play_audio.py`, `navigation.py`, cloud TTS adapters, `vui_module/vad.onnx`) |
| `/unitree/module/vui_service/bin/vui_service` | 4-mic array, local voice commands, and system voice announcements |
| `/unitree/module/video_hub/videohub high` + `videohub_rtsp_server` | Head camera capture + local RTSP server |
| `/unitree/module/webrtc_bridge/bin/unitreeWebRTCClientMaster` | WebRTC signaling & media bridge (`src/webrtc_dds_bridge/multicast_responder.py` on UDP 10131/10134) |
| `/unitree/module/ros_bridge/ros_bridge` | ROS 2 / CycloneDDS bridge (`ros_bridge.json`) |

### CycloneDDS on the robot (no Ethernet hardware mod required over SSH)
External DDS over a cable requires soldering a JST-GH 1.25 → RJ45 adapter into the empty LiDAR port on the mainboard and running `unitree_firmware_tools` because `/unitree/etc/cyclonedds_noshm.xml` binds to `eth0` and requires Unitree's DDS security certificates (`/unitree/etc/ds/*.crt` with `/unitree/lib/libdds_security_auth.so`).

Because we have SSH on the robot over Wi-Fi, **any script run on the robot itself** with:
```bash
CYCLONEDDS_URI=/unitree/etc/cyclonedds_noshm.xml
LD_LIBRARY_PATH=/unitree/module/r1_arm_example/lib
PYTHONPATH=/unitree/module/r1_arm_example:/unitree/module/r1_arm_example/lib/python3.8/site-packages
```
automatically uses the robot's signed DDS certificates and talks to every internal DDS topic (`rt/arm_sdk`, `rt/lowstate`, `rt/api/voice/request`, `rt/api/audiohub/request`, `rt/arm_service_inbound`) over Wi-Fi with zero hardware modifications.

### Upper-body arm control & teach-mode YAML format on the R1 AIR
Although `GET_ARM_SDK_STATUS` over WebRTC returns `3203`, the R1 AIR **does** have full 100 Hz joint-level arm control on the robot via `r1.pub.ArmSdk()` (`rt/arm_sdk`).
- Whenever `arm_server.py` sets `armsdk.weight = 1.0`, `r1_controller` automatically transitions from `Locomotion20Dofs` into `LocomotionArmsdk` (`r1air_armsdk_loco_new_alljoint.onnx`), which balances the lower body while `rt/arm_sdk` drives the upper body at 100 Hz (`kp = [50, 50, 40, 40, 30]`, `kd = [2, 2, 2, 2, 2]`). When `weight` ramps back to `0.0`, it transitions back to `Locomotion20Dofs`.
  **Probably no walking in it:** in the shipping ai_sport cores (1.0.2.154 / .181) this FSM (831) overwrites the stick
  command with 0, so the robot balances in place while the arms are streamed (unitree-mujoco-web's decoded firmware,
  docs/community-firmware-and-sim.md). Not yet checked on our robot or its ai_sport version.
- **22 built-in upper-body actions** live in `/unitree/module/r1_arm_example/config/motions/unitree/*.yaml` (indexed in `/unitree/module/r1_arm_example/config/actions_list.yaml`).
- **Custom / taught actions** live in `/unitree/etc/r1_arm_example/<name>.yaml` (preserved across OTA updates). Each file is plain YAML linearly interpolated at 100 Hz by `MotionLoader` (`scipy.interpolate.interp1d`):
  ```yaml
  hold: false
  time: [0.0, 0.8, 1.6]
  q:
    # 17 values per keyframe (radians):
    # [0..4]   LeftShoulderPitch, LeftShoulderRoll, LeftShoulderYaw, LeftElbow, LeftWristRoll
    # [5..6]   0.0, 0.0 (unused wrist pitch/yaw)
    # [7..11]  RightShoulderPitch, RightShoulderRoll, RightShoulderYaw, RightElbow, RightWristRoll
    # [12..13] 0.0, 0.0 (unused wrist pitch/yaw)
    # [14..16] WaistYaw, HeadPitch, HeadYaw (0.0 on R1 AIR)
    - [0.3, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0, 0.3, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0]
  ```
- **URDF joint limits (`R1_AIR.urdf`):**
  - Shoulder pitch: `[-3.1416, +2.0944]` rad (60 Nm, 18.8 rad/s)
  - Left shoulder roll: `[-0.2269, +2.4784]` rad; Right shoulder roll: `[-2.4785, +0.2268]` rad
  - Shoulder yaw: `[-1.9199, +1.9199]` rad (33 Nm, 33.4 rad/s)
  - Elbow: `[-0.9756, +2.1852]` rad (33 Nm, 33.4 rad/s)
- **Wireless YAML upload (`file_sync.py`):** `arm_server.py` runs `ArmFileSyncService` on DDS topics `rt/arm_service_inbound` / `rt/arm_service_outbound` (`API_ID_UPLOAD_HANDSHAKE = 1001`, `API_ID_DOWNLOAD_HANDSHAKE = 1002`, `API_ID_DOWNLOAD_SLICE = 1003`, 48 KB base64-encoded `.tar.gz` slices), which extracts `.yaml` files into `/unitree/etc/r1_arm_example/` and calls `runner.refresh_custom_actions()` live.
- **Sitting mode caveat (`SitDown`):** When the robot is placed in sitting mode (`SitDown`), `LocoServer::GetFsmIdImpl` logs `FSM state name 'SitDown' not in white list, deny returning fsm_id` in `humanoid.INFO`, so `GET_FSM_ID` over WebRTC does not update and the bridge continues showing the previous `fsm_id` (`830`). Check the hip/knee angles (`left_knee ≈ 1.73 rad`, `rpy` pitch `≈ -0.42 rad`) to detect when the robot is sitting.

### Audio & speaker playback on the robot
- `audio_player_service.py` plays `.wav` files from `/unitree/data/audio_hub/audiolib/audiofiles/<uuid>.wav` via `rt/api/voice/request` (`VOICE_SERVICE_API_ID_PLAY_WAV_FILE = 1009`, `STOP_PLAYING = 1004`), and `megaphone.py` (`api_id` `4001` enter, `4002` exit, `4003` upload base64 WAV chunks) streams audio directly through `pyaudio` to the default ALSA output device.
- Measured 2026-12-31: `rt/api/voice/request` `1005` reads and `1006` sets the volume (`{"volume": 80}`; it was 20), and `1009` plays any path
  (`{"path": "/root/x.wav"}`, mono 16 kHz). ALSA `default` is a 16 kHz `dmix` shared by root's processes, so our own player and the voice service can
  both use the speaker. [`tools/onrobot_audio/`](../tools/onrobot_audio/README.md) has a player and an AirPlay receiver for playing Spotify from a Mac.
- Microphones: `arecord -D r1-record-card -f S16_LE -r 16000 -c 6`, channels 0 to 3 are the four microphones. `vui_service` holds them all the time, so
  pause it first (`mscli stopservice vui_service`, then `startservice`). Its own listening mode (`L1 + L2` on the remote) wakes on "robot" and also takes
  spoken commands, so we don't switch it on. [`tools/onrobot_audio/talk.py`](../tools/onrobot_audio/README.md) uses this to hold a spoken conversation.
- `Unitree.local` can resolve to the cable (`192.168.123.161`), Wi-Fi and hotspot (`192.168.12.1`) addresses at once. Anything the robot announces on
  the network should be tied to `wlan0`, or other devices may try an address they can't reach.

### On-robot building blocks for autonomy (measured 2026-10-30 over SSH, robot hanging in damping)
- **Odometry exists on the robot**: `state_estimator_service` publishes `rt/odommodestate` (≈90 Hz) and `rt/lf/odommodestate`
  (≈17 Hz), type `unitree_go.msg.dds_.SportModeState_`: `position` xyz (z 0.737 m while hanging), `velocity`, `yaw_speed`,
  `imu_state.rpy`. At rest it drifted 0.2 mm and 0.001° in 45 s; accuracy while walking is untested. `rt/sportmodestate` was silent in
  damping. The WebRTC backend subscribes to both (and drops the 90 Hz one once the 17 Hz one delivers) and the memory map uses
  the pose when it arrives (`state()["odom"]`, dead reckoning otherwise); whether the robot's WebRTC bridge forwards these
  topics is not verified yet. The library's `ROBOTODOM` is the Go2 lidar pose, not this.
- **Camera frames on the robot**: `rt/api/videohub/request` api 1001 → 1280×720 JPEG in `Response_.binary`, 20–30 ms.
  The physical camera is a USB "Abham" cam (`/dev/video0`, MJPG up to 1024×1280 at 15 fps, held by `videohub`).
- **No depth hardware on the AIR**: `/dev/video-left|right|dep|img` are v4l2loopback devices for the PRO/EDU stereo head
  (`r1_stereo_patch_pc1` expects a USB-network camera at 192.168.128.11 on `usb0`, which doesn't exist here).
- **NPU idle**: RK3588 NPU (3 cores, about 6 TOPS) at 0% load; `librknnrt` 2.3.2 and the RKNPU 0.8.2 driver are installed. There is no
  `rknnlite` Python package yet. The CPU already runs at load ≈8 on 8 cores (`state_estimator` 120%, `r1_controller` 75%), so on-robot vision
  should run on the NPU, not the CPU. 5.7 GB of RAM and 32 GB of disk are free, and the robot has internet over Wi-Fi.
- **CPU/RAM in the viewer** (`src/r1ai/sysload.py`, `/api/state` → `sysload`, the CPU/RAM chip next to the battery): on the Wi-Fi
  backend the bridge keeps one `ssh root@<robot>` session open running a `sh` loop at nice 19, which prints the `cpu` lines of
  `/proc/stat`, `/proc/loadavg` and `MemTotal`/`MemAvailable` every 2 s, plus one `awk` pass over `/proc/<pid>/stat` every 10 s
  for the busiest processes; usage is computed from deltas in the bridge. Nothing is installed; the loop dies with the session,
  which is closed when nobody has polled `/api/state` for 15 s.
  Cost measured in a Linux container with 400 processes: ~0.7 ms per 2 s round, ~8 ms per process scan (a shell loop took ~85 ms,
  hence awk), ~1 kB/2 s plus ~10 kB/10 s over Wi-Fi. If ssh fails it retries after 2–30 s and the chip shows n/a.
  The chip turns amber from 75 % CPU or 80 % RAM and red from 90 %; in the simulator it shows the laptop's numbers, labelled "host".
- A DDS participant from off the robot with the wrong certificates keeps trying to join (`Remote secure participant ... not allowed`).

### Fans and cooling (tested 2026-10-30, robot at `10.68.10.69`)
Goal was to quiet the fan while the robot hangs idle. Result: **the audible fan is not controllable from software.**
It keeps the same noise in damping mode (so it is not motor whine), and none of the three software fan controls changes it.
It is most likely wired straight to power; finding it needs ears next to the torso, battery and head with the covers off.

What exists and how to drive it:
- **SoC fan** (`/sys/class/hwmon/hwmon7`, name `pwmfan`, thermal `cooling_device3`). `pwm1` = 0..255, normal polarity
  (device tree cooling levels 0/150/200/255, 50 µs period). It is **not bound to any thermal zone**, so the kernel never
  turns it on; it sits at 0. Idle temperatures are 44–48 °C against a 75 °C passive trip (cpufreq throttling only).
  Setting `pwm1=150` made no audible difference (either not fitted or drowned out). Restore with `echo 0 > .../pwm1`.
- **Two main-board fans via the MCU** (`basic_service`): DDS request on `rt/api/basic_demarcate/request`,
  `api_id = 1001` (`RPC::ID_AUXILIARY_CALI`), parameter `{"mode": "fan1"|"fan2", "data": "<n>"}`, with `data` as a **string**.
  `basic.log` confirms delivery (`mode:fan1,data:10` → `external fan1 EN,cmd:10`). The values are one-shot latches with an unknown scale. The vendor
  `publisher` tool's examples are fan1=40 and fan2=70 (the boot defaults are unknown; a reboot resets the MCU).
  0, 10, 20 and 40 on both fans made **no audible change**. The same service also does joint/IMU calibration (`basic_demarcate`,
  `auxiliarycali`, `powerswitch`, `clearalllimberr`...), so never scan API ids or send unknown modes there.
  Don't run `basic_service/publisher` without reading it first: it can write `rt/lowcmd`.
- `rt/lf/mainboardstate` (`unitree_hg MainBoardState_`): `fan_state` reads `[0]*6` regardless of the commands (no tach
  reported on the AIR), `temperature[0]` ≈ 39 °C board, `value[0..2]` ≈ 36.3 V, 36.3 V, 1.3 A at idle.
  `basic_service/basic_protect.json` has a startup `fan` block (`enable: false`); it only sets fan values at boot.
- `fan_frequency` strings in `r1_controller`, `battery_guard` and `motion_switcher` are a shared message field, not a control path.
- The motion mode reads over `rt/api/motion_switcher` api 1001 → `{"form":"0","name":"ai"}`.

Note: during the test, other fan commands (fan1/fan2 = 20, then 0) arrived from somewhere off the robot. They did not come from a
process or SSH session on the robot; probably another client on DDS/WebRTC. If fan values look odd, check
`grep -a "mode:fan" /unitree/module/basic_service/basic.log`.

**Microphone A/B (2026-10-30, robot hanging in damping).** Recorded 6 s from the head mic array (`arecord -D hw:1,0 -f S16_LE
-r 48000 -c 8`; only ch 0–3 carry signal) after 8 s of settling in each state: baseline (fan1=40, fan2=70, SoC 0, recorded 4×),
SoC pwm 255, MCU fans 0/0, 100/100, 255/255, and everything 0. Result: overall level -34.6 to -37.0 dBFS **identical within ±0.1 dB**
in every state; every octave band from 20 Hz to 24 kHz is within ±1.8 dB, the same spread the four baselines show; no tonal peak
moved more than 3 dB. The mics do hear a real sound: inter-mic coherence is 0.76–0.91 below 1 kHz (acoustic, not
electrical hiss), with a steady tone at **785 Hz**, a plausible blade-pass frequency of a small fixed-speed fan (for example 7 blades at about 6,700 rpm).
Linux has no other fan control: one PWM channel (`febf0020.pwm`, the SoC fan), no fan GPIO, no fan controller on I2C
(only rk8602/rk8603 PMICs, an RTC and the audio codecs), and no fan device on USB. The SoC fan's `fan-supply` is the shared
`vcc-5v0-s` rail, so don't switch it. Conclusion: the noise comes from a fan that runs at a fixed speed in hardware. Next step is physical:
find it with covers off, then change the hardware (resistor/low-noise adapter, quieter fan) if it is safe thermally.

Recording needs the mics, which `vui_service` holds exclusively (eth0 is down, so its 239.168.123.161 multicast is not sent; `mscli`
can't reach the master socket over SSH). Kill it, record, then restart it the way it ran at boot; the supervisor does not restart it on its own:
`cd /unitree/module/vui_service/bin && /unitree/sbin/start-stop-daemon --start --background --make-pidfile
--pidfile /unitree/var/run/vui_service.pid --chdir $PWD --exec $PWD/vui_service` (it plays its startup sounds; init ends with
"Unitree vui service program finish" in `vui_log.txt`).

Raw request from the robot (cyclonedds Python + Unitree's IDL from `r1_arm_example`, the env above). The
`unitree_dds_wrapper.client.Client` helper hung; plain `DataWriter`/`DataReader` on `unitree_api.msg.dds_.Request_`/`Response_`
works if you wait about 2.5 s for discovery before writing, and resend on a timeout.

### Robot day 2026-11-03: what is on the robot (read-only checks, robot at `10.68.10.69`)

- **`arm_server.py` is modified on the robot.** `/unitree/module/r1_arm_example/scripts/arm_server.py` changed
  2026-10-26 01:25 (+0800) from the stock file, which sits next to it as `arm_server.py.bak` (2026-06-10). Not from
  this repo. The change adds a thread that binds **UDP 8891 on all interfaces** and writes `rt/arm_sdk` straight from
  each JSON packet (`{"q": [...], "weight": w}`, kp/kd fixed in the file). Unlike `onrobot/arm_relay.py`, it has no
  sender filter, no finite/limit check, no speed or weight ramp, and no freeze/hand-back when packets stop: the arms
  are released only by `weight <= 0.01`, the server's 20 s holding timeout, or leaving the FSM. The running
  `arm_server.py` (pid 1417 that day) holds 8891, so our relay cannot bind it, and `webrtc.py` already sends the
  bridge's arm stream (Rooted + Arms) to 8891. Anything on the same Wi-Fi can drive the arms through it.
- `unitree_sdk2py` is not on the robot; its Python 3.8 has `unitree_dds_wrapper` (`r1.sub.ArmSdk()`: `msg.motor_cmd[jid]`,
  `.weight`, `.write()`), which is what `arm_server.py` uses. `SdkArm` in the relay has to use that.
- Rust kernel (`libr1map-robot.so`, `scripts/build_native.sh robot`) on the robot's Python 3.8 / numpy 1.24.4:
  bit-identical grid to NumPy, 1.86 ms against 21.2 ms per frame (11.4x), robot services running (`/root/r1exp/native_check.py`).
- ai_sport: `r1_controller` md5 `7f536611…`, dated 2026-06-12 (OTA 1.4.2); the FSM configs are encrypted (`FMX`
  header). Arm-SDK nets on the robot, matched by md5 to the r1-all packs: `r1air_armsdk_loco_new_alljoint` = `831_alljoint`
  (pack source: ai_sport 1.0.2.154, the core that zeroes the stick in 831), `r1air_armsdk_loco_new` = `831_legs_new`,
  `r1air_armsdk_loco_old` = `r1air_armsdk_loco23000` (the legs-only net that walks), `locomotion_armsdk_gait/policy`
  = `locomotion_armsdk_gait`, `arm_sdk_locomotion/2026-04-07_13-26-00/policy_37k` = `816_arm_sdk`. Which of them 831
  loads is in the encrypted config; the stick test in the frame decides.

### Low-level leg control on the AIR (tested 2026-11-03, robot hanging on the stand, zero torque)

Tools: `tools/onrobot_lowlevel/`. Short version: **plain `rt/lowcmd` does not move the AIR's motors**, even with the
controller released.

- The controller's own `rt/lowcmd` (about 550 Hz, also in zero torque) is encrypted: the payload doesn't decode as
  `unitree_hg LowCmd_` (NaN, 1e29 values) and its CRC never matches (0/20), while our CRC matches Unitree's `crc32` on
  test vectors. `r1_controller` logs `Bridge::init_encrypt: Encryption initialized`, `basic_service` logs `encryption init`.
  `basic_service.json` has every `developerMode` block set to `false`.
- `rt/api/motion_switcher` works from the robot: 1001 check → `{"name":"ai"}`, **1003 release** → `{"name":""}`, the
  controller's lowcmd stops (0 Hz) and `basic_service` logs `timeout upper level data`; nothing moved. **1002 select
  `{"name":"ai"}`** brings it back (returned 7002 but check reads `ai`; lowcmd 558 Hz, `upperlevel data is ok`, ZeroTorque).
- Released, `legtest.py` sent 3,892 plain LowCmd_ frames at 200 Hz (valid CRC, `mode_machine` 2 copied from lowstate,
  motor mode 1, hip/knee kp 30-40): **no joint moved** (q constant to 4 decimals, torque under 0.25 Nm), nothing in
  `basic.log`. So the AIR's `basic_service` takes only the encrypted stream, at least after a software release.
- The remote's Debug Mode combo emulated on `rt/wirelesscontroller` (L2+R2 3 s, then L2+A) changed nothing: the controller
  stayed in ZeroTorque, so it doesn't read combos from that topic.
- **Physical remote combo (Njål, L2+R2 then L2+A, robot hanging):** this one works through the MCU: `basic.log` shows
  `L2+A` and `demacatepar now status : :10`, the controller's lowcmd stops (0 Hz), the LED config changes (no calibration
  or motor file was written), and `basic_service` itself holds the legs near 0 rad (about 2 Nm at hip pitch and ankles).
  `legtest.py` again: 3,899 valid-CRC frames at 200 Hz, **no joint moved**, and `basic.log` never logged
  `upperlevel data is ok` (it does when the controller's encrypted stream returns). Conclusion: on the AIR, `basic_service`
  accepts only the encrypted lowcmd, even in real Debug Mode. Other routes to the legs: the policy-slot hijack (our net run by `r1_controller`,
  docs/community-firmware-and-sim.md) or the encryption in `r1_controller` (`ucontrol::Bridge::init_encrypt`).

### Camera calibration, odometry and the arms in view (measured 2026-11-03, robot standing in 830)

- **Head camera:** 1.115 m from the floor to the lens (tape, pelvis z 0.713) and 17.16 deg below level at body pitch 0
  (`geometry.R1_CAM_HEIGHT_M` / `R1_CAM_PITCH_DEG`; the simulators keep 1.05 m / 20 deg, `r1_fisheye(sim=True)`).
  The pitch was fitted on a flat wall at tape distances 0.96 / 1.50 / 2.00 / 2.50 / 3.00 m (the floor-wall line's row on
  the centre column, the IMU body pitch added): 0.97 / 1.49 / 2.02 / 2.51 / 2.97 m, 0.9 % rms; a tape end on the floor at
  0.60 m comes out 0.60-0.64 m at the picture's bottom edge. The old 20 deg / 1.05 m gave 15-17 % short distances (the
  viewer's "2 m" ring sat at the true 2.4-2.5 m). **The body leans 0-8 deg forward while standing** (IMU pitch, e.g. 5.3
  deg at rest): `/api/camera/floor_rings` adds it, the viewer refreshes the rings every second. Rings measure horizontal
  floor distance from the point below the camera (a level tape from the face), not the slant line from the eye. The
  nearest floor in view is about 0.56-0.69 m away, so a 0.5 m ring is outside the picture.
- **Ground truth set:** `~/.r1ai/robot-checks/depth-gt-20261103/` (laptop only): `0N_wall_<d>m/` (12 frames + bridge state
  each, `gt.json` with the tape distance), `07/08_tape_end_*`, `hands_<gesture>/` (frames + state at ~3 Hz through a
  gesture), `body_measurements.json` (elbow to elbow 0.49 m in the neutral stance). Use it to pick and scale depth models.
- **Odometry:** state_estimator publishes `rt/odommodestate` (~500 Hz) and `rt/lf/odommodestate` (20 Hz) on the robot,
  but the AIR's WebRTC never forwards them: the whole first office walk ran on dead reckoning (`"odom": false` on every
  keyframe) and the live map and explore planner walked into walls. `src/r1ai/ssh_odom.py` relays `rt/lf/odommodestate`
  over root ssh (~11 Hz, ~40 ms old) into the backend's odom path; `R1AI_SSH_ODOM=0` turns it off.
- **The arms in the camera:** in the neutral pose they are out of view. `hands_up` (on the AIR: arms straight forward,
  shoulder pitch -0.26, elbows 0.03) puts both fists in the bottom of the picture (about x 410-770, rows 600-720 of
  1280 x 720); `hug` raises both forearms and fists into the bottom quarter at the sides (x 170-330 and 840-990, fists up
  to row ~495); `shake_hand` barely grazes the bottom centre but the body leans to balance and the view tilts. The live
  depth map and the obstacle scan see these as obstacles 0.3-0.5 m ahead: they need a self-mask from the joint state,
  and the planner's footprint needs the arms' reach (not done yet).
- **BLE Wi-Fi (`scripts/robot.sh wifi`):** `status` worked for the session that wrote it (serial read back); at 14:55 the
  same day `status` and `connect` both timed out with the robot at -72 dBm and **no connection logged** in
  `/unitree/var/log/network_manager/btgatt-server.LOG`, so the failure was before GATT (radio range or the Mac side).
  Retry with the laptop within ~2 m, `tail -f` that log on the robot while running `wifi status`, and make sure no phone
  holds the app's BLE link. `connect` is still unproven on the robot. The app sends country `NO`, connection mode 1.

### Hardware & community notes from RoboLegion Discord & Wiki (2026-10-25)
- **Mainboard & MCUs:**
  - Main compute: Rockchip **RK3588** (`Linux 5.10.176-rt86+`). Has an onboard gigabit Ethernet switch IC and 4 unused internal USB 2.0 headers.
  - Motor IO MCU: **HPMICRO HPM5361ICF1** (RISC-V) with 8 high-speed UARTs driving 6× RS485 motor bus channels at **6 Mbaud** (unencrypted CRC-framed command/response protocol; motor controller IC is MindMotion `MM32SPIN580C`).
  - Sensor MCU: **GD32F303** handling IMU (**Bosch BMI270**, heated to 80 °C via a PCB resistor PID loop), BMS (RS485 battery protocol; board has a spare 3-pin `G A B` RS485 header for a secondary battery), and LEDs.
  - Head module (PRO/EDU): **D-Robotics RDK X5** (Horizon BPU, `unitree_r1_x5_v2603`) connected to the RK3588 over internal Ethernet, running `multi_pipe_stereo_infer` (`GS130WI` stereo sensor).
- **Power & expansion ports (top/rear under cover):**
  - `XT30UPB-F 24V` (24 V / 3 A output — community members use this with a 5 V buck converter to power a Raspberry Pi 5 backpack) and `XT30UPB-F 36V` (36 V / 5 A).
  - Go2 / R1 EDU Jetson Orin backpacks are interchangeable; the 40 TOPS Orin Nano backpack can be reconfigured to 67 TOPS (`legion1581/unitree-jetpack`, branch `go2-r1`).
  - Empty 8-pin **JST-GH 1.25** LiDAR connector on the mainboard carries Gigabit Ethernet (`192.168.123.161`, T568B pinout in `unitree_firmware_tools/docs/R1_ETHERNET.md`; multiplexed, so only one Ethernet port can be plugged in at a time).
- **3D models & CAD:**
  - Community Fusion 360 assembly (`R1 Assembly.f3z`), replacement modular head shell STLs (`CameraBracket.stl`, `CameraSpacer.stl`, `HeadShellLeft/Right.stl` with M3 heat-set inserts), and rear RJ45/power panel KiCad PCB (`r1_panel.kicad_pcb`) are shared in `#r1-3d-models`.
  - Rubber fists wear quickly during floor get-ups (`Qishen` / `Tangxia`) or acrobatics; 3D-printed TPU fists are recommended if running floor routines.

## How we connect

Over Wi-Fi with the Unitree app's protocol (`--backend webrtc`). See the README, "Start the real robot".
Close the Unitree app on the phone first: the robot accepts one Wi-Fi client at a time.

```bash
export UNITREE_AES_128_KEY=<key>
uv run r1ai bridge --backend webrtc --robot-ip <robot IP>
# or let it find the robot on the Wi-Fi by serial number:
uv run r1ai bridge --backend webrtc --serial E39N1000Q5UB1F0D
```

## Getting the AES key

Fetching it from the Unitree cloud (`unitree-fetch-aes-key`) is blocked by Unitree's bot protection
as of 2026-10-24 ([unitree_webrtc_connect#65](https://github.com/legion1581/unitree_webrtc_connect/issues/65)).
Once the cloud works again:

```bash
uv run unitree-fetch-aes-key --email <Unitree account> --device-type R1 --sn E39N1000Q5UB1F0D --quiet
```

Or read it from the Unitree app's own traffic (the app gets past the bot protection), with
`scripts/mitm_unitree_key.py`. Steps are in the script's docstring and below under "Key via the app".

Request to send to the seller or Unitree support:

> Hi, we have a Unitree R1 (serial: E39N1000Q5UB1F0D). We'd like to connect to it from a laptop over
> the local network using the same WebRTC connection as the Unitree Explore app. R1 firmware requires
> the per-device AES-128 key for this (the one stored on the robot at `/unitree/etc/key/aes_key.bin`).
> Fetching it through the cloud API currently fails for us with HTTP 567. Could you send us the AES key
> for this robot? Thanks!

## Wi-Fi over BLE (`scripts/robot.sh wifi`) — put the robot on a network like the app

The Unitree app sets the robot's Wi-Fi over Bluetooth LE. `scripts/robot.sh wifi` does the same
from the laptop, so you can move the robot to a new network without the phone. Code: `src/r1ai/ble_wifi.py`
(bleak for BLE, `cryptography` for AES-GCM; `uv sync --extra ble`). Tests: `tests/test_ble_wifi.py` (stubbed
robot, no hardware). macOS asks the terminal for Bluetooth access on first use
(System Settings > Privacy & Security > Bluetooth); without it, scan returns nothing.

```bash
scripts/robot.sh wifi scan                      # find the robot over BLE (no key needed)
scripts/robot.sh wifi status                    # handshake + read its time/serial/AP-MAC (read-only)
scripts/robot.sh wifi connect Framdrift '<pw>'  # provision a Wi-Fi (STA) network   <-- see the warning
```

**Warning — provisioning drops the live connection.** Applying a network (the 0x06 step below) runs
`wpa_connect.sh -i wlan0 -S` (brings `wlan0` down) and then `mscli restart webrtc_multicast_responder`
+ `robot_state`. That kills whatever WebRTC/bridge session is holding the robot. Only provision when no
bridge is running and nobody is driving — never while `scripts/robot.sh start` is up. `scan` and `status`
are safe anytime (BLE on `hci0` is independent of Wi-Fi/WebRTC).

### The protocol (reverse-engineered from the robot's `btgatt-server`, firmware 1.4.2)

GATT service `0xFFE0`; write commands to `0xFFE2` (write-with-response), enable notifications on `0xFFE1`
(CCC `0x2902`) for replies. The robot advertises device name `R1_04033` and 16 bytes of manufacturer data
(= the serial). The remote also advertises, as `Unitree-<binding id>` — ignore it.

Every message is one AES-128-GCM-encrypted, checksummed frame. **The key is `/unitree/etc/key/aes_key.bin`
— the same 16-byte key the WebRTC backend uses** (macOS Keychain, service `unitree-r1-aes-key`). No key
exchange is needed; the handshake is only a freshness check. Outer frame (both directions), no length prefix:

```
[nonce_len=0x0C][nonce:12][tag_len=0x10][tag:16][ct_len:1][ciphertext][checksum:1]
```

`checksum` is the two's complement of the sum of every earlier byte (so the whole frame sums to 0 mod 256).
The ciphertext decrypts (12-byte nonce, 16-byte tag, no AAD) to a checksummed inner frame:

```
[marker][inner_len:1][instruction:1][data...][checksum:1]
```

`marker` is `0x52` for laptop→robot commands, `0x51` for robot→laptop replies; `inner_len = len(data)+4`.
The robot echoes the command's instruction in its reply. Instructions:

| Instr | Meaning | Command data | Reply data |
|---|---|---|---|
| `0x0B` | ask for timestamp | — | robot unix time, 8 bytes big-endian |
| `0x0C` | handshake | `robot_time + 1`, 8 bytes big-endian | status |
| `0x02` | serial number | — | ascii serial (needs handshake) |
| `0x07` | AP interface MAC | — | 6 MAC bytes (needs handshake) |
| `0x03` | set Wi-Fi mode | `[mode]` (1=AP, 2=STA); resets ssid/pass | status |
| `0x04` | set SSID | `[seq][total][ssid chunk]` | status |
| `0x05` | set password | `[seq][total][password chunk]` | status |
| `0x06` | set country + **apply** | `[cc0][cc1][flag]` | status (1 = applied) |

`0x02`–`0x07` are refused until a `0x0C` handshake has succeeded. Provisioning order is
`0x0B → 0x0C → 0x03(mode) → 0x04(ssid) → 0x05(pass) → 0x06(country, applies)`.

**Validated live 2026-11-03** (read-only): `scan` found `R1_04033`; `status` handshook and read back the
serial `E39N1000Q5UB1F0D` and AP MAC. The provisioning (write) path reuses that same proven codec and is
unit-tested, but was **not** run against the robot — the only safe write test (re-provisioning Framdrift in
STA) still bounces `wlan0` and restarts the WebRTC responder, which would drop the live bridge. Run it only
with the bridge down.

## Remote control (from MYBOTSHOP's R1 manual)

| Buttons | Does |
|---|---|
| `L2 + UP` | Standing preparation (hold the rear shoulder handle: it can't balance yet) |
| `R2 + A` | Walking mode: balances by itself; let go. The laptop needs this mode to walk |
| hold `L2 + B` > 5 s | **Emergency stop**: damping, sinks to the ground |
| `L2 + Y` | Zero torque (only lying on its back, at shutdown) |

Start from lying on its back or hanging in a frame, not from sitting.

The app's Peripheral → **Remote testing** page shows each button press live: a quick way to check the remote works before standing the robot up.

## Key via the app (mitmproxy)

Laptop and phone on the **same** Wi-Fi (not the phone's own hotspot).

1. Laptop: `mitmdump -q --listen-port 8080 --allow-hosts 'unitree\.com' -s scripts/mitm_unitree_key.py`
2. iPhone: Settings → Wi-Fi → (i) on the network → Configure Proxy → Manual → server = laptop's Wi-Fi IP, port 8080.
3. iPhone Safari: open `http://mitm.it`, tap the Apple icon, allow the profile download. Settings → Profile Downloaded → Install.
   Then Settings → General → About → Certificate Trust Settings → turn on mitmproxy.
4. Open the Unitree app (log out and in, or reopen the robot list). The laptop prints the serial and `AES key`.
5. **Undo afterwards:** proxy back to Off; Settings → General → VPN & Device Management → mitmproxy → Remove Profile.
