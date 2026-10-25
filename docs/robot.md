# Our robot

| | |
|---|---|
| Model | Unitree **R1 AIR**, hardware v1.0 (not the EDU: no SDK / onboard developer computer; no waist or head motors) |
| Robot name (app) | `R1_04033` |
| Serial number | `E39N1000Q5UB1F0D` |
| Firmware | v1.4.2 (checked 2026-10-24; supported by unitree_webrtc_connect 2.2) |
| Remote binding ID | `35R528` (app → Peripheral; to re-pair: change the ID, hold SELECT 3 s, restart the remote) |
| Wi-Fi AES key | obtained 2026-10-24 from the app's traffic; stored in the macOS Keychain (service `unitree-r1-aes-key`, account = serial). Never commit it |
| IP on the hotspot | `172.20.10.4` (seen 2026-10-24; WebRTC port 9991 answers, auth mode `data2=3` = AES key required) |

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
- `SET_VELOCITY` is refused over Wi-Fi (code 127), so the bridge emulates the remote's joystick.
- Turning: 30% stick for 2.0 s turned 68 deg against 69 planned. Short commands lose ~0.25 s to ramp-up.
- Forward: **30% stick does not start walking at all**; 50% for 1 s walked about 0.3 m. The bridge
  therefore never sends less than 50% forward stick, and shortens the time instead (minimum walking speed
  is about 0.4 m/s, slightly above the 0.3 m/s cap).
- STOP during a 2 s turn: stopped after -5.5 deg instead of -69 deg.
- Sideways: not measured yet.
- Joint state arrives about once a second over Wi-Fi, so "fresh" means under 2.5 s there.
- The arm SDK is not implemented on the AIR (GET_ARM_SDK_STATUS -> 3203): arms only via built-in gestures.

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

## Root access: UniShell (not done yet)

https://wiki.robolegion.com/en/r1/jailbreak/unishell (RoboLegion, read 2026-10-25). Our robot matches what it
supports: **R1 AIR, firmware 1.4.2** (the page lists AIR and PRO on 1.4.2 only). It's one Python script,
`unishell.py`, run from the laptop with the robot's IP. You press **L1 + L2 + Start** on the remote twice in a
row, which starts a shell helper on the robot (via `vui_service`). The script then turns on root SSH:
`PermitRootLogin yes`, the ssh service enabled on every boot, and a **published root password**
(`robolegion`).

If we do it:
- change the root password right after the first login; until then anyone on the same Wi-Fi can log in as root;
- it edits the robot's system files: expect a firmware update to undo or block it, and check whether it voids
  the warranty first;
- what root would give us is untested. Possibly Unitree's DDS topics on the robot itself (the Wi-Fi path has
  no arm control and refuses `SET_VELOCITY`), but the arm SDK answered "not implemented" (3203) on the AIR, so
  arm control may still not be there.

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
