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
