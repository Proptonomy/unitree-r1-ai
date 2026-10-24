# Our robot

| | |
|---|---|
| Model | Unitree R1, **not the EDU** (no SDK / onboard developer computer) |
| Exact variant | unknown yet (AIR or Basic): check in the Unitree app |
| Serial number | `E39N1000Q5UB1F0D` |
| Firmware | unknown yet: check in the Unitree app |
| Wi-Fi AES key | **not obtained yet**. Never commit it here: keep it in `UNITREE_AES_128_KEY` |
| IP on our Wi-Fi | unknown yet |

## How we connect

Over Wi-Fi with the Unitree app's protocol (`--backend webrtc`). See the README, "Wi-Fi setup".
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
