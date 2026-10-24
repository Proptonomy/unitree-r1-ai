# unitree-r1-ai

Drive a **Unitree R1** humanoid from a laptop, let **Claude Code or Codex** see through its head camera and walk it around, and make it **copy your arm movements from a webcam**.

```
 laptop (everything runs here)                                   robot (nothing installed)
┌──────────────────────────────────────────────────┐            ┌───────────────────────────┐
│ browser viewer ─┐                                │   Wi-Fi    │ Unitree's own services    │
│ Claude / Codex ─┼─ HTTP ─▶ r1ai bridge ──────────┼── WebRTC ─▶│  (same as the phone app): │
│  (r1ai mcp)     │          limits, stop, watchdog│  or cable  │  camera, walking, gestures│
│ r1ai mimic ─────┘                                │  (DDS SDK) │  arm joints (cable, EDU)  │
└──────────────────────────────────────────────────┘            └───────────────────────────┘
```

Everything talks to the robot through one small HTTP **bridge**, which runs on your laptop. All the safety limits live there, so it doesn't matter whether a person, a script or an AI sends the command.

| Part | What it does |
|---|---|
| `r1ai bridge` | HTTP API and browser viewer. Clamps speeds, caps each walk command to a few seconds (the robot stops by itself), streams arm targets at 50 Hz with speed limits and a watchdog, refuses to walk when the robot is tipped over. `--backend sim` runs a simulated R1 in a small room. |
| `r1ai mcp` | MCP server for Claude Code / Codex: `look`, `move`, `look_direction`, `stop`, `gesture`, `get_state`. Each movement returns a fresh camera image. |
| `r1ai mimic` | Webcam → MediaPipe Pose → inverse kinematics on the R1's real arm geometry → arms, waist and (optionally) head follow you. |

> **Status:** everything is tested against the simulator (50 tests, including a real MCP client driving the sim, both robot backends against stubbed libraries, and the failure cases from an independent review). The robot backends follow Unitree's official R1 examples and the app protocol library's R1 examples, but **have not run on a real robot yet**. Follow [Connecting to the real robot](#connecting-to-the-real-robot-two-ways-both-from-the-laptop), with the robot hung up and the remote in hand.

## Quick start (simulator, no robot needed)

```bash
git clone https://github.com/mathiash98/unitree-r1-ai && cd unitree-r1-ai
uv sync --all-extras          # or: python -m venv .venv && .venv/bin/pip install -e '.[mcp,mimic,camera,dev]'
uv run r1ai bridge            # simulated R1 at http://127.0.0.1:8765
```

Open <http://127.0.0.1:8765>: camera, top-down map, the robot's upper body, and W/A/S/D/Q/E driving (space = stop).

**Scripted demo:** `uv run python scripts/demo.py` while the page is open. The robot looks around, finds the red pillar using only its camera and walks up to it, then runs through arm poses (including a clap that the self-collision guard stops) and waves.

**Let Claude drive it:** start `claude` in this folder. The `.mcp.json` here registers the `unitree-r1` MCP server. Then try *"look around and walk to the red pillar"*.

**Copy your arms:** `uv run r1ai mimic`. It starts **paused**; press space to go live, `m` for mirror mode, `q` to quit. On macOS, allow camera access for your terminal.

## Connecting to the real robot: two ways, both from the laptop

Our robot (serial, variant, key status, remote buttons): [docs/robot.md](docs/robot.md).

| | **Wi-Fi (like the Unitree app)** — `--backend webrtc` | **Ethernet cable (Unitree SDK)** — `--backend unitree` |
|---|---|---|
| Installed on the robot | nothing | nothing (the SDK runs on the laptop) |
| Which R1 | AIR, PRO, EDU | EDU only |
| Head camera | yes, the app's video stream | no (it is wired to the robot's own computer) |
| Walking, modes, robot state | yes | yes |
| Gestures | the app's set: wave, handshake, high five, clap, hands up… | wave, handshake |
| Direct arm/waist/head control (webcam mimic, `look_direction`) | no | yes |
| Laptop | macOS or Linux | macOS or Linux (`scripts/setup_sdk_laptop.sh`) |

Start with **Wi-Fi**: it gives Claude the camera, works on every R1 and needs no cable. Use the cable later for the webcam mimic.

The **physical remote keeps working** either way. It's a separate radio to the robot's own controller, and **L2 + B (hold) = damping stop** works whatever the laptop is doing. Untested until you try it: whether joystick and laptop commands mix (don't drive with both at once), and the order of priority when the laptop holds the arms (cable mode) and you press L2 + B. Check both with the robot hung up.

### Wi-Fi setup (`--backend webrtc`)

1. **Close the Unitree app on your phone.** The robot accepts one Wi-Fi client at a time.
2. **Same network:** put the robot on your Wi-Fi with the app (then find its IP in the app or your router), or join the robot's own hotspot with the laptop (then leave out `--robot-ip`).
3. **Install the Wi-Fi library and get the robot's key** (once). The key is per robot; the tool fetches it from your Unitree account:
   ```bash
   brew install portaudio                          # macOS; Linux: sudo apt install portaudio19-dev
   uv pip install unitree_webrtc_connect           # or: uv sync --all-extras
   uv run unitree-fetch-aes-key --email <your Unitree account email> --device-type R1
   ```
   Keep the 32-character key out of the repo, e.g. in your shell profile: `export UNITREE_AES_128_KEY=<key>`.

   **Known blocker (checked 2026-10-24):** Unitree's cloud login answers this tool with a bot-protection page (HTTP 567), so the fetch fails for everyone at the moment ([unitree_webrtc_connect#65](https://github.com/legion1581/unitree_webrtc_connect/issues/65)). Until that's fixed, ask your reseller or Unitree support for the robot's WebRTC AES key (it's per robot; quote the serial number), or pass `--token <access token>` if you have one from the app.
4. **Start the bridge** and open <http://127.0.0.1:8765>:
   ```bash
   uv run r1ai bridge --backend webrtc --robot-ip <robot IP>
   ```
   Check that the camera shows, the mode reads correctly, and the angles in the state panel change when someone moves an arm. Then stand the robot up and put it in walking mode **with the remote**, and tap W.
5. **Claude:** start `claude` in this folder and ask it to look around.

This uses [unitree_webrtc_connect](https://github.com/legion1581/unitree_webrtc_connect) (MIT), which speaks the app's protocol, including the per-device key that R1 firmware requires. Walking still goes through `SET_VELOCITY` with a duration, so the robot stops by itself after each step.

### Cable setup on the laptop (`--backend unitree`, R1 EDU)

1. Ethernet cable from the laptop to the robot. Give that port the manual address `192.168.123.222`, mask `255.255.255.0`. `ping 192.168.123.164` should answer.
2. Install Unitree's SDK into this project (builds CycloneDDS; tested on macOS):
   ```bash
   bash scripts/setup_sdk_laptop.sh
   ```
3. Start the bridge on that interface (the one with `192.168.123.222` in `ifconfig`, e.g. `en6`):
   ```bash
   uv run r1ai bridge --backend unitree --iface en6 --camera none
   ```
   If the state never shows "connected", start it with `CYCLONEDDS_HOME="$PWD/.deps/cyclonedds/install"` set. If it's still not connected, macOS multicast on that adapter is the likely culprit: a Linux machine on the same cable is the fallback.
4. Continue with the checks below, from step 6 (arms).

## First time on the real robot (bridge on the robot's Jetson, EDU)

You only need this if you want the bridge *on the robot* (for example, to reach the head camera over the SDK while using the cable). The laptop setups above are simpler.

Do these in order, with the robot hung in its gantry or held by someone, and a second person holding the remote. **Emergency stop: hold L2 + B for 5 s** (damping; the robot sinks to the ground).

1. **Look at what's on the Jetson.** Connect the laptop to the robot network (Ethernet, static IP `192.168.123.222/24`), then:
   ```bash
   scp scripts/robot_check.sh unitree@192.168.123.164: && ssh unitree@192.168.123.164 bash robot_check.sh
   ```
   It prints the OS and Python version, whether `unitree_sdk2py` with R1 support is installed, the network interface on `192.168.123.x`, the camera devices and whether `rt/lowstate` is arriving. It doesn't change anything.

2. **Install the SDK on the Jetson** if it's missing. Follow [unitree_sdk2_python's install steps](https://github.com/unitreerobotics/unitree_sdk2_python#installation). This is not a one-liner: it needs CycloneDDS **0.10.x** built from source and `CYCLONEDDS_HOME` set before `pip install -e .`. Use a checkout from `master`, since R1 support (`unitree_sdk2py/r1`) is recent.

3. **Install the bridge on the Jetson.** It works on Python 3.8+, so Ubuntu 20.04 / JetPack 5 is fine:
   ```bash
   git clone https://github.com/mathiash98/unitree-r1-ai && cd unitree-r1-ai
   pip3 install -e '.[camera]'     # or use the system python3-opencv instead of the camera extra
   ```

4. **Start the bridge in read-only fashion first.** Don't send commands yet; check that the state looks right:
   ```bash
   r1ai bridge --backend unitree --iface eth0 --camera none --host 0.0.0.0 --token <pick-one>
   ```
   From the laptop, open `http://192.168.123.164:8765/?token=<token>`. The mode, IMU angles and joint angles should update, and the stick figure should match the robot's real arm pose. If the arms in the figure are wrong, **stop here**: the joint map or signs are off.

5. **Camera.** Use the device `robot_check.sh` found, e.g. `--camera /dev/video0`. If the frame shows both eyes side by side, add `--camera-split left`.

6. **Arms.** With the robot standing, in the viewer's state panel compare the measured joints. Then send one small target and watch it ramp in slowly (1 s blend, ≤1.5 rad/s):
   ```bash
   curl -XPOST -H 'X-R1-Token: <token>' -H 'content-type: application/json' \
     http://192.168.123.164:8765/api/head -d '{"yaw_deg": 15, "hold_s": 3}'
   ```
   The head (then arms) should move gently and hand back to the robot about 2 s after the hold ends. The R1's arm_sdk weight lives in `LowCmd.mode_pr` (0–100); see `src/r1ai/backends/unitree.py`.

   **Crash test, before using the mimic:** with the arms held (e.g. `hold_s: 20`), `kill -9` the bridge and watch the robot. Ctrl-C hands the arms back cleanly, but a crash or power blip leaves the last command (full arm weight) with nothing after it, and what the R1 does then is unknown. If the arms stay frozen under our gains instead of returning to the robot, keep that in mind (and tell whoever maintains this) before streaming from a webcam.

   **If nothing moves:** first try copying `low_state.mode_machine` into the arm `LowCmd` before publishing. Unitree's low-level examples do this, but their R1 arm_sdk example doesn't, so whether the arm path needs it is unknown until it's tried on the robot.

7. **Walking.** Get the robot into locomotion mode with the remote (or start the bridge with `--allow-modes` and use `/api/mode`; Unitree says the robot must be hung up and in stance before `locomotion`). Then tap W in the viewer. Each command is at most 2 s and 0.3 m/s by default.

Only after all of that: connect Claude Code or the webcam mimic.

## Claude Code and Codex

**Claude Code:** `.mcp.json` in this repo starts the MCP server with `uv`. Point it at the robot with an environment variable:

```bash
R1AI_BRIDGE_URL=http://192.168.123.164:8765 R1AI_TOKEN=<token> claude
```

**Codex:** add to `~/.codex/config.toml`:

```toml
[mcp_servers.unitree-r1]
command = "uv"
args = ["run", "--project", "/path/to/unitree-r1-ai", "--extra", "mcp", "r1ai", "mcp"]
env = { R1AI_BRIDGE_URL = "http://192.168.123.164:8765", R1AI_TOKEN = "<token>" }
```

Tools the AI gets:

| Tool | What it does |
|---|---|
| `look(width)` | Camera image plus a one-line status |
| `move(forward_m, left_m, turn_deg)` | Relative move as one velocity command, then a fresh image. Big requests are shortened to one capped command, and the reply says so. |
| `look_direction(yaw_deg, pitch_deg)` | Turns only the head, then an image |
| `stop()` | Stops walking |
| `gesture(name)` | `wave`, `shake_hand` (`wave_and_turn` is left out: it turns the body outside the walk caps) |
| `get_state()` | Full state from the bridge |
| `set_mode(name)` | Only if `R1AI_ALLOW_MODES=1`. Off by default. |

The AI is slow compared with the robot: every look-think-act step takes seconds. It works for "walk to the door in small steps", not for anything dynamic. Movement is open loop (no odometry), so the AI is told to check with the camera instead of trusting distances.

## Webcam mimic

```bash
uv run r1ai mimic --bridge http://192.168.123.164:8765 --token <token>        # copy (your left arm → its left arm)
uv run r1ai mimic --mirror                                                    # mirror (face the robot)
uv run r1ai mimic --head                                                      # also the head (noisier)
uv run r1ai mimic --dry-run                                                   # just watch the tracking
```

How it works: MediaPipe gives 3D body landmarks. We build a torso frame from your shoulders (and hips if they're visible; sitting at a laptop, it assumes you're upright), take the directions of your upper arm and forearm, and solve the R1's arm inverse kinematics on its URDF geometry (warm-started, about 7 ms per frame). The bridge then limits every joint to 1.5 rad/s, ramps control in and out, freezes the arms if targets stop for 0.5 s and hands them back to the robot after 2 s.

**Legs are not copied, on purpose.** Sending leg angles straight to a humanoid makes it fall. The robot's own controller keeps balancing while the arms, waist and head follow you. Whole-body imitation needs a trained balance policy (see HumanPlus, OmniH2O, GMR), which is a separate project.

## Safety design

- Speed caps: 0.3 m/s forward, 0.2 m/s sideways, 0.6 rad/s turning (all flags on `r1ai bridge`).
- Every walk command carries a duration of at most 2 s, which the robot enforces itself. If the laptop, network or AI dies mid-step, the robot stops.
- STOP always wins: walk requests that were waiting when a stop arrived are dropped, and so is any walk that waited more than 0.5 s behind a slow call. If the robot doesn't confirm a stop, the API returns an error and the AI is told to use the e-stop.
- No continuous-move commands and no `zero_torque` anywhere. Mode changes are off unless `--allow-modes`.
- Walking and gestures are refused when body roll or pitch is over 0.6 rad, or when the robot's state is missing or stale.
- NaN and Infinity are rejected everywhere (JSON allows them; a NaN would otherwise slip past every `min`/`max` limit).
- Arm targets stay 0.05 rad inside the URDF joint limits; the waist is limited to ±0.6 rad and the head to ±69°/±29°.
- Self-collision guard: on every 50 Hz step, a capsule model checks the forearms against the torso, the head and each other. A step that would bring them too close is not taken; the arm stops at the boundary and can always move away. It is deliberately conservative: claps and crossed arms are stopped too.
- Arm control only takes over from fresh joint readings (under 0.5 s old), never holds for more than 30 s per request, and hands back 2 s after the last request.
- Arm streaming never calls `MotionSwitcher.ReleaseMode`, so the balance controller stays active.
- Ctrl-C stops the robot and hands the arms back within about 3 s, even with viewers connected.
- Without `--token`, the bridge listens on localhost only unless you pass `--host`, and then it warns.

None of this replaces a person with the e-stop and an open area.

## Conventions

Robot frame: x forward, y left, z up. Positive turn = left. Joint signs follow the URDF: negative shoulder pitch raises the arm forward, positive roll on the left arm (negative on the right) lifts it sideways, **elbow 0 is a 90° bend** with the forearm pointing forward, and the arm is straight near +π/2. Head pitch positive = look down.

## Development

```bash
uv run pytest                 # 50 tests; the MCP test starts a real bridge and MCP client
```

Layout: `src/r1ai/joints.py` (R1 joint map, limits, gains), `kinematics.py` (FK/IK from the URDF), `safety.py`, `arm_control.py`, `backends/{sim,unitree}.py`, `bridge/` (FastAPI and viewer), `mcp_server.py`, `mimic/`.

Joint indices, gains and geometry come from Unitree's BSD-3-Clause repositories; see [NOTICE](NOTICE).
