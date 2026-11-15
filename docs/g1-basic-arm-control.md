# Enabling Arm, Whole-Body & Hand Control on the Unitree G1 Basic for Commercial Cleaning

**Date:** 2026-11-13
**Context:** Synthesized from RoboLegion (`#g1-general`, `#g1-reverse-engineering`, `#g1-jailbreak`), `legion1581/unitree_firmware_tools` (`v2`), public G1 security disclosures, our R1 AIR on-robot findings ([docs/robot.md](robot.md)), and our G1 cleaning & hand simulations ([docs/g1-whole-body-control.md](g1-whole-body-control.md), [docs/hand-sweep.md](hand-sweep.md), [docs/pillowcase-hands.md](pillowcase-hands.md)).

---

## 1. Executive Summary & Go/No-Go Gate

Out of the box, Unitree sells the **G1 Basic ("G1 AIR", 23-DOF)** with secondary development locked: CycloneDDS enforces `<Security>` certificates, `basic_service` encrypts `rt/lowcmd`, and `master_service` disables the Sport API endpoint (`7109` / `enable_arm_sdk`) so publishing to `rt/arm_sdk` produces zero torque (`ai_sport` keeps motor ownership).

**Can we unlock full arm, whole-body, and hand control on our G1 Basic for commercial cleaning?**
- **Yes — if the robot's firmware is `1.4.0` through `1.5.4`.** Once rooted and patched with `legion1581/unitree_firmware_tools` (`v2`), CycloneDDS opens, `rt/lowcmd` switches to plaintext CDR, and SDK arm/body control works over Ethernet (`192.168.123.161`) or from on-robot processes just like on an EDU.
- **No (currently blocked for low-level body SDK) — if the robot ships on or updates to `1.5.5.0` or `1.5.6+`.** Unitree patched the public owner-root entry points around 2026-09-01 in `1.5.5.0` (confirmed failing on `1.5.6` in `#g1-jailbreak` on 2026-11-13), and `unitree_firmware_tools` `v2` only has verified packages up to `1.5.4`.
- **Dexterous hands work regardless of body edition:** On the G1, hands (BrainCo Revo 2, Inspire RH56, Dex3-1) connect via an external cable to a **USB-UART / RS-485 converter**, not an internal locked arm bus. Driven from a backpack Jetson (or unlocked PC1 USB), hand control is completely independent of Unitree's body firmware.

### Software-Unlockable vs Fixed Hardware Differences (G1 Basic vs G1 EDU)

`basic_service` loads motor parameters by `machine_type`, and the Basic edition has physically different hardware in four places. Unlocking secondary development **does not** turn the hardware into a 29-DOF EDU:

| Capability / Spec | Stock G1 Basic (AIR) | Unlocked G1 Basic (`≤ 1.5.4`) | G1 EDU (U2+ / 29-DOF) | Impact on Commercial Cleaning |
|---|---|---|---|---|
| **Secondary Dev / DDS** | Locked (`<Security>`, encrypted `rt/lowcmd`, no API 7109) | **Unlocked** (`dds: open`, plaintext `rt/lowcmd`, `rt/arm_sdk`) | Native open | Full SDK control once unlocked |
| **Total Body DOFs** | **23 DOF** (`mode_machine = 4`) | **23 DOF** (`mode_machine = 4`) | **29 DOF** (U1 = 23 DOF) | Must zero-pad/disable 6 absent slots (see §5) |
| **Waist DOFs** | **1 DOF** (`waist_yaw` only) | **1 DOF** (`waist_yaw` only) | **3 DOF** (`yaw`, `roll`, `pitch`) | No `waist_pitch` lean; crouch + hip/ankle lean needed for low beds |
| **Arm DOFs (per arm)** | **5 DOF** (ends at `wrist_roll`, 25 N·m) | **5 DOF** (ends at `wrist_roll`, 25 N·m) | **7 DOF** (+ `wrist_pitch`, `wrist_yaw` at 5 N·m) | Mount hands on a **`+25°..+30°` angled flange**; avoids EDU's 5 N·m wrist slip limit |
| **Peak Knee / Leg Torque** | **90 N·m** | **90 N·m** (physical motor limit) | **120 – 139 N·m** | Cap sim torque limits to 90 N·m before deploying crouch/walk policies |
| **Onboard Compute** | **PC1 only** (RK3588, `192.168.123.161`) | **PC1** + unlocked USB + D435i | PC1 + **PC2 Jetson Orin** (`192.168.123.164`) | Add external Jetson Orin backpack (or run thin relay on PC1) |

---

## 2. Phase 0: Unboxing & Firmware Quarantine (Do This First)

Unitree can deliver OTA updates when the robot has internet access, and updating past `1.5.4` closes the known root path.

1. **Quarantine the network before first boot:**
   - Use an **offline router / isolated VLAN** or a phone hotspot with cellular data turned **OFF** after initial app login.
   - Never connect the G1 Basic to internet-routed office Wi-Fi (`Framdrift`) until firewall rules block outbound WAN traffic for the robot's MAC address (or OTA services are disabled on-robot).
   - In the **Unitree Explore** app, **never accept or tap any firmware / OTA update prompt**.
2. **Check firmware & service versions immediately:**
   - Power on the robot lying flat or on its stand, connect via Bluetooth in Unitree Explore, and open **Device Settings → Firmware / Services**.
   - Record:
     - **System firmware version** (target: `1.4.0`, `1.4.5`, `1.4.9`, `1.5.3`, or `1.5.4`).
     - **`ai_sport`**, **`basic_service`**, **`g1_arm_example`**, and **`motion_switcher`** versions.
     - **Serial number (`SN`)**.
   - **Gate check:**
     - **`1.4.0` – `1.5.4`:** Proceed to Phase 1.
     - **`≥ 1.5.5` (`1.5.5.0`, `1.5.6+`):** Stop here before committing SDK-dependent hardware to this chassis. Public root chains (`UniBLEed` CVE-2026-76640 / `chat_go` CVE-2026-76639) are patched; options are an EDU unit, waiting for offline Rockchip partition flashing to port from Go2 to G1 in `unitree_firmware_tools`, or running external hands with built-in/scripted motions only.
3. **Capture the robot's Wi-Fi AES-128 key (for WebRTC / viewer parity):**
   - While inspecting in the app, capture `/device/bindExtData` traffic from our own Unitree account using `scripts/mitm_unitree_key.py` (same flow as our R1 AIR in [docs/robot.md](robot.md)) and store it in macOS Keychain (`scripts/robot.sh save-key <32-hex-key>`). Never commit keys to git.

---

## 3. Phase 1: Root SSH Access on PC1 (`192.168.123.161`)

All secondary-development unlocking runs as `root` on **PC1** (the Rockchip RK3588 locomotion computer, reachable at `192.168.123.161` over the rear Gigabit Ethernet port or at its DHCP IP on an isolated Wi-Fi AP).

1. **Obtain owner root shell on PC1** (applicable on firmware `≤ 1.5.4` via the documented owner BLE / `wpa_connect` or `chat_go` service paths — see RoboLegion `#g1-jailbreak` / `robolegion.com` wiki for the exact firmware-specific bootstrap).
2. **Lock down SSH and persist root login:**
   - Connect a laptop via Ethernet to the G1's rear RJ45 port (configure laptop Ethernet to static IP `192.168.123.99`, netmask `255.255.255.0`).
   - Install your SSH public key (`~/.ssh/id_ed25519.pub` → `/root/.ssh/authorized_keys`), set `PermitRootLogin yes` in `/etc/ssh/sshd_config`, and **immediately set a strong custom `root` password** (`passwd root`).
   - Check `/unitree/var/data/deb_update/deb_update.sh` (as on our R1 AIR, [docs/robot.md](robot.md#root-ssh-access--on-robot-architecture-verified-2026-10-25)) to ensure no boot hook resets the root password.
3. **Read-only baseline snapshot (before changing anything):**
   ```bash
   ssh root@192.168.123.161 '
     uname -a
     cat /unitree/robot/basic/ver 2>/dev/null || true
     md5sum /unitree/module/master_service/master_service \
            /unitree/robot/tool/basic_service_check \
            /unitree/module/basic_service/basic_service \
            /unitree/etc/master_service/cmd/net-init
     ls -la /unitree/module/
   '
   ```
   Save the output and copy `/unitree/etc/` + the four vanilla binaries above to a safe offline backup folder on the Mac (`~/.r1ai/g1-backups/<serial>-vanilla/`).

---

## 4. Phase 2: Unlock Secondary Development (`unitree_firmware_tools` `v2`)

`legion1581/unitree_firmware_tools` (`v2` branch, v2.1.15+) replaces four files (`master_service`, `basic_service_check`, `basic_service`, `net-init`) with md5-verified packages for G1 `1.4.0`, `1.4.5`, `1.4.9`, `1.5.3`, and `1.5.4` (and matches unlisted point releases by md5 fingerprint). This removes CycloneDDS `<Security>`, switches `basic_service` to plaintext `rt/lowcmd`, and opens the SDK endpoints.

### Safety Rules Before Running
- **Lay the G1 flat on padded flooring or suspend it securely in a gantry hoist.** Enabling secondary development stops `master_service` and `ai_sport`; **a standing humanoid will collapse immediately.**
- **NEVER run `legion1581/unitree_ui` on a G1 Basic / Air.** Multiple owners (`Michal`, `MadMaxBR` in `#g1-general`) confirmed that `unitree_ui` triggers a firmware bug that flips a 23-DOF G1 Air into a **29-DOF configuration**, causing persistent `Joint Overlimit` and `Communication firmware error` faults that required Unitree support to push a remote OTA fix.
- **Install the Guardian failsafe first.** `unitree_firmware_tools` enforces this on humanoids: Guardian keeps `sshd` alive, preserves root credentials, and brings Wi-Fi back up if the Unitree stack ever fails to start.

### Step-by-Step Unlock Procedure

1. **Stage `unitree_firmware_tools` (`v2`) and matching G1 package:**
   - Because the robot is quarantined from the internet, either clone & download the matching `unitree_secondary_dev_g1_<fw>_v1.zip` (verify `zip_md5` against `assets/manifests/G1.index.json`) on your laptop and `scp` both to `/unitree/dev/`, or use `deploy.sh`:
   ```bash
   # On laptop (with internet), fetch repo + verify manifest:
   git clone -b v2 https://github.com/legion1581/unitree_firmware_tools.git /tmp/unitree_firmware_tools
   # Copy repo (and downloaded unitree_secondary_dev_g1_<fw>_v1.zip) to robot over Ethernet:
   ssh root@192.168.123.161 'mkdir -p /unitree/dev'
   scp -r /tmp/unitree_firmware_tools root@192.168.123.161:/unitree/dev/
   ```
2. **Install dependencies & start the tool on PC1:**
   ```bash
   ssh -t root@192.168.123.161 '
     cd /unitree/dev/unitree_firmware_tools
     pip install -r requirements.txt
     ./start.sh --platform G1 --cli
   '
   ```
   *(Alternatively run `./start.sh --platform G1 --port 8080`, open `http://192.168.123.161:8080/`, log in with `robolegion`, and immediately change the web password under **Settings**.)*
3. **Install Guardian & verify preflight:**
   - Accept **Install Guardian failsafe** (`Y`) and confirm Guardian status is `installed`.
   - Run **Enable Secondary Development** (pass `--package /unitree/dev/unitree_secondary_dev_g1_<fw>_v1.zip` if offline).
   - Verify the preflight plan shows `VANILLA → INSTALL` (exact `original_md5` match) on all four targets (`master_service`, `basic_service_check`, `basic_service`, `net-init`). If the tool refuses due to an unknown binary md5, **stop — do not force-overwrite mismatched binaries.**
4. **Stop stack, apply patch, and copy backups off-robot:**
   - Confirm the robot is lying down / hoisted, type `STOP` at the motion-safety prompt, and let the installer back up originals and write the patched files.
   - Copy the generated backup directory off the robot to your Mac immediately (`scp -r root@192.168.123.161:/unitree/dev/unitree_firmware_tools/backups ~/.r1ai/g1-backups/`).
5. **Physical power-cycle (MANDATORY — never soft `reboot`):**
   - **Do NOT run Linux `reboot`.** On Unitree humanoids, a soft `reboot` cycles the RK3588 SoC without cycling the MCU / motor power rail, leaving `basic_service` and motor states out of sync.
   - Power the G1 **completely OFF** via the battery button, wait 10 seconds, and power it **back ON**.
6. **Verify live secondary-development signals:**
   - Open the `unitree_firmware_tools` status check (`./start.sh --platform G1 --cli` → Status):
     - `dds`: **`open`** (`/unitree/etc/cyclonedds.xml` has no `<Security>` block)
     - `rt/lowcmd`: **`plaintext`** (CDR header `00 01 00 00`, low idle entropy)
     - `LowState.mode_machine`: **`4`** (confirms 23-DOF Basic identity is intact, NOT flipped to 29-DOF)
   - **Future OTA rule:** If we ever intentionally run an official Unitree firmware update later, **switch Secondary Development OFF first** (restores vanilla md5 binaries), power-cycle, apply the update, then re-enable.

---

## 5. Phase 3: Compute & Network Architecture for Commercial Cleaning

CycloneDDS on the G1 binds to **`eth0` (`192.168.123.161/24`)**, not `wlan0`. For commercial cleaning (untethered room-to-room operation), use one of two architectures:

### Architecture A — Backpack Compute Unit (Recommended for Production Cleaning)
Because the G1 Basic omits the internal PC2 Jetson Orin (`192.168.123.164`), mount our own compute module on the rear torso M4 mounting pattern (community-proven on G1 Basic, e.g. `MadMaxBR`'s 3D-printed AGX/Orin NX backpack):
- **Compute:** NVIDIA Jetson Orin NX 16 GB or AGX Orin (runs 50 Hz GR00T/23-DOF WBC policy, IK, depth/VLM client, and hand serial drivers locally with `< 2 ms` jitter).
- **Power:** Rear torso `XT30` DC output (`24 V` / `36 V` rail — verify voltage regulator spec before connecting).
- **Body link:** Short Cat6 patch cable from the Jetson's Ethernet port (`192.168.123.164/24`) straight into the G1's rear Gigabit RJ45 port (`192.168.123.161`). `unitree_sdk2py` runs natively over `eth0`.
- **Peripherals:** Both dexterous hands (USB-UART / RS-485) and any wrist/chest cameras plug straight into the Jetson's USB-C / USB-A ports, bypassing Unitree's OS peripheral gating completely.

### Architecture B — Zero-Backpack On-Robot Relay (Fastest Bring-Up, Matches Our R1 AIR)
For rapid testing before mounting a backpack:
- Keep all custom code isolated in `/root/g1exp/` on PC1 (`192.168.123.161`).
- Run a thin on-robot relay (`g1_arm_relay.py`, adapted from `src/r1ai/onrobot/arm_relay.py`) + ONNX Runtime loop on PC1 that talks to local CycloneDDS (`CYCLONEDDS_URI=/unitree/etc/cyclonedds.xml`) and receives high-level targets over Wi-Fi from our bridge (`http://127.0.0.1:8765`), with an on-robot **0.3 s freeze / 1.0 s smooth handback / damping watchdog** if Wi-Fi drops.
- Also unlock the built-in head **Intel RealSense D435i** and internal USB bus on PC1 (confirmed unlockable on G1 Basic by `mattred85`).

---

## 6. Phase 4: Arm & Whole-Body Control Procedures (Critical G1 Basic Specifics)

### 6.1 Exact 23-DOF vs 29-DOF Motor Index Map (`unitree_hg::msg::dds_::LowCmd_`)

On the G1 Basic (`mode_machine = 4`), **6 joint slots in the 29-joint G1 array do not physically exist**. Never command non-zero `kp`, `kd`, or `tau` on absent slots, and never load a 29-DOF config that flips `machine_type`:

| `motor_cmd` Index | Joint Name | Present on G1 Basic (23-DOF)? | Peak Torque (Basic / EDU) | Control Notes |
|---:|---|---:|---:|---|
| `0 .. 5` | `left_hip_{pitch,roll,yaw}`, `left_knee`, `left_ankle_{pitch,roll}` | **Yes (6)** | **90 N·m** knee/roll (EDU: 139 N·m) | Owned by `ai_sport` in Mode A; owned by WBC in Mode B |
| `6 .. 11` | `right_hip_{pitch,roll,yaw}`, `right_knee`, `right_ankle_{pitch,roll}` | **Yes (6)** | **90 N·m** knee/roll (EDU: 139 N·m) | `mode_pr = 0` (PR ankle linkage mode) |
| `12` | `waist_yaw` | **Yes (1)** | 88 N·m | Active in both `rt/arm_sdk` and `rt/lowcmd` |
| `13`, `14` | `waist_roll`, `waist_pitch` | **NO (Absent)** | — (EDU: 50 N·m) | **Keep `mode=0, kp=0, kd=0, q=0, tau=0`** |
| `15 .. 19` | `left_shoulder_{pitch,roll,yaw}`, `left_elbow`, `left_wrist_roll` | **Yes (5)** | 25 N·m | 5-DOF left arm (`kp ≈ 50–80`, `kd ≈ 2–3`) |
| `20`, `21` | `left_wrist_pitch`, `left_wrist_yaw` | **NO (Absent)** | — (EDU: 5 N·m) | **Keep `mode=0, kp=0, kd=0, q=0, tau=0`** |
| `22 .. 26` | `right_shoulder_{pitch,roll,yaw}`, `right_elbow`, `right_wrist_roll` | **Yes (5)** | 25 N·m | 5-DOF right arm (`kp ≈ 50–80`, `kd ≈ 2–3`) |
| `27`, `28` | `right_wrist_pitch`, `right_wrist_yaw` | **NO (Absent)** | — (EDU: 5 N·m) | **Keep `mode=0, kp=0, kd=0, q=0, tau=0`** |
| **`29`** | **`NOT_USED_JOINT` (`arm_sdk` weight)** | **Virtual** | — | **In `rt/arm_sdk`, `motor_cmd[29].q` = blend weight (`0.0 .. 1.0`)!** |
| `31 .. 34` | `dex_hand` bus IDs | Optional | — | Keep `dex3_service` **OFF** unless Unitree Dex3-1 is attached |

> **CRITICAL DIFFERENCE vs OUR R1 AIR CODE (`src/r1ai`):**
> - On the **R1**, `rt/arm_sdk` weight is written to `LowCmd.mode_pr` (`0..100`), and `motor_cmd[29]` is head pitch (`AGENTS.md`).
> - On the **G1**, `LowCmd.mode_pr` is the **ankle linkage mode (`0` = PR)** — **never write `0..100` into `mode_pr` on the G1!** On the G1, `rt/arm_sdk` reads the enable/blend weight (`0.0` to `1.0`) from **`motor_cmd[29].q`**.

---

### 6.2 Choosing the Right Control Tier per Cleaning Task

Commercial cleaning requires two active control modes (plus a fallback), depending on whether the robot stands upright at a counter or crouches/reaches over a bed or floor:

#### Mode A: Standing Upper-Body Overlay (`rt/arm_sdk` @ 100 Hz while `ai_sport` balances)
- **Use for:** **Wiping kitchen/bathroom counters, sweeping crumbs into a pan, picking rubbish into a bin, tidying items onto shelves, spraying surfaces** — tasks where the robot walks to a station, stops upright, and works at waist-to-chest height.
- **How to run it:**
  1. Stand the G1 up in normal walking/balance mode with the remote (or `LocoClient` on unlocked secondary dev; call `enable_arm_sdk(True)` / Sport API `7109` if required by the running `ai_sport` build).
  2. Subscribe to `rt/lowstate` (`unitree_hg::msg::dds_::LowState_`) to read current joint positions `q` on `[12, 15..19, 22..26]`.
  3. Ramp `motor_cmd[29].q` smoothly from `0.0 → 1.0` over `1.0 s` while initializing `q_target = q_measured` (prevents startup snap).
  4. Stream joint targets at `100 Hz` on `rt/arm_sdk` (`kp = [80]` on `waist_yaw`, `kp = [60, 60, 50, 50, 40]`, `kd = [2, 2, 2, 2, 1.5]` on the 5 joints of each arm, plus Pinocchio gravity feed-forward `tau` from the 23-DOF URDF + hand mass).
  5. Before walking to the next cleaning spot, ramp `motor_cmd[29].q` smoothly from `1.0 → 0.0` over `1.0 s` so `ai_sport` regains arm swing and accepts velocity commands.
- **Known limits (measured in [docs/g1-whole-body-control.md](g1-whole-body-control.md)):**
  - At `weight = 1.0`, `ai_sport` ignores velocity sticks (cannot walk while streaming arms).
  - `ai_sport` was not trained with external arm CoM disturbances: extending both arms forward with a ~1 kg load tilted the G1 12° in simulation and tripped its balance reflex, and `ai_sport` cannot crouch to `0.52 m` to reach a low mattress.

#### Mode B: Whole-Body Control via `rt/lowcmd` @ 500 Hz (Lower-Body RL Policy + 5-DOF Arm IK)
- **Use for:** **Bed stripping, pillowcase removal & put-on, picking laundry off the floor into a basket, dragging pillows closer (`crouch_at = 0.38 m`, crouch `0.52 m`), and walking while carrying a laundry basket.**
- **Required 23-DOF Sim Preparation BEFORE Hardware Run:**
  - Our current household G1 controller (`sim/household/g1.py`, `R1AI_G1_POLICY=groot`) wraps `nepyope/GR00T-WholeBodyControl_g1`, which expects **29 joints** (including `waist_roll` and `waist_pitch` at `kp=250` for forward torso lean `pitch +0.27 rad`) and **139 N·m** knee/hip-roll limits.
  - Before running Mode B on the G1 Basic:
    1. Build a `g1_23dof` variant in `sim/household/g1.py` with joints `13, 14, 20, 21, 27, 28` locked/removed and knee/hip-roll effort capped to **`90 N·m`**.
    2. Test whether GR00T-WBC maintains upright balance and crouch (`0.52 m`) when `waist_roll`/`waist_pitch` observations are fixed at `0.0` (hip + ankle pitch providing the lean), OR fine-tune/train a native 23-DOF lower-body policy (`tools/wbc` / Isaac Lab `g1_23dof`) that takes `(vx, vy, wz, base_height, pelvis_pitch)` while the 10 arm joints + `waist_yaw` move freely.
- **How to run it on hardware (ONLY with gantry/harness first):**
  1. With the robot supported in a harness and remote in hand (`L2 + B` ready), read `LowState.mode_machine` (verify `== 4`).
  2. In the dedicated 500 Hz WBC runner (never from the bridge's normal arm path, per `AGENTS.md`), release `ai_sport` via `MotionSwitcherClient.ReleaseMode()` (or enter Debug Mode via remote) while immediately streaming `rt/lowcmd` holding the current standing pose.
  3. On every 2 ms tick (`500 Hz`), populate `LowCmd`:
     - `mode_machine = lowstate.mode_machine` (`4`)
     - `mode_pr = 0`
     - Active joints (`0..12`, `15..19`, `22..26`): `mode = 1`, `q`, `dq = 0`, `kp`, `kd`, `tau` (clipped to 90 N·m legs / 25 N·m arms, checked with `math.isfinite`)
     - Absent joints (`13, 14, 20, 21, 27, 28`): `mode = 0, kp = 0, kd = 0, q = 0, dq = 0, tau = 0`
     - Compute and set `cmd.crc` (`crc32_core` for `unitree_hg::msg::dds_::LowCmd_`).
  4. Run the lower-body ONNX policy at `50 Hz` (`0..12`) and 5-DOF damped-least-squares ArmIK + `kinematics.clearance` self-collision filter on `15..19` and `22..26`.
  5. **Hard safety trip:** If `|roll|` or `|pitch|` exceeds threshold, any `q` nears joint limit, `LowState` goes stale (`> 20 ms`), or `STOP` fires → immediately switch all active joints to pure damping (`kp = 0, kd = 5.0, tau = 0`).

#### Mode C: Synthetic Motion Trajectory Injection (Fallback)
- If running a task without active streaming (e.g. a fixed repeatable arm gesture while `ai_sport` stays untouched), synthetic motion trajectories can be uploaded to `g1_arm_example` (analogous to `/unitree/etc/r1_arm_example/*.yaml` on our R1 AIR, verified on G1 Basic by `mattred85`). Useful for demos or tool-holster stow/unstow, not closed-loop cloth handling.

---

## 7. Phase 5: Dexterous Hands & End-Effector Setup for Cleaning

### 1. Electrical & Software Hookup
- **Physical routing:** Run each hand's external cable up the arm (with slack loops at elbow and shoulder pitch/roll, secured with Velcro straps so it cannot snag bedframes or door handles) to its **USB-UART / RS-485 converter** plugged into the backpack Jetson (or unlocked PC1 USB).
- **Disable `dex3_service` if not using Dex3-1:** On G1 firmware, `basic_service` / `dex3_service_l` & `dex3_service_r` poll motor IDs `31–34`. In the Unitree Explore app (**Services** / hand settings), turn hands / `dex3_service` **OFF** when using BrainCo Revo 2 or Inspire hands so the robot does not raise `Communication firmware error`.

### 2. Hand Selection & the `+30°` Wrist Adapter (Solving the 23-DOF Wrist)
From our 420-run G1 cleaning benchmark ([docs/hand-sweep.md](hand-sweep.md)) and human housekeeping study ([docs/pillowcase-hands.md](pillowcase-hands.md)):
- **Primary recommendation — BrainCo Revo 2 (Touch / Pro):**
  - `≥ 50 N` grip, `≥ 15 N` pinch, `383 g` mass — comfortably clears the **35 N holding-load knee** where wet/heavy laundry and pillows stop slipping, while keeping distal arm mass minimal on the 25 N·m shoulder/elbow motors.
  - Five fingers allow pinching **only the top cloth layer** of a flat pillowcase (`1.5–1.6 cm` thumb-index aperture, [docs/pillowcase-hands.md](pillowcase-hands.md)) as well as wrapping spray bottles, microfiber blocks, and laundry handles.
- **Secondary / low-cost tool option — Unitree Dex1-1 Advanced (`~$1,160/pair`):**
  - `5–120 N` parallel jaws (`550 g`) — high holding force for sponges, squeegees, dusters, and rubbish bags, but cannot separate a single cloth layer flat on a mattress.
- **Mechanical fix for missing `wrist_pitch` / `wrist_yaw` on 23-DOF Basic:**
  - Because the G1 Basic forearm ends at `wrist_roll` (`25 N·m`), machine/print a rigid **`+25° to +30°` pitched mounting flange** between `wrist_roll` and the hand base.
  - Why this works so well:
    1. In [docs/hand-sweep.md](hand-sweep.md), bolting a Revo 2 at **`+30°` pitch** on a wristless arm wiped **60% of the counter** vs **55% on the wristed EDU**.
    2. On the 29-DOF G1 EDU, the `5 N·m` `wrist_pitch` / `wrist_yaw` servos were the **actual slip bottleneck** during pillow and wiping tasks (peaking at `8.8 N·m`). Eliminating those weak servos with a rigid `+30°` flange transfers load straight into the `25 N·m` elbow/shoulder/wrist-roll actuators.

---

## 8. Phase 6: Progressive Commissioning Checklist

Never skip steps. Keep a second person holding the physical remote with fingers on **`L2 + B` (emergency damping)** at all times.

- [ ] **1. Quarantine & Version Check:** Verified firmware is `1.4.0 – 1.5.4` on an offline network; WAN/OTA blocked for the robot's MAC; serial & Wi-Fi AES key saved to Keychain.
- [ ] **2. Root & Vanilla Backup:** Root SSH key installed on `192.168.123.161`; custom root password set; vanilla `master_service`, `basic_service`, `basic_service_check`, `net-init`, and `/unitree/etc/` backed up to Mac.
- [ ] **3. Guardian + Secondary Dev Unlock:** Robot lying flat; Guardian installed; `unitree_firmware_tools` (`v2`) applied with exact md5 match; backup folder copied off-robot; **battery physically power-cycled OFF → ON**; verified `dds: open`, `rt/lowcmd: plaintext`, and `mode_machine == 4` (never run `unitree_ui`).
- [ ] **4. Gantry Dry-Run (`rt/lowstate` + Sign Check):** Robot suspended in gantry/hoist (feet 5 cm off floor). Read `rt/lowstate` at 500 Hz; move each of the 10 arm joints (`15..19`, `22..26`) and `waist_yaw` (`12`) by hand in damping and verify joint index, sign, and zero offset match our 23-DOF URDF.
- [ ] **5. Gantry `rt/arm_sdk` & Watchdog Check:** Start `g1_arm_relay` in dry-run, then live in hoist (`kp = 20`, small `±0.15 rad` moves on one joint at a time). Disconnect Ethernet/Wi-Fi mid-stream and verify `motor_cmd[29].q` ramps cleanly to `0.0` within `1.0 s`.
- [ ] **6. Standing Mode A Cleaning Test (Floor, Mat Around Robot):** Stand robot with remote; run `rt/arm_sdk` self-collision-filtered IK to wipe a test counter with a sponge in hand (`+30°` flange); verify `STOP` returns arms smoothly to neutral before walking.
- [ ] **7. Sim-Verified 23-DOF Mode B WBC Test (Harnessed):** Only after the 23-DOF (`90 N·m`-capped) lower-body policy passes 100% upright in `sim/household` with noise and 1-step delay: test standing hold → `10 cm` crouch → `0.52 m` bedside crouch + pillow drag in the overhead safety harness.

---

## References
- **Secondary Development Tool (`v2`):** <https://github.com/legion1581/unitree_firmware_tools/tree/v2> (`platforms/g1.py`, `core/secdev.py`, `assets/manifests/G1.index.json`)
- **Firmware-Faithful Policy & FSM Reference:** <https://github.com/legion1581/unitree-mujoco-web> ([docs/community-firmware-and-sim.md](community-firmware-and-sim.md))
- **G1 Security / Root Research:** Olivier Laflamme ("Boschko"), *UniBLEed* (`CVE-2026-76640`, `CVE-2026-76639`, disclosed 2026-08-27; patched in `1.5.5.0`+)
- **Internal Repo References:**
  - [docs/g1-whole-body-control.md](g1-whole-body-control.md) — GR00T-WBC balance, crouch `0.52 m`, `crouch_at = 0.38 m` bed reach findings
  - [docs/hand-sweep.md](hand-sweep.md) — 420-run G1 hand force/mass sweep & `+30°` fixed-wrist wiping result
  - [docs/pillowcase-hands.md](pillowcase-hands.md) — Two-hand five-finger pillowcase trajectories & single-layer pinch requirements
  - [docs/robot.md](robot.md) — R1 AIR SSH, CycloneDDS, Keychain AES key, and bridge safety architecture
  - [docs/g1-autonomous-cleaning-models.md](g1-autonomous-cleaning-models.md) — Learned cross-apartment `ResMLP` & ego-RGB `SpatialSoftmax2d` visuomotor benchmarks under `R1AI_G1_VARIANT=basic_23dof` (`90 N·m` cap + Revo 2)
