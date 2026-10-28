# Unitree R1 Official Developer Documentation (`R1_developer`)

Complete mirror and reference of Unitree's official R1 Developer Center (`https://support.unitree.com/home/en/R1_developer/about_R1` and all 52 subpages from `doc-cdn.unitree.com`), combined with the exact per-link masses from `R1_AIR.urdf` and our physical measurements.

---

## 1. About R1 (`about_R1`)

### Humanoid Robot Development Tips (from Unitree)
Since people prefer movements that look natural and close to human posture, Unitree recommends:
1. **Leg movement:** Keep knee joints straight or close to straight when developing walking/standing programs.
2. **Step frequency:** Reduce step frequency as much as possible and avoid stepping in place.
3. **Foot spacing:** Keep the feet slightly close together and avoid splaying the feet outward when walking.

---

### Component Names & DOF Breakdown

The R1 is divided into an upper body and a lower body:
- **Single Arm:** Available in **4 DOF** (`R1 AIR`: shoulder pitch, shoulder roll, shoulder yaw, and 1 elbow joint) and **5 DOF** (`R1 Basic` & `R1-EDU`: adds wrist roll).
- **Single Leg:** **6 DOF** on all editions (hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll — note that both ankle motors sit inside the calf and drive the foot through dual connecting rods).
- **Waist:** **0 DOF** on `R1 AIR` (fixed torso); **2 DOF** on `R1 Basic` & `R1-EDU` (waist roll `±30°`, waist yaw `±150°`).
- **Head / Neck:** **0 DOF** on `R1 AIR` (fixed head); **2 DOF** on `R1 Basic` & `R1-EDU` (head pitch `±36°`, head yaw `±115°`).

| Parameter | **R1 (AIR)** | **R1 Basic** | **R1-EDU** |
|---|---:|---:|---:|
| **Total DOF** | **20** | **26** | **26** |
| **Single Leg DOF** | 6 | 6 | 6 |
| **Waist DOF** | 0 | 2 | 2 |
| **Single Arm DOF** | 4 | 5 | 5 |
| **Head DOF** | 0 | 2 | 2 |

![R1 Component Description](img/unitree/r1-components.png)

---

### Full Robot Specifications Table

| Parameter | **R1 (AIR)** | **R1 Basic** | **R1-EDU** |
|---|---|---|---|
| **Dimensions (Standing)** | `1230 × 357 × 190 mm` | `1230 × 357 × 190 mm` | `1230 × 357 × 190 mm` |
| **Dimensions (Folded)** | `690 × 450 × 300 mm` | `690 × 450 × 300 mm` | `690 × 450 × 300 mm` |
| **Weight (Official Spec)** | Approx. `27 kg` | Approx. `29 kg` | Approx. `29 kg` |
| **Measured Weight (Ours)** | **`26.45 kg` without battery** (`26.68 kg` in `R1_AIR.urdf`); single arm **`3.00 kg`** (only requires a `T-10` Torx wrench; has a cable connector mounted directly on the shoulder/arm part itself, not the body side — front chest cover `0.32 kg` does not need to be removed); battery `BT2-72` `~1.6 kg`; charger `0.84 kg`; EPP case `7.00 kg` + `0.38 kg` inner foam (`7.38 kg`). Packed robot + case with 1 arm removed = **`30.83 kg`**, both arms removed = **`27.83 kg`** (`< 32.0 kg` airline limit) | — | — |
| **Total DOF** | `20` | `26` | `26` |
| **Single Leg DOF** | `6` | `6` | `6` |
| **Waist DOF** | `0` | `2` | `2` |
| **Single Arm DOF** | `4` | `5` | `5` |
| **Head DOF** | `0` | `2` | `2` |
| **Dexterous Hand** | `/` | `/` | Optional (`Dex3-1`, `Dex1-1`, `Dex2/5`, `LinkerHand O6`, `Revo 2`) |
| **Joint Output Bearing** | Cross Roller + Double Row Ball | Cross Roller + Double Row Ball | Cross Roller + Double Row Ball |
| **Joint Motor** | Low-Inertia High-Speed Inner-Rotor PMSM | Low-Inertia High-Speed Inner-Rotor PMSM | Low-Inertia High-Speed Inner-Rotor PMSM |
| **Max Arm Payload** [1] | Approx. `2 kg` | Approx. `2 kg` | Approx. `2 kg` |
| **Lower + Upper Leg Length** | `0.6 m` | `0.6 m` | `0.6 m` |
| **Arm Span** | `0.435 m` | `0.435 m` | `0.435 m` |
| **Large Joint Range** | **Knee:** `-10° ~ +139°`<br>**Hip:** `Y: ±157°`, `P: -168° ~ +146°`, `R: -60° ~ +100°` | **Waist:** `Y: ±150°`, `R: ±30°`<br>**Knee:** `-10° ~ +139°`<br>**Hip:** `Y: ±157°`, `P: -168° ~ +146°`, `R: -60° ~ +100°` | Same as R1 Basic |
| **Wiring Method** | Hollow Shaft + Internal Wiring | Hollow Shaft + Internal Wiring | Hollow Shaft + Internal Wiring |
| **Joint Encoder** | Dual Encoders | Dual + Single Encoder | Dual + Single Encoder |
| **Cooling System** | Localized Air Cooling | Localized Air Cooling | Localized Air Cooling |
| **Power Supply** | Lithium Battery (`BT2-72`, `33.12 V`, `6000 mAh`, `199 Wh`) | Lithium Battery | Lithium Battery |
| **Basic Computing (PC1)** | 8-core High Performance CPU (Rockchip **RK3588**, `192.168.123.161`) | 8-core High Performance CPU | 8-core High Performance CPU |
| **High Computing Module (PC2)** | `/` | `/` | Optional NVIDIA Jetson Orin (`40–100 TOPS`, `192.168.123.164`) |
| **Mic Array** | 4-mic array (`20 mm` spacing, linear silicon mics) | 4-mic array | 4-mic array |
| **Speaker** | Yes (`8 Ω`, `3 W` nominal / `5 W` peak, stereo pair) | Yes | Yes |
| **Wi-Fi 6, Bluetooth 5.2** | Yes | Yes | Yes |
| **Camera Module** | Monocular Wide Camera (`146° × 110°` FOV) | Binocular Depth Camera (`146° × 124°` FOV, RDK X5) | Binocular Depth Camera (`146° × 124°` FOV, RDK X5) |
| **Smart Battery (Quick Release)** | Yes | Yes | Yes |
| **Charger & Handheld Remote** | Yes | Yes | Yes |
| **Battery Life** | Approx. `1 h` | Approx. `1 h` | Approx. `1 h` |
| **Smart OTA Upgrade** | Yes | Yes | Yes |
| **Secondary Development** | Locked at factory (unlocked on ours via SSH) | Locked at factory | Yes |
| **Warranty Period** | 6 Months | 8 Months | 12 Months |

> **[1]** Max arm payload varies significantly with arm extension posture.

---

### Installation Holes & Chest/Torso Cover Removal

- **Official Video:** [Installation Hole Instructions and Usage (`ce9db434d2b6440a8bdd34931c9149f2.mp4`)](https://doc-cdn.unitree.com/static/2026/4/23/ce9db434d2b6440a8bdd34931c9149f2.mp4)

#### How to remove the R1 chest/torso cover & use front chest mounting holes:
1. Remove the **8 cover fixing screws**:
   - **2× Neck fixing screws** from the front (under the chin/neck base)
   - **2× Shoulder fixing screws** from the back (top of the upper back)
   - **4× Waist fixing screws** from the left and right sides (2 per side, below the battery bay)
2. To open the front chest M4 mounting holes through the outer plastic cover: use a **`3.3 mm` drill bit** from the **inside** of the front panel to drill through the pre-marked holes.
3. Use an **`M4` tap** from the inside of the front panel to tap through along the existing internal M4 threads (be careful not to cross-thread).

| Front (2× Neck Screws) | Back (2× Shoulder Screws) | Side (4× Waist Screws — 2 per side) |
|---|---|---|
| ![Front Neck Screws](img/unitree/r1-chest-screws-front.png) | ![Back Shoulder Screws](img/unitree/r1-chest-screws-back.png) | ![Side Waist Screws](img/unitree/r1-chest-screws-side.png) |

#### R1 M4 Threaded Mounting Hole Dimensions (Unit: `mm`)
- **Front Chest:** 4× `M4` threaded holes in a **`120 × 120 mm` square** pattern.
- **Back Torso:** 4× `M4` threaded holes in a trapezoid pattern (**`130 mm` top width**, **`113 mm` bottom width**, **`103 mm` vertical spacing**), plus 2 upper backpack bracket holes.
- **Head Top:** 6× `M4` threaded holes on the top crown of the head shell.

| Front (`120 × 120 mm`, M4) | Back (`130 / 113 × 103 mm`, M4) | Head (6× M4) |
|---|---|---|
| ![Front Mounting Holes](img/unitree/r1-mounting-holes-front.png) | ![Back Mounting Holes](img/unitree/r1-mounting-holes-back.png) | ![Head Mounting Holes](img/unitree/r1-mounting-holes-head.png) |

---

### Electrical Interfaces (Top/Rear Panel)

Located on the upper back of the torso:

![R1 Electrical Interfaces](img/unitree/r1-electrical-interfaces.png)

| No. | Interface Type | Label | Description |
|---:|---|---|---|
| **1** | Button | Stand up / Lie down | Short press: executes the action **3 seconds** after the voice announcement completes |
| **2** | Type-C | Type-C | `NC` (removed on newer machines) |
| **3** | `XT30UPB-F` | `24V` | **24 V / 3 A** DC power output |
| **4** | `XT30UPB-F` | `36V` | **36 V / 5 A** DC power output |
| **5** | `GH1.25` | Reserved Socket | `NC` (removed on newer machines) |
| **6** | `GH1.25` | Reserved Socket | `NC` (removed on newer machines) |
| **7** | `RJ45` | `1000 BASE-T` | Gigabit Ethernet (`192.168.123.161` internal robot switch) |
| **8** | Reserved Button | Reserved Button | `NC` |

---

### Extension Module (R1-EDU Computing Knapsack)
- Mounts to the rear torso M4 mounting pattern ([Installation Video](https://doc-cdn.unitree.com/static/2026/4/23/fd1b80846c6e4a61a2c0ea7a92ccd1ac.mp4)).
- **Default SSH credentials on PC2 (Development Computing Unit):**
  - **IP Address:** `192.168.123.164`
  - **Username:** `unitree`
  - **Password:** `123`
- **Factory NVMe Backup & Recovery Image (`Backup and Recovery`):**
  - Google Drive folder (40 TOPS Orin Nano & 100 TOPS Orin NX images, `r1_nx_img_jetpack5.1.1_v2603.tar.gz`):
    `https://drive.google.com/drive/folders/1FatwUW_PGPow5CGcFTcr6SBtkPEWblJP?usp=drive_link`

---

### Dexterous Hand `Dex3-1` Specifications

| Parameter | Specification |
|---|---|
| **Preview** | ![Dex3-1 Hand](img/unitree/r1-dex3-1-hand.png) |
| **Working Voltage** | `12 – 58 V` |
| **Force Perception Range** | `10 g – 2500 g` |
| **Degrees of Freedom (DOF)** | **7 active DOFs** per hand:<br>• **Thumb:** 3 active DOFs (`0°~+100°`, `-35°~+60°`, `-60°~+60°`)<br>• **Index finger:** 2 active DOFs (`0°~+90°`, `0°~+100°`)<br>• **Middle finger:** 2 active DOFs (`0°~+90°`, `0°~+100°`) |
| **Tactile Array Sensors** | `9` sensor pads |
| **DDS Topics** | Left hand: `rt/dex3/left/cmd`, `rt/dex3/left/state` (`rt/lf/dex3/left/state`)<br>Right hand: `rt/dex3/right/cmd`, `rt/dex3/right/state` (`rt/lf/dex3/right/state`) |

---

### FOV & Specifications of R1 Head Cameras

- **R1 AIR:** Monocular head camera — **146° horizontal FOV × 110° vertical FOV** (streams `1280 × 720` fisheye over WebRTC).
- **R1 Basic & R1-EDU:** Binocular stereo depth camera module (D-Robotics RDK X5) — **146° horizontal FOV × 124° vertical FOV** (outputs stitched/rectified `1280 × 720` RGB, `544 × 448` left/right RGB, and `544 × 448` depth map at 10 Hz over ZeroMQ TCP ports `5555` / `5556` on `192.168.123.163`).

| Vertical FOV (`110°` AIR / `124°` Basic & EDU) | Horizontal FOV (`146°`) |
|---|---|
| ![Vertical FOV](img/unitree/r1-camera-fov-vertical.png) | ![Horizontal FOV](img/unitree/r1-camera-fov-horizontal.png) |

![Camera Spatial Coverage](img/unitree/r1-camera-fov-overview.png)

| Camera Parameter | Value |
|---|---|
| **RGB Full Resolution** | `1280 × 1080` (`1280 × 720` stream) |
| **Depth Resolution** | `544 × 448` |
| **Depth Map Frame Rate** | `10 Hz` |
| **RGB Frame Rate** | `30 Hz` |
| **Sensor Resolution** | `13 MP` |
| **Dynamic Range** | Normal Mode `66 dB` · HDR Mode `> 100 dB` |
| **Sensor Features** | Global Exposure, High Sensitivity, HDR Output, High SNR, `850 nm / 940 nm` NIR Enhancement, External Exposure Control & Multi-Sensor Sync, Auto Exposure/Gain, LED Strobe Support, H/V Window Adjustment, `15.5×` Analog Gain + `16×` Digital Gain, I2C Programmable |

---

### Joint Sequence (`0..30`), Limits & Exact Link Masses (`R1_AIR.urdf`)

Total mass in `R1_AIR.urdf` is **`26.676 kg`** (our physical scale measurement of the complete robot without battery is **`26.45 kg`**).

| DDS Slot | Official Joint Name | URDF Joint / Link | Limit (Radians) | Limit (Degrees) | `R1_AIR` Link Mass | Notes |
|---:|---|---|---|---|---:|---|
| `—` | `pelvis_link` + `imu` | Base torso + pelvis + head | — | — | **`9.137 kg`** | Fixed torso/pelvis/head on AIR |
| **0** | `L_LEG_HIP_PITCH` | `left_hip_pitch_link` | `-2.9322 ~ +2.5482` | `-168° ~ +146°` | `0.935 kg` | Left leg total = **`5.808 kg`** |
| **1** | `L_LEG_HIP_ROLL` | `left_hip_roll_link` | `-1.0472 ~ +1.7453` | `-60° ~ +100°` | `0.208 kg` | |
| **2** | `L_LEG_HIP_YAW` | `left_hip_yaw_link` | `-2.7402 ~ +2.7402` | `-157° ~ +157°` | `1.740 kg` | Thigh |
| **3** | `L_LEG_KNEE` | `left_knee_link` | `-0.1745 ~ +2.4260` | `-10° ~ +139°` | `2.266 kg` | Calf (houses both ankle motors) |
| **4** | `L_LEG_ANKLE_PITCH` | `left_ankle_pitch_link` (+ rods) | `-0.8727 ~ +0.5760` | `-50° ~ +33°` | `0.189 kg` | Parallel linkage (`A/B` links + rods) |
| **5** | `L_LEG_ANKLE_ROLL` | `left_ankle_roll_link` | `-0.2618 ~ +0.2618` | `-15° ~ +15°` | **`0.473 kg`** | **Foot sole (no motor/wires inside)** |
| **6** | `R_LEG_HIP_PITCH` | `right_hip_pitch_link` | `-2.9322 ~ +2.5482` | `-168° ~ +146°` | `0.935 kg` | Right leg total = **`5.808 kg`** |
| **7** | `R_LEG_HIP_ROLL` | `right_hip_roll_link` | `-1.7453 ~ +1.0472` | `-100° ~ +60°` | `0.208 kg` | |
| **8** | `R_LEG_HIP_YAW` | `right_hip_yaw_link` | `-2.7402 ~ +2.7402` | `-157° ~ +157°` | `1.740 kg` | Thigh |
| **9** | `R_LEG_KNEE` | `right_knee_link` | `-0.1745 ~ +2.4260` | `-10° ~ +139°` | `2.266 kg` | Calf (houses both ankle motors) |
| **10** | `R_LEG_ANKLE_PITCH` | `right_ankle_pitch_link` (+ rods) | `-0.8727 ~ +0.5760` | `-50° ~ +33°` | `0.189 kg` | Parallel linkage (`A/B` links + rods) |
| **11** | `R_LEG_ANKLE_ROLL` | `right_ankle_roll_link` | `-0.2618 ~ +0.2618` | `-15° ~ +15°` | **`0.473 kg`** | **Foot sole (no motor/wires inside)** |
| **12** | `WAIST_ROLL` | *(26-DOF only)* | `-0.5236 ~ +0.5236` | `-30° ~ +30°` | — | Not present on R1 AIR |
| **13** | `WAIST_YAW` | *(26-DOF only)* | `-2.6180 ~ +2.6180` | `-150° ~ +150°` | — | Not present on R1 AIR |
| **14** | `EMPTY` | — | — | — | — | Unused slot |
| **15** | `L_SHOULDER_PITCH` | `left_shoulder_pitch_link` | `-3.1416 ~ +2.0944` | `-180° ~ +120°` | `0.838 kg` | Left arm total = **`2.959 kg`** |
| **16** | `L_SHOULDER_ROLL` | `left_shoulder_roll_link` | `-0.2269 ~ +2.4784` | `-13° ~ +142°` | `0.740 kg` | |
| **17** | `L_SHOULDER_YAW` | `left_shoulder_yaw_link` | `-1.9199 ~ +1.9199` | `-110° ~ +110°` | `0.726 kg` | Upper arm |
| **18** | `L_ELBOW` | `left_elbow_link` | `-0.9757 ~ +2.1850` | `-55.9° ~ +125.2°` | **`0.655 kg`** | Elbow + forearm + rubber fist |
| **19** | `L_WRIST_ROLL` | *(26-DOF only)* | `-1.9199 ~ +1.9199` | `-110° ~ +110°` | — | Not present on R1 AIR |
| **20–21** | `EMPTY` | — | — | — | — | Unused slots |
| **22** | `R_SHOULDER_PITCH` | `right_shoulder_pitch_link` | `-3.1416 ~ +2.0944` | `-180° ~ +120°` | `0.838 kg` | Right arm total = **`2.959 kg`** |
| **23** | `R_SHOULDER_ROLL` | `right_shoulder_roll_link` | `-2.4784 ~ +0.2269` | `-142° ~ +13°` | `0.740 kg` | |
| **24** | `R_SHOULDER_YAW` | `right_shoulder_yaw_link` | `-1.9199 ~ +1.9199` | `-110° ~ +110°` | `0.726 kg` | Upper arm |
| **25** | `R_ELBOW` | `right_elbow_link` | `-0.9757 ~ +2.1850` | `-55.9° ~ +125.2°` | **`0.655 kg`** | Elbow + forearm + rubber fist |
| **26** | `R_WRIST_ROLL` | *(26-DOF only)* | `-1.9199 ~ +1.9199` | `-110° ~ +110°` | — | Not present on R1 AIR |
| **27–28** | `EMPTY` | — | — | — | — | Unused slots |
| **29** | `HEAD_PITCH` | *(26-DOF only)* | `-0.6283 ~ +0.6283` | `-36° ~ +36°` | — | Not present on R1 AIR |
| **30** | `HEAD_YAW` | *(26-DOF only)* | `-2.0071 ~ +2.0071` | `-115° ~ +115°` | — | Not present on R1 AIR |

---

## 2. Operational Guidance (`quick_start`, `remote_control`, `voice_assistant_instructions`, `audio_playback`)

### Startup & Shutdown Procedures

#### A. Supine Startup (Lying Flat on the Back — Recommended without Frame)
1. Lay the R1 flat on open, hard ground with its chest/face pointing **upward** and arms/legs straight.
2. Lift the left arm, slide the battery into the left-side bay until it **clicks** (verify the latch is locked).
3. Short-press the battery button (`1 s`), then press and hold (`> 2 s`) to power on. The chest LED turns **purple** and announces *"Startup Complete"*.
4. Turn on the remote (short press + hold `> 2 s`; `DL` indicator stays solid).
5. Press **`L2 + UP`** → Robot announces *"Standing Lock mode"*.
6. Long-press **`L2 + X`** → Robot automatically stands up from lying flat on its back.
7. Press **`R2 + A`** → Enters walking/running balance mode.

#### B. Standing Startup (from Suspension Bracket)
1. Hang the R1 on the support bracket facing forward, insert battery, and power on.
2. Press **`L2 + UP`** (*"Standing Lock mode"* — dark blue LED; **no balance control yet**).
3. Hold the robot's waist/handle with both hands, unhook it from the bracket, and set both feet flat on the floor.
4. Press **`R2 + A`** to enter walking/running mode, then let go.

#### C. Shutdown Procedure
1. Stand in an open area and long-press **`L2 + X`** so the robot lies down flat on its back (or hold it and press **`L2 + B`** for damping).
2. Short-press, then press and hold the battery button (`> 2 s`) to power off.
3. Lift the left arm and slide the battery out.

---

### Remote Control Button Map & Chest LED Status Colors

- **Official Remote Manual:** [R1 Remote Control User Manual](https://marketing.unitree.com/article/en/R1/Remote_Control.html)
- **Printable Button Sticker PDF:** [Remote Control Button Instructions (`34bedfe99eae48a2ab39cefab43c48a2.pdf`)](https://oss-global-cdn.unitree.com/static/34bedfe99eae48a2ab39cefab43c48a2.pdf)

#### Chest LED Status Colors
| Control Mode | Chest LED Color | Description |
|---|---|---|
| **Normal Operation & Control** | **White** (solid) | Active walking / balancing mode |
| **Prep / Standing Lock Mode** | **Dark Blue** (solid) | Takes preparation pose over 5 s (no balance control) |
| **Damping Mode** | **Orange** (solid) | Motors stop active movement with viscous damping resistance |
| **Zero Torque Mode** | **Purple** (solid) | All motors limp with zero damping resistance |
| **Debug Mode** | **Yellow** (solid) | Built-in `ai_sport` motion controller stopped for low-level SDK control |
| **Low Battery** | **Yellow** (breathing) | Charge or swap battery immediately |
| **Abnormal / Fault Status** | **Red** (breathing) | Hardware/motor fault |
| **Voice Assistant Listening** | **Blue** (breathing) / **Green** (breathing) | Blue = hearing voice while unawakened; Green = awakened & receiving command |

#### Remote Key Combinations
| Action / Mode | Remote Key Combination |
|---|---|
| **Damping Mode (Soft Emergency Stop)** | Long-press **`L2 + B`** (hold `> 5 s` during walking to force emergency damping) |
| **Zero Torque Mode** | Long-press **`L2 + Y`** |
| **Standing Lock / Prep Mode** | Long-press **`L2 + UP`** |
| **Lie Down ↔ Stand Up** | Long-press **`L2 + X`** |
| **Sitting Mode (`SitDown`)** | Long-press **`L2 + LEFT`** |
| **Debug Mode (Stop built-in controller for SDK)** | From Damping/Zero-Torque: Long-press **`L2 + R2`**, then **`L2 + A`** to confirm |
| **Walking & Running Control** | **`R2 + A`** (then **`R2 + DOWN`** = Slow Run, **`R2 + UP`** = Fast Run) |
| **Wave Gesture** | Long-press **`SELECT + Y`** |
| **Handshake Gesture** | Long-press **`SELECT + A`** |
| **Turn Around & Wave** | Long-press **`SELECT + X`** |
| **Toggle Voice Conversation Mode** | Press **`L1 + L2`** simultaneously |
| **Push-to-Talk / Wake Voice Assistant** | Hold **`L2 + SELECT`** |
| **Interrupt Voice / Audio Playback** | Press **`L1 + SELECT`** simultaneously |
| **Audio Test / `audio_detect.py` (twice)** | Press **`L1 + L2 + START`** twice in a row |

---

### Voice Assistant & Audio Playback Specifications
- **Wake-up phrase:** `"Hello Robot"` (in Wake-up Dialogue Mode; times out after 15 s of silence).
- **Audio Import Requirements (`audio_playback`):**
  - **Format:** `WAV`
  - **Sample Rate:** `16 kHz`
  - **Channels:** **`Mono`** (1 channel — stereo files cause playback issues)
  - **Max Size / Duration:** `≤ 10 MB`, `≤ 3 minutes`

---

### Official Instructional Videos (`doc-cdn.unitree.com` Direct MP4 Links)

| Tutorial Topic | Direct Video URL |
|---|---|
| **1. R1 Unboxing** | https://doc-cdn.unitree.com/static/2026/4/23/36e4dcaa09194d3a91640dd78e0a9c5c.mp4 |
| **2. R1 Bracket Installation** | https://doc-cdn.unitree.com/static/2026/4/23/4183cad82946408eb1161c1fd88da9a3.mp4 |
| **3. R1 Startup (Lying Flat)** | https://doc-cdn.unitree.com/static/2026/4/23/392d2f9031824a21b064111643feee46.mp4 |
| **4. R1 Startup on Bracket** | https://doc-cdn.unitree.com/static/2026/4/23/1000a191adbf4f4584559e4978e868c7.mp4 |
| **5. Remote Control Binding** | https://doc-cdn.unitree.com/static/2026/4/23/df0051d5c6284bb5b15f262d8e1197b4.mp4 |
| **6. Robot Control via Remote** | https://doc-cdn.unitree.com/static/2026/4/23/fee3cb4c2d3e408aa4b1ce3672156a02.mp4 |
| **7. R1 Shutdown** | https://doc-cdn.unitree.com/static/2026/4/23/fb6ae033f56748988ba1f96126830e92.mp4 |
| **8. R1 Packing into Case** | https://doc-cdn.unitree.com/static/2026/4/23/d1c34d0ee97f48bbb29c4c2fb5236331.mp4 |
| **9. Joint Calibration (20 DoF — R1 AIR)** | https://doc-cdn.unitree.com/static/2026/4/23/43d4acdc528d45159c4ac30f0c981b98.mp4 |
| **10. Joint Calibration (26 DoF — Basic/EDU)** | https://doc-cdn.unitree.com/static/2026/4/23/b8d6975450ad491ab16392677090a027.mp4 |
| **11. IMU Calibration** | https://doc-cdn.unitree.com/static/2026/4/23/909f45d760c7419e8e9be4b398c07c00.mp4 |
| **12. Development & Debugging** | https://doc-cdn.unitree.com/static/2026/4/23/76032b3dc0e843b293066d911e736bbf.mp4 |
| **13. Installation Holes & Chest Cover Removal** | https://doc-cdn.unitree.com/static/2026/4/23/ce9db434d2b6440a8bdd34931c9149f2.mp4 |
| **14. R1 EDU Backpack Installation** | https://doc-cdn.unitree.com/static/2026/4/23/fd1b80846c6e4a61a2c0ea7a92ccd1ac.mp4 |
| **15. Dex1-1 Hand Installation** | https://doc-cdn.unitree.com/static/2026/9/7/30ec89cda1114e9eb3f12ef3ca04e687.mp4 |
| **16. Dex2/5 Hand Installation** | https://doc-cdn.unitree.com/static/2026/9/7/437a1948dea0448ab8cb4528445c95e4.mp4 |
| **17. Dex3-1 Hand Installation** | https://doc-cdn.unitree.com/static/2026/9/7/945a80360fa0435f93d44b9f1459c553.mp4 |
| **18. LinkerHand O6 Hand Installation** | https://doc-cdn.unitree.com/static/2026/9/7/a930e15a269a4ca0879eaae2ee125cff.mp4 |
| **19. Revo 2 Hand Installation** | https://doc-cdn.unitree.com/static/2026/9/7/efcba7e67e4348dbb7261fe1c8bc4043.mp4 |

---

## 3. CAD Models, URDF & SDK Links (`get_sdk`)

- **Simplified 3D STEP CAD Model (R1 26-DOF with backpack, hand interface, dual cameras):**
  [Download `b46c78eed0d2417c8a2b968df8e8e2b3.zip` (Unitree CDN)](https://oss-global-cdn.unitree.com/static/b46c78eed0d2417c8a2b968df8e8e2b3.zip)
- **Official URDF & Meshes (`unitree_ros`):**
  - R1 AIR (20 DOF): `https://github.com/unitreerobotics/unitree_ros/tree/master/robots/r1_air_description`
  - R1 EDU (26 DOF): `https://github.com/unitreerobotics/unitree_ros/tree/master/robots/r1_description`
- **Official C++ SDK (`unitree_sdk2`):**
  `https://github.com/unitreerobotics/unitree_sdk2`

---

## 4. SDK, DDS Topics & RPC Services Reference (`services_interface`, `high_motion_development`)

### Internal Network Topology (`192.168.123.0/24`)
| Host | IP Address | Role |
|---|---|---|
| **PC1 (Main Control Board — RK3588)** | `192.168.123.161` | Runs `r1_controller` (`ai_sport`), `arm_server.py`, `vui_service`, `audio_player_service.py`, `webrtc_bridge` |
| **Head AI Module (RDK X5 — Basic/EDU)** | `192.168.123.163` | Stereo depth inference (`multi_pipe_stereo_infer`), ZeroMQ video server on ports `5555` / `5556` |
| **PC2 (EDU Expansion Dock — Orin)** | `192.168.123.164` | Secondary development computer (`unitree` / `123`) |

### Key DDS Topics (`unitree_hg::msg::dds_`)
| DDS Topic | IDL Message Type | Rate / Direction | Purpose |
|---|---|---|---|
| `rt/lowstate` (`rt/lf/lowstate`) | `unitree_hg::msg::dds_::LowState_` | 500 Hz (20 Hz `lf`) | IMU (`imu_state`), 35× `motor_state`, 40-byte `wireless_remote`, `mode_pr`, `mode_machine` |
| `rt/lowcmd` | `unitree_hg::msg::dds_::LowCmd_` | 500 Hz | Full-body low-level motor control (only when robot is in **Debug Mode**) |
| `rt/arm_sdk` | `unitree_hg::msg::dds_::LowCmd_` | 50–100 Hz | Upper-body joint control while `ai_sport` balances lower body (`motor_cmd[28].q` = weight `0.0..1.0` on `arm_server.py` / `LowCmd.mode_pr` `0..100` in C++ SDK) |
| `rt/wirelesscontroller` | `unitree_go::msg::dds_::WirelessController_` | 20–50 Hz | Emulated/physical remote joystick (`lx`, `ly`, `rx`, `ry`, `keys`) |
| `rt/odommodestate` (`rt/lf/odommodestate`) | `unitree_hg::msg::dds_::OdomModeState_` | High / Low freq | Odometry position, velocity, yaw |

### High-Level Locomotion RPC (`LocoClient`, service `"sport"` for `ai_sport >= 1.0.2.0`)
| Method / Concept | FSM ID | Description |
|---|---:|---|
| `Damp()` | `1` | Enter viscous damping mode |
| `ZeroTorque()` | `0` | Enter zero-torque limp mode |
| `StandUp()` / `LockedStanding` | `4` | Stand up into preparation lock pose |
| `BalanceStand()` / Locomotion | `830` (AIR) / `801` | Enter active balance & walking mode (`Locomotion20Dofs` on R1 AIR) |
| `SetVelocity(vx, vy, omega, duration)` | — | Walk at target velocity `(vx, vy, omega)` for `duration` seconds |
| `StopMove()` | — | Zero target velocities immediately |

### Arm Action Service (`arm_action` RPC & DDS topics)
- **Built-in gestures (`ExecuteActionById`):**
  - `10`: High Five (`high_five`)
  - `11`: Hug (`hug`)
  - `12`: Right Hand Heart (`right_heart`)
  - `13`: Both Hands Up (`hands_up`)
  - `14`: Reject / No (`reject`)
  - `15`: Right Hand Up (`right_hand_up`)
  - `16`: X-Ray / Ultraman Pose (`x_ray`)
  - `17`: Face Wave (`face_wave`)
  - `18`: Clap (`clap`)
  - `19`: Wave High (`wave`)
  - `20`: Kiss (`kiss` — two-hand kiss on 26-DOF, single-hand kiss on 20-DOF)
  - `21`: Shake Hand (`shake_hand` — holds pose until `StopAction()` or timeout)
- **Teach-mode & Custom Action API:**
  - `EnterTeach(action_name)` / `ExitTeach()` — records taught trajectories into `/unitree/etc/r1_arm_example/<name>.yaml`
  - `PlayAction(action_name)` — plays a recorded or uploaded YAML trajectory
  - `GetActionList()` — lists built-in + custom actions
  - `rt/arm_service_inbound` / `rt/arm_service_outbound` — wireless `.tar.gz` YAML motion upload/download (`API_ID 1001..1003`)

### VuiClient & Audio (`vui_service` / `audio_hub`)
- **LED Strip Control (`SetLedColor`):** 256-color RGB chest/head light bar.
- **Volume Control (`SetVolume` / `GetVolume`):** `0..10`.
- **Voice Playback (`rt/api/voice/request`):** Plays mono `16 kHz` WAV files (`API_ID 1009`) or streams megaphone PCM chunks (`API_ID 4001..4003`).
