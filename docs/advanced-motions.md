# Advanced motions: dances, kung fu, handstands, cartwheels

What people show online comes in three kinds, from cheapest to hardest:

1. **Unitree's own routines** built into the firmware: dances, kung fu, some acrobatics. Started with one command.
2. **Custom motions** trained for the robot: someone records a person (video or motion capture), maps it onto
   the robot's body, trains a controller in a physics simulator on a GPU, then runs it on the robot.
3. **Fight scenes**: usually a person in a motion-capture suit or VR rig driving the robot live through such a
   controller, plus video editing.

Our R1 AIR over Wi-Fi gets joystick walking, preset gestures and state about once a second. Tier 1 may work
over Wi-Fi today; tiers 2 and 3 need joint-level control, which the AIR doesn't give us over Wi-Fi.

## Step 1: the built-in routines (verified from `humanoid.INFO` on 2026-10-25)

`unitree_webrtc_connect` lists 6 R1 motion states (601–604, 607, 608), but inspecting
`/unitree/module/ai_sport/build/humanoid.INFO` on our R1 AIR (firmware 1.4.2) shows that `r1_controller`
(`ucontrol::FSM::loadDanceStates`) actually registers **3 whole-body routines** on the AIR:

| FSM ID | Internal name | Policy ONNX (`/unitree/module/ai_sport/net/motions/dances_air/`) | Time range | Duration |
|---|---|---|---|---|
| `602` | `dance1_subject2_segment2` (Dance 2) | `dance1_subject2/new_policy_30k.onnx` | `[48.56, 61.5]` | **12.9 s** |
| `604` | `niuniuwu` (Twist) | `dance1_subject2_niuniuwu/air_urdf_40k.onnx` | `[0, 29.15]` | **29.15 s** |
| `607` | `gongfu` (Kung fu) | `gongfu/new_policy_25k.onnx` | `[17.47, 25.54]` | **8.1 s** |

Key facts from `humanoid.INFO`:
- Trigger keys for `602`, `604`, and `607` are registered on **`Locomotion20Dofs` (FSM 830)** and `AmpLocomotion`, and when a routine finishes (`Dance finished: time out`) `r1_controller` automatically transitions back into **`Locomotion20Dofs` (FSM 830)**.
- Other `.onnx` policies and trajectory CSVs exist on disk under `/unitree/module/ai_sport/net/motions/` and `/unitree/module/ai_sport/config/trajs/`:
  - `dances_air/weibosite/` and `dances_air/jiequandao/` (ONNX policies present on disk, not loaded by default in `dances_air.yaml`, which is `FMX`-encrypted);
  - `qishen/r1_air_tangqi_faceup.onnx` (`[0, 3.5]` s) and `r1_air_tangqi_facedown.onnx` (getting up from lying face-up or face-down);
  - `tangxia/r1_tangxia_qili.onnx` (`[3.5, 9.7]` s, lying down / standing up);
  - `sitdown/r1_sitdown.csv` (sitting down trajectory);
  - `mimic_actor/` (3 mocap takes + `model.onnx`) and `mimic_punch/` (19 boxing mocap clips + `model.onnx` — present on disk, not in the default callable FSM list).

The viewer's **Routines** panel starts them (`src/r1ai/performances.py`):

- off unless the bridge runs with `--allow-performances`: `scripts/robot.sh start <ip> --allow-performances --allow-modes`;
- requires battery 30 % or more, nothing else running, and an on-screen confirmation; walking is refused while one plays;
- never in the MCP tools: a person next to the robot starts these, never Claude or the AI pilot;
- the remote's emergency stop (`L2 + B`; the robot goes limp and sinks) is the guaranteed way out.

## Step 2: handstands and cartwheels

Inspection of `/unitree/module/ai_sport/net/motions/` on our R1 AIR (firmware 1.4.2) confirms there is **no cartwheel or handstand ONNX policy** in the AIR's `/unitree/module/ai_sport/net/motions/dances_air/` directory (only `dance1_subject2`, `dance1_subject2_niuniuwu`, `gongfu`, `jiequandao`, `weibosite`, `qishen`, and `tangxia`). Community reports in the RoboLegion `#r1-general` channel also note that floor acrobatics quickly tear the stock rubber fists (3D-printed TPU replacements are used for floor routines).

## Step 3: root SSH access & upper-body custom choreography (done 2026-10-25)

See `docs/robot.md` ("Root SSH access & on-robot architecture") for full details. With root SSH on `172.20.10.3`, we found that **upper-body custom choreography and 100 Hz joint control work out of the box on the R1 AIR** without training an RL policy:

1. **Custom YAML keyframe motions (`/unitree/etc/r1_arm_example/<name>.yaml`):**
   - `/unitree/module/r1_arm_example/scripts/arm_server.py` interpolates 17-DOF upper-body keyframes at 100 Hz (`MotionLoader`) and streams them to `r1.pub.ArmSdk()` (`rt/arm_sdk`).
   - While an arm motion runs (`armsdk.weight = 1.0`), `r1_controller` automatically switches the lower body into `LocomotionArmsdk` (`r1air_armsdk_loco_new_alljoint.onnx`) to keep balance, or runs in place while the robot is sitting.
   - New `.yaml` motions can be uploaded over DDS (`file_sync.py` on `rt/arm_service_inbound`) or copied via `scp` to `/unitree/etc/r1_arm_example/` and played by name through the bridge (`POST /api/taught`).
2. **Live 100 Hz arm streaming (`r1.pub.ArmSdk()`):**
   - A lightweight Python relay on the robot (`CYCLONEDDS_URI=/unitree/etc/cyclonedds_noshm.xml`) can receive target arm joint angles over SSH/UDP from the laptop (`r1ai mimic` webcam skeleton tracker) and write them at 100 Hz to `r1.pub.ArmSdk()`.

### Proptonomy show presets

Six additional AIR upper-body routines are available in **Rooted → Custom YAML motions**:
Proptonomy Welcome, Disco Spotlight, Robot Ripple, Maestro, Victory Pulse, and Proptonomy Showtime.
They use eased shoulder/elbow trajectories with a neutral start and finish. The viewer discovers
them from the bridge catalog after the updated Python code is loaded. Clicking a preset installs
and immediately plays it. See [`motions/proptonomy/`](../motions/proptonomy/README.md) for exported
YAML, durations, regeneration, and validation limits. These routines have simulator and geometric
checks; they have not been physically tested on the robot.

## Floor motions through the lie-down slot (2026-12-31)

On the AIR we can also play our own full-body motion, legs included, while the robot lies on its back. The controller's lie-down
slot (Tangxia, FSM 702) plays a trajectory CSV through a policy ONNX, and it accepts other files in the same format. Measured on
our robot (firmware 1.4.2):

- 702 is accepted from stance (FSM 4) while the robot lies on the floor. It plays 6.2 s and ends in damping (mode 1).
- The controller reads the files only when it starts, so a swap needs `mscli restartservice ai_sport`. That takes about 3.6 s and
  leaves the robot limp in mode 0.
- `TangxiaCore::check_safety` ends the motion in damping when the robot leans more than 1 rad from the orientation in the CSV, sideways
  included (turning about the vertical is ignored). The CSV's quaternions therefore have to follow the motion.
- One leg at a time ran on the real robot. The first try at rolling onto the stomach was stopped by that check at 1.02 rad, about a third of
  the way over, because our CSV said "flat on its back" throughout. The corrected roll went all the way over on the second try.
- New and only tried in the simulator so far: `to_back` turns the robot from its stomach onto its back, so Unitree's get-up can stand it up from almost any
  fall (1094 of 1100 random falls), and `soft_liedown` lies down with about half the impact of Unitree's own.

Files, results, the safety steps and the run script: [`tools/floor_motions/`](../tools/floor_motions/README.md). It works over root
SSH, outside the bridge and its limits, so it is only for a person beside the robot who says go for that run.

## Step 4: full-body custom RL choreography (legs + arms)

For motions that also move the legs (custom dances, boxing footwork, acrobatics):
1. **Capture** a person (video pose estimator or BVH mocap, matching the 50–60 Hz CSVs in `/unitree/module/ai_sport/config/trajs/`).
2. **Retarget** onto `/unitree/module/r1_arm_example/assets/R1_AIR.urdf` (20 DOF: 6 per leg + 4 per arm).
3. **Train** an ONNX policy in Isaac Lab / MuJoCo on a RunPod GPU (`unitree_rl_lab`).
4. **Check in MuJoCo** before running on the real robot (as community members in `#r1-showcase` and `#r1-general` have done for custom R1 walking/boxing policies).
5. **Deploy** either on the robot's onboard RK3588 CPU (via `unitree_firmware_tools` secondary development unlock) or from an external SBC/PC over the JST-GH 1.25 Gigabit Ethernet port.

**Ready-made material (checked 2026-10-25).** Nothing ready to run exists for the R1. Everything shared is for
Unitree's bigger G1, whose body differs (29 joints against the AIR's 20), so the trained controllers don't carry
over, but the recorded motions do:
- [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) has `robots/r1_air_description/R1_AIR.urdf`:
  our robot's body model, the starting point for training;
- [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab): Unitree's Isaac Lab training
  code, with G1 dance tasks;
- [experientialtech/g1-moves](https://github.com/experientialtech/g1-moves): 60 dance, martial-arts and acrobatic clips
  with trained G1 controllers; the clips could be retargeted to the R1;
- Unitree's open motion-capture dataset for H1/G1, and community G1 dance projects
  ([g1-dance-rl](https://github.com/OyunbatBatzorig/g1-dance-rl), [g1-dance-studio](https://github.com/mizuharaa/g1-dance-studio));
- [xr_teleoperate issue #287](https://github.com/unitreerobotics/xr_teleoperate/issues/287): R1 support for Unitree's VR
  teleoperation is asked for, and promised for later.

Fight scenes reuse step 4 with a live input instead of a recorded one. Our webcam pose tracking (`r1ai poses`,
the viewer's "Me") is the beginning of that input, but today it only triggers preset gestures.
