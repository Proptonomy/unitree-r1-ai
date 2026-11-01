# What the community knows: the firmware's policies, a firmware-faithful simulator, and the leg hacks (2026-11-01)

Notes from the RoboLegion Discord and from legion1581/unitree-mujoco-web, collected for our R1 AIR. Everything here is
other people's findings on their robots; nothing in this file has been tried on ours yet. Where it changes our plans it
says so.

## unitree-mujoco-web: the R1's real policies in a browser physics sim

<https://github.com/legion1581/unitree-mujoco-web> (MIT, Konstantin Severov; read at commit 319941c, 2026-09-29).

- MuJoCo compiled to WebAssembly runs the physics, onnxruntime-web runs the policies, Three.js draws it. The whole
  sim (MuJoCo, ONNX, the firmware's FSM and policy drivers) runs in a Web Worker; the page only renders and reads input.
- Robots: R1 EDU (24 DOF) and **R1 AIR (20 DOF)**, G1, Go2. Unitree's own MJCF and meshes ship in the repo
  (`public/assets/models/r1`, 34 MB). Terrains: flat, rough, slope, stairs, park.
- The same safety FSM as the robot: ZeroTorque / Damping / Lock / Stance / Policy (keys 0-4), hoist (H), gamepad and
  keyboard teleop including the remote's button combos, a policy inspector (live observations and actions), mocap CSV
  playback, screenshot and webm recording.
- **Firmware-faithful:** `src/core/drivers/r1_fw.ts` drives every policy the way `r1_controller` (ai_sport) does,
  decoded from the robot's binaries, and the author compared it against a bench where the real firmware drove an
  emulated MuJoCo plant ("I can emulate the R1 firmware and attach it to MuJoCo so I can risk it without breaking the
  robot", alar on the Discord). Walking speeds match the bench within about 0.05 m/s (`docs/R1_FIRMWARE_POLICIES.md`
  there). The ankles are modelled as on the robot: `basic_service` turns the joint-space PD of `rt/lowcmd` into motor
  commands for the two-motor ankle linkage, so the stiffness stays the joint kp but the damping is motor-space
  (about 1.7 × kd in pitch, 0.7 × kd in roll). So `rt/lowcmd` takes ankle **joint** angles (an open question in
  `tools/wbc/README.md`), and our training model should copy that damping.
- Needs `SharedArrayBuffer`, so the page must be cross-origin isolated: `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp` (the dev server sets them).
- **Policies are not in the repo.** They are packs (`pack.json` + `config.yaml` + ONNX checkpoints + clips) bundled as
  `r1-all.zip` (87 packs, about 205 MB) from <https://disk.yandex.com/d/TDS0JYh1GSjXow>, imported in the app and kept in
  the browser (IndexedDB). They are Unitree's weights extracted from robots: keep them out of git (ours live in
  `~/.cache/r1ai/policy-packs/`).

### The AIR's policies (from their `docs/R1_FIRMWARE_POLICIES.md`)

| FSM | pack | what it does |
|---|---|---|
| 830 | `locomotion_20dofs` (+16 alternative nets) | the AIR's walking (`Locomotion20Dofs`, what our robot runs); 0.5 m/s at half stick, about 1.75 m/s at full stick in the fast profile |
| 831 | `locomotion_armsdk/831_alljoint` | `LocomotionArmsdk`, entered when an arm-SDK client sets weight 1 (`r1air_armsdk_loco_new_alljoint.onnx`, docs/robot.md) |
| 831 | `831_legs_{new,old}`, `223_r1air_armsdk_loco23000` | legs-only arm-SDK nets from firmware 1.0.2.223: **these walk** (0.45-0.63 m/s) with the arms free |
| 832 / 833 | `locomotion_gait`, `locomotion_armsdk_gait` | slow gait nets, both bench-checked on the Air body too |
| 602, 604, 607 (+601, 603, 608 commented out) | `dances_air` | the dances |
| 702 → 701 | `tangxia_air` → `qishen_air` | lie down and get up (remote L2+X long) |
| 804 / 805 | `mimic_actor`, `mimic_punch` | flips and boxing from firmware 1.0.2.223; the shipping firmware does not register them |

### The finding that matters for us: 831 does not walk on the shipping firmware

In the shipping ai_sport cores (1.0.2.154, and 1.0.2.181 before it) **FSM 831 computes the stick command and then
overwrites it with 0** (`r1_fw.ts`: "831 alljoint (1.0.2.181 / .154 core): the stick command is computed then
overwritten with 0"; bench-confirmed for the EDU's 816 the same way). And without an arm-SDK client the firmware drops
back to 830 about 3 s after entering 831.

So if our robot runs that core, **streaming the arms (`rt/arm_sdk`, weight 1) makes the robot balance in place and
ignore the walking sticks**: arms while standing works, arms while walking does not. Our arm relay and the viewer's
Arms mode were built assuming it walks (docs/whole-body-control.md). What to do about it:

1. Robot day 1 first reads the robot's ai_sport version and checks this directly (docs/whole-body-control.md).
2. If it holds: walk with the arms at the robot's own control (weight 0), and stream the arms when standing still, or
   ramp the weight down whenever the sticks move. The relay's 1 s ramp makes the hand-over smooth but not instant.
3. The real fix is a lower-body policy that walks with free arms: either one of the 1.0.2.223 legs-only 831 nets that
   do walk (swapping it in is firmware surgery, see the slot hijack below), or our own (`tools/wbc/`).

## The Discord: getting at the legs

Hikari's recap of running an unwired motion (`weibosite`) on an R1, RoboLegion Discord, in substance:

- `weibosite` is an orphan motion: its policy and trajectory files are on the robot, but it has no FSM id (it is not in
  the encrypted `dances.yaml`), so `/motion` cannot call it. Editing the generated yaml is useless: it is rebuilt at
  every boot.
- **Slot hijack:** the asset files survive the regeneration and the PD gains are common to all dances, so they
  overwrote the files of a wired slot, `niuniuwu` (FSM 604): the policy with weibosite's stable checkpoint
  (`dances/weibosite/policy_23k.onnx`; the `dance_weibosite/policy.onnx` one fell at 5 s), the trajectory with
  `WEIBOSITE_50hz.csv` resampled from 50 to 60 Hz (the slot's rate), plus a smooth transition to the start pose and a
  short hold at the end (without it the robot toppled in the post-dance hold: "that was the key").
- **Trigger:** going from 811 straight to a dance FSM is rejected (code 1001). It must pass through FSM 4 (locked
  standing) just before, and FSM 4 is unstable, so the timing is tight: about 0.25 s in FSM 4, then fire the dance.
- **Deploy:** lie the robot down, `mscli restartservice ai_sport` (policies load when the service starts), stand it up.
  Result: `/motion 604` plays weibosite for about 10 s and returns to 811, stable. They kept backups (`*.niuniu.bak`).
- It needs root, or at least write access to the robot's file system (Hikari). The weibosite files were
  on the robot itself, not in the Yandex bundle.

Other setups on the Discord (search "mujoco" / "armsdk" in RoboLegion, read 2026-11-01):

- **Firmware in the loop (alar, #r1-general, 2026-10-04):** the R1's own OTA binaries (legion1581 extracted them) run
  in Docker on Apple Silicon (both arm64), and a bridge forwards the low-level motor commands they publish over DDS to
  MuJoCo; unitree-mujoco-web gained a mode that takes motor commands from such an external source instead of running
  the ONNX policies itself. That tests the real firmware, including policies and static motions the web packs don't
  cover. NoamLevi (2026-10-05) runs mimic_punch / mimic_actor in MuJoCo and is moving them to a real robot (not in the
  shipping callable list).
- **Arms on the default walking policy (legion1581, #r1-general, 2026-08-04):** "you can even operate upper body at the
  default WBC running policies": Unitree may blend arm-topic commands into the normal walking policy. Untried by him;
  worth testing on robot day with a weight below 1 (does the robot stay in 830 and still walk?).
- **a-bissell/r1-motion-sim** (App13, #r1-general): a BeyondMimic / whole-body-tracking policy for the R1 with a
  129-dim observation (reference joint positions and velocities, anchor orientation, base angular velocity, joint
  positions and velocities, last action); `pipeline_spec.md` there. A reference for motion tracking beyond our
  `tools/wbc`.
- The meshes in the community sims are Unitree's own (`unitreerobotics/unitree_mujoco`, `unitree_robots/r1`), the same
  files as our `~/.cache/r1ai/mujoco/r1_air/`.

**For us:** the same trick would swap a walking legs-only 831 net (or later our own policy) into the arm-SDK slot. It
writes under `/unitree/module/ai_sport`, outside `/root/r1exp`, restarts Unitree's controller and changes what a
stock FSM does: we only do it with the person at the robot deciding to, backups first, robot lying down, and after it
has worked in the web sim with the same files. Never from a script on our own.

## What we do with it

1. **Embedded (2026-11-01): `sim/mujoco-web`**, vendored at upstream 319941c (VENDOR.md lists our changes; how to run
   it: its README-r1ai.md). `scripts/robot.sh physics` serves it on http://127.0.0.1:5196 with the two isolation
   headers, proxying `/api` to the bridge on `$R1AI_PORT`. Unitree's packs go in `~/.cache/r1ai/policy-packs/`
   (`r1-all.zip`, pack zips or extracted folders; never in git) and are imported into the browser on the first load
   and whenever that folder changes.
   It starts on the R1 AIR body, FSM 830 `locomotion_20dofs`, flat ground. **Follow mode** (on whenever the bridge
   answers) makes the physics robot do what the bridge tells ours, from `GET /api/state` at ~15 Hz:
   - every walk becomes the same remote sticks the Wi-Fi backend sends (`sticks_for`: vx 0.3 m/s is ly 0.5 for a
     shortened time), fed to the firmware's own stick path; a STOP (the bridge's `stops` counter) centres them at once;
   - the webcam Arms mode's targets and weight drive an emulated `rt/arm_sdk` client in the sim (target and gains
     blended by the weight, slewed at the bridge's `max_arm_speed`); at weight 1 the sim enters 831 like the
     firmware and returns to 830 at weight 0;
   - the **Arms** choice compares Unitree's shipping 831 all-joint net (command overwritten with 0), a legs-only
     1.0.2.223 net (`831_legs_new` / `r1air_armsdk_loco23000`, which walk) and staying in 830 with the arms blended.
   Checked with Playwright (`sim/mujoco-web/e2e/follow.mjs`, headless Chrome, a spare sim bridge), **16/16 with
   Unitree's real packs** (2026-11-02, all 87 packs of `r1-all` imported on the first load):
   - 830 (`locomotion_20dofs/locomotion_20dofs`, the 1.0.2.154 Air default walk, forward limit 1.0 m/s): a bridge
     walk of vx 0.3 becomes stick ly 0.5 (command vx 0.5) and the robot walks **0.59-0.61 m/s**, 1.72-1.75 m in the
     test window. The Wi-Fi backend sends a slow walk as half stick for a shortened time, so the distance is about
     right but the speed is twice what the bridge asked for. Worth knowing on the real robot, not fixed here;
   - weight 1 hands over to 831 in 1.18 s with the arms in the T-pose (shoulder roll ±1.63), still standing (0.72 m);
   - **831 all-joint, Unitree's config: the stick is held at ly 0.5, the command stays 0 and the robot stands still**
     (speed below 0.001 m/s). The decoded finding holds in the sim with the real net;
   - the legs-only `831_legs_new` net gets vx 0.5 and **walks 0.48-0.50 m/s with the arms out**
     (docs/img/physics-sim-831-legs-arms-out.png);
   - STOP centres the sticks in 0.10 s, the release returns to 830, a hand-picked policy stays while following;
   - the physics runs 17-20 times faster than real time headless on this Mac.
   (The earlier run on zero-weight stand-ins, `DUMMY=1`, only checked the plumbing.)
2. **Test our own policy there:** export `tools/wbc` policies as a pack (same ONNX), so a crouch or lean is seen next to
   Unitree's walking in the same physics.
3. **Model fixes for training:** copy their motor-space ankle damping and the Air torque limits (60 / 50 / 33 N·m,
   which `tools/wbc` already uses).
