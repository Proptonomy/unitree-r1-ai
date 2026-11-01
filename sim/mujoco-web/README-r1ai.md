# The physics sim (our R1 AIR on Unitree's own policies)

[unitree-mujoco-web](https://github.com/legion1581/unitree-mujoco-web) vendored (VENDOR.md): MuJoCo in WebAssembly runs
the physics, onnxruntime-web runs Unitree's firmware policies the way the robot's `r1_controller` does. We added a
**Follow** mode so the physics robot does what our bridge tells the real one. Background:
docs/community-firmware-and-sim.md.

## Run it

```bash
scripts/robot.sh physics              # http://127.0.0.1:5196, following the bridge on :$R1AI_PORT (8765 by default)
R1AI_PORT=8766 scripts/robot.sh physics   # following the simulator bridge instead
# or by hand:
cd sim/mujoco-web && npm install && R1AI_BRIDGE_URL=http://127.0.0.1:8766 npm run dev
```

The dev server listens on 127.0.0.1:5196 only, sends the two cross-origin isolation headers MuJoCo's threads need
(`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`) and proxies `/api` to the
bridge (`R1AI_BRIDGE_URL`, default http://127.0.0.1:8766), so the page's requests stay same-origin. Follow only reads
`GET /api/state`; the page never sends commands to the bridge. A bridge token goes in the URL: `?token=…`.
Log of `robot.sh physics`: `~/.r1ai/physics.log`.

## Policies

Unitree's weights are not in the repo and never go in. Put them in **`~/.cache/r1ai/policy-packs/`**
(or point `R1AI_POLICY_PACKS` elsewhere) in any of these forms, also mixed and in subfolders:

- the bundle `r1-all.zip` (a zip of pack zips, from the upstream README's download),
- single pack `.zip`s,
- extracted pack folders (a folder with `pack.json`; zipped on the fly).

The page imports everything there into the browser (IndexedDB; a progress line shows each file) on the first load,
and again whenever the folder's listing changed since (files added, removed or resized); otherwise it uses the
browser's copy. **Packs → Import .zip…** by hand still works. With an empty folder the page loads, shows the
R1 AIR without a policy and says where the packs go.

Defaults: the R1 AIR body (20 DOF), FSM 830 `locomotion_20dofs/locomotion_20dofs` (the AIR's walk), flat terrain.

**Our own leg policy** (tools/wbc) runs here too: `cd tools/wbc && .venv/bin/python make_pack.py policies/r1wbc_v1.onnx`
writes it into the pack folder; reload and pick `r1ai_wbc/r1wbc_v1` under Policy. The sticks (or the bridge, in
Follow mode) walk it; the **Moves** buttons (or L1 + D-pad on a gamepad) change height and lean: reach low, stretch
up, stand. It stays picked while following, and the arm stream blends in on top of it instead of switching to 831.
`e2e/wbc.mjs` checks it; results in tools/wbc/README.md.

## Follow mode

On by default whenever the bridge answers (the **Follow** button turns it off; then the sim's own keys and gamepad
drive it again). Turning it on puts the AIR's walk (830) on once; a policy picked by hand afterwards stays (the sticks
and arms still follow, the 830/831 switching only runs from 830). The page polls `/api/state` about 15 times a second (`src/r1ai/follow.ts`):

- **Walking:** each walk (`last_walk`) becomes the remote sticks the Wi-Fi backend sends for it (`sticks_for`: a forward
  stick under half is raised to half and the time shortened), held for the same time, then centred. The firmware
  driver then does what the robot does with those sticks (dead band, speed profile, slew).
- **STOP:** the bridge's stop counter (`stops` in `/api/state`) centres the sticks at once. A bridge from before
  the counter: the simulator backends' `moving: false` ends the walk early, else the walk's time does (at most the
  bridge's 2 s cap; the Wi-Fi backend reports no `moving`).
- **Arms:** while the webcam Arms mode streams (`/api/arms/pose` → the bridge's arm controller), its targets and
  weight feed an emulated `rt/arm_sdk` client in the sim worker: the arm command slews to the targets at the bridge's
  `max_arm_speed` and stops while the bridge's collision filter blocks; target and gains (kp 50/50/40/40, kd 2) blend
  with the policy's by the weight. Joint mapping and signs: `src/r1ai/armsdk.ts`, checked by
  `tests/test_physics_sim.py`.
- **830 → 831:** at weight 1 the sim switches to `LocomotionArmsdk` like the firmware (keeping the robot's state) and
  back to 830 at weight 0. **Arms** picks which 831: Unitree's shipping all-joint net (on the 1.0.2.154 / .181 core
  the stick command is overwritten with 0: it balances but does not walk; the status line says "ignores the
  sticks"), a legs-only 1.0.2.223 net (`831_legs_new`, `r1air_armsdk_loco23000`, ...: these walk), or staying in 830
  with the arms blended in (the community's untested "arms on the default walking policy").

`window.r1sim.status()`, `.inspect()` and `.follow()` give the live state in the console.

## Check it

`e2e/follow.mjs` drives a fresh headless Chrome against a **spare** simulator bridge (never 8765): packs imported,
the AIR stands, walks when the bridge walks, takes the arms from a posted T-pose, switches to 831 at weight 1, the
legs-only toggle, STOP. Usage in its header; `DUMMY=1` for zero-weight stand-in packs (plumbing only). With Unitree's real packs it passes 16/16 (2026-11-02; numbers in docs/community-firmware-and-sim.md).
