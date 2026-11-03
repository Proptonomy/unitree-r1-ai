# Whole-body remote control: arms while walking, bending, stretching (plan and status, 2026-11-01)

The goal: one person drives the robot remotely (a gamepad or the keys), the robot's arms copy theirs live, and the robot
balances by itself while it walks, bends down, reaches low and stretches up. Housework needs all of it at once.

## What the robot gives us

| Part | Who moves it | How we command it |
|---|---|---|
| Legs (12 joints) | Unitree's walking policy (`Locomotion20Dofs`, FSM 830) | velocity only: the remote's sticks, which the bridge emulates over Wi-Fi |
| Arms (8 joints, AIR) | the walking policy, or us | `rt/arm_sdk` on the robot: weight 1 switches the legs to `LocomotionArmsdk`, a policy trained to balance while the arms are driven (docs/robot.md) |
| Body height, lean | nobody | the R1's loco server serves four APIs (`GET_FSM_ID`, `SET_FSM_ID`, `SET_VELOCITY`, `SET_MOTION`); none is a height or pitch command. The height commands in unitree_webrtc_connect are the Go2's |
| Whole body | only in Debug Mode (remote: L2+R2, then L2+A) | `rt/lowcmd` at 500 Hz: Unitree's controller stops and ours must balance all 26.7 kg |

So arms while *standing* needs no new controller, only a way to stream the arms on the robot. Arms while *walking*
probably does: in the shipping ai_sport cores (1.0.2.154 / .181) `LocomotionArmsdk` (FSM 831) overwrites the stick
command with 0, so with the arms streamed the robot balances but does not walk (decoded and bench-checked by
unitree-mujoco-web; confirmed in our physics sim with Unitree's own 831 net and config on 2026-11-02, while the
legs-only 1.0.2.223 net walks 0.5 m/s with the arms out: docs/community-firmware-and-sim.md). Robot day 1 checks
this first. Bending and stretching change
the legs, which the walking policy owns: that needs a controller of our own either way.

## Built so far

1. **Gamepad driving** (viewer, `web/src/lib/drive.ts`): left stick walks and steps sideways, right stick turns, B or
   circle is STOP. It uses the keyboard's path: 0.4 s capped walks every 200 ms, sticks centred when let go.
2. **Arms copy you live** (viewer, Me → Arms; `POST /api/arms/pose`): the laptop's webcam pose is retargeted in the
   bridge (the same code as `r1ai mimic`: IK, smoothing, limits, the self-collision filter) and streamed while you
   drive. Letting go of the sticks keeps the arms (a zero walk instead of `/api/stop`); STOP hands them back.
   Tested in the sim: walking with the arms held out, the arms stay where they were put.
3. **On-robot arm relay** (`src/r1ai/onrobot/arm_relay.py`): over Wi-Fi the bridge sends the arm targets about 50 times
   a second to UDP 8891; the relay checks them, publishes `rt/arm_sdk` at 100 Hz and, if the link drops, freezes the
   arms after 0.3 s and hands them back after 1 s on its own. With **Swing** on (Me panel), each arm also swings with
   the other leg, read at 500 Hz on the robot. Tested against a stubbed SDK; never run on the robot yet.
4. **Training environment for our own leg controller** (`tools/wbc/`, in progress): MuJoCo with Unitree's R1 model, a
   policy for the legs that tracks walking speed, body height and forward lean while the arms move at random.

## Robot day 1: arms while walking (robot hanging in the frame, then on the floor; remote in hand)

Nothing below changes modes; the person at the robot stands it up and holds the remote's emergency stop (L2+B).

**Status 2026-11-03 (docs/robot.md, "Robot day 2026-11-03"):** step 1 done. The robot has no `unitree_sdk2py`
(use `unitree_dds_wrapper` like `arm_server.py`), and a modified `arm_server.py` already listens on UDP 8891 with no
watchdog, so steps 2-3 wait until that is sorted out. Expect 831 not to walk with the arms streamed: its all-joint net
is the 1.0.2.154 one. The legs-only net that walks (`r1air_armsdk_loco_old` = `loco23000`) is on the robot too.

1. Copy and probe (read-only):
   `scp -r src/r1ai root@<robot>:/root/r1exp/py/` then
   `ssh root@<robot> 'cd /root/r1exp && PYTHONPATH=/root/r1exp/py python3 -m r1ai.onrobot.arm_relay --probe'`.
   It prints how the robot's own `arm_server.py` writes `rt/arm_sdk` (the weight: `mode_pr` or `motor_cmd[28].q`) and
   whether `unitree_sdk2py` imports there. Fix `SdkArm` to match before going on.
2. Dry run: start the relay with `--dry-run`, start the bridge with Rooted on, tick Me → Arms (not Dry run): the relay
   prints the joint targets it would send. Pull the laptop's Wi-Fi: it must print the weight going to 0 within about
   2 s.
3. Hanging in the frame, relay live: raise one arm slowly from the webcam; check the direction of every joint;
   STOP must hand the arms back.
4. Measure, standing, then walking 1 m with the gamepad:
   - first, read the ai_sport version (`ls /unitree/module/ai_sport/`, the head of `build/humanoid.INFO`): in 1.0.2.154
     and .181, FSM 831 zeroes the stick command (docs/community-firmware-and-sim.md);
   - **the gating test:** with the arms streamed (weight 1, `LocomotionArmsdk`), do the sticks move the robot at all?
     If not, arms while walking needs a different lower-body policy (a walking legs-only 831 net, or ours);
     the viewer then has to ramp the arms out while the sticks are held;
   - with no arm stream (weight 0): do the arms swing by themselves? If yes, the walking policy already swings them;
   - if it walks with the arms streamed: steps, speed, any wobble;
   - with Swing on: does each arm go forward with the other leg? If it's backwards, flip the sign in `swing_offsets`.
5. Read the walking policies' input sizes (`/unitree/module/ai_sport/net/...onnx`), and grep `humanoid.INFO` and the
   loco config for `height`: if a policy takes a height command, bending may need no controller of ours. Also note what
   `SET_MOTION` (7108) does, from the logs, without calling it.

## Bending and stretching: our own leg controller

The route that works on other humanoids (HOMIE, OmniH2O, Unitree's own G1 work): a reinforcement-learned policy for
the legs that takes walking speed, body height and lean as commands and treats the arms as a disturbance, trained in
simulation with randomised physics, then run on the robot.

| Milestone | Where | Done when |
|---|---|---|
| A. Training environment | laptop CPU | the model loads, PD holds it standing, a smoke training runs (`tools/wbc/README.md`) |
| B. First policy | rented GPU (RunPod) | in MuJoCo it walks at 0.4 m/s, crouches to its lowest height and back, leans 30 degrees, with random arm motion and pushes **First pass 2026-11-01** (`tools/wbc/policies/r1wbc_v1.onnx`): walks, turns, crouches to 0.52 m, leans 0.4 rad crouched, stands with the arms up, no falls; actions too large for a robot yet (tools/wbc/README.md) |
| C. Sim to sim | laptop | the exported ONNX policy, run in plain MuJoCo at 500 Hz with one step of delay and sensor noise, still does B **Passed 2026-11-02** in `sim/mujoco-web` (Unitree's model, motor-space ankle damping): walks, turns, reaches low, stretches up, keeps standing and walking with the arms streamed, never falls; with noise and delay it turns at a third of the command (tools/wbc/README.md) |
| D. On-robot runner | robot, Debug Mode, hanging in the frame | a 500 Hz `rt/lowcmd` loop on the robot runs the ONNX policy on the RK3588 CPU with hard limits (joint, torque, tilt: any breach goes to damping), arms from the relay |
| E. First steps | robot on the floor, harness, remote in hand | stands, crouches 10 cm, walks 1 m |
| F. Teleop | robot | gamepad axes for height and lean in the viewer; the arms from the webcam |

D onwards needs the person at the robot to put it in Debug Mode with the remote (we never change modes), and a frame or
a harness: if our controller fails, the robot falls. The analytic squat with gravity compensation that another session
is working on (`scripts/sim_squat_mujoco.py`, `src/r1ai/leg_control.py`) is a useful baseline in the same simulator.

Open questions: whether the policy fits the RK3588 CPU at 50 Hz next to the robot's own services (load about 8 of 8
cores already: docs/robot.md), and how well MuJoCo's contact model matches the AIR's feet.
