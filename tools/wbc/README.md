# Whole-body control, milestone 1: a lower-body RL policy for the R1 AIR

A HOMIE-style setup: one policy drives the 12 leg joints so the robot walks and holds a commanded pelvis height
(deep crouch to full stand) and forward lean, while someone else moves the 8 arm joints (live teleoperation).
In training the arms follow random targets through their own PD and act as a disturbance; the policy sees
their joint positions and velocities.

Status: a first policy, `policies/r1wbc_v1.onnx`, trained on 2026-11-01 (below). Simulation only: never run on
the robot. These are experiment tools, not part of the `r1ai` package or its tests.

## First policy: r1wbc_v1 (2026-11-01)

One RTX 4090 (RunPod), the default `train.py` settings, 400 M env steps in 27 min (about 290,000 env steps/s while
training; about $0.90 of GPU time). Final evaluation: every robot survives the full 20 s episode (1000 steps), height
error 0.8 cm, lean error 0.03 rad, velocity error 0.15 m/s. `play.py`'s scripted 20 s demo in C MuJoCo (500 Hz, the
loop the robot runner will use) does not fall:

| t (s) | command | arms | rms error: height (m), lean (rad), vx, vy (m/s), wz (rad/s) |
| --- | --- | --- | --- |
| 0 | stand, 0.70 m | neutral | 0.001, 0.024, 0.01, 0.01, 0.01 |
| 2 | walk 0.3 m/s | neutral | 0.003, 0.013, 0.02, 0.03, 0.12 |
| 6 | turn 0.8 rad/s | out to the side | 0.003, 0.030, 0.05, 0.05, 0.14 |
| 9 | crouch to 0.52 m | neutral | 0.000, 0.022, 0.01, 0.01, 0.02 |
| 13 | crouched, lean 0.4 rad | reaching low | 0.005, 0.076, 0.01, 0.01, 0.01 |
| 17 | stand tall, 0.73 m | up | 0.014, 0.046, 0.15, 0.12, 0.40 |

![r1wbc_v1: walking, turning with the arms out, crouched, leaning crouched, stretching up](../../docs/img/r1-wbc-v1-strip.png)

Before it goes near the robot:
- **Actions are huge:** the largest action is 33 units (0.5 rad each), so many leg targets sit on the clip at the
  joint limits: bang-bang control that real motors and gearboxes won't like. v2 should bound the actions (clip or
  tanh at a few units) and penalise their size.
- Standing tall with the arms up wobbles (yaw rate error 0.4 rad/s).
- Velocity tracking is loose (0.15 m/s average error).
- The ankles are serial joints with joint-space damping; the robot damps them in motor space (about 1.7 × kd in
  pitch, 0.7 × kd in roll: docs/community-firmware-and-sim.md). v2 should copy that.
- Sim to sim (milestone C, below): it passes in a different physics with the robot's ankle damping.

`runs/r1wbc_v1/` (gitignored) has the checkpoints, `progress.jsonl` and the full demo GIF.

## Sim to sim: r1wbc_v1 in the physics sim (2026-11-02)

`make_pack.py` writes the ONNX as a policy pack next to Unitree's (`~/.cache/r1ai/policy-packs/r1ai/<name>/`, not
committed); `sim/mujoco-web/src/r1ai/wbc.ts` runs it there. What changes from training: Unitree's own `r1_air.xml`
(meshes and foot collision instead of our foot spheres), the **motor-space ankle damping** the robot has, that sim's
contact settings, and the command path the Wi-Fi backend uses (the bridge's walk becomes remote sticks; the stick
times our `vel_range`). Height and lean are on L1 + D-pad and panel buttons there; the arms come from the bridge's
arm stream through the emulated arm-SDK client. `sim/mujoco-web/e2e/wbc.mjs` drives it from a spare sim bridge:

| check (e2e/wbc.mjs) | r1wbc_v1 | + training's sensor noise and one step (20 ms) of delay |
| --- | --- | --- |
| stands 3 s | 0.70 m | 0.70 m |
| bridge walk vx 0.3 → command 0.2 m/s | 0.21 m/s, 0.89 m in 5 s, sideways drift 0.04 m/s | 0.24 m/s, drift 0.10 m/s |
| turn: command 0.25 rad/s | 0.20 rad/s | **0.09 rad/s** (the only failed check) |
| reach low (0.52 m, lean 0.4 rad) | 0.52 m, 0.39 rad | 0.53 m, 0.38 rad |
| stretch up (0.73 m) | 0.72 m | 0.72 m |
| arms streamed (T-pose, weight 1): policy kept, standing | yes, 0.69 m | yes, 0.69 m |
| walk with the arms out, command 0.2 m/s | 0.31 m/s, drift 0.13 m/s | 0.24 m/s, drift 0.13 m/s |
| STOP: stands still, policy kept | yes | yes |
| never fell | yes (11/11 checks) | yes (10/11) |

Speeds are the sim's estimate at the end of each window. So the policy is not tuned to its training physics: it
carries over to Unitree's model and ankle damping. What's left before a robot: the action size (the ankle roll still
asks for ±13 units, clipped to its ±0.21 rad travel), turning under noise and delay, the sideways drift with the arms
out, and the gap between what the bridge asks (0.3 m/s) and what the stick gives our policy (0.2 m/s).

![r1wbc_v1 in the physics sim, reaching low](../../docs/img/physics-sim-r1wbc-reach-low.jpg)
![r1wbc_v1 walking with the arms streamed](../../docs/img/physics-sim-r1wbc-walking-arms-out.jpg)

```bash
.venv/bin/python make_pack.py policies/r1wbc_v1.onnx                    # plain
.venv/bin/python make_pack.py policies/r1wbc_v1.onnx --name r1wbc_v1_delay_noise --cmd-delay 0.02 --noise
# then reload the Physics page and pick r1ai_wbc/r1wbc_v1 under Policy; e2e: header of sim/mujoco-web/e2e/wbc.mjs
```

## Files

| file | what it is |
| --- | --- |
| `r1_model.py` | builds `assets/r1_air_wbc.xml` from Unitree's `R1_AIR.urdf` + foot spheres and joint defaults from `R1_C++.xml`; PD gains; leg IK for the standing pose and the reachable height/lean range |
| `assets/r1_air_wbc.xml`, `assets/r1_air_wbc.json` | the generated training model (no meshes, 19 KB) and its derived numbers (standing pose, height table) |
| `wbc_common.py` | observation and action layout, command ranges, arm teleop ranges; numpy/jax-agnostic, so the robot-side runner can reuse it |
| `env.py` | the MuJoCo Playground (MJX) environment: commands, arms, rewards, termination, domain randomisation |
| `train.py` | Brax PPO training; `--smoke` is a tiny CPU run |
| `play.py` | rollout in plain C MuJoCo with the 500 Hz / 50 Hz loop the robot will run, GIF/MP4 output, ONNX export and check |
| `policy_io.py` | load params, numpy policy, ONNX graph |
| `check.py` | the checks listed below |
| `make_pack.py` | writes a policy as a pack for the physics sim (`sim/mujoco-web`), with every constant its driver needs |
| `requirements.txt` | pinned venv |

Outputs (checkpoints, videos, ONNX) go to `runs/` (gitignored), the venv to `.venv/` (gitignored).

## Model

- The full R1 XML has waist roll/yaw, wrist roll and three dummy joints; the AIR has 20 joints (6 per leg, 4 per
  arm) and a fixed torso. The model is built from `R1_AIR.urdf` (26.676 kg), so none of the full R1's extra joints
  exist. `check.py` compares it joint by joint with the URDF and the leg/arm kinematics with `R1_C++.xml`
  (0.01 mm).
- Contacts: only the 4 sole spheres per foot touch the floor (MJX needs primitives; meshes are visual only),
  through 8 explicit floor-sphere pairs whose friction is randomised per env. Friction cones are elliptic: with
  pyramidal cones MuJoCo Warp 3.17 ignored the friction coefficient (a sole at friction 0.02 held like one at
  1.0, where C MuJoCo and MJX-JAX slide 4-13 cm); with elliptic cones all three agree.
- Joint order = URDF order = DDS slots 0-11, 15-18, 22-25 (`r1_model.DDS_SLOT`).
- The ankles are a parallel linkage on the real robot; the model treats them as serial pitch/roll joints,
  like Unitree's own MuJoCo model.
- Reachable pelvis height (soles flat, centre of mass over the soles, arms down, 0.05 rad inside the limits):
  0.44 m (ankle dorsiflexion limit) to 0.74 m (straight legs). Commanded range: 0.46-0.73 m. Standing pose:
  0.70 m (knee 0.78 rad). The hip pitch axis is canted 25 degrees, so the IK uses all 6 leg joints.
- Forward lean: the IK keeps the centre of mass over the soles up to 0.65 rad at full height and at least 1.2 rad
  (the end of the sweep) when crouched; commands are capped at 0.5 rad (29 degrees).

### PD gains

Position actuators at 500 Hz, force limits = URDF effort limits (hip/knee 60 N·m, ankle 50, shoulder 60/60/33,
elbow 33). `R1_C++.xml` says 88/139 N·m for hip/knee; we use the URDF's lower numbers.

| joint | kp (N·m/rad) | kd (N·m·s/rad) | why |
| --- | --- | --- | --- |
| hip pitch / roll | 80 | 2 | saturates at 0.75 rad error |
| hip yaw | 60 | 2 | |
| knee | 100 | 3 | saturates at 0.6 rad; the deep-crouch gravity torque (about 19 N·m) is 0.19 rad of error |
| ankle pitch | 80 | 3 | must beat the inverted-pendulum stiffness m·g·l = 157 N·m/rad over two ankles; at 30 (G1-like) the robot tips over its toes within a second under PD alone |
| ankle roll | 40 | 2 | |
| arms | 50 / 50 / 40 / 40 | 2 | Unitree's arm_sdk gains (`src/r1ai/joints.py`) |

## Task

- Policy at 50 Hz, physics at 500 Hz (10 substeps). Actions: 12 leg position offsets from the standing pose,
  0.5 rad per unit (ankle roll 0.25), unbounded Gaussian policy (legged_gym / HOMIE style), targets clipped
  0.05 rad inside the joint limits.
- Commands, resampled every 4-8 s: 35 % stand (zero velocity, height 0.46-0.73 m, lean 0-0.5 rad); otherwise
  walk with vx ±0.4 m/s, vy ±0.3 m/s, yaw rate ±1 rad/s, height 0.62-0.73 m, lean 0-0.2 rad.
- Arms: a new random target every 0.5-3 s (scaled 0-100 % from the neutral pose, 20 % neutral), approached at
  0.5-4 rad/s.
- Policy observation (68): gyro, gravity from the IMU quaternion, 20 joint positions and velocities, last
  action, command (5), gait clock (frozen when standing), stand flag. No base linear velocity. The critic also
  gets base velocity, height, contacts, sole velocities, leg torques, pushes, latency and the arm goal.
- Rewards: velocity, height, lean tracking (exponential kernels); roll, angular velocity, vertical velocity,
  torque, action rate, joint acceleration, joint limits, knee below 0.1 rad, hip roll/yaw away from the IK pose
  for the commanded height, foot slip, air time and gait phase (walking only), feet closer than 12 cm, foot motion
  when standing, termination.
- Termination: roll > 0.6 rad, lean > command + 0.6 rad or < -0.5 rad, pelvis below 0.3 m.
- Domain randomisation: floor/sole friction 0.4-1.25, link masses ±10 %, torso -0.5..+2 kg (battery), hands
  0-1 kg payload, torso centre of mass ±2 cm, leg motor strength ±15 % (kp, kd and torque limit together),
  joint friction ×0.5-2, armature ×1-1.5, velocity kicks 0.1-0.8 m/s every 4-8 s, actuation latency 0-20 ms
  (up to one policy step), observation noise and a ±0.02 rad joint calibration offset per episode.
  `check.py` confirms per-env friction and motor strength change the physics under MuJoCo Warp (it can silently
  ignore per-env fields; geom friction and pyramidal-cone friction were ignored before the change above).

## Setup

```bash
cd tools/wbc
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python r1_model.py   # only to rebuild assets/ (needs ~/.cache/r1ai/mujoco/r1_air or R1AI_MODEL_DIR)
```

Training needs only the repo (the model is in `assets/`). `check.py` and mesh renders in `play.py` also need
Unitree's files in `~/.cache/r1ai/mujoco/r1_air/` (`R1_AIR.urdf`, `R1_C++.xml`, `meshes/`).

## CPU smoke run and checks

```bash
.venv/bin/python check.py              # all checks incl. a smoke training run
.venv/bin/python check.py --no-train   # about a minute
.venv/bin/python train.py --smoke      # the smoke run alone
.venv/bin/python play.py runs/smoke --onnx runs/smoke/policy.onnx --video runs/smoke/demo.gif
.venv/bin/python play.py runs/smoke --zero --arms neutral   # PD only, no policy
```

Measured on 2026-11-01 on an M1 Max, CPU only, while other jobs kept the machine at a load average of 30-140
(10 cores), so the times below vary by 3x between runs:

- `check.py`: 12/12 passed (11 min 13 s at load 50-65; 3 min 50 s for an earlier run at lower load). The model
  is 26.676 kg with the URDF's 20 joints and limits; legs and arms match `R1_C++.xml` to 0.012 mm; from the
  standing keyframe under PD only the robot stays up (max tilt 3.5 degrees, pelvis drop 1.4 cm, no sole slip
  over 3 s; in the MJX env 8/8 envs survive 1 s with zero action); the MJX observation equals the C MuJoCo one
  in `play.py` to 3e-8; per-env friction (0.02: sole slides 128 mm, 1.0: 9 mm) and motor strength reach the
  physics under Warp; ONNX and numpy actions equal Brax's to 2e-6.
- Smoke training (32 envs, 42 k env steps, 4 evaluations on 16 envs, same code path as the GPU run): 207 s end
  to end at lower load, before the switch to elliptic cones (about 30 s of it compilation, 300-415 env steps/s while training, i.e. 3,000-4,000
  physics steps/s), 648 s in the last run (13-153 env steps/s under load).

| env steps | eval reward | eval episode length (steps of 20 ms) | height error (m) | velocity error (m/s) |
| --- | --- | --- | --- | --- |
| 0 | -3.49 | 22.9 | 0.079 | 0.77 |
| 14,080 | -2.91 | 30.2 | 0.081 | 0.67 |
| 28,160 | -2.68 | 34.3 | 0.055 | 0.61 |
| 42,240 | -3.45 | 41.8 | 0.063 | 0.71 |

Episode length rises steadily (the policy falls later); the reward is noisy at this size (16 eval envs).
Brax's per-training-episode metrics did not appear in the log (only steps/s), so the direction is judged from
these 4 evaluations. This proves the pipeline, not learning: a useful policy needs about 10,000 times more steps.

MJX on a CPU is slow: MuJoCo Warp (`--impl warp`, the default) runs about 2.5 times faster here than the JAX
backend (245 against 87 env steps/s for 64 envs). C MuJoCo runs the same model at about 49,000 physics steps/s (100× real time) on one core, so `play.py` is fast.

## GPU run

On one NVIDIA GPU (CUDA 12 driver), from a clone of this repo:

```bash
cd tools/wbc
uv venv --python 3.12 .venv
sed 's/^jax==0.12.0.1/jax[cuda12]==0.12.0.1/' requirements.txt > /tmp/req-gpu.txt
uv pip install --python .venv/bin/python -r /tmp/req-gpu.txt
.venv/bin/python check.py --no-train
.venv/bin/python train.py --run r1wbc_v1          # 8192 envs, 400 M steps, 20 evaluations
.venv/bin/python play.py runs/r1wbc_v1 --onnx runs/r1wbc_v1/policy.onnx --video runs/r1wbc_v1/demo.mp4
```

PPO settings (`train.py` `GPU`): 8192 envs, unroll 20, batch 256 × 32 minibatches, 4 epochs, γ 0.97, lr 3e-4,
entropy 0.005, clip 0.2, policy 512-256-128 and critic 512-256-128 (swish), observation normalisation. This is
Playground's tuned G1 joystick configuration, with twice the steps for the extra height/lean/arm task.
`--impl jax` switches MJX from MuJoCo Warp (Playground's default for G1) to the JAX backend if Warp gives trouble
(untested in a training run: only env steps were run with it). `--restore` (start from a checkpoint) is untested.

The venv pins brax to a main-branch commit: brax 0.14.2 on PyPI calls `jax.device_put_replicated`, which jax 0.12
removed (PPO crashes at the start). Don't "fix" that line back to the PyPI release unless jax is pinned to 0.9.x.

Expected time: the MuJoCo Playground paper reports G1 and Booster T1 joystick policies on flat ground in under
30 minutes on two RTX 4090s (their config: 200 M steps). Our robot is a bit smaller (20 joints, 8 contacts) and
the default run is 400 M steps, so about 1.5-2 hours on one RTX 4090 or similar, less on an H100. A first
policy that walks and crouches will likely take 2-4 runs of reward tuning: plan on 4-8 GPU hours. This is an
estimate from the paper, not a measurement: CPU speed here says nothing useful about a GPU.

What to watch: `eval/avg_episode_length` should reach 1000 (no falls in 20 s), then `eval/mean_height_error`
should drop under about 0.03 m and `eval/mean_vel_error` under about 0.15 m/s.

## Open questions

- Reward weights and command ranges are untested at scale; the first GPU run is the real test.
- Only the feet collide. Arms can pass through the torso and legs in simulation, knees and hands through the
  floor; a real teleop arm pose that hits the body is not modelled.
- Effort limits: the URDF (60 N·m hip/knee) and `R1_C++.xml` (88/139 N·m) disagree; we use the URDF.
- Armature (0.01 kg·m²), joint friction and the IMU noise are guesses; randomisation covers a range.
- Does `rt/lowstate` give ankle pitch/roll in joint space (as here) or the two motor angles of the linkage?
  This decides whether the robot-side runner needs the linkage kinematics.
- The robot-side runner (500 Hz `rt/lowcmd` in Debug Mode, ONNX on the RK3588) is the next milestone. It must use
  the same observation (`wbc_common.policy_obs`), the same gains, clip the leg targets, and send the arm targets
  from teleoperation with the arm gains above.
- Lean is capped at 0.5 rad and the crouch at 0.46 m; both could go further once a policy works.
