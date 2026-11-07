# How others make robot simulation realistic: variation, randomness, generated video

2026-11-07. A survey of what LeRobot, NVIDIA, 1X, Google DeepMind, AgiBot and recent papers do to make simulated
training data varied and close to reality, and what it means for our pillow work (`sim/household`, the dynamic G1;
`docs/g1-whole-body-control.md`). Sources at the end; vendor numbers are vendor claims.

## The five techniques in use

| Technique | What it is | Who uses it | Evidence |
|---|---|---|---|
| **1. Domain randomization (DR)** | Every episode samples new physics (mass, friction, actuator gains, damping, delays) and visuals (colours, textures, lighting, camera pose), so the policy learns to ignore what varies | Isaac Lab (event terms; automatic DR as a curriculum), mjlab (MuJoCo: `pd_gains`, `effort_limits`, mass with valid inertia), NVIDIA's SO-101 sim-to-real course, LeHome | Isaac Gym's reference ranges: actuator P-gain x0.75-1.5 (log-uniform), joint damping 0.3-3.0, resampled at reset. The standard first step for sim-to-real |
| **2. Real-to-sim calibration and digital twins** | Fit the simulator to the real thing: physical parameters from real video (system identification), scenes from a phone scan (Gaussian splatting) | PhysTwin + Gaussian-splat policy evaluation (soft bodies: plush toys, rope), GSWorld, RoboGSim, AgiBot World 2026 (1:1 digital twins released with the real data), DiffCloth (differentiable cloth with friction: identifies cloth friction) | Real-to-sim evaluation of soft-body tasks correlates strongly with real-world success; limits: unmodelled physics, needs good video |
| **3. Generated video as training data** | A video world model, fine-tuned on a few robot demos, "dreams" the robot doing new tasks in new places; an inverse-dynamics model recovers actions from the video ("neural trajectories") | NVIDIA DreamGen / GR00T-Dreams (Cosmos Predict + Cosmos Reason picks good dreams), 1X World Model (14 B video model: web video, then 900 h egocentric human video, then 70 h of robot data; an IDM maps pixels to actuators) | DreamGen: a humanoid learned 22 new behaviours in 10 new environments from teleop data of one pick-and-place task (11 -> 43 % on new behaviours in seen environments). NVIDIA: GR00T N1.5's synthetic data in 36 h instead of ~3 months of teleop |
| **4. Generative visual augmentation of sim** | Render the simulation, then repaint it photorealistically with a model conditioned on segmentation / depth / edges, with text prompts for new looks ("wooden floor", "dim evening light") | NVIDIA Cosmos Transfer (1, 2.5), RoboTransfer; NVIDIA's SO-101 course ("Strategy 3: augmenting datasets with Cosmos") | A 2026 paper: zero-shot sim-to-real on a Franka, 35 % average success from ~800 synthetic demos per task and no real ones. NVIDIA: combining DR + Cosmos beats either alone (no numbers given) |
| **5. Human video, and world models as evaluators** | Co-train on cheap first-person human video; use a video world model to evaluate a policy before running it on the robot | EgoHumanoid (+51 % over robot-only, mostly in unseen places), ZeroWBC (whole-body control from egocentric video, on a Unitree G1), Human-as-Humanoid (4.8-7.2x demo throughput over teleop); DeepMind evaluates Gemini Robotics policies in a Veo world simulator (1600+ real evaluations to validate it) | Human video helps most in new environments; world-model evaluation tracks real success but can hallucinate |

**LeRobot** itself is the glue rather than a simulator: one dataset format and `make_env` interface over many
simulators (LIBERO, Meta-World, Aloha, IsaacLab Arena via EnvHub with GR00T / pi0 / SmolVLA / ACT / Diffusion
policies, LeIsaac for the SO-101). Its DR comes from the simulator underneath. The closest work to ours is
**LeHome** (ICRA 2026): a household simulator for deformable objects (garments, food) aimed at low-cost robots and
LeRobot hardware.

**Cloth is the weak spot everywhere.** No paper found trains a humanoid to handle laundry entirely in simulation; cloth
work uses simulation for perception (randomized Blender cloth with labelled keypoints) and real demonstrations for
control. A 2026 survey names irregular sizes and varied starting states as unsolved.

## What this means for us

Our dynamic-G1 results so far come from fixed, deterministic scenes: the put-on passed at exactly two settings
(lift 0.40 / 10 cm, lift 0.36 / 8 cm) and failed at the neighbours (25-67 %). That is the fragility DR is meant to
expose and train out. In order of cost:

1. **Seeded randomization in `sim/household` (cheap, do first).** Each run draws, from a seed: the pillow's place
   and yaw (+-10 cm, +-15 deg), the robot's start, the case's and pillow's friction (x0.7-1.3), the pillow's mass
   (0.6-1.1 kg) and softness (foam/fluffy), the case's size (+-3 cm), the arm gains (x0.75-1.5, Isaac Gym's range),
   a control delay (0-20 ms), lighting and camera pose (+-5 cm, +-3 deg). Report the pass rate over 24-50 seeds, not
   one setting. The teleop scene already does this for rooms (`scene.WORLD` per seed); the dynamic scene needs the
   same.
2. **Calibrate the cloth to the real pillowcase (cheap).** Film the real case being lifted, dropped and dragged
   (we have the demo recorder) and fit the sim case's stiffness, damping and friction to it (system identification,
   as DiffCloth / PhysTwin do). Then randomize around the fitted values, not around guesses.
3. **Use the user's videos twice.** They are already labelled (`docs/human-demos.md`); co-training a policy on them
   with sim data is what EgoHumanoid / 1X do, and our recorder captures the robot's (chest-camera) view.
4. **A digital twin of the real bedroom.** The property-walkthrough pipeline (video -> MapAnything -> geometry)
   already turns a phone video into a scene; a Gaussian-splat render of the room would make the camera images real.
5. **Photoreal repainting of sim episodes (Cosmos Transfer).** Condition on our MuJoCo segmentation + depth renders.
   Heavy: needs checking whether the 2B model fits the 4070's 12 GB, else a RunPod A6000.
6. **Dream new episodes (DreamGen-style).** Fine-tune a video model on our sim and real demos, recover actions with
   an IDM. Only worth it once 1-3 are in place and a learned policy exists to train.

## Sources

- LeRobot simulation overview: https://www.mintlify.com/huggingface/lerobot/simulation/overview
- LeRobot EnvHub / IsaacLab Arena: https://shzhoutlhf.pages.dev/docs/lerobot/envhub_isaaclab_arena
- LeHome (ICRA 2026): https://arxiv.org/abs/2604.22363
- NVIDIA SO-101 sim-to-real, domain randomization: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/09-strategy1-dr-teleop.html
- NVIDIA SO-101, augmenting datasets with Cosmos: https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/14-strategy3-cosmos.html
- Isaac Lab paper: https://arxiv.org/pdf/2511.04831 ; event terms: https://isaac-sim.github.io/IsaacLab/main/_modules/isaaclab/envs/mdp/events.html
- Isaac Gym (DR ranges): https://arxiv.org/pdf/2108.10470
- mjlab domain randomization (MuJoCo): https://mujocolab.github.io/mjlab/main/source/randomization.html
- Robot learning from randomized simulations, review: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9038844/
- DreamGen: https://arxiv.org/abs/2505.12705 ; https://research.nvidia.com/labs/gear/dreamgen
- GR00T-Dreams: https://www.hackster.io/news/nvidia-s-robots-dream-of-trajectories-not-electric-sheep-with-gr00t-dreams-1f12db16c80f
- Cosmos world foundation models: https://developer.nvidia.com/blog/scale-synthetic-data-and-physical-ai-reasoning-with-nvidia-cosmos-world-foundation-models
- Cosmos-Transfer1: https://ar5iv.labs.arxiv.org/html/2503.14492 ; World Simulation with video foundation models: https://arxiv.org/pdf/2511.00062
- RoboTransfer: https://www.arxiv.org/pdf/2505.23171 ; sim-to-real of world-action models: https://arxiv.org/abs/2606.31101
- 1X world model: https://eu.36kr.com/en/p/3638621438414215 ; https://www.eweek.com/de/news/1x-neo-humanoid-robot-self-learning/
- Gemini Robotics policies evaluated in a Veo world simulator: https://arxiv.org/abs/2512.10675v2
- Real-to-sim evaluation with Gaussian splatting (soft bodies): https://arxiv.org/abs/2511.04665 ; GSWorld: https://arxiv.org/pdf/2510.20813v1
- DiffCloth: https://arxiv.org/abs/2106.05306
- AgiBot World 2026: https://www.therobotreport.com/agibot-world-2026-dataset-open-source-accelerate-embodied-ai-development/ ; https://arxiv.org/html/2503.06669v4
- EgoHumanoid: https://opendrivelab.com/EgoHumanoid/ ; ZeroWBC: https://arxiv.org/abs/2603.09170 ; EgoVLA: https://arxiv.org/html/2507.12440v1
- Cloth manipulation survey (2026): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12921407/ ; sim-to-real for deformables: https://arxiv.org/pdf/1806.07851

## Implemented (2026-11-07)

**1. Seeded domain randomization** (`sim/household/pillow_scenes.py`, `_randomize`). Every pillow scene
(`pillow_off`, `pillow_on`, `pillow_swap`) takes `seed` (> 0 turns it on) and `rand_scale` (scales every range).
Per seed it draws, and logs as a `randomized` event:

| Drawn | Range (rand_scale 1) |
|---|---|
| pillow position across / along the bed | -3..+5 cm / +-8 cm |
| pillow turn (the pillow and its cases turn together, `linen.PILLOW_YAW`) | +-180 deg, any way round (`yaw_range`; the user, 2026-11-07); the first seeded batch used +-10 |
| robot start across / along | +-4 cm / +-5 cm |
| case friction, pillow friction | x0.7-1.3 each (log-uniform) |
| pillow mass | x0.7-1.25 |
| case size (both sides) | -2..+3 cm |
| arm gains (`g1.ARM_GAIN`) | x0.75-1.5 (Isaac Gym's P-gain range) |

Not yet randomized: control delay, sensor noise, lighting and camera (the strategies are scripted and do not look
at images; they matter once a learned policy does). Evaluation is now a pass rate over seeds: the first run is the
take-off recipe and the drape put-on over seeds 1-24 each (`sim/teleop/pc_worker.py`, PC).

**2. Calibration against the user's video** (`sim/household/calibrate_cloth.py`). The recorded put-ons end with the
"upright drop": the case held up by its mouth, the pillow slides fully in on its own weight (3/3 episodes). The
script reproduces it on `pillow_bench` (two free hands, the case started over the pillow, both hands pinch the mouth's
sides, lift 0.6 m, hold, shake, hold) and sweeps the case's friction (0.3-1.1) and size (+-2 cm), foam and fluffy.
The settings where the pillow ends >= 90 % inside match the video; the randomization ranges should be centred on
them. The take-offs give no such test (the hands hold pillow and case throughout; with the case's closed end
below, gravity keeps it on whatever the friction).

**3. The user's videos as data** were already turned into labelled phases and LeRobot-format human-hand episodes
(`docs/human-demos.md`, `docs/pillowcase-hands.md`); the drape put-on and the gravity take-off came from them.
Co-training a learned policy on them waits for the learned policy on the dynamic G1.

**Calibration result (2026-11-07, 16 drop tests on the PC).** Foam pillow, the case lifted by its mouth: the pillow
slid fully in, as in the video, in 5 tests spanning case friction 0.3-1.1 (sizes -2..+2 cm); the 6 failures
were grip failures (a hand took 0-2 points of the mouth; the case tore loose and the pillow fell off the bed), not
friction. So the sim's friction is not too high anywhere in 0.3-1.1 (the pillow slides in whenever the case is
held), and this test cannot narrow it further until the mouth grip holds; the randomization keeps x0.7-1.3 around
0.5. The fluffy pillow disagreed with the video in all 4 (the lifted case came off it, the pillow stayed on the bed):
its contact model (softer, winning the contact priority) needs a look before it is used for the put-on.
(First sweep: all 16 crashed: `linen.prepare`'s default spec is bound at import, so the bench loaded the coarse
case's 76 points into the fine case; fixed in pillow_bench.py.)

**First randomized evaluation (2026-11-07 10:00, PC, 48 runs).** The yaw range and the put-on rating changed
mid-batch (both were synced while it ran), so the batch mixes them; read it as:
- **take-off (lift recipe), pillow within +-10 deg (seeds 1-18): 13/18 = 72 %** (fixed scenes: 83 %). Failures: the
  pillow still fully in (3), 83 % in (1), off the bed (1);
- take-off, pillow turned 27-148 deg (seeds 19-24): 1/6 (only +76 deg passed): the recipe assumes the pillow lies
  along the bed with its opening toward the foot;
- put-on (drape), any angle: 0/24 (the drape's earlier "passes" were a measuring error anyway).
Next: stuffing as the put-on, and a turn-the-pillow step for pillows lying turned.

**Randomized, pillow any way round (2026-11-07 11:00-12:20, seeds 101-124, yaw +-180):** take-off **13/24 (54 %)**:
|yaw| 0-30: 3/4, 30-90: 2/5, 90-150: 6/13, 150-180: 2/2 (the lift finds the closed end from the cloth, so a turned or
reversed pillow is often fine); put-on (drape) 0/24.
