# Isaac Sim as a second engine: Unitree H2 + SharpaWave hands, pillowcase scenes (2026-11-03)

Question: can NVIDIA Isaac Sim run our household pillow scenes on the RTX 4070 PC (`ssh gpu4070`, 12 GB, below
Isaac's 16 GB minimum), with the Unitree H2 humanoid and SharpaWave five-finger hands, and show the runs live in the
same backend and browser as the MuJoCo runs? Builds on [household-sim.md](household-sim.md) (the scenes, the
backend) and [gpu-cloth-research.md](gpu-cloth-research.md) (MuJoCo Warp, Newton and the CPU on the same PC).

## Short answer

- **Isaac Sim 6.2 runs on the 4070** (headless, no rendering): 8 s to start once warm (47 s the first time),
  0.7 GB VRAM for an empty stage, 2.5-2.7 GB for the H2 + SharpaWave pillow scene. The 12 GB card is not the limit.
- **The case behaves like cloth** in PhysX's surface deformables (beta): it drapes over the mattress edge (0.23-0.27 m
  of a 0.27 m overhang), hangs its full length from a pinch (0.79-0.82 m of 0.80 m) and slides over a held pillow
  (0.22 m for a 0.25 m pull). Not the rigid sheets of the forum report, at any of the settings tried.
- **pillow_off passes** with the user's method (the hand goes into the case, takes the pillow and pulls it all the way
  out, the other hand holding the case): case 100 % -> 0 % on in one stroke, pillow on the bed
  ([run](http://127.0.0.1:8790/?run=20261103-135252-225-pillow_off-h2)). **pillow_on does not** (0 % in after five
  strokes: the hand at the flat case's opening catches 0-3 vertices, as in MuJoCo).
- **It is slow**: the scene with the robot steps at about 62 physics steps per second on the GPU (16 ms a step), so
  a run is 0.48x real time at 120 Hz and 0.79x at 60 Hz (the reach-in pillow_off passes at both), against 2.2x for a MuJoCo R1 pillow_off on one Mac core.
- **Recommendation:** keep Isaac as a second engine for visual checks and cross-checking cloth, not for the loop;
  run the H2 + SharpaWave in MuJoCo too (both have MJCF files). Details at the end.

## Setup

- **Isaac Sim 6.2.0** (pip wheels `isaacsim[all,extscache]==6.2.0.0` from pypi.nvidia.com, Python 3.12, the newest
  release with Windows wheels on 2026-11-03) in `C:\r1ai\isaac\.venv` on the 4070 PC: `sim/isaac/setup_pc.ps1`.
  13.8 GB installed, 15 min to install (uv; its 14 GB download cache deleted afterwards). Paths kept short on purpose:
  Windows long paths are off on that PC and we are not administrator there. MuJoCo 3.12 comes with it (Isaac's MJCF
  importer); our kinematics run on it.
- **Licence:** the first start asks to accept the NVIDIA Isaac Sim Additional Software and Materials License. **The
  user accepted it for the 4070 PC on 2026-11-03**; runs set `OMNI_KIT_ACCEPT_EULA=YES` (in the `isaac` entry of
  `sim/household/out/hosts.json`, not committed). No NVIDIA account or other licence was needed.
- No Isaac Lab: nothing here needed it (Sharpa's `sharpa-rl-lab` example targets Isaac Lab 2.2/2.3, i.e. Isaac Sim
  5.x, for RL training).
- Run one by hand on the PC:
  `$env:OMNI_KIT_ACCEPT_EULA='YES'; $env:R1AI_HOUSEHOLD_CACHE='C:/r1ai/cache/household'; cd C:/r1ai/repo/sim/isaac;
  C:/r1ai/isaac/.venv/Scripts/python.exe isaac_worker.py '{"task": "pillow_off", "robot": "h2"}'`
  (also `{"smoke": true}`, `{"cloth_bench": true}`, `{"probe": true}`).
- From the backend: settings `{"task": "pillow_off", "robot": "h2", "engine": "isaac"}`. worker.py sees `engine:
  isaac` and relays `sim/isaac/isaac_worker.py` (run over ssh on the host whose `out/hosts.json` entry has an
  `"isaac": {"dir", "python", "env"}` block); server.py and the web app are unchanged, MuJoCo runs too.

## The robot: H2 + SharpaWave

`sim/isaac/h2_sharpa.py` builds one URDF from Unitree's H2 (`unitree_ros/robots/h2_description/H2.urdf`, BSD-3) and
Sharpa's Wave hands (`sharpa-urdf-usd-xml/wave_01/{left,right}_sharpa_wave/*_with_flange.urdf`, Apache-2.0), fetched
into the cache (nothing from either is committed). As `sim/household/dex5.py` grafts the Dex5 onto the G1 and R1: the
H2's own placeholder hand (`<side>_hand_link`, 0.42 kg, fixed 5.8 cm out from `<side>_wrist_yaw_link`) goes, and the
Wave's flange is fixed there, turned so the fingers point along the forearm, the palm faces the body and the thumb
is up (handshake). 105 links, **75 joints: 31 of the H2 (legs 12, waist 3, head 2, arms 14) and 22 per hand**,
77.4 kg in the URDF. In MuJoCo the fingers flex toward the body and the thumbs stand up as they should.

- **Base pinned.** There is no walking policy for the H2 that we know of, so it does not walk: the pelvis is fixed
  where it stands (the importer's `fix_base`), and it cannot fall (`fell` is always false).
- **It crouches.** The H2 is 1.8 m tall: standing straight with the waist bent to its 0.52 rad limit, its hands
  stopped 0.15-0.3 m above a pillow on the 0.55 m mattress (`kin.ik`, measured). The pinned pelvis is lowered 0.4 m
  with the knees bent (`kin.crouch`: leg IK keeps both feet flat where they stood), and it stands 0.42 m from the
  mattress so the bent knees clear the bed frame; from there both hands reach points 0.64 m in front and +-0.3 m to
  the side within 0-2 cm.
- **Kinematics in MuJoCo, physics in Isaac** (`sim/isaac/kin.py`): the same URDF compiled in MuJoCo does the arm IK
  (waist + both arms, damped least squares, palms down as a soft second goal), the crouch, the hands' pinch pose
  (thumb tip on the index and middle tips: a grid search put it 7 mm off) and the browser's scene and body poses,
  from the joint positions Isaac reports. Same frames by construction; Isaac's articulation has every joint (checked
  on load).
- **Drives:** PD position targets on all 75 joints, set in the importer (legs and waist 2000 / 80, arms 800 / 40,
  head 200 / 10, fingers 8 / 0.3 N m/rad, N m s/rad). The fingers close to the pinch pose when a hand grips.
- **Import:** Isaac 6.2's URDF importer (`isaacsim.asset.importer.urdf`, now on `urdf-usd-converter`) converted it in
  4.9 s, cached as USD by the URDF's hash. Its output has a `Physics` variant set (`mujoco | none | physics | physx`)
  with **nothing selected**: referenced as is, the robot had no joints and no rigid bodies. The worker selects `physx`.

## The scene

`sim/isaac/scene.py`, from `pillow_scenes.py` and `linen.py` (sizes copied, not imported): the small 1.0 x 2.0 m bed
(frame, mattress at 0.55 m, headboard), one rigid pillow (0.44 x 0.70 x 0.12 m, 0.6 kg) and one case (0.54 x 0.80 m,
two layers joined on three sides, `bags.bag_points`, 0.12 kg). In pillow_off the dirty case is fully on, opening
toward the foot; in pillow_on the clean case lies flat beyond the pillow's head end, opening toward it.

- **The case is a PhysX surface deformable** (the new FEM cloth; particle cloth is deprecated) on **our own triangle
  mesh** (`deformableUtils.set_physics_surface_deformable_body`, no remeshing), so the simulated vertices are the
  ones the browser draws, in the same order. The MuJoCo grid (6 x 8, 76 vertices, ~10 cm) refined twice per edge:
  291 vertices. Material: 1 mm thick, density for cotton's 0.14 kg/m2, Young's modulus 5 MPa, Poisson 0.3,
  friction 0.8, self-collision on, 16 solver iterations.
- The arms and hands pass through the cloth (`FilteredPairsAPI` case-robot), as in the MuJoCo scenes
  (`sim._arms_through_cloth`): the case moves only where a hand pinches it.
- **Holding the case** is a helper, as MuJoCo's pinch welds are: at a pinch the chosen vertices (manip.Pinch's rule:
  within `grip_r` of the grasp point, an even share from each layer) are bound to a pinch body by an
  `OmniPhysicsVtxXformAttachment` made right then; the pinch body is put on the hand's grasp point every physics
  step; the release removes the attachment. A gripped pillow is put at its offset from the hand the same way. What
  did not work (`isaac_worker.py probe`): writing the vertex positions every step (the solver pulls a written
  vertex back to its neighbours: 0.3 m asked, 0.01-0.12 m got); kinematic vertex targets (volume deformables only);
  a kinematic pinch body moved through the tensor API (the attachment stayed at the body's authored pose and dragged
  the case 1.4 m down); a body added after the start (not in the tensor views).

## Is it cloth? (cloth_bench, no robot, bodiless hands)

`isaac_worker.py '{"cloth_bench": true}'`: three measures on the case alone, with bodiless hands (pinch bodies, no
robot); 291 vertices unless noted. `drape`: the flat case moved so half of it overhangs the mattress's long side, 2 s;
`slide`: pillow_off's start, both layers taken 0.12 m from the closed end and pulled 0.25 m toward the head in 1 s
with the pillow held; `pinch`: the flat case lifted 0.9 m by the middle of its closed end.

| setting | drape: drop of the outer edge (of 0.27 m) | slide: case / pillow moved | inside after | pinch: opening below the hand (of 0.80 m) | fastest vertex |
|---|---|---|---|---|---|
| E 5 MPa, 1 mm, self-collision, 16 iterations, 120 Hz | 0.23-0.27 m | 0.218 / 0.003 m | 1.00 -> 0.83 | 0.79-0.80 m | 0.01 m/s |
| self-collision off | 0.26 m | 0.218 / 0.003 m | 0.83 | 0.80 m | 0.03 m/s |
| 4 iterations | 0.26 m | 0.218 / 0.003 m | 0.83 | 0.80 m | 0.01 m/s |
| 76 vertices (the MuJoCo grid) | 0.26 m | 0.244 / -0.002 m | 0.83 | 0.79 m | 0.004 m/s |
| 76 vertices, no self-collision, 4 iterations | 0.26 m | 0.246 / -0.001 m | 0.83 | 0.80 m | 0.34 m/s |
| E 0.5 MPa | 0.23 m | 0.169 / 0.009 m | 0.92 | 0.81 m | 0.29 m/s |
| 60 Hz | 0.26 m | 0.197 / 0.003 m | 0.92 | 0.82 m | 0.02 m/s |

The pinch held its vertices within 1.0-1.6 cm of the hand in every row. So for this thin, light case the surface
deformable is cloth, not a rigid sheet; the forum report of rigid thin sheets in 5.1 did not reproduce in 6.2 at
1 mm thickness and 0.5-5 MPa.

## Speed and memory

All on the 4070 PC (i5-13600KF, RTX 4070 12 GB, driver 610.88), headless, physics on the GPU (deformables need
it; the tensor views must be on `cuda:0` too). "Raw" is `SimulationManager.step` called in a loop with no Python in
between; "run" is the whole worker (IK, helpers, frames).

| scene | raw steps/s | real time (120 Hz) | VRAM in use |
|---|---|---|---|
| empty stage, one box | 1243 | 10.4x | 0.74 GB |
| case alone (291 vertices) | 232 | 1.6-1.9x (bench) | 2.5 GB |
| case on pillow, bodiless hands | | 1.2-1.4x (bench) | 2.5 GB |
| H2 + SharpaWave + pillow + case, reach_in pillow_off, 120 Hz (GPU otherwise idle) | 62-68 | 0.48x (14.3 s in 30 s) | 2.7 GB |
| the same at 60 Hz | 67 | 0.79x (14.2 s in 18 s), still passes | 2.5 GB |
| the same, only the hands collide (`robot_collide: hands`) | 68 | 0.43x | 2.5 GB |
| the same, articulation at 8 solver iterations (`robot_iters: 8`) | 114 | broke: the pillow was knocked off the bed before the first stroke | |
| the same while gpucloth's MuJoCo Warp sweep held the GPU (8.6-9.6 GB, 100 %) | 12-64 | 0.1-0.2x run | up to 11.8 GB |

The cloth's own settings (vertices, iterations, self-collision) barely change the speed: the GPU pipeline costs
about 4 ms a step with a deformable in the scene and 15 ms with the 75-joint, 105-link robot, and the robot's
colliders do not matter (hands only: the same); its solver iterations do (8 instead of the importer's: 1.7x faster,
but the run broke). Compare
([gpu-cloth-research.md](gpu-cloth-research.md)): CPU MuJoCo runs the R1 pillow_off at 2.2x real time on one Mac
core, the PC's CPU the pillow bench at 3.3x per core and 20-30x for the whole CPU; MuJoCo Warp runs the batched
pillow bench at about 300x real time at 1024 worlds. Isaac with one world is 5-10x slower than one CPU core of
MuJoCo here. Isaac's own speed comes from many environments in one stage (Isaac Lab), which we have not built.

## Runs in the frontend

Started from the Mac through the backend (`POST /api/runs {"task": ..., "robot": "h2", "engine": "isaac"}`), streamed
live over the relayed ssh link (the 2 MB scene once, then frames):

- **pillow_off, pass**: [20261103-135252-225-pillow_off-h2](http://127.0.0.1:8790/?run=20261103-135252-225-pillow_off-h2).
  The user's method (2026-11-03: "put the arm inside the pillowcase and pull the pillow all the way out"),
  `off_mode: reach_in`: the left hand pinches both layers near the closed end and holds the case (drawing it 0.1 m
  toward the head); the right goes to the opening at the height of the pillow's top, slides 0.5 m in along the
  pillow, takes it and pulls it 0.7 m out toward the foot. The right hand and forearm collide with the case (they
  open it from inside); every other link passes through. Case 100 % -> 0 % on in one stroke, pillow on the bed. The
  pillow lies 0.4 m further toward the head than in pillow_scenes so that it stays on the bed after 0.8 m.
  (The earlier `apart` strokes of pillow_scenes, left drawing the case toward the head and right holding the pillow,
  took the case from 100 % to 58 % in one stroke:
  [20261103-134834-224-pillow_off-h2](http://127.0.0.1:8790/?run=20261103-134834-224-pillow_off-h2), recorded.)
- **pillow_on, fail**: [20261103-135614-226-pillow_on-h2](http://127.0.0.1:8790/?run=20261103-135614-226-pillow_on-h2).
  pillow_scenes' pull_over strokes: the right hand catches 2, 1, 3, 0, 0 vertices of the flat case's opening, the
  case never gets over the pillow (0 % in after five strokes). The same failure as on the R1 in MuJoCo.
- A kinematic contract test (no physics) of the scene format: 20261103-132129-222-pillow_off-h2.

## Recommendation

**Keep Isaac as a second engine, but not as the loop's engine; use the H2 + SharpaWave in MuJoCo as well.**

- Isaac works here and its cloth is usable for a pillowcase: it drapes, slides and holds a pinch, and the
  reach-in pillow_off passes. As a second opinion on cloth behaviour it is worth keeping, and the plumbing
  (`engine: isaac`) costs nothing when unused.
- But one Isaac run is 0.5-0.8x real time where CPU MuJoCo is 2-3x per core and the loop runs 16 at once; the GPU is
  shared with the MuJoCo Warp sweeps, and both slow down when they overlap. Isaac only pays off with many
  environments in one stage (Isaac Lab-style RL), which is a different project.
- The robot itself is not an Isaac reason: both the H2 (`H2_loop.xml`) and the SharpaWave (`*_sharpa_wave*.xml`) ship
  MJCF, and `h2_sharpa.py`'s graft loads in MuJoCo as is (kin.py compiles it). The next useful step is an H2 +
  SharpaWave robot in `sim/household` (as dex5.py did for the Dex5), so the loop can tune it on CPU.
- Open: the H2 has no walking policy, so the base is pinned and crouched; pillow_on still fails in both engines.
