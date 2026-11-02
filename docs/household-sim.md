# Household simulation: a humanoid changing a bed, cleaning floors and the kitchen (plan and status, 2026-11-02)

The goal, as given: *simulate a humanoid robot changing bed sheets, duvet cover, pillow cases; using a real physics
simulator and the manufacturer's SDK, to establish how a humanoid robot will function in a real apartment, walking
around changing bed sheets, cleaning floor, kitchen.* Robots: Unitree R1 with hands, Unitree G1 with hands, maybe
others. Where to find robots, models and assets: docs/humanoid-sim-resources.md.

## What is realistic

| Job | Physics needed | Reachable in simulation now? |
|---|---|---|
| Walk the apartment, through doors, to the bed, the kitchen | rigid bodies, a walking policy | yes: Unitree's own policies run in MuJoCo |
| Strip a flat sheet / duvet off the bed (grab a corner, pull, drop in a basket) | cloth, a pinch grasp | yes, with a simplified grasp (below) |
| Spread a new flat sheet over the mattress | cloth on a box, two-handed pull | likely, two arms, scripted |
| Fitted sheet over the corners | cloth stretched under tension over corners | hard: needs elastic cloth and precise bimanual moves |
| Duvet into its cover, pillow into its case | cloth inside cloth, self-collision, in-hand regrasps | **not with today's open simulators and controllers**: a research problem. Documented as a negative, with what fails |
| Wipe a counter, mop or vacuum a floor | contact force on a surface, "dirt" as particles | yes: a wiping tool held at a set force, dirt removed where it passes |
| Load a dishwasher, put away dishes | rigid grasping | yes for simple shapes |

"Establish how the robot will function" is answered just as well by a measured negative ("the R1's arm reaches 0.6 m
from the hip, so it cannot reach the far side of a 1.6 m bed without walking around it") as by a demo.

**The grasp is simplified.** Pinching cloth between fingers is unstable in every real-time simulator. Here a closed
hand near cloth attaches the nearest cloth vertices to the fingertip (a weld turned on and off), the same trick the
cloth-manipulation papers use. Everything else (the cloth's weight and drape, the robot's balance while it pulls,
reach, joint limits, torque) is physical.

## The setup

- **Simulator:** MuJoCo 3.17 on this Mac (`flexcomp` cloth). If cloth plus a humanoid runs much slower than real
  time here, Unitree's Isaac Lab sim (`unitree_sim_isaaclab`, G1 with Dex3 hands) on a rented GPU is the next step.
- **Manufacturer software:** Unitree's MuJoCo models (`unitree_mujoco`), Unitree's walking policies (`unitree_rl_lab`
  for the G1, Unitree's R1 packs and our `tools/wbc` policy for the R1), and Unitree's SDK (`unitree_sdk2py`) over
  the simulator's DDS bridge, so the task code talks to the simulated robot the way it would talk to a real one.
- **Robots:** G1 (29 joints) with its three-finger hands; R1 (Unitree's full model, 7-joint arms, no hands in
  Unitree's model): we fit it with the G1's hands, which is the "R1 with hands" Unitree sells as an option.
- **Apartment:** a bedroom (1.6 m double bed, bedside table, laundry basket), a doorway, a kitchen counter with a sink,
  floor dirt. Furniture shapes from NVIDIA SimReady where the licence allows (CC-BY-4.0).

## Ladder (each step a commit)

| Step | Done when | Status |
|---|---|---|
| 1. Resources | docs/humanoid-sim-resources.md | done 2026-11-02 |
| 2. Apartment scene, rigid | bedroom + doorway + kitchen in MuJoCo; a robot stands in it | |
| 3. G1 walks in it | Unitree's G1 policy walks to the bed in MuJoCo | |
| 4. Hands | G1 with hands; R1 with hands fitted | |
| 5. Cloth | a sheet on the mattress; steps per second measured at several cloth sizes | |
| 6. Strip the bed | the robot walks to the bed, grabs a sheet corner, pulls it off, drops it in the basket, without falling | |
| 7. Make the bed | a new flat sheet spread with two hands | |
| 8. Kitchen and floor | wipe a counter, clean floor dirt | |
| 9. Through the SDK | the same task driven over DDS with `unitree_sdk2py` | |
| 10. Duvet cover, pillowcase | attempt; record what fails | |

## R1 (EDU) with hands

`sim/household/r1.py` (`R1`, `r1_spec()`): Unitree's R1 EDU model (`R1_C++.xml`, 24 joints, as vendored in
`sim/mujoco-web`) with the G1's three-finger hands fixed to the end of each `*_wrist_roll_link` (the R1 EDU has no
hands in Unitree's model and only a wrist roll; the hand body is named `*_wrist_yaw_link` so `manip.py`'s grasp
sites, pinch and tool welds work unchanged). Unitree's R1 firmware policies run in Python as
`sim/mujoco-web/src/core/drivers/r1_fw.ts` runs them (packs read from the zips in `~/.cache/r1ai/policy-packs/r1-all`,
nothing committed): 10-frame history, firmware stick shaping and slew, turn/run nets, motor-space ankle damping.

Measured 2026-11-02 on a flat floor (MuJoCo 3.17, 2 ms; the 816 rows repeat within 0.01-0.02 m/s at the apartment's
4 ms CG settings), steady speed over the last half of each phase. "Arms forward" overrides both arms to reach
forward at hip height, as at a bed:

| | 811 AmpLocomotion (EDU default, full-body net) | 816 ArmSdkLocomotion, shipping net (1.0.2.154), fed a command | 816 from 1.0.2.223 (policy_32.5k) |
|---|---|---|---|
| stand 3 s | 0.73 m | 0.73 m | 0.73 m |
| forward, half stick | 0.38 m/s (browser sim / bench: 0.35) | 0.20 m/s (cmd 0.25) | 0.00 (cmd 0.25: dead zone, browser sim 0.02) |
| forward, full stick | 0.88 m/s (bench 0.71; the browser sim notes 10-20 % too fast at speed) | 0.52 m/s (cmd 0.5) | 0.53 m/s (browser sim 0.49) |
| turn, full stick | 2.48 rad/s (turn net, cmd 2.5) | 0.81 rad/s (cmd 0.8) | 0.80 rad/s |
| sidestep, full stick | 0.52 m/s (cmd 0.6) | 0.36 m/s (cmd 0.4) | 0.36 m/s |
| arms forward, standing | **falls at once** | stands | stands |
| arms forward, walking half / full | falls | 0.30 / 0.54 m/s | 0.19 / 0.53 m/s |

811 is a whole-body net: it drives the arms itself, and overriding them topples it. The 816 nets drive only the legs
and waist (14 actions) and leave the arms to an arm-SDK client, so they are the ones for manipulation; `R1` defaults
to the shipping 816 net fed a command (`policy="816_154", feed_cmd=True`). **That is a simulation-only setting:** on
the shipping firmware 816 forces the walking command to 0 (docs/community-firmware-and-sim.md), so on a real R1 EDU
the arms can be driven while it stands, not while it walks, until the firmware changes. Hand mass: about 0.78 kg per
hand (the G1's), not something these nets were trained with; 816 carried it without trouble.
