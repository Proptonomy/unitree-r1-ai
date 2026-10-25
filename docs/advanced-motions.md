# Advanced motions: dances, kung fu, handstands, cartwheels

What people show online comes in three kinds, from cheapest to hardest:

1. **Unitree's own routines** built into the firmware: dances, kung fu, some acrobatics. Started with one command.
2. **Custom motions** trained for the robot: someone records a person (video or motion capture), maps it onto
   the robot's body, trains a controller in a physics simulator on a GPU, then runs it on the robot.
3. **Fight scenes**: usually a person in a motion-capture suit or VR rig driving the robot live through such a
   controller, plus video editing.

Our R1 AIR over Wi-Fi gets joystick walking, preset gestures and state about once a second. Tier 1 may work
over Wi-Fi today; tiers 2 and 3 need joint-level control, which the AIR doesn't give us over Wi-Fi.

## Step 1: the built-in routines (in the code, untested on the robot)

`unitree_webrtc_connect` lists these R1 motion states: Dance 1-3 (601-603), Twist (604), Kung fu (607) and
Jeet Kune Do (608). The viewer's **Routines** panel starts them (`src/r1ai/performances.py`):

- off unless the bridge runs with `--allow-performances`: `scripts/robot.sh start <ip> --allow-performances --allow-modes`
  (`--allow-modes` adds the Stand still / Walk mode buttons; without it, stand still with the remote, L2 + UP);
- only from standing still (mode stance), battery 30 % or more, nothing else running, and after an on-screen
  confirmation; walking is refused while one plays;
- never in the MCP tools: a person next to the robot starts these, never Claude or the AI pilot;
- STOP asks the robot back to Lock (stand still). Whether it accepts that in the middle of a routine is not known,
  so the remote's emergency stop (L2 + B; the robot goes limp and sinks) is the real way out.

The simulator plays a stand-in (arms swing) for 15-20 s, then stands still, so the panel can be tried without the robot.

**Robot-day test** (a second person holds the remote):
1. a 3 m empty circle, foam mats if you have them, the battery well charged;
2. Stand still, then **Dance 1** first. Note what happens: the answer (0 = started, 1003 = this firmware doesn't
   have it, 1001 = refused from this state), how long it lasts, and which state it ends in;
3. try STOP once during a routine, to learn whether Lock is accepted mid-routine;
4. then the others, one at a time, filming each.

## Step 2: handstands and cartwheels

Neither is in the library's R1 list, so we don't have an id for them. Unitree has shown such acrobatics on the R1,
but whether the AIR's firmware ships them is unknown. Guessing ids over Wi-Fi is not an option: an unknown id
can start any motion. The way to find out is root access (step 3): if the firmware has them, we add them to
`performances.py` with the same gates, plus a gantry or harness and mats, and only after the dances behave.

## Step 3: root access (UniShell, not done)

docs/robot.md has the details: our robot (AIR, firmware 1.4.2) matches what it supports. After it:
- change the published root password first;
- then look around, changing nothing: which motions the firmware knows, how much compute the robot has, and
  whether Unitree's joint-level control is reachable on the robot itself. That last point decides step 4.

## Step 4: custom choreography (only if step 3 says joint-level control works)

1. **Capture** a person: phone video with a pose estimator, or a motion-capture suit.
2. **Retarget** the motion onto the R1's body (open-source tools exist, e.g. GMR).
3. **Train** a controller that tracks that motion while keeping balance, in Isaac Lab or MuJoCo, on a RunPod GPU.
   Unitree publishes robot models and reinforcement-learning examples for its humanoids; check that the R1 is covered.
4. **Check in a second simulator** (MuJoCo) before the real robot.
5. **Deploy**: the controller has to command every joint 50 or more times a second, so it runs on the robot or over a
   cable, not over Wi-Fi.
6. **First runs on a gantry or harness**, then on mats.

Weeks of work per routine at first; falls can break parts, and the warranty question from step 3 applies.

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
