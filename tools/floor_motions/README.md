# Floor motions for the R1 AIR

Our own motions for a robot lying on its back, played by Unitree's controller in place of its lie-down motion.

| Motion | What it does | Simulator | Real robot |
|---|---|---|---|
| `legs_lying` | left leg bends, lifts and comes down, then the right | 20 of 42 cases pass every limit; the rest miss only "the resting leg gives less than 0.10 rad" | **ran 2026-12-31**, no safety stop |
| `roll_left` | rolls over the left side onto the stomach | 77 of 77 cases | **ran 2026-12-31** on the second try, no safety stop |
| `roll_right` | the same, mirrored | 77 of 77 cases | **not run yet** |

Passing in the simulator doesn't prove the real robot does the same.

## How it works

The controller's lie-down slot (Tangxia, FSM 702) plays a trajectory CSV through a small policy ONNX at 50 Hz for 6.2 s and
ends in damping. We copy our CSV and ONNX over Unitree's two files, restart the controller, start 702 and put Unitree's files
back. Nothing is trained: our ONNX only turns the trajectory into motor targets. `slot.py` has the format and gains.

The slot stops the motion when the robot leans more than 1 rad from the orientation in the CSV. `check_roll.py` therefore writes the
planned orientation for every tick, and tests each case against the same rule. The largest deviation is 0.29 rad.

The simulator model matters. `air_scene.xml` stands in for the trunk with two boxes, which is wrong for lying. `model.py`
replaces them with the real shapes, including the metal handle across the upper back and the camera housing on the face.

## Make and check the files

```bash
cd tools/floor_motions
alias py='uv run --no-project --with mujoco --with onnx --with onnxruntime python'
py legs.py                                   # writes out/legs_lying.*
py check_roll.py --video out/roll_left.mp4   # writes out/roll_left.*, 11 conditions x 7 starting positions (video needs ffmpeg)
py check_roll.py --right                     # writes out/roll_right.*
```

`roll_keys.json` holds the roll. `search_roll.py` found it and can look for a better one (add `--with cma`).
To feed the same states to the decoded firmware code, add `--record out/roll_rec.json` and run
`sim/mujoco-web/scripts/replay_slot.ts`.

## Run it on the robot

This goes around the bridge and its limits, over root SSH. Only do it when the person beside the robot says go for that run.
Never start it from the bridge, the MCP tools or a schedule.

1. The robot lies on its back with its legs side by side. Someone stands beside it with the remote (hold `L2 + B` for more than
   5 s = emergency stop).
2. Leave 1 m free around it. For a roll, leave 1.5 m on the side it rolls to and put something soft where the face lands.
3. Back up Unitree's two files once, before anything else, and check them with `md5sum`:

   ```bash
   ssh root@<robot> 'mkdir -p /root/r1legs/originals /root/r1legs/new && cd /unitree/module/ai_sport &&
     cp -n config/trajs/tangxia/r1_air_tangxia_qili.csv net/motions/tangxia/r1_tangxia_qili.onnx /root/r1legs/originals/'
   ```

4. Copy ours and look. This moves nothing:

   ```bash
   scp out/*.csv out/*.onnx root@<robot>:/root/r1legs/new/
   scp robot/run_motion.py root@<robot>:/root/r1legs/        # needs tools/onrobot_lowlevel/lowlib.py in /root/r1exp
   ssh root@<robot>
   cd /root/r1legs && export CYCLONEDDS_URI=/unitree/etc/cyclonedds_noshm.xml LD_LIBRARY_PATH=/unitree/module/r1_arm_example/lib \
     PYTHONPATH=/unitree/module/r1_arm_example:/unitree/module/r1_arm_example/lib/python3.8/site-packages
   python3 run_motion.py roll_left
   ```

5. On the person's go: `setsid nohup python3 run_motion.py roll_left --go > go.log 2>&1 &`, then `tail -f go.log`.
   `setsid` keeps it running if the Wi-Fi drops, so Unitree's files still go back.

The script stops the motion in damping if a leg motor, a joint speed or the body angle passes its limit. It puts Unitree's files
back whether the motion worked or not. If the robot loses power halfway, copy `originals/` back by hand before anyone uses it.

**While our files are in the slot, never use the normal lie-down (`L2 + X` held while walking).** The slot's tilt check would cut
the motors with the robot standing, and it would fall.

After a roll it lies on its stomach. Unitree's get-up (`L2 + X` held, from stance) has a face-down version; we haven't tried it
after our roll.

## First real roll: 2026-12-31, second try

The robot ended on its stomach at 182 degrees (189 in the simulator) and was on its side at 2.9 s. The largest deviation in the slot's tilt check was
0.18 of 1.00 rad, the strongest leg motor gave 23 Nm and the fastest joint moved at 5.2 rad/s. The slot ended by itself ("time out").

| Seconds into the motion | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|---|---|---|
| Turned, robot (degrees) | -11 | 39 | 71 | 98 | 125 | 137 | 169 | 189 |
| Turned, simulator (degrees) | -8 | 35 | 79 | 99 | 119 | 135 | 179 | 188 |

## First try of the roll: 2026-12-31, stopped

The robot followed the simulator closely for 2.2 s (48 degrees over, 50 expected). At 2.41 s, about 58 degrees over, the controller's tilt check
put it in damping and it sank back to 38 degrees. Our CSV had kept "flat on its back" for the whole motion. The strongest leg motor gave 20 Nm,
the fastest joint moved at 4.5 rad/s, and Unitree's files went back as planned. With the old CSV the corrected simulator now stops at the same
point (2.28 s).

## First real run: `legs_lying`, 2026-12-31, firmware 1.4.2

21.2 s in total, using an earlier script with the same sequence. `run_motion.py` has since played both tries of the roll.

| Step | Time |
|---|---|
| safety check, copy ours in | 0.03 s |
| restart the controller (robot limp) | 3.6 s |
| back to stance | 0.7 s |
| countdown | 3.0 s |
| motion, watched for | 7.6 s |
| damping, Unitree's files back | 0.07 s |
| restart the controller | 3.6 s |

Each leg reached 75 degrees at the hip and 105 at the knee, about 1 s up and 1 s down. The resting leg moved 5 degrees at most.
The strongest motor gave 20 Nm and the fastest joint moved at 2.5 rad/s.
