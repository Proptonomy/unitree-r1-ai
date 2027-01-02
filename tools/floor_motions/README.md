# Floor motions for the R1 AIR

Our own motions for a robot on the floor, played by Unitree's controller in place of its lie-down motion: moving the legs, rolling over
both ways, and a softer way to lie down. With them the robot can get from any position on the floor to standing.

| Motion | What it does | Simulator | Real robot |
|---|---|---|---|
| `legs_lying` | left leg bends, lifts and comes down, then the right | 20 of 42 cases pass every limit; the rest miss only "the resting leg gives less than 0.10 rad" | **ran 2026-12-31**, no safety stop |
| `roll_left` | rolls over the left side onto the stomach | 77 of 77 cases | **ran 2026-12-31** on the second try, no safety stop |
| `roll_right` | the same, mirrored | 77 of 77 cases | **not run yet** |
| `to_back` | from the stomach over the left side onto the back | 151 of 154 cases; all 154 end on the back | **ran 2026-12-31** on the first try, no safety stop |
| `pushups` | on the stomach: two push-ups from the knees, then flops down | 149 of 154 cases (softer ending) | the first version **ran 2026-12-31**: 21 cm up, twice, and two knocks on the face. The softer one **ran the same evening**, see below |
| `spin_left`, `spin_right` | on the back: turns the feet to one side with the legs, 76 to 94 degrees per go | 66 of 66 cases | `spin_left` **ran 2026-12-31**: 105 degrees in one go. `spin_right` **ran 2027-01-01**: about 90 degrees |
| `scoot` | on the back: slides 49 cm towards the head | 66 of 66 cases | **not run yet** |
| `pull_free` | half sitting against something and unable to lie flat: digs in the heels and pulls itself forward, about 40 cm per go | one go 30 of 66 cases, two goes 64 of 66 | **ran 2027-01-01** on the first try: from 59 to 6 degrees in 6.4 s, 24 Nm, no safety stop |
| `soft_liedown` | from standing down onto the back, softer than Unitree's own | 125 of 154 cases (Unitree's own: 0); all 154 end on the back | **ran 2027-01-01**: 3.4 g, Unitree's own 3.6. Hardly softer: the bump is when it sits down |

Passing in the simulator doesn't prove the real robot does the same.

## How it works

The controller's lie-down slot (Tangxia, FSM 702) plays a trajectory CSV through a small policy ONNX at 50 Hz for 6.2 s and
ends in damping. We copy our CSV and ONNX over Unitree's two files, restart the controller, start 702 and put Unitree's files
back. For the motions on the floor our ONNX only turns the trajectory into motor targets. `slot.py` has the format and gains.

The slot stops the motion when the robot leans more than 1 rad from the orientation in the CSV. `check_roll.py` therefore writes the
planned orientation for every tick, and tests each case against the same rule. The largest deviation is 0.29 rad for the rolls.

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

```bash
export UNITREE=~/r1-originals                 # robot-originals-2.../ with the lie-down's two files, robot-originals-qishen/ with the get-up's four
py train.py bank --out out/bank.npz           # 1100 random falls (add --with cma to this alias for train.py)
py check_moves.py to_back --video out/to_back.mp4
py check_moves.py soft_liedown --video out/soft_liedown.mp4
py check_moves.py recover                     # every fall through the whole chain to standing
```

`roll_keys.json` holds the roll. `search_roll.py` found it and can look for a better one (add `--with cma`).
To feed the same states to the decoded firmware code, add `--record out/roll_rec.json` and run
`sim/mujoco-web/scripts/replay_slot.ts`.

## From any fall to standing

Unitree's get-up (`L2 + X` held, from stance) works from flat on the back or the stomach. In our simulator it never works from the side,
and from the stomach it presses the face into the floor with up to 414 N. `to_back` turns the robot over first:

1. `L2 + Up` (stance). As the joints straighten, the robot nearly always tips flat: 1091 of 1100 random falls.
2. Still on its side: let it go limp and press stance again.
3. On its stomach: `run_motion.py to_back`.
4. On its back: `L2 + Up`, then hold `L2 + X`, or run [`stand.py`](../onrobot_moves/README.md). It stands up.

In the simulator 1094 of 1100 random falls end standing this way (`check_moves.py recover`): all 457 from the stomach, all 9 that stayed on the
side, and 628 of 634 from the back. In the six misses Unitree's own get-up fell. `to_back` presses the face down with at most 178 N (it weighs about 100 N
just lying there) and the metal handle with 148 N; the roll that ran on the robot gave the handle up to 241 N in the same simulator. Three cases miss a limit:
the face at 178 N (limit 170), one joint slightly over 6 rad/s, and limbs touching.

`train.py` finds `to_back` by changing seven keyframes and scoring every try on the floor model (CMA-ES). It starts from the roll that worked on the
robot, played backwards, and trains on 458 stomach positions that random falls ended in. The conditions change every round: friction, weight, motor
strength, delay, sensor noise, soft floor. `check_moves.py` then plays the finished files from positions the training never used.

## Two push-ups

`pushups.py` trains and checks them: four poses (reach, low, up, flop), the same left and right, and a fixed timetable in which the second one is slower.
CMA-ES scored the height of the shoulders, the hips leaving the floor, a low bottom between the two, and the force on the face. It took 8 minutes on 32 rented cores.

```bash
py pushups.py check --video out/pushups.mp4                     # writes out/pushups.*, needs out/bank.npz
UNITREE=~/r1-originals py pushups.py chain                      # back -> roll_left -> pushups -> to_back -> standing: 33 of 33 in the simulator
```

On the robot, one after the other with one controller restart in between (50 s in all, `run_motion.py` puts Unitree's files back at the end or as soon as a step goes wrong):

```bash
python3 run_motion.py roll_left pushups to_back --go
```

| First real run, 2026-12-31 | Simulator | Robot |
|---|---|---|
| Shoulders up, first and second (from the joint angles) | 27 and 27 cm | 21 and 21 cm |
| Head end up at the top | 16 and 16 deg | 9 and 10 deg |
| Strongest arm motor / leg motor | 16 / 20 Nm | 14 / 11 Nm |
| Fastest joint | 3.9 rad/s | 3.6 rad/s |

**Standing up afterwards failed.** The robot was upright after 1.0 s, stood for about 1.5 s with its shins against a daybed and a blanket under its feet, and fell over
backwards; the controller let go at its tilt limit. Nothing was wrong with the motions. On the floor it had turned about 45 degrees towards the furniture, and nobody
had checked which way it would face. The simulator had it too, had we looked: the push-ups alone turn the robot by about 30 degrees, in every world we tried.
So the space to keep free is a circle, about 1.7 m around the place where it lies down, and the direction needs a look before the get-up.

**It also knocked its face on the floor, twice.** A film from beside the robot showed it, our numbers did not. The motions themselves press the face down with about 110 N.
But each motion ends with the arms stretched forward, and the stance after it (all joints to the standing pose, stiff) sweeps the arms back to the sides. That lifts the chest
about 20 cm and drops the face: 900 to 2,000 N in the simulator once we looked at the seconds *between* the motions too. The new `pushups.py` and `roll_soft.py` bring the arms
back before the end and count the force in the stance that follows: at most 137 N in the motion and 138 N after it. Check what happens between two motions, not only the motions.

## Getting up when something is in the way

`shift.py` trains and checks `spin_left` (mirrored: `spin_right`) and `scoot`, for a robot on its back whose feet point at furniture. On 2026-12-31, 18 minutes after the
fall above, the robot turned itself 105 degrees on the floor (21 Nm in the legs, 9 Nm in the arms, 24 s with both restarts) and stood up with nobody helping.

```bash
UNITREE=~/r1-originals py shift.py check spin_left
python3 run_motion.py spin_left spin_left spin_left --turn 60 --go      # on the robot: up to three goes, stops when it has turned far enough
```

`pull_free.py` is for the other way of being stuck: on 2027-01-01 the robot stepped back too far, lay down against a chair and ended up half sitting, with a table at its right shoulder, where
Unitree's get-up would have hit the table. It pulled itself forward and lay flat after one go, with nobody helping. `robot/pull_free.py` swaps the files in, runs it and puts Unitree's back.

```bash
UNITREE=~/r1-originals py pull_free.py check          # writes out/pull_free.*: copy both to new/ on the robot
python3 pull_free.py --times 2 --go                    # on the robot; without --go it only looks
```

## An armchair: sitting down, using the arms, getting up

`chair.py` trains sitting down backwards into an armchair and getting out of it, `chair_gestures.py` makes arm gestures for a robot that sits, and `robot/chair_motion.py` runs them.
State on 2026-12-31, one real robot and one real chair (seat edge 44 cm high, 60 cm between the armrests, a cushion that gives way about 10 cm):

| | In the simulator | On the real robot |
|---|---|---|
| Sitting down | sits in 11 different worlds, but throws its feet up; judged on that too, 14 of 55 pass | done on the first try: 7.5 s, motors up to 30 Nm, 3.8 g. It toppled the last part with arms and legs in the air. A calmer version is in training |
| Wave, cheer, toast from the chair | no contact with the face in 34 cases each | done, 3 to 6 rad/s at the hand's joints, no sliding in the seat |
| Getting up | the files stand up in 163 of 176 cases | done on the first try: a 3.5 s motion, motors up to 47 Nm and 18.0 rad/s, 3.4 g. It ended leaning 6 degrees back and the walking controller took over. One try, so not proof that it always works |

What the real chair taught us:

- **The controller takes a motion only from stance.** From limp or damping the answer is error 1001. Stance itself straightens the legs in about two seconds and pushes the robot off the seat, so `door()` asks
  for the motion in the same moment stance is accepted (40 ms). Every second time stance goes on instead and the mode reads as a nonsense number (-1879064568 and others). Then: damping at once, and again. All 18 tries we watched alternated like that; we do not know why.
- **A seated gesture is a whole-body motion.** The arm service is off when the robot is limp, so the legs are told to hold the pose it sits in and only the arms move. Read that pose from the robot first.
- **Hands start in the lap.** Raised straight from the side they hook under the armrest and spring loose at 12 rad/s in the simulator. In first, then up.
- **Train from the pose the robot really ends in.** A get-up trained on the simulator's own seats passed 4 of 66 from the real pose (leaning back 42 degrees, 25 cm deep, on a cushion that gives way).
- **It gets up the way people leave a deep armchair:** legs up, rock forward on the swing, stand. That needs speed: our limit of 7 rad/s ruled it out, while Unitree's own get-up reaches 11.6.
- **Judge the way, not only the end.** The first sitting-down scored well because only the final pose counted.
- **Test the files, not the plan.** The plan passed and the files failed 176 of 176: numpy forgot the balance reflex on the way to the worker processes, so the reference tilt in the file came from a robot without it. `tests/test_chair.py` covers it.

```bash
SEATS=out/seats_real.npz py chair.py train rise --minutes 15 --out out/rise.npz      # 16 cores; one try takes about 0.3 s
py chair_gestures.py pose.txt                  # pose.txt: the joints and the IMU of the robot as it sits
python3 chair_motion.py put wave --yes         # on the robot, sitting limp: the wave goes into the lie-down slot (the controller restarts, 4 s)
python3 chair_motion.py gesture wave --go      # waves, ends limp and seated
```

While one of these files is in a slot, the remote's L2 + X and Unitree's lie-down start **ours**. `chair_motion.py restore --yes` puts Unitree's files back; the robot must sit or lie limp for that.

## The softer push-ups, for real

Run once, 2026-12-31 in the evening, as `roll_left pushups to_back`: 48.7 s in all, no safety stop, nothing stopped early.

| | First version | Softer version |
|---|---|---|
| Fastest change of the trunk's tilt | 91 degrees/s, when it dropped at the end | 46 degrees/s |
| Strongest arm motor | 14 Nm | 11 Nm |
| The face | two knocks | in the head camera's pictures (five a second) it stays off the floor between the push-ups and is laid down over about a second at the end |

The robot has no sensor in its face, so the force was not measured; the simulator says 173 N at most in 154 cases. The series turned the feet by 85 degrees, so look again before it stands up.

## A softer lie-down

Unitree's network keeps the balance; we only change the poses and the timing it follows, so the file that differs is the CSV. The CSV is made from
your own robot's file and isn't in this repository; `soft_liedown_keys.json` holds our changes.

| 154 cases, starting with small pushes | Unitree's own | Ours |
|---|---|---|
| Hardest press on the floor, typical / worst | 1875 / 3631 N | 962 / 2517 N |
| Arms land at, typical / worst | 1.49 / 3.23 m/s | 0.83 / 2.07 m/s |
| Hips land at, typical / worst | 0.30 / 0.45 m/s | 0.02 / 0.21 m/s |
| Falls over 1.5 m/s down | 14 | 4 |
| Within all our limits | 0 | 125 |

The remaining misses are mostly stumbles right after a push, which Unitree's own has too. It is gentler, not free of risk: stand by the robot.

Restarting the controller lets go of all motors, so the file has to go in while the robot lies limp. The person with the remote then stands it
up and lays it down. The script never starts it:

```bash
python3 run_motion.py soft_liedown --install     # robot lying limp
python3 run_motion.py soft_liedown --watch       # records and times the lie-down that the person starts (L2 + X held)
python3 run_motion.py soft_liedown --restore     # robot lying limp: Unitree's own file back
```

## Run it on the robot

This goes around the bridge and its limits, over root SSH. Only do it when the person beside the robot says go for that run.
Never start it from the bridge, the MCP tools or a schedule.

1. The robot lies on its back (for `to_back` on its stomach) with its legs side by side. Someone stands beside it with the remote (hold `L2 + B` for more than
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

After a roll it lies on its stomach. `to_back` turns it back, see "From any fall to standing".

## Stomach to standing on the real robot: 2026-12-31

`to_back` worked on the first try. The robot turned from -178 to 0 degrees and was on its side at 3.5 s. The strongest leg motor gave 32 Nm and the fastest
joint moved at 5.8 rad/s. The whole run, with both restarts and the countdown, took 23.5 s.

Three minutes later it stood up with Unitree's get-up, started over the sport API instead of the remote
([`stand.py`](../onrobot_moves/README.md)): stance (FSM 4), two seconds, then 701. It was upright after 1.0 s, with 60 Nm in the strongest leg motor. That is
one run of the chain from the stomach, on one wooden floor, starting flat.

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

## Live posture on his own walk (`posture.py`, `poses.py`, `robot/live_posture.py`)

The slot motions above play one file and need a controller restart (4 s, limp) for the next. The walk (FSM 830) is different: its network gets forward, left and
turn 50 times a second, and `SetVelocity` (sport 7105) passes values far too small to walk on through untouched. `posture.py build` wraps Unitree's own network so that
those small values steer crouch, lean and sway while it keeps the balance. Without them it answers like Unitree's. Install once while he lies down, then no restart between moves.

FSM 833 (`locomotion_armsdk_gait`) is the one mode that passes the same three numbers on **and** lets another program move the arms. 831 zeroes them. Our file there is Unitree's
arm-mode network (the one from 831) with the same postures on top: with the arms moved at random the normal walk network fell even standing. In from 830 with 833, back with 811.

```
python posture.py build WALK.onnx walk_posture.onnx;  python posture.py check WALK.onnx walk_posture.onnx
python posture.py arms ARMSDK.onnx arms_posture.onnx; python posture.py armcheck arms_posture.onnx
live_posture.py install --go            on the robot, lying down; `restore --go` puts Unitree's files back
live_posture.py "crouch=0.5 2" "lean=1 crouch=1 2" "crouch=0.3 walk=0.3 2" "bounce=0.5 hz=0.7 8" --go
live_posture.py "crouch=0.5 right_shoulder_pitch=-1.2 3" --go          arms too, in mode 833
```

Two sets of files. **plain**: Unitree's network plus the calculated pose. **trained**: the same with a small trained correction (`../posture_rl`). Simulator only so far (1 January 2027),
ten seconds in each posture, normal / 20 ms late / heavier / 20 % weaker motors:

| | plain | trained |
|---|---|---|
| Half a crouch | stays up, creeps and steps after about 10 s | no creep |
| Full crouch, hips 21 to 24 cm lower | **fell in 2 of 4 after 7 s** | 4 of 4, feet in place, 44 % motor |
| Full crouch + full lean | 4 of 4 | 4 of 4, feet in place, 38 % |
| Full lean, full sway | 4 of 4, steps in some | 4 of 4, feet in place, 37 % |
| Crouch + sway | not possible | 4 of 4, feet in place, 48 % |
| One leg, other foot 14 cm up | not possible | 4 of 4 on either leg, 59 % |
| One leg, arms moved slowly at random (833) | not possible | stays up, but a step in 2 of 8 |

The first check held a posture for 2.5 s only and missed that the plain full crouch falls. Walking works down to a third of a crouch, sidestepping to a quarter, turning to a fifth (plain files only).
Arms thrown around fast while he is on one leg: 30 of 36. `rehearse.py` runs the unchanged robot program against the simulated robot: use it on every new sequence before it goes to him.

On the real robot, evening of 1 January 2027 (trained files, on a quilted blanket unless it says floor). One run each unless it says more:

| | real robot |
|---|---|
| Full crouch for 6 s | still, 23 to 29 Nm |
| Full lean | 17.1 degrees (simulator 17.2) |
| Full crouch + full lean, 5 s | 16.5 degrees, 22 Nm |
| Crouch while another program moves the right arm (833) | no step, 20 Nm |
| Floor reach: crouch 1, lean 1, both arms | 24 Nm |
| Bounce 0.5 | 25 Nm at 0.5 Hz, 25 to 35 at 0.7, grows from 24 to 57 at 1 Hz: bounce times hz is limited to 0.35 |
| One leg, first files | up 1 s on the blanket. On the floor he lost it after 1.8 s, the program kept asking for the lift and he **fell forwards** |
| One leg, files trained on soft floors (`lift_right=1 ease=1.5 3`, floor) | foot up 4.8 s, about 18 cm, while he turned 65 degrees and moved about 30 cm; second try 3.1 s |
| One leg, the same, left foot | 1.7 s |

Since the fall the program lets go by itself: over 11.5 degrees to the side with a foot up, both feet are down half a second later. It was needed in two of the three lifts after that and he stayed
on his feet both times. The simulator never fell in these lifts, with or without the rule, so it can't say how much the rule helps. No single error in the model (balance point, tilt sensor, motors, grip,
floor, 20 ms delay) explains the four real lifts better than the model as it is.

**Larger errors in training made one leg worse.** With the balance point up to 2 cm off and the tilt sensor up to 2 degrees wrong in training, the new walk file held 11 of 126 lifts in `one_leg_exam.py`'s one-leg part, against 93
for the file it started from. It had learned to hop on the standing foot, with about 50 Nm instead of 35. It coped slightly better with a moved balance point (28 of 48 against 25). Hopping was too cheap in the reward.

Punishing hopping harder (and smaller errors) gave 86 of 126, so that file is not used either.

### The lifted leg, joint by joint (simulator only, not on the robot yet)

With a foot up, the walk file `walk_free.onnx` lets us place all six joints of that leg while the network balances on the other one. No restart and no other mode: a lifted foot doesn't use the forward number,
so it carries one joint per tick, each joint about 8 times a second (`common.free` and `pack` in `../posture_rl`). The network was trained with that leg moved at random and isn't told where the leg is, only what we asked for.

```
live_posture.py install free --go
live_posture.py "lift_right=1 ease=3 1" "lift_right=1 hip=20 knee=-30 2" "lift_right=1 out=15 speed=2 2" "lift_right=1 1" --go      degrees from the lifted pose
```

`robot/leg_reach.py` works out where knee, foot and sole end up, and the program refuses a pose, or a way to it, that brings the legs within 13 cm, the foot under 5 cm or a joint to its end (same verdict as MuJoCo in 3000 of 3000 poses).

| Simulator, 1 and 2 January 2027 | file he has now | first training | **second training, used** |
|---|---|---|---|
| Leg moved one joint at a time, kicks, whole-leg poses (216, random numbers not used for choosing) | - | 203 | **213** |
| Plain one-leg lifts on seven floors (126) | 93 | 100 | **123** |
| Four random leg poses after each other through the robot program, five floors (120) | - | 98 | **114** |
| The planned first try on him, both legs, eight floors, three starts (144) | - | 118 | **144** |

The joints end up 1 to 3 degrees from where they were asked to be. Crouch, lean, walk, turn and sidestep passed on all six floors tried, and the normal walk still answers like Unitree's. Two of the last four checkpoints of the second training
were compared on the 120 runs, so that number flatters the chosen one a little. In the first training plain lifts only worked that well with the joint numbers sent too (70 of 126 without), so the program always sends them while a foot is up.

**Measured on the real motors** (2 January, lying down): the torque they report is the stiffness times the angle error minus the damping, with the gains we send and 6 to 8 ms late, as the simulator assumes. The ankles need 2 to 3 Nm before they move; the
simulator has 0.1. With 2.5 Nm in the simulated ankles the lifts went as well as before (31 of 36 against 30 for the file he has, 36 against 35 for the new one), so neither explains why he hops on one leg in reality.

Unitree's own dance gains on this robot point to about 0.021 kg m2 of rotor inertia in hips and knees and 0.008 in the ankles, where the simulator has 0.01 (worked out from the gains, not measured). With that, plus 0.8 Nm of friction in hips and knees
and 2.5 in the ankles, the file he has held 32 of 36 lifts (31 without) and the new one 36 (35 without). From standing he turned 8 degrees at most in the simulator, against 65 on the real floor, so the cause is still open.

Then with the friction measured on him joint by joint (Nm, leg in the air, slow: hip roll 0.37, hip yaw 0.41, knee 0.55, ankle pitch 2.1, ankle roll 1.1; hip pitch set to 1.0 for its 0.36 + 0.075 x load), legs 4.5 % heavier, and a floor grip of 1, 0.5 and 0.3,
also 20 ms late: 57 of 60 lifts for the file he has, 60 of 60 for the new one, and 12 degrees of turning at most from standing. Almost no friction in the hip yaw: 56 of 60, 7 degrees. Play in the joints is not tried yet.

**Left and right as measured, 4 ms delay, 5 s holds** (the lifts above hold 3 s). Separate friction for left and right, equal friction and the two sides swapped all give the same picture, so the difference between his ankles is not the reason.
What does bring out hopping and turning with the right foot up is a steady small disturbance. Joint noise of 0.005 rad and 0.1 rad/s: 1 of 9 lifts for the file he has (up to 73 cm moved and 155 degrees turned, like the real floor), 9 of 9 for the new one,
which starts to fail at twice that (7 and 8 of 9). His real joint sensors are far quieter when still (0.003 to 0.008 rad/s), so the disturbance on the real floor must come from something else.
His tilt sensor is quiet too (gyro 0.004 rad/s at rest). Against the same lifts in the simulator, his logs from 1 January show 3 to 10 times more shaking in most joints of the standing leg in two of three lifts (1 to 3 degrees, 2 to 12 Hz); in the third he was
still but leaned 5 degrees over the outer edge from the start. Starting the simulator from the stances he really had changes nothing (47 of 48). The program now logs the gyro as well, and `robot/record.py` keeps every message from his body beside it (1000 a second: gyro, tilt, angle, speed and torque of each leg joint).
Rotor inertia, as far as it could be measured on him (kg m2): hip yaw 0.013, knee about 0.021, elbow 0.004 (rough), ankles somewhere from 0.005 to 0.03 because their friction hides it. Tried with the ankle pitch at 0.0067 and at 0.02 (hip yaw 0.0214 and 0.014), and the picture is the same. At 0.02: 18 of 27 with the right foot up for the file he has, 1 of 9 of them with
the small disturbance, 27 of 27 with the left, and 108 of 108 for the new file. With the left foot up the old file held 27 of 27.

`limbs.py` writes lying and sitting motions by joint name, without training.
