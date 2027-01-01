# Quick moves for the standing robot

`robot/body.py` stays awake on the robot and takes one command per line, so a turn or a wave starts in under 0.1 s instead of after the several seconds a
new script needs to connect. A voice assistant can use it for reflexes: people ask, and the robot moves while it answers.

    turn 90            on the spot, plus = left, 5 to 180 degrees, measured with the body's own sense of direction
    walk 0.5           straight ahead, 0.2 to 1.0 m, measured with the legs (feet.py), keeps its direction
    stride 0.8         the same with bigger, quicker steps, for a door sill
    back 0.3           backwards, 0.2 to 0.5 m, blind
    flow 1.2 0.3       walk towards a spot and keep going: every new flow line moves the spot, so it goes in curves without stopping ("big" at the end: big steps)
    gesture wave       also low_wave high_five handshake hug hands_up right_hand_up hand_on_heart blow_kiss refuse emphasize arm_forward
    stop               ends a turn, lets go of a held gesture, drops what is waiting (a wave still plays to its end)
    state              upright, mode, hottest motor, ready or why not

## Before you use it

It runs over root SSH, around the bridge and its limits. Only use it with nobody within arm's reach and someone in the room with the remote (hold `L2 + B` for
more than 5 s = emergency stop). It can't see: whoever sends the commands has to look first. It is not in the bridge or the MCP tools.

It refuses unless the robot stands upright and still in walking mode (FSM 830), and it never changes the mode. A turn ends if the robot leans more than
14 degrees, doesn't turn, or takes longer than 9 s. A walk also ends when something turns it more than 15 degrees off course. When the connection drops, the stick is centred and the program ends.

## Run it

```bash
scp robot/*.py root@<robot>:/root/r1legs/        # needs tools/onrobot_lowlevel/lowlib.py in /root/r1exp
ssh root@<robot> 'cd /root/r1legs && export CYCLONEDDS_URI=/unitree/etc/cyclonedds_noshm.xml LD_LIBRARY_PATH=/unitree/module/r1_arm_example/lib \
  PYTHONPATH=/unitree/module/r1_arm_example:/unitree/module/r1_arm_example/lib/python3.8/site-packages && python3 body.py --live'
```

Then type commands. Without `--live` it only looks; `--go turn 45` does one move. Each answer is a line of JSON.

With `--live` it also prints 20 pose lines a second: `{"pose": [time, x, y, direction, upright, tilt forward, tilt right]}`, in metres and degrees, felt through the legs since the program
started. The spot of `flow` is in the same frame, at most 1.6 m away. A flow ends at the spot, or by itself when no new line has come for 0.8 s.
It also ends with "something turned me" and `"side": "left"` or `"right"` when the body swings faster than 48 degrees a second without having been asked to turn, because then that side has caught on something.
That limit comes from the pose log of four real touches (49 to 88 degrees a second) and has only been tried with a made-up robot. [`tools/autonomy`](../autonomy/README.md) uses both to find its own way.

`robot/stand.py --go` stands the robot up from its back: stance, two seconds, then Unitree's own get-up (FSM 701). It needs
[`run_motion.py`](../floor_motions/README.md) beside it, and at least 1 m free around the robot. `robot/liedown.py --go` is the way back down: Unitree's own
lie-down (FSM 702) from walking mode. The robot goes down backwards, so keep 1.3 m free behind it. It can't be interrupted on the way.

## Measured on our R1 AIR, 2026-12-31

| What | Result |
|---|---|
| Command to start, over Wi-Fi | 8 to 78 ms (connecting takes 6 s, once) |
| `turn 180` | turned 186 degrees in 6.1 s, leaned 5 degrees at most |
| `turn 60` | turned 62 degrees in 2.7 s |
| `stop` 1.2 s into `turn 90` | ended 1.1 s later, 34 degrees turned |
| `stop` 2 s into `gesture wave` | the wave played to its end anyway |
| `gesture wave`, `gesture hand_on_heart` | 8 to 10 s, arm joints moved up to 144 degrees |
| `gesture high_five` (three times), `hands_up`, `arm_forward` | 7 to 9 s, arm joints moved up to 87 degrees. One of them was a real high five with a person |
| `walk`, asked 0.3 to 1.0 m (24 walks that ended by themselves) | the legs measured between 0.05 m less and 0.28 m more than asked |
| `walk`, direction | with weak steering 1 to 8 degrees off course (8 walks); with the stronger steering that is in now 0 to 3 degrees in 14 of 16 walks, 12 and 18 in the other two, on a round where it also walked into a table |
| `stride 1.0` over a door sill about a finger high, 1 m run-up | over it, 0 degrees off course, leaned 9 degrees |
| `walk 0.4` over the same sill from a standstill | caught on it, turned 31 degrees, stayed up |
| `back 0.3` on a wooden floor, `back 0.2` on tiles | 0.66 and 0.69 m |
| `back 0.2` on a thick, soft blanket | leaned 14 degrees and stopped itself |
| `stand.py`, twice | upright 1.0 s after the get-up command, strongest leg motor 60 Nm |
| `liedown.py`, the first time | on its back after 4.8 s, strongest leg motor 25 Nm, hardest bump 3.9 g |
| `liedown.py`, later the same day | on its back after 4.7 s, hardest bump 4.2 to 4.3 g |

- **Distance comes from the legs.** The robot's own odometry (`rt/odommodestate`) read a third to a quarter of the real distance while walking. `feet.py` takes the foot
  that stands still and follows the joints up to the body. Against the simulator it is 6 % short to 3 % long. On the floor we have only compared it by eye, not with a tape.
- **It is still blind.** [`ground.py`](../autonomy/README.md) says from one camera picture how far the floor is free. Look before every step.
- **Turning sends the remote's stick signals** (`rt/wirelesscontroller`, right stick at 0.3). `SET_VELOCITY` (7105) answers 127 on the robot itself too, as it does over Wi-Fi.
- **Only run what was confirmed.** Fast voice assistants prepare an answer while someone is still talking and often throw it away. Start the move when the
  sentence is confirmed, and only once. Let the word "stop" skip the language model.
- **Not tried yet on the robot:** `flow`, the gestures not in the table, and losing the connection in the middle of a turn. The tests cover the second with a stand-in robot.
