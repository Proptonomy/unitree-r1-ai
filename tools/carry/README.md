# Fetching a beer

Simulator only so far, apart from one small arm test. The robot walks to a fridge shelf, puts a peg through the loop on a can, lifts it, backs out, walks to the couch and
holds it out. Unitree's leg network keeps the balance; we decide where it walks and what the right arm does.

    python fetch.py --net PACK --video trip.mp4              one trip, filmed
    python fetch.py --net PACK --trips 66                    all floors, weights, motors and delays
    python fetch.py --net PACK --still --video pick.mp4      only the first real test: standing at the shelf, hook, lift, hold

`PACK` is a folder with Unitree's network and its `config.yaml` (see `sim/mujoco-web/README-r1ai.md`; their weights are not in this repo). Needs
`mujoco onnxruntime pyyaml` and ffmpeg for the films.

| Pack | Balances with our arms | Walks with our arms |
|---|---|---|
| `831_alljoint`, what the robot's controller uses now | yes | no: it ignores the stick |
| `r1air_armsdk_loco23000`, on our robot as `r1air_armsdk_loco_old` | yes | yes, 0.4 m/s |

## What you need to make

- **Peg** on the right fist: straight, 10 cm, about 1 cm thick, with a small knob at the end, in line with the forearm.
- **Sleeve** for the can: square, about 7.5 cm wide (a cut milk carton). A bare round can spins when it's nudged and the loop turns away.
- **Loop** on the sleeve: stiff wire, 14 cm wide and 9 cm high, facing the room. 12 cm high was worse: the can then hangs too low to clear the shelf.
- **Shelf** at 85 cm, the can at the front edge, about 40 cm free above it.

## Results

A new starting position for every attempt, none of them used while building it.

| Delivered | Whole trip | Standing pick, today's network |
|---|---|---|
| 11 conditions (floor, weight, motors, delay, noise), camera about 1 cm wrong | 56 of 66 | 47 of 66 |
| Camera exact | 12 of 14 | 9 of 14 |
| Camera about 1 cm wrong | 14 of 14 | 12 of 14 |
| Camera about 2 cm wrong | 11 of 14 | 10 of 14 |
| Camera about 3 cm wrong | 7 of 14 | 9 of 14 |
| Typical time | 31 to 45 s | 21 s |

No falls in these 244 attempts; earlier versions fell a few times. The whole trip fails on a missed loop or a can pushed over; stronger motors than
expected are the hardest (2 of 6). The standing pick mostly fails because raising the arm makes the robot shuffle out of reach, and there it can't step back in.

## Arm moves for the real robot

`robot/arm_moves.py` runs on the robot and plays three fixed moves over `rt/arm_sdk` while it stands: `wiggle`, `offer` (holds the peg out so that someone
can hang the bottle on it) and `pick_up` (then lifts it 12 cm, holds it, lowers it). Without `--go` it only looks. **On the robot only `wiggle` has run** (2026-12-31): it took the arm over and handed it back without a safety stop, and the robot kept standing. We didn't measure whether the elbow moved as planned.
The same script drove the simulated robot, with today's network, through 66 of 66 runs: up to 1 kg on the peg, 11 conditions, bumps up to 0.5 m/s, leaning at
most 7 degrees. A bump makes it step, up to 1.4 m in all, so keep the space around it free.

## What we learned

- **Small steps don't work.** From standing, the first step takes 0.5 to 2 s to come, and it can't step sideways. One steady walk at 0.5 m/s that
  stops by coasting lands within about 5 cm. If it lands wrong, it backs off half a metre and walks in again.
- **Feet creep in the simulator.** MuJoCo's soft friction let standing feet slide apart by 1 cm/s on every floor, which ended in the splits after 37 s.
  `noslip_iterations` fixes it. All numbers here are with the fix; the first ones, without it, were not worth keeping.
- **Raise the arm before walking in.** Raising it at the shelf makes the body shuffle up to 8 cm. With the arm up, the steps are also more even.
- **Never act on time, only on what you see.** Lowering the arm after a fixed time put the can back on the shelf when the feet hadn't started.
- **Lift 10 cm, not 20.** Higher and the knob catches under the shelf above.
- **Stop 3 cm past the loop.** At 5.5 cm the fist reaches the loop and tips the can over backwards.
- **Standing at the shelf, tuck the elbow back first.** Straight up hits the shelf from below.

## Not true to life yet

The camera is pretended (5 pictures a second, 0.2 s old, a constant error per trip). The robot's own position is taken as exact. The fridge has no
door. The shelf, the couch and the can's place are known in advance. None of the walking or picking has run on the robot.
