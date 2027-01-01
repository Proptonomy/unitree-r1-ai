# Finding its own way (experiment)

Say a place in words, and the robot looks for it with its own camera and walks there. The robot only sends pictures and follows its legs; everything else runs on a Mac beside it.

| Part | State on 2026-12-31 |
|---|---|
| Stop and go: look, think, take a step, look again (`way.mjs` with [`free.py`](../floor_check/README.md)) | walked between two rooms on the real robot, three trips, with four touches |
| Walking without stopping (`flow.mjs`), going back the way it came (`trail.mjs`) | **simulator only** |
| The new floor check (`eyes/ground.py`) | **recorded pictures only** |
| Where people stand (`guests.mjs`), where a voice comes from (`ears.mjs`) | **made-up people and voices in the tests only** |

The parts marked in bold had not walked on the real robot when this was written. What went wrong on the way, and why: [docs/autonomy-learnings.md](../../docs/autonomy-learnings.md).
What others do, with sources: [docs/autonomy-research.md](../../docs/autonomy-research.md).

## Before you use it

It runs over root SSH, around the bridge and its limits, like [`onrobot_moves`](../onrobot_moves/README.md). Read "Before you use it" there. Someone has to be in the room with the remote
(hold `L2 + B` for more than 5 s = emergency stop) for the whole trip, because it does touch things. It is not in the bridge or the MCP tools.

It does not see steps down. Close doors to stairs. It asks a model about glass and stands still without an answer, but a model can be wrong.

Every question sends a picture of the room to the model you choose.

## How the parts fit together

```
 robot                       Mac
 eyes/look.py ──pictures──▶ eyes/find.swift ──▶ eye.jpg ──▶ eyes/ground.py    how far is the floor free, what stands where
   5 a second, each with      people, faces        │                │
   the time it was taken           │               └──▶ model.mjs ──┼──▶ goto.mjs    where in the picture is the way?
                                   ▼                        │       │
                            sight.mjs, guests.mjs           └───────┼──▶ glass.mjs   is there glass I could walk into?
                              who stands where ─────────────┐       ▼
                                                            └▶ flow.mjs (or way.mjs)   plans on map.mjs, remembers in trail.mjs
 body.py ◀──── "flow 1.2 0.3", "turn 45", "stop" ─────────────────┘
   20 pose lines a second ──▶ reflex.mjs    where was I, and how did I lean, when that picture was taken?
```

- **The model gives a direction, the floor check gives the distance.** The model points 50 to 240 pixels wrong, so it never decides how far to walk or whether the floor is free.
- **Every picture is put where the body was when it was taken.** A picture that is 1.3 s old while the robot turns lands about 45 degrees wrong otherwise.
- **No answer means standing still.** That holds for the floor, the glass and the model, and while walking without stopping also for a picture older than 0.5 s.
- **A touch at the side is felt while walking without stopping** (tried with a made-up robot only). When the body swings round by itself, `body.py` stops and says which side caught. The unseen thing goes on the map there, then a step back and round it. After more than five touches it gives up.
- **A doorway is a plan of its own** (`gate` in `map.mjs`): measure both posts, line up on the middle, then go straight through.

| File | What it does |
|---|---|
| `flow.mjs` | walks without stopping: eyes, model and glass check run side by side and move the spot the legs head for |
| `way.mjs` | the stop-and-go version on the same map, and `bed`: find floor to lie down on |
| `goto.mjs` | the question to the model, and the first version without a map (kept to compare with) |
| `map.mjs` | the floor seen so far, the cheapest way over it, doorways, and where the goal must be |
| `trail.mjs` | the ways it has walked, and back along them without asking the model |
| `walk.mjs` | one step with a look before and during it; follow a person; explore a room |
| `glass.mjs` | two questions about glass: is there any, and is it a window or only an inner door or a cabinet; 45 cm of room beside a window, 30 beside the others |
| `sight.mjs`, `guests.mjs`, `ears.mjs` | people in the picture, people in the room, who is talking |
| `heard.mjs` | what was heard: a name somebody gives, the robot's own voice coming back, being called by name |
| `pace.mjs` | sends speech half a second ahead, so that gaps in the Wi-Fi are not heard |
| `reflex.mjs`, `posture.mjs` | the line to the body, moves out of a spoken answer, "I am lying down" and the battery in words |
| `model.mjs` | the chat call; the address, key and model name come from the environment |
| `eyes/floor.py`, `eyes/picture.py` | the lens in formulas, and the check for broken pictures |
| `eyes/camera_again.sh` | on the robot: brings the head camera back after it dropped off USB |
| `eyes/slam.py` | draws a home from above out of film and poses, afterwards. The walking does not use it |

## Simulator and tests (no robot, no model, no key)

```bash
node --test test/*.test.mjs             # about 12 s
node sim/flow.sim.mjs 7 5 1 t           # without stopping: seed, trips, size of the errors, show what went wrong
BACK=1 node sim/flow.sim.mjs 7 5 1 t    # there, and back along its own trail; the seconds are those of the way back
PANE=soft AIM=2 node sim/flow.sim.mjs 11 9   # the open door has a pane in it (PANE=hard: it counts as a window); AIM: degrees my mind points too far to the right
sim/sims.sh                             # 800 stop-and-go trips, a bit over a minute
uv run pytest tests/test_autonomy.py    # from the root of the repo: the same node tests, and the eyes without their models
```

The practice kitchen is made up: an island, an open door leaf and a doorway of 64 cm. For `flow.sim.mjs` pictures are 0.3 s late and in bursts 1.4 s, thinking takes 0.6 to 1.4 s,
and the legs measure up to 5 % wrong. It is a drawing on a flat floor: it has no balance and no people, glass only as a pane in the open door (`PANE`), and a touch counts from 20 cm around the middle of the body, which is less than the real robot needs.

## On the robot

You need a Mac (`find.swift` uses Apple's Vision), Node 20.11 or newer, root SSH to the robot, [`lowlib.py`](../onrobot_lowlevel/README.md) in `/root/r1exp`, and a server with the OpenAI chat format whose model takes pictures.

```bash
scp eyes/look.py ../onrobot_moves/robot/{body,feet}.py root@<robot>:/root/r1legs/
swiftc -O eyes/find.swift -o eyes/find
uv venv && uv pip install torch transformers opencv-python-headless
HF_HUB_OFFLINE=0 .venv/bin/python eyes/ground.py --serve /tmp/floor.sock eyes/eye.jpg &     # the first run downloads two models; wait for "ready"

export ROBOT=<robot> AUTONOMY_MODEL_URL=https://<server>/v1 AUTONOMY_MODEL=<model> AUTONOMY_MODEL_KEY=<key>
node go.mjs "the kitchen" --home home.txt            # without stopping
node go.mjs "the kitchen" --home home.txt --steps    # stop and go
```

`home.txt` is a few lines about your home for the model, for example which room lies behind which door. `--steps` with `free.py` in place of `ground.py` on the same socket
is closest to the set that walked; the glass rule to the side, the real tilt and the people came after those trips.
`go.mjs` is new and has only run against a stand-in for the robot, the floor check and the model. On our robot the parts were wired together by a private program that also holds the conversation; this file does the same without the voice.

Three things from that program are worth copying when you add a voice:

- Run a move only when the sentence it answers is confirmed, and only once (`Reflex` in `reflex.mjs`). Let "stop" skip the model.
- Only one program sends moves. A slower plan made before the last reflex is out of date, so refuse it.
- Tell the model what is true right now in the last lines before the question: the picture, `sight.say()`, `posture()` and `battery()`. Older lines in the talk win otherwise.

## Measured

**In the simulator**

| What | Result |
|---|---|
| Stop and go, 800 trips, half of them with about double errors | 797 arrived when we first measured. The version here: 799, none touched anything, 41 to 42 s in the middle |
| Without stopping, there and back, 70 new trips, when we first measured | 68 arrived, none touched anything. The way there about 50 s, the way back along its own trail 22 to 30 s |
| The same with the version here, after two bugs were fixed, 70 trips (seed 21) | 69 arrived, none touched anything. 32 s there and 20 s back in the middle. One could not find the way and gave up |
| The same, 20 other trips (seed 7) | 19 arrived, none touched anything. One said it was back and was more than 0.8 m off |

Because nothing was touched, these trips never try what the robot does after a touch. Only `test/flow.touch.test.mjs` does.

**On the real robot, stop and go, between two rooms, nobody steering**

| Trip | Distance | Time |
|---|---|---|
| 1 | 6.6 m | 119 s |
| 2 | 14.3 m | 238 s |
| 3 | 8.7 m | 229 s |

It touched something with its sides four times: a table or bench, a door frame, a post, and a glass cabinet or the post beside it. At the last one the rule about glass only looked straight ahead; it now keeps 45 cm to the side as well.

**The distance check on recorded walks** (`evals/eyes_exam.py`): after a straight walk the free distance must have shrunk by the metres walked.

| | `free.py` (old) | `ground.py` (new) |
|---|---|---|
| Wrong by, in the middle | 0.25 m | 0.26 m |
| Wrong by, in the worst tenth | 1.09 m | 0.57 m |
| Walks more than half a metre wrong | 9 of 41 | 4 of 23 |
| Three looks at one still scene differ by more than half a metre | 5 of 50 | 3 of 48 |

So the new one is better in the worst cases and no better in the middle.

## Remembering people

`people/faces.py` learns a face when somebody says their own name, and says the name when it sees that face again. `heard.mjs` finds the name in what was heard, `memory.mjs` connects the two, `guests.mjs` keeps the name on a person who looks away for a moment.

- **It asks first.** It learns only from people who tell the robot their name, and "forget me" erases them. It stores 128 numbers per look, never a picture, in `known.json`. That file is personal data: it is ignored by git and belongs on your computer only. Check what the law where you live says about face data before you use this with guests.
- It needs two model files from the [OpenCV model zoo](https://github.com/opencv/opencv_zoo) in `people/models/`: YuNet as `yunet.onnx` and SFace as `sface.onnx`, and `opencv-python` and `numpy` in `people/env`.
- The robot is 1.2 m tall, so a standing adult's face is in view only from about 1.5 m away, and it is just 45 to 60 pixels wide there. One look at that size is not enough; eight looks together are.

What went wrong on the first evening with several guests, and what we changed:

| What happened | Why | Now |
|---|---|---|
| A guest left, and the cook behind them was called by the guest's name | the name stayed with the direction | a face that is looked at five times and not known takes the name away; so do 20 to 40 seconds without seeing the face |
| Somebody said their name in a full room and was not learnt | learning waited for the robot's own answer, which never came | the name is taken from the heard sentence itself |
| A guest got another guest's name | the robot turned while it was learning, so the looks came from two people | looks must agree with each other (300 of 300 made-up blends refused), and there is no second try after the robot has moved |
| The robot answered itself | its own voice came back through the microphones | a sentence that repeats its last words is ignored |

Tested in one evening only. We know of the wrong names above because we read the log; there may have been more.

## A lap around something

`lap.mjs` lays a curve around a box (a kitchen island) and `flow.mjs` walks it without stopping. `sim/lap.sim.mjs LAPS ERR_CM` practises it: 20 of 20 laps without touching, about 25 s and 3 stops each, when pictures arrive within 0.6 s.
**Not walked on the real robot yet.** Our first real lap was called off before the start: the curve would have passed within about a metre of a glass door, and the limit is 1.5 m.

## Smaller pictures

`eyes/look.py` makes the camera picture smaller on the robot before it goes over Wi-Fi (300 kB to about 95 kB at quality 88). At quality 75 the age of a picture when it is used fell from 545 to 318 ms (median), and the worst from 1483 to 576 ms. Quality 88 is the compromise for faces; its delay has not been measured yet.

## Exams

`evals/` holds what we test with. None of our pictures, film or logs are in the repo, so bring your own.

| File | Question |
|---|---|
| `eyes_exam.py free\|ground FILM LOG` | do the distances shrink by what the legs walked? |
| `glass_exam.mjs FOLDER` | does the model name the glass in these pictures? A miss counts, a false alarm only costs a detour |
| `mind_exam.mjs PROMPT.txt [N]` | does the voice do, say or keep quiet as it should? |
| `where_time_goes.py LOG` | how much of a trip was walking, turning and standing? |
| `calibrate_turns.py FILM POSES` | are the lens and the camera tilt right? Compares how far the picture turned with how far the legs say, and needs no floor. With `REST=1` only turns with a rest before and after count, so the picture delay doesn't matter |
| `calibrate_eyes.py FILM POSES` | which delay, tilt, lens and leg distance put the floor edges at the same spot from everywhere? Good for checking one number at a time; a free fit of all four is not to be trusted |
| `measure_eyes.py FILM POSES` | which eye height, tilt and lens explain how floor points move? Needs film stamped on the robot. We have no answer from it that we trust yet |

`calibrate_eyes.py` and `measure_eyes.py` also need `scipy`.

To film with the robot's eyes, write the name of a folder into a file `REC` beside `eye.jpg`. Every picture is then saved there until the file is gone.
`POSES` are the pose lines of `body.py` as plain numbers: `jq -r 'select(.pose) | .pose[:5] | join(" ")'`. What the calibration said is in [the learnings](../../docs/autonomy-learnings.md#calibration).
