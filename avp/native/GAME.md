# Robot World's game: shifts

Play a shift in an apartment: 3 to 5 chores in a row with a simulated robot, a clock, points, and personal bests. Every chore is an ordinary task attempt, recorded by `PlayRecorder` in `avp/training/recording.py`'s format, so playing makes training data.

| `G1Sim/Game/` | What |
|---|---|
| `GameCore.swift` | Shifts and levels (`ShiftPlanner`), the run (`ShiftRun`), scoring (`GameScore`), progress and bests (`GameProgress`, `GameStore`: `Documents/game/progress.json`, `shifts.jsonl`), the tutorial |
| `GameTally.swift` | Counted on the simulation thread (`SimLoop.tap`): drops, pickups, seconds over the grip limits, balance help, how far the robot walked. Also what goes in a recording's `meta["game"]` (`SimLoop.recordingExtra`) |
| `GameMarks.swift` | In the world, under its root: a beacon on the next thing, a glow where it goes, a tag with chore, clock and score, confetti, fail and drop rings, spatial sounds |
| `GameSound.swift` | The sounds, synthesised from sine partials and noise. No audio files |
| `GameDirector.swift` | Per display frame on the main thread: runs the shift or tutorial, the marks, speech. Returns `startTask`/`stopTask` for the session |
| `App/GameViews.swift` | The panel: the shift menu, the HUD card, the result. visionOS only |

**Scoring.** A chore is done only when its `TaskAttempt` succeeded: the task's physics check held for a second on a robot that hadn't fallen. Done: 100, up to 50 for time to spare, and 25 each for nothing dropped, staying on its feet, a steady grip, no balance help. Not done: a quarter of its progress and no bonus, so no failed chore outscores a passed one. Stars: one for half the chores, two for all, three for all with no falls or drops and a quarter of the time to spare.

**Grip limits** are training's (`sim/household` `TaskHands._limit`: 35 N pulled or sideways plus 0.8 of the push, 5 N m), read from the grip weld's `efc_force`. `WorldHands` enforces them (a slip after 3 ticks over, lost after 5 cm or 0.6 rad); the game counts seconds over, slips and lost grips, and Steady grip needs under half a second over and no slip. **A drop** is a thing let go that comes to rest 15 cm lower and not in a goal region.

**Progress.** The tutorial opens the first apartment (real floor plans first, smallest first, worlds with 3 or more chores). A star opens the next apartment. Two stars at a level open the next level there: Against the clock (70% of the time), then Full house (up to 5 chores, 60%). The R1 AIR is marked as hard mode (fists, no crouch, falls more) with its own bests, and is never locked. A shift with hand-picked chores keeps its own bests and unlocks nothing.

**The tutorial**, in the first apartment: reach (a hand seen), pinch (a hand closed), walk there (the robot moved a metre), Show My Room (the room really shown, then the world back). Each passes on what the simulation and the safety saw; the first three are skipped after 15 s, Show My Room waits.

**Safety.** The game never fades, moves or opens anything. A chore starts with the session's own `startTask`, the world moves only under the safety's fade, and the game waits for opacity > 0.9 before each chore. Its marks are children of the world's root, so the fade covers them, and new effects start only at full opacity.

**Recordings** get `meta["game"]`: `mode`, `run_id`, `shift_id`, `level`, `chores`, `chore_index`, `time_limit_s`, `grip_limits`, and at the end `outcome`, `points`, `score_lines`, `drops`, `pickups`, `grip_over_s`, `peak_grip_n`, `assist_s` (this chore only; `WorldSim.assistSeconds` itself runs on across a session). Nothing else in the recording changes. The game's own time limit stops a chore with `stopTask`, so a tight-level chore's attempt ends `abandoned` at that time.

## On the Mac

    avp/native/mac/build.sh
    g1sim-check game-logic                                    # the rules: no fake pass, time limits, unlocks, the tutorial
    g1sim-check game G1Assets <out> <world> g1 [--chores a,b,c] [--level 0|1|2] [--recordings dir] [--fps 5] [--no-video]
    sim/household/.venv/bin/python avp/training/recording.py validate <recordings dir>

`game` has `mac/ScriptedPerson.swift` (worldCheck's scripted person) play the shift through `GameDirector`, starts each chore as `SimLoop` does, records it, and draws the game's marks offscreen with RealityKit. It doesn't show the panel (SwiftUI), the headset's displays, passthrough, sound, hand tracking, or the room safety: opacity is held at 1.
