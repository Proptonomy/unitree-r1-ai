# Robot World: simulated robots on the Vision Pro itself

An installed app (bundle id `ai.proptonomy.g1sim`, display name Robot World): pick a world and a robot (or none, for a tour of the house), walk around and work. Simulation runs on the headset without a Mac or network; the optional Online Skills browser reads public repositories and model cards. It replaces G1 House. Simulation only: nothing here talks to a robot. MuJoCo's engine runs in the app from models compiled on the Mac; the app has no compiler.

## Installing

The headset paired, unlocked, on the same network as the Mac (or its hotspot), and Robot World closed on it:

    cd ~/Documents/GitHub/unitree-r1-ai
    TEAM=T47M9TK97G avp/native/build.sh                                        # everything: about 1.1 GB of worlds and robots
    ROBOT_WORLD_ONLY="a3_301 t32_201" TEAM=T47M9TK97G avp/native/build.sh      # or a smaller first install: two worlds

It rebuilds the bundle from `~/.cache/r1ai/avp_worlds` first, so ask whoever generates worlds that none is being rewritten. It refuses if the app is running (installing kills it; `INSTALL_ANYWAY=1` when you know nobody is in it) and it never launches anything. Afterwards, `avp/native/build.sh report` fetches what the app wrote: `timing.jsonl` (a safety row a second, style switches), `g1house.log`, falls, recordings.

**What to tap first:** Robot World, then a world (Berjaflotvegen 301 or a3_301), robot G1, "Just walk around", Go. Look round the room for a moment while the panel says what it's waiting for. Then:

- **The crown** sets how much of the house surrounds you, a portal ahead to all around ("Turn with the crown", on in a world). Whenever the safety wants the room (something real close, moving fast, tracking lost, Show my room) the app goes to Mixed at once, and comes back to the crown's portal after 2 s of all clear. Off: the house fills the room as before.
- **Robot menu** on the panel switches the robot in place, the house kept, or No robot for a tour. **House** turns the house off and on: off, the robot in your own room.
- **Pinch the floor** to jump there through a short fade; **Go to…** for the rooms.
- **Fade near real objects** is on at every launch. In a small room it may hold the house back almost everywhere: the panel says the nearest thing; step somewhere open, turn the crown down, or switch the fade off and watch your step.

G1Assets/ is gitignored: nothing from Unitree, NVIDIA or Booster, no meshes or weights, and no generated world goes in git. `LICENSES-assets.txt` in the bundle says what each is.

## Worlds

Everything in `~/.cache/r1ai/avp_worlds/<id>/` with a world.json (`avp/worlds/FORMAT.md`) is compiled by `tools/bundle_assets.py` for every robot into `G1Assets/worlds/<id>/physics/`, along with a clearance map and `reach.json`. Floor-plan worlds stay on this Mac and the headset: never in git, a Drive or the GPU PC.

A world hides the real room by being opaque in a mixed space, never by a full immersion style, so the safety in `house_app/G1House/Logic` (`RoomGuard`) can bring the room back whenever it says so, every launch with its fade near real objects on. A world with a `splat.spz` opens in a second immersive space instead, a CompositorLayer from `avp/splats`, driven by the same safety through `FreshOpacity`: if that frame stops, the room shows. No movables are drawn in a splat, so no tasks that way; a toggle in the menu goes back to its meshes.

`tools/task_reach.py` estimates which tasks a robot can reach from where a route can take it. The menu says "probably not with this robot" and still lets you try.

## Robots

A robot is `G1Assets/robots/<id>/`: `robot.json` (`RobotDefinition`: joints, gains, arms, walking limits, which locomotion), its policy weights, `bare.mjb`, and `render.bin` with `render.json`. `tools/robots.py [id]` makes them and a numpy reference run, which `g1sim-check robot G1Assets <id>` holds the Swift to.

| Robot | Walks by | Locomotion | Licences |
|---|---|---|---|
| Unitree G1 | NVIDIA GR00T balance and walk networks | `groot` | model BSD-3, **weights' repo states no licence** |
| Unitree R1 EDU | the 816 arm-SDK policy | `mlp_816` | **community-sourced, from the GPU PC; never in git** |
| Unitree R1 AIR | two of its firmware's nets: its own walk, arms included (830 `locomotion_20dofs`, firmware 1.0.2.154, what the real robot runs: stands still, walks from about 0.25 m/s), and while arms are copied or it waves the arm-SDK net that walks with the arms free (831 `831_legs_new`, firmware 1.0.2.223: creeps forward about 0.15 m/s on a zero command). A switch starts the new net with a fresh history, as the firmware hands over; `g1sim-check armswitch` switches 60 times standing, walking and turning. On Unitree's AIR body (`r1_air.xml`: no waist, 4-joint arms, fixed hands); the EDU's waist and wrist joints are weightless and move nothing | `r1_gait`, `locomotion_arms` | model BSD-3; **policies community-sourced, never in git** |
| Unitree H1 | Unitree's rl_gym LSTM, its model cut to rl_gym's joints with the arms added | `lstm_phase` | BSD-3 |
| Unitree H1-2 | Unitree's rl_gym LSTM | `lstm_phase` | BSD-3 |
| Booster T1 | Booster's booster_gym network | `mlp_gait` | Apache-2.0 |
| AgiBot X1 | AgiBot's deployed legs-only policy (`rl_walk_leg`, agibot_x1_infer) at its own 100 Hz: a 66-frame history through 1-D convolutions. Waist welded, as in training. AgiBot's command limiter in front; a stride finished before it stands, and commands kept to x -0.4..0.6, y ±0.3, yaw ±0.5: both ours, not AgiBot's | `x1_dh` | Mulan PSL v2 |
| Berkeley Humanoid Lite | the project's legs policy (`policy_humanoid_legs.onnx`) at its own 25 Hz. 0.8 m tall | `mlp_velocity` | policy MIT; model and meshes CC BY-SA 4.0 (share-alike on our adapted copy) |

A robot's `locomotion.policy_dt` runs its policy at its own rate on the substep clock (`Humanoid.applyPD`) instead of once a 50 Hz tick. The X1's policy was trained on 1 ms physics and the Lite's on 0.5 ms; both run here on the app's 2 ms.

The H1s' policies have no true stand: their gait clock keeps stepping in place. A robot with no balance policy may only appear as a labelled mime (`MimeLocomotion`, `isMime`); none ships, and that path has never run.

"Help it balance" (on by default) is an invisible hand on the pelvis past 14 degrees of lean, and a soft spring holds it while it's nearly upright. Neither exists on a real robot. Recordings carry how long the assist worked, so training can leave those out.

## Tasks and recordings

**Online Skills…** under Watch a skill searches live ASPIRE recipes, Isaac-GR00T
integration guides and NVIDIA GR00T model cards. Read pinned source text, open
demos, or preview and import a compatible public JSON URL. Listings are cached
for offline browsing. See [the online browser guide](../../docs/vision-pro-online-skills.md)
for compatibility, private-repository access and network behavior.

**Watch a skill** in the panel plays bounded JSON movement recipes through the
robot's IK and physics, with pause/stop, step progress, wrist errors and grip
feedback. Three prototype recipes are included; **Import JSON…** accepts candidates
from the offline skill loop. This does not establish cleaning/linen-changing
success. See [the playback guide](../../docs/vision-pro-skill-playback.md) for the
format, limits, capture improvements and remaining headset checks.

`TaskCheck` in Swift mirrors `avp/training/tasks.py`, checked against its fixtures (`g1sim-check tasks`). A finished attempt goes to `Documents/recordings/<world>/<task>/<stamp>/` in `avp/training/recording.py`'s form; `build.sh report` fetches them.

## Checks without a headset

`mac/build.sh` builds `~/.cache/r1ai/avp_native/bin/g1sim-check` from the app's own Swift against the macOS engine. `G1Assets` is `avp/native/G1Assets`:

    g1sim-check policy|replay ...                 # the G1 against Python on a take, from tools/reference.py
    g1sim-check robot G1Assets <id>               # one robot's network and a whole walk against numpy
    g1sim-check tasks <checks.json>               # the task checks against avp/training's fixtures
    g1sim-check world G1Assets <world> <robot> [--task id] [--recordings dir]  # a scripted person does the task, with a live score
    g1sim-check worlds G1Assets [world...]        # every robot at every spawn: stands? tick cost? walks a route?
    g1sim-check spawns G1Assets [world...] [--robot g1,r1,...]   # stood at a task's spawn with nobody's hands in view: do the task's things stay put, does it stay up?
    g1sim-check session G1Assets <world> <robot> <dir>   # the real-time thread's own controls, through a whole session
    g1sim-check swing|shove|fuzz G1Assets ...     # arms thrown about, pushes, random people with a reset; --robot, --assist, --world
    g1sim-check fall G1Assets <file.avp> [follow] # a fall from the headset's Documents/falls, second by second, with the contacts
    g1sim-check render G1Assets <dir> <world> <robot> [--task id] [--scene wave|face]  # RealityKit's offscreen renderer, PNGs

Judge replays on the metrics, not tick by tick. The stack is chaotic: a 1e-12 nudge moves the trajectory by millimetres. A single case that didn't fall proves little.

The Mac says nothing about the headset's speed, its hand tracking, how RealityKit lights a room there, the safety with a real room, or the splat space, which has only been compiled.
