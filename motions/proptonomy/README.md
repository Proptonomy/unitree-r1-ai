# Proptonomy R1 AIR show motions

Six custom upper-body routines for the remote control's **Rooted → Custom YAML motions** panel.
The buttons get their names and durations from `/api/rooted`; no separate viewer build is needed.
Clicking a preset **installs and immediately plays it** through the existing bridge controls.
The real bridge must load the updated Python code before these buttons appear; do not restart
an active robot connection just to refresh the catalog.

| Preset | Duration | Choreography |
|---|---:|---|
| `proptonomy_welcome` | 12 s | Open-arm greeting, three right-arm waves, presentation |
| `disco_spotlight` | 14 s | Alternating diagonal disco poses, double-arm finale |
| `robot_ripple` | 12.5 s | Staggered forward/open/overhead arm ripple and cascade |
| `maestro` | 12.5 s | Opening cue, alternating conductor beats, final cutoff |
| `victory_pulse` | 10.5 s | Overhead celebration pulses and wide hero pose |
| `proptonomy_showtime` | 19 s | Signature reveal, ripple, spotlights, victory finale |

The YAML files here are ready for the robot's `MotionLoader`: `hold: false`, increasing
`time`, and 17-value `q` rows in radians. Only the eight shoulder/elbow motors move. All
wrist, waist, and head slots stay zero, matching the AIR's available motors. There are no
leg commands or base turns. Every motion starts and ends with a 0.5 s neutral pause.

The source of truth is `src/r1ai/custom_motions.py`. Its authored beats use quintic easing,
baked into keyframes no more than 50 ms apart because the firmware interpolates linearly.
Regenerate the files from the repository root:

```sh
uv run python -m r1ai.custom_motions motions/proptonomy
```

The focused test checks the complete 100 Hz path against the repository's coarse kinematic
collision model, soft joint limits, a 2.5 rad/s joint-speed ceiling, and a 10 rad/s² finite-difference
acceleration ceiling. It also checks catalog discovery, creation, actual interpolated simulator
joints, STOP, and natural completion. This is geometric/simulator evidence; the routines have
**not been physically tested** for balance, clearance to people/objects, or real-world appearance.
An operator beside the robot should supervise the first trial in a clear area with the remote ready.
Use the viewer's STOP; if it is unconfirmed, hold **L2 + B** on the physical remote as documented
in `docs/robot.md`.

Creating a preset alone uses `/api/taught/create`; playback is a separate `/api/taught/play`
call. Use the bridge's existing Rooted controls rather than writing files or sending joint
commands directly to a connected robot. Generating these local files never installs or plays them.
