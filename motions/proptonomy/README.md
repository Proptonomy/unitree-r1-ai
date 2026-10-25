# Proptonomy R1 AIR show motions

Six custom upper-body routines for the remote control's **Rooted → Custom YAML motions** panel.
The buttons get their names and durations from `/api/rooted`; no separate viewer build is needed.
Clicking a preset **installs and immediately plays it** through the existing bridge controls.
The real bridge must load the updated Python code before these buttons appear; do not restart
an active robot connection just to refresh the catalog.

| Preset | Duration | Choreography |
|---|---:|---|
| `proptonomy_welcome` | 8 s | Presenting left arm, continuous right-hand wave and elbow follow-through |
| `disco_spotlight` | 9 s | Opposing disco diagonals with circular shoulder sweeps |
| `robot_ripple` | 8 s | Eight-motor traveling wave with staggered shoulder, yaw, and elbow phases |
| `maestro` | 8 s | Fast conducting loops against a slower left-hand phrase, broad cutoff |
| `victory_pulse` | 7 s | Alternating fist pumps build into synchronized celebration |
| `proptonomy_showtime` | 12 s | Four flowing acts: welcome, ripple, disco, victory, curtain pose |

The YAML files here are ready for the robot's `MotionLoader`: `hold: false`, increasing
`time`, and 17-value `q` rows in radians. Only the eight shoulder/elbow motors move. All
wrist, waist, and head slots stay zero, matching the AIR's available motors. There are no
leg commands or base turns. Every motion starts and ends with a 0.25 s neutral pause.

The source of truth is `src/r1ai/custom_motions.py`. Continuous periodic paths, phase offsets,
and smooth phrase crossfades replace the original stop-at-every-beat pose interpolation.
The entrance and exit are eased once; joints keep moving through the interior beats.
Every routine is at least one third shorter than the first version. The paths are sampled
at 100 Hz (10 ms keyframes), matching the firmware's interpolation rate.
Regenerate the files from the repository root:

```sh
uv run python -m r1ai.custom_motions motions/proptonomy
```

Preview the actual paths without connecting to a robot:

```sh
PYTHONPATH=src uv run python scripts/preview_custom_motions.py motions/proptonomy/previews
```

The generated [animated preview](previews/motions.gif) runs at real time; shorter routines
finish and rest while Showtime finishes. The [pose sheet](previews/poses.png) shows selected
frames. These use the repo's coarse forward kinematics, not a physical balance simulation.

The focused test checks the complete 100 Hz path against the repository's coarse kinematic
collision model, soft joint limits, a 2.5 rad/s joint-speed ceiling, and a 10 rad/s² finite-difference
acceleration ceiling. It also checks catalog discovery, creation, actual interpolated simulator
joints, STOP, natural completion, shorter durations, and continuous interior motion. This is geometric/simulator evidence; the routines have
**not been physically tested** for balance, clearance to people/objects, or real-world appearance.
An operator beside the robot should supervise the first trial in a clear area with the remote ready.
Use the viewer's STOP; if it is unconfirmed, hold **L2 + B** on the physical remote as documented
in `docs/robot.md`.

Creating a preset alone uses `/api/taught/create`; playback is a separate `/api/taught/play`
call. Use the bridge's existing Rooted controls rather than writing files or sending joint
commands directly to a connected robot. Generating these local files never installs or plays them.
