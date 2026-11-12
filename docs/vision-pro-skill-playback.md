# Watch skill playbooks on Vision Pro

Robot World (`avp/native`, bundle `ai.proptonomy.g1sim`) can run bounded movement
recipes on its simulated robots. This is the active headset simulator; G1 House
is the older fallback. AVPCapture remains the separate demonstration recorder.
Neither app sends commands to a physical robot.

## Try it

1. Open Robot World, choose a **world** and a **robot**, choose **Just walk around**,
   then **Go**. Use mesh drawing. A photograph/splat tour does not draw the robot
   and movable objects, so playback is unavailable there.
2. Use **Go to…** to place the robot near a work area. A recipe starts at its
   current achieved wrist positions; it does not search for an object or navigate
   to it. For an apartment scene, start with G1.
3. Expand **Watch a skill**. Choose **Lift and regrasp**, **Two-handed tension** or
   **Short wipe pattern**, then **Play**. The app selects **Watch it**, **Stay** and
   turns arm copying off. It cancels any task recording and pending walking route.
4. Watch the robot, step progress, wrist errors, grip states and balance-help time.
   **Pause/Resume** freezes/resumes the physics clock. **Stop** releases both hands,
   even while paused. Use **Replay** to try again from the current pose.
5. Copying your arms, walking commands, a teleport, starting a task, reset, loss of
   head tracking, a fall or closing the world ends playback. Persistent wrist
   error above **15 cm for 0.5 simulated seconds** also stops it. Restart explicitly.

The samples are **unvalidated movement recipes**, not trained cleaning or
linen-changing policies. A finished sequence means its commands played, with no
task-success score. A wipe path in empty air is not evidence of a clean surface.
Grips use the existing simulator's attachment constraints: fingers do not carry
the load. In particular, a fixed-hand R1 AIR does not gain a physical gripper.
Balance help is an existing simulation assist; the panel reports its cumulative
time in the current scene, not a per-playback measurement.

## Import a candidate from the skill-discovery loop

**Online Skills…** now browses ASPIRE, Isaac-GR00T and NVIDIA model listings and
can preview/import public JSON links. See [the online browser guide](vision-pro-online-skills.md).
Upstream recipes and model cards remain reference material until adapted.

Use **Import JSON…** and choose a file in Files. The format is the same bounded
version-1 primitive format used by `sim/teleop/skill_program.py`, including
`sim/teleop/skills/regrasp_probe.json`. Unknown fields/actions are refused. There
is no executable Python, network fetch or model-generated code in an imported file.

```json
{
  "version": 1,
  "name": "Small left-hand lift",
  "steps": [
    {"op": "release", "side": "left", "ticks": 9},
    {"op": "move", "side": "left", "delta": [0, 0, 0.05], "ticks": 30},
    {"op": "wait", "ticks": 15}
  ]
}
```

Actions: `move`, `grip`, `release`, `wait`. Hand: `left` or `right`, omitted for
`wait`. A move's delta is in **MuJoCo world axes, metres, Z up**, relative to the
achieved wrist at that primitive's start. Wrist orientation stays at its initial
orientation. Walking and object-conditioned grasp selection are outside this DSL.

Limits: 64 KB file, 120-character name, 100 operations, 900 total program ticks,
25 cm maximum delta per move. Program ticks mean **30 Hz**, so 900 ticks is 30 s.
Native control runs at 50 Hz and interpolates over that duration. This is a
resampling of the recipe, not a claim of identical trajectories to the Python
simulator. Native worlds, robot policies and grip/contact models differ.

The native runner uses the existing IK, arm speed/acceleration limits, locomotion
network handover and MuJoCo contacts. It never assigns object positions or task
scores. Scripted playback is excluded from the human demonstration recorder.
Imported recipes are session-local; keep the source JSON in the research workflow
if it needs to be reused after restarting the app.

For an ASPIRE-style iteration: propose a bounded primitive sequence, evaluate it
in the offline simulator with separate development/validation/held-out resets,
then import promising candidates to inspect embodiment and reach in the headset.
Visual inspection supplements those evaluations; it does not replace them. See
[research experiments](nvidia-gear-experiments.md) and
[offline data tools](robot-data-tools.md).

## Capture improvements

AVPCapture now writes each native camera frame's eye, dimensions, rectification
mode and complete 3×3 intrinsics alongside its existing exposure timestamp and
4×4 extrinsics. Matrices are column-major; values come from ARKit's frame
parameters. A rectification label alone does not establish cross-eye geometry or
a room registration: measure reprojection and metric scale before fusion.

Each video has a final `cam_<eye>.video.json` report with accepted frames,
writer-dropped frames, dimensions, writer status and completion. The preflight
checker rejects incomplete/inconsistent reports and warns about dropped frames.
Older takes without reports stay explicitly unmeasured. Writer counts do not
measure all sensor/provider loss; inspect source timestamp gaps as well.

Native main-camera capture still requires Apple's enterprise licence, entitlement
and camera authorization. These changes do not enable camera access on an
unentitled headset. Capture calibration and stereo pairing need a real-device test.

A static Gaussian splat supplies appearance, not deformable bed-linen physics.
Use registered collision geometry and separate dynamic cloth/objects in the
offline simulator. The current headset splat renderer does not compose a dynamic
robot over the splat. Mesh-mode playback is the supported path in this change.

## Build and verification

With the native engine and generated assets available:

```bash
bash avp/native/checks/skill_playback.sh
ROBOT_WORLD_BUILD_OUT="$HOME/.cache/r1ai/avp_native/playback_preview" \
  bash avp/native/MacApp/build.sh open
avp/native/build.sh check
avp/app/build.sh check
```

The focused native check compiles the real app Core. It covers JSON validation,
30-to-50 Hz timing, relative goals, grip release, unreachable targets, joint speed
limits, and the background loop's paused stop, takeover, tracking loss and reset.
Its physics runs use G1 in the apartment and R1 AIR on the bare floor; those are
specific local assets, not coverage of every world/robot combination. Mac UI
checks cannot establish headset performance, real-room safety or hand tracking.

Local checkpoint (2026-11-11): both visionOS apps built and signed, their bundle
signatures verified, and the shared Mac app compiled;
seven focused capture-preflight tests passed. The native check passed its parser,
timing, grip-release, reach-stop and threaded cancellation checks for G1 and R1 AIR.
In one sequential run of the three recipes, G1 in the apartment completed them
with peak wrist errors of 2.6, 3.8 and 2.1 cm and no balance-assist time. On the
bare floor R1 AIR completed the lift (13.0 cm peak error), then stopped the tension
and wipe recipes for unreachable targets (24.3 and 26.3 cm peak error). These are
local diagnostic observations with specific assets and starting states, not
task-success or generalization benchmarks. The Mac interface was also exercised
through scene selection, play, progress, completion and pause; the progress display
explicitly disclaimed task success.

A fresh read-only OpenCode `google/gemini-4-carbon` review was attempted at this
checkpoint. The provider rejected its configured API key (`API_KEY_INVALID`), so
there is no fresh Gemini review of this patch. The earlier research consultation
does not constitute a code review. No headset was available to install or test
these builds during this checkpoint.

Install when the paired headset is available, unlocked and Robot World is closed:

```bash
avp/native/build.sh
TEAM=<your-team-id> avp/app/build.sh
```

Robot World's installer refuses to replace the running immersive app and does
not launch it. AVPCapture's installer launches its window. A successful build
does not mean either update has reached the headset.
