# Splat worlds: a real place as a Gaussian splat, with the robot in it

Status, 2026-11-09: one world, the Framdrift office (`office_3f`), trained from Njål's iPhone LiDAR scan. A real trained splat, not photoreal. It has run offscreen on a Mac only, never on a headset.
What it's like: where the phone looked from, it reads as the room; away from the phone's route (close to walls, among chairs and desks, at the ceiling) it smears, because the trainer is held to the
photos only. The scan pipeline's `train.py` (Proptonomy repo, branch `scan-app/build`, `pipeline/splat/`) has LiDAR depth supervision and is the next step, but needs a CUDA Linux GPU.

Nothing here goes in git but the code: no splats, photos or generated worlds. The photos have people in them, so a splat can too: keep it on the team's own machines.

## Recipe

The source is a scan folder with `keyframes/{images,cameras,depth,confidence}/` and `robot/{points.ply,transform.json}`, the Proptonomy Scan layout (Drive: Proptonomy/Engineering/Robot scans).

    PY=sim/household/.venv/bin/python; export PYTHONPATH=avp/splats
    $PY avp/splats/prep_scan.py SCAN CHECK --check 3             # the LiDAR through three cameras over their photos: look at it first
    $PY avp/splats/prep_scan.py SCAN DATA --width 1280           # photos, cameras, and the LiDAR as the first Gaussians, in the scan's map frame
    swiftc -O avp/splats/tools/person_masks.swift -o masks && ./masks DATA/images DATA/masks     # people don't train into ghosts
    brush_app DATA --total-steps 45000 --sh-degree 0 --max-splats 2200000 --growth-stop-iter 25000 --eval-every 5000 --eval-save-to-disk --export-every 5000 --export-path OUT
    $PY avp/splats/eval_scores.py DATA OUT/eval_45000            # against the held-out photos, people left out
    $PY avp/splats/carve.py OUT/export_45000.ply carved.ply --scan SCAN --tips     # what hangs in air the LiDAR saw through
    $PY avp/splats/finish_splat.py carved.ply finished.ply --scan SCAN --cap 1000000     # floor bent onto z = 0, capped
    SplatConverter finished.ply -o WORLD/splat.spz               # MetalSplatter's own tool

SH degree 0: the renderer can't afford view-dependent colour on the headset, so it's trained without. Brush v0.3.0's release binary (Apache-2.0) runs headless over ssh on a Mac or Windows; about 6-9 steps/s
on an M1 Max at this size, so 45,000 steps take about 2 h 15 min.

Alignment: the set is in the scan's map frame (metres, z up), which `tools/scan_scene/build_scene.py` and the world built from it share, so no fit is needed. ARKit's floor drifts up to 14 cm across this scan and the
simulator's is flat, so `finish_splat.py` bends the splat's z by `build_scene.py`'s own floor map and prints the floor's height against z = 0. `overlay.py` draws the colliders over the splat from above and at eye height.

## Rendering

`SplatWorld/` is a Swift package. `SplatWorldCore.SplatSpace` is the visionOS content (Compositor Services, MetalSplatter), `WorldRenderer` the drawing shared with the Mac check:

    cd avp/splats/SplatWorld && swift build -c release --product splatworld-check      # needs Xcode's Metal Toolchain: xcodebuild -downloadComponent MetalToolchain
    splatworld-check render WORLD/splat.spz views.json OUT --robot G1Assets/robots/g1 --poses robot_poses.bin
    splatworld-check bench  WORLD/splat.spz walk.json --robot ... --poses ...          # stereo frame times, one frame in flight
    splatworld-check fade   WORLD/splat.spz views.json --robot ... --poses ...         # the safety fade, read back from the frame
    PYTHONPATH=avp/splats sim/household/.venv/bin/python avp/splats/make_views.py SCAN VIEWS --world WORLD/world.json    # views.json, walk.json, robot_poses.bin

Why not RealityKit: a sorted splat needs its own shaders, and a CompositorLayer and a RealityView can't share an immersive space. So the robot's meshes are drawn in the same Metal pass (`RobotPass`), after the splats and
against their depth, taken 0.35 m nearer the eye so that thin fog in front of the robot doesn't hide it. The world's opacity (`FadePass`, `FreshOpacity`) is the safety path's: at 0, on a stale value, without a head pose, or on
any failure, the frame is exactly (0, 0, 0, 0) and the real room shows in full.

Speed is mostly fill, not splat count: see the numbers in the commit log. The Mac is only a stand-in. It has twice the headset's GPU cores, and the headset's speed has not been measured.
