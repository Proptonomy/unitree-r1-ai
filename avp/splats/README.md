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

Off-path smear, tried 2026-11-09 on the M1 (Brush 0.3.0 has no depth loss, so only its own regularisers; same set and schedule as runB): scale and opacity loss 30x the default (regA) collapsed,
held-out 18.2 dB at 10k steps against runB's 23.1; 10x (regB) held 22.9 dB at 10k, but `shape_stats.py` shows what it did: fewer sharp needles, more faint veils (18 % of coverage against runA's 3 %),
and from off the route it reads softer, not cleaner (`_previews/splat_worlds/framdrift/`). Stopped at 10k. Judged again with the renderer after bf58047 (the stale sort): the same. What would help is LiDAR depth in the loss (the scan pipeline's `train.py`, CUDA) or Brush with a
depth term added.

## Public scenes

Worlds from public captures, for rooms we haven't scanned. Only data whose licence allows a company to use it; the raw files stay in `~/.cache/r1ai/avp_worlds/_src/` and out of git, and
each world.json says where it came from in `source` (FORMAT.md). Picked, 2026-11-09:

| world | scene | licence | commercial | what it is |
|---|---|---|---|---|
| `eyeful_playroom` | Eyeful Tower `playroom_small` | MIT (Meta, relicensed 2026-03-11) | yes | a small white room, stools and poufs, about 2.7 x 3 m |
| `eyeful_lounge` | Eyeful Tower `lounge_room` | MIT | yes | sofa, coffee table, TV wall, about 4 x 3 m |

Eyeful Tower (github.com/facebookresearch/EyefulTower) is metric (y up, floor at y = 0), has an undistorted COLMAP export and a textured photogrammetry mesh in the same frame: the mesh gives the colliders, the
photos the splat, and nothing needs fitting. Looked at and not used: InteriorGS (1,000 rooms with floor plans, but non-commercial research only, gated, no redistribution, the employer bound by it);
SceneSplat-7K's Replica/ScanNet/ScanNet++/Matterport/ARKitScenes parts (non-commercial); its Hypersim splats (CC BY-SA 3.0, commercial with share-alike, no mesh, scale to check: a candidate);
Mip-NeRF 360's indoor scenes (CC BY 4.0 only by Google's SMERF page, not metric, no mesh). A non-commercial scene may only be built for internal research and its world.json must say so.

    PY=sim/household/.venv/bin/python; export PYTHONPATH=avp/splats
    S3=https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/EyefulTower/<scene>/     # fetch colmap/sparse, colmap/images_4, splits.json, mesh.obj, mesh.jpg (no account)
    $PY avp/splats/prep_eyeful.py SRC SET --images images_4       # Brush set and robot/ points in MuJoCo's frame, mesh-surface init
    $PY avp/splats/check_cameras.py SET check.jpg                 # the mesh through three training cameras over their photos: look first
    brush_app SET --total-steps 30000 --sh-degree 0 --max-splats 1200000 --growth-stop-iter 18000 --eval-every 5000 --eval-save-to-disk --export-every 5000 --export-path SET/out
    $PY avp/splats/eval_scores.py SET SET/out/eval_30000          # the held-out photos are splits.json's test camera
    $PY avp/splats/finish_splat.py SET/out/export_30000.ply fin.ply --scan SET --flat-floor --crop 0.3 --cap 600000
    SplatConverter fin.ply -o fin.spz -f spz                      # MetalSplatter's tool: swift build -c release --product SplatConverter in its checkout
    R1AI_G1_POLICY=groot $PY avp/splats/public_world.py eyeful_playroom SET --splat fin.spz --trained "..."
    $PY avp/splats/make_views.py SET VIEWS --set --world WORLD/world.json --assets WORLD/physics --ahead 0.9 --cam-dist 1.25

`public_world.py` builds through `avp/worlds/office.py`, as the Framdrift office: `tools/scan_scene/build_scene.py` reads the mesh's points for the walls, and the furniture is the mesh's own 10 cm
height map as boxes from the floor to each cell's top (a sofa's seat and back, a table solid to the floor), only inside the walls. A scene whose capture never saw one of its walls gets a `room` rectangle in
`PUBLIC_SCENES`, or the outline closes through the room. `overlay_top.py` draws every collider over the splat from above. Chores: laundry_to_basket in both (since 0fce134 a chore's
furniture may take a fixed amount of floor), passed by `check_chores.py`; no counter, bed or dining table, so nothing else. The splat check doesn't draw a chore's props, only its colliders' wires. A mesh's floor is flat, so `--flat-floor` (no bend); `--crop` drops what the trainer put outside the room. Don't prune with `--min-opacity`/`--max-sigma` here: white walls are made of large faint
splats, and taking them out opens holes.

Frame cost, 2026-11-09, on this Mac (M5 Pro) while other agents' simulations kept its load average at 40-70, so only the comparison holds: best median GPU ms per stereo frame over three rounds,
interleaved: office_3f (the 1.5 M splat it shipped then; since 19:00 it's run F, 993 k) 20.2, playroom 600 k 20.5, playroom 300 k 18.4, lounge 600 k 17.5. Halving the splats saves about 10 %: these rooms are small and close, every pixel is covered many times over,
so it's fill. The worlds ship at 600 k; neither fits the headset's 11.1 ms at about half this GPU without foveation or a lower resolution.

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
