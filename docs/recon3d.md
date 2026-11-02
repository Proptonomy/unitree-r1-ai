# 3D map from the robot's keyframes

While the bridge records a session (viewer: Memory → Record, or `POST /api/memory/record {"on": true}`), it saves a
keyframe about once a second with its pose (`src/r1ai/memory.py`: the robot's odometry when it arrives, else dead reckoning). Two ways turn those into 3D, both
shown on **`http://127.0.0.1:8765/map3d`** (add `?token=...` when the bridge has a token, `&session=<name>` to open
an older session):

| | Live rough 3D (laptop) | Metric 3D (MapAnything on a GPU pod) |
| --- | --- | --- |
| Start | page button, `POST /api/recon/live {"on": true}`, or `uv run --extra depth python -m r1ai.recon.live <session> [--follow]` | page button (bridge started with `R1AI_ALLOW_RUNPOD=1`), or `uv run python scripts/recon_session.py <session>` |
| Model | Depth Anything V2 **Small**, metric indoor (`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`) | MapAnything, `facebook/map-anything-apache` |
| Licence | Apache-2.0 (the upstream `Depth-Anything-V2-Metric-Hypersim-Small` checkpoint is tagged Apache-2.0; the `-hf` copy carries no tag). Base/Large are CC-BY-NC and not used | Apache-2.0 (the default `facebook/map-anything` is CC-BY-NC; not used) |
| Poses | dead reckoning (drifts 10-30 %) | MapAnything's own, then aligned to dead reckoning (similarity) |
| Scale | from the floor: camera 1.05 m above it when upright, tilted and lowered with the body (below) | MapAnything's metric scale, rescaled to the map frame |
| Speed (measured) | ~85-100 ms per keyframe on an M1 Max (MPS): rectify 20, depth 40-60, points 20; model load 8-25 s | 3.5-7 min pod lifetime per run (pod start 0.5-4 min, install 2 min, model load 30 s, inference 3-5 s for 11-22 views) |
| Cost | free | $0.035-0.07 per run on an RTX A6000 or A40 ($0.59/h secure; community is cheaper when available) |
| Quality | rough: walls within ~10-20 % at 2-5 m in the simulator, smeared where dead reckoning and depth disagree | sharp geometry; alignment residual 9 cm / 6.1 deg on the real lobby walk; fails on the simulator's flat-shaded room |

Both write into the session folder (`~/.r1ai/sessions/<session>/`): `live/chunks/*.bin` + `live/status.json`, and
`recon/points.ply` (map frame, at most 1.5 M points) + `recon/cameras.json` + `recon/meta.json` (+ `recon/raw/` with
the pod's output, `recon/pod.log`, `recon/status.json`).

## The camera model (estimates, not a calibration)

- **R1 AIR head camera**: equidistant fisheye, r = f·θ, 146° across the full image width, principal point at the
  image centre: f = (W/2)/radians(73) = 502 px at 1280×720 (314 px at 800×450). Mounted 1.05 m above the floor,
  pitched 20° down (URDF `camera_joint`). With these constants, door frames and window mullions come out straight
  after rectification and the floor/wall line sits where 20° of pitch puts it.
- **Simulator**: the default `r1air` profile renders this same fisheye (1280×720), so its sessions use the fisheye
  model (live floor fit on an r1air walk: scale 0.43, 97 % inliers, like the real robot's 0.36-0.42). The old `ideal`
  profile is a level pinhole, 100° wide, principal point shifted up by f·tan(20°) (its shear pitch).
- Both are rectified to the same virtual camera: a centred pinhole, 518×336 px, 110° wide (f = 181.4 px), pitched
  20° down. 518×336 is one of MapAnything's own input sizes, so it neither crops nor rescales and the intrinsics we
  give it are exact. The fisheye rim beyond 110° (and the lens housing on the left edge) is dropped.

`session.json` in the session says which backend and simulator profile recorded it; without it, 16:10 frames are taken to be the pinhole simulator.

## Live layer, step by step (`src/r1ai/recon/live.py`)

1. Rectify (above). 2. Depth Anything V2 Small, metric indoor. Its metres assume a normal field of view, so on our
110° view it overestimates depth by about 2.6× (the measured floor scale is 0.36-0.42 on every real keyframe,
inliers 94-100 %). 3. Floor-anchored scale: every floor pixel's true depth follows from the camera height and pitch;
the median ratio over rays at least 30° below the horizontal that meet the floor within 4 m rescales the prediction
(upright, that is the lower 40 % of the image; YOLO26-depth gets a power law instead, below).
4. Drop flying pixels at depth jumps, points beyond 6 m and above 3 m; back-project; move into the map frame with the
keyframe's pose; keep only points in 5 cm voxels nobody filled before. 5. Append as a chunk; the page polls
`/api/recon/live/points?since=<last chunk>`.

It runs as its own process at `nice 10`, never in the bridge: with the worker busy on 220 keyframes the bridge's
`/api/state` latency stayed at median 2.1 ms, p95 3.1 ms (idle: 2.2 / 2.9 ms).

Measured in the simulator (exact poses there): the coloured pillars land 0.3 m (at ~2 m) to 0.9 m (at ~5 m) short of
their true position, the side walls at y = -2.87 / +2.95 m (true ±3). On the real lobby walk the window wall moves
1.1 m closer over a walk that dead reckoning calls 1.8 m and MapAnything 1.6 m, so successive frames smear.

## Metric layer (`scripts/recon_session.py`, `scripts/pod/`, `src/r1ai/recon/metric.py`, `align.py`)

1. Pick at most `--max-views` keyframes (default 200; capped by GPU memory with the team's limits: ~220 on 48 GB) and
   rectify them. 2. `runpod create` (RTX A6000 → A40 → RTX A5000; community first, secure if none), image
   `runpod/pytorch:1.1.0-cu1281-torch291-ubuntu2404` (the team's MapAnything setup), our public key in `PUBLIC_KEY`.
3. Install MapAnything (pinned torch 2.9.1 / numpy < 2) and run `mapanything_views.py` with our intrinsics; it checks
   that `depth_z` through K and `camera_poses` lands on `pts3d` (OpenCV cam-to-world; 0.6 % on the lobby run).
4. Download `raw.npz` + `points.ply`, **remove the pod** (always, also on failure or SIGTERM; `--keep-pod` and
   `--pod <id>` for iterating), then align and write `recon/`.

**Alignment**: Umeyama on the camera centres alone is degenerate for straight walks and turns on the spot (the roll
about the walking line is free, so the floor tilts). Each camera adds two more points, 0.5 m along its optical axis
and along its up axis, and the similarity is fitted to all of them (`align.align_cameras`; tests cover the collinear
case). A walk with no translation keeps MapAnything's metric scale. `--no-scale` keeps it always; `--align-only`
redoes the alignment from `recon/raw/` without a pod. In `meta.json`, `alignment.scale` > 1 means dead reckoning
walked further than MapAnything saw.

Runs so far:

| session | views | pod | setup | inference | pod lifetime | cost | alignment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| autowalk 2026-10-24 17:18 (real lobby, 800×450 frames) | 11 | A6000 secure | 106 s | 2.7 s | 277 s | $0.045 | 10/11 cameras: scale 1.16, 9 cm, 6.1° |
| same autowalk, started from the bridge (`POST /api/recon/run`); no A6000 free, fell back to an A40 | 11 | A40 secure | 115 s | 51 s incl. model load | 402 s | $0.066 | same result: 10/11, scale 1.16, 9 cm, 6.1° |
| simulator walk 2026-10-24 18:40 (exact poses) | 22 | A6000 secure | 126 s | 5.2 s | 217 s | $0.035 | 22/22: scale 0.79, 65 cm, 18° — MapAnything fails on the flat-shaded raycast room |

## RunPod: how runs are managed (decided 2026-10-25)

- **Manual only.** A pod is rented only when someone asks for a metric model of a session: from the terminal
  (`uv run python scripts/recon_session.py ~/.r1ai/sessions/<session>`) or with "Run on RunPod" on `/map3d`. The page
  button only works when the bridge was started with `R1AI_ALLOW_RUNPOD=1`; otherwise it is refused, so a click can't
  spend money. Nothing runs per keyframe or on a timer: the live laptop layer covers "while walking", and one run
  after a walk worth keeping is enough.
- **One pod per run, created and removed by the script**, also when the run fails or is stopped. `--keep-pod` and
  `--pod <id>` are only for iterating by hand; a kept pod is yours to remove (`runpod rm <id> --yes`). Check
  `runpod list` is empty afterwards.
- **Key and balance:** `~/bin/runpod` on the team's RunPod account (see the team `runpod` skill). The build of this
  feature spent $0.19 on 4 pods (balance $24.22 → $24.03, 2026-10-24).
- **Cost per run:** $0.035-0.07 and 3.5-7 minutes of pod time. Most of it is waiting for the pod (0.5-4 min) and
  installing MapAnything (~2 min); MapAnything itself takes under a minute.
- **Not now: a ready-made Docker image** with MapAnything and its weights preinstalled. It would cut a run to about
  1-2 minutes and roughly halve the cost, but it needs a container registry, which isn't decided (asked Mathias). It
  would be built from `scripts/pod/setup_mapanything.sh`; `recon_session.py` would then take the image name and skip
  the install step.
- **Untested paths:** `--keep-pod` / `--pod` reuse, community cloud and the A5000 fallback (the A6000 → A40 fallback
  has run), cleanup when the script is killed mid-run, and sessions with more than 200 keyframes (thinned evenly).

## Endpoints

`GET /map3d`, `GET /api/recon/sessions`, `GET /api/recon/session?name=`, `GET /api/recon/frame?name=&file=`,
`GET /api/recon/points.ply?name=`, `GET /api/recon/live/points?name=&since=`, `POST /api/recon/live {name?, on, model?}`,
`POST /api/recon/run {name}` (403 unless `R1AI_ALLOW_RUNPOD=1`: it rents a GPU), `GET /api/recon/run?name=`.

## Test data

`scripts/session_from_autowalk.py autowalk-runs/<stamp> ~/.r1ai/sessions/autowalk-<stamp>` turns an autowalk run into a
session (each `stepNN.jpg` is taken before step NN's move).

## Body tilt, frame timing and the gravity check (2026-11-02)

Lessons from the walkthrough-video 3D work in Codex ("Cleaner video 3d model", 2026-10-31 to 11-02), where depth was
never the problem and wrong camera poses bent every whole-video map:

- **Each keyframe has its own tilt and height.** `poses.jsonl` lines carry the IMU's `roll` and `pitch` and the
  odometry's body height `z` when the robot reports them (`memory.py`). The live layer, the `/map3d` frustums and the
  MapAnything alignment place the camera with `geometry.keyframe_c2w`: the upright 1.05 m / 20° camera, tilted by how far
  the frame's roll and pitch differ from the session's upright frames (`keyframe_tilt`: the medians of its highest
  frames), lowered by the body-height difference, turning about the pelvis 0.32 m below the camera. The floor is found
  by gravity (rays 30° or more below the horizontal), not by "the bottom of the image". A crouch to 0.55 m with a 0.4 rad
  lean, placed as if upright, gets its floor scale 50 % wrong while the inlier check still reads 0.93
  (`tests/test_recon_live.py`). Frames without those fields are upright, as before; implausible values (tilt beyond
  0.5 / 0.9 rad, height beyond -0.45 / +0.10 m) are ignored, and so are tilts under 0.05 rad and height changes under
  3 cm: the gait bobs the body about 1° and over Wi-Fi the IMU reading can be a second old, so those are as likely noise
  as truth (a crouch or a lean is well above them). Odometry's own IMU block (~17 Hz) is preferred to lowstate's
  (~1 Hz) when it arrives. The upright reference is settled from a session's first 10 keyframes in the live layer and
  from all of them for the frustums and the MapAnything alignment: **start a recording standing.** Bending or leaning
  on the spot is now a new view (`moved_enough`). The floor region also changed for the obstacle path, which shares
  `floor_scale`: upright, the 30° rule and the old lower-40 % rule agree on 92 % of pixels (they differ at the image
  edges); the obstacle tests pass unchanged.
- **The pose of the frame, not of the save.** Keyframes record `frame_age_s` (how long ago the video frame arrived)
  and the pose interpolated at that moment from the last 3 s of ticks; before, a frame 0.3 s old at 0.4 m/s was placed
  12 cm ahead of where it was seen. Network latency before the frame arrived is still not counted.
- **The gravity check.** Every fused frame's floor plane (a trimmed fit, rms under 3 cm, else skipped) is compared with
  the down its pose says; `live/status.json` `gravity` has the median, 90th percentile, where new stretches start
  (`jumps`) and the series, and `/map3d` shows it under the live controls with a sparkline. Gates from the Codex work:
  median under 3°, p90 under 6°. Small everywhere: poses and depth agree. Small in stretches with jumps between them:
  the map is bent there, however clean it looks.
- **End to end in the simulator** (a spare sim bridge recording a short walk): keyframes carry roll and pitch (within
  ±0.023 rad, so upright), the live layer reads its reference from them; the simulator's odometry has no body height
  and its camera no frame age, so those two are only exercised by the tests until the robot.
- **What it found at once:** on a 288-keyframe simulator walk (exact, upright poses) YOLO26n-depth's floors tilt 10.3°
  median / 19.3° p90 off gravity, and only 16 of 85 fused frames give a clean floor plane; MoGe-2 passes (2.7° / 5.9°,
  43 frames). YOLO's raw depth isn't proportional to depth there, so the live layer now fits it with a power law on
  the floor (`floor_scale(power=True)`, exponent kept in 0.7-1.4): 2.1° / 7.2° on the same walk (fitted exponent 0.72).
  On the real LiDAR frame the exponent comes out 1.05 and the obstacle error within 3 m goes 15.5 -> 14.7 cm, so it
  costs nothing where YOLO is straight. The obstacle path (`obstacle.py`) keeps its single scale.

- **MapAnything runs on this Mac** (from the same work, not tried here yet): about 19 s for 23 views given poses on MPS,
  93-99 s at 518 px after removing duplicate weight copies to fit memory. That could replace the pod for short sessions.
  With our unscaled poses it needs `is_metric_scale=False`, and intrinsics given to it guide rather than bind (8-10 px
  off at low resolution), so keep the depth-vs-camera check of `scripts/pod/mapanything_views.py`.

Not taken from that work: SuperPoint/LightGlue/COLMAP over whole videos (offline, and it still failed there), photo
and hand-marked landmark tricks (the robot has odometry), its hand-drawn floor plans.

## Not done yet

- SAM 3 labels on the keyframes (the team's vocabulary approach) → landmarks in 3D.
- The ready-made pod image (above), once a registry is chosen.
- The page loads three.js from cdnjs/jsDelivr, so it needs internet on the laptop.
- The live layer doesn't correct poses (no ICP against the cloud). If it ever does, the Codex work's rules apply:
  several reference frames must agree on a match (accepted frames went 2 -> 10 there), mask doors and people, and keep
  window reflections (below the fitted floor) out of the floor.
- The fisheye constants are not calibrated: in the Codex work a wrong focal length (793 vs ~470 px) bent whole maps.
  One GeoCalib run on a few keyframes (it runs on the Mac's GPU) would check our 502 px.
- The pelvis-to-camera lever (0.32 m) and the IMU's sign conventions are from the URDF and Unitree's docs, not measured
  on our robot: lean it forward once on robot day and check that /map3d's floor stays flat.
- The 3D view (`web/src/lib/world3d.ts`) does not recover from a lost WebGL context (the Codex work's page blanked
  that way).

See docs/depth-models.md for the 2026-10-30 benchmark of single-camera depth models (MoGe-2 ViT-S recommended; RK3588 NPU build).
