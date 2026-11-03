# Household simulation (MuJoCo, Unitree's G1 and R1)

A humanoid in a small apartment doing housework in MuJoCo: stripping a bed (cloth), wiping a kitchen counter.
Plan, results and limits: [docs/household-sim.md](../../docs/household-sim.md).

```bash
scripts/household.sh setup      # once: models + Unitree's policies into ~/.cache/r1ai/household, the venv
scripts/household.sh            # the web app at http://127.0.0.1:8790: pick task, robot, settings; Run; watch in 3D
scripts/household.sh drive      # drive the G1 yourself in a MuJoCo window (arrow keys)
```

How it fits together: the browser (`web/index.html`, three.js) talks only to the backend (`server.py`). The backend
starts each run as a worker process (`worker.py`, settings as JSON) and relays what it prints: the scene once, then
frames of body poses and cloth vertices, events and a summary (`stream.py`). Every run is kept as those lines in
`out/runs/<id>.jsonl`, so the browser replays it at any speed; no video is recorded. A worker on another machine
(cloud compute) can post the same lines to `/api/runs/<id>/ingest`, so moving the simulation changes where workers
start, not the web app. The task scripts also run on their own (`.venv/bin/python strip_bed.py --robot r1`, add
`--video out/x.mp4` for an mp4).

| File | What |
|---|---|
| `apartment.py` | the scene: bedroom with a double bed and a cloth sheet, doorway, kitchen counter with sink, sponge, crumbs, floor dirt |
| `g1.py` | Unitree G1 (29 joints, three-finger hands) with Unitree's `unitree_rl_lab` velocity policy, run as Unitree's C++ deploy code runs it |
| `manip.py` | arm IK, the cloth pinch, tool grip (weld) |
| `sim.py` | the harness: walk to a point, reach (closed loop), grab, fall detection, event log, the stream |
| `r1.py` | Unitree R1 EDU with the G1's hands, Unitree's 811 / 816 firmware nets ported from the browser sim |
| `stream.py`, `worker.py`, `server.py`, `web/index.html` | the web app: worker protocol, worker, backend, 3D frontend |
| `drive.py` | drive the G1 with the keyboard in a MuJoCo window |
| `strip_bed.py`, `wipe_counter.py` | the tasks; each prints events and a JSON summary with measured outcomes |
| `sensors.py`, `autonav.py` | the robot's own head camera (RGB + depth) and 360-degree lidar from its pose; `autonav` walks every room on them (lidar occupancy grid, A*) |

Nothing from Unitree or DeepMind is committed: `fetch.sh` downloads it. `out/` and `.venv/` are gitignored.
