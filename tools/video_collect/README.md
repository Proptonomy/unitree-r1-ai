# video_collect: YouTube video of hands at work -> tracked two-hand human-motion dataset

One command from a video URL to contact sheets for labelling and a LeRobot-style dataset with both hands' wrist pose
and finger joints:

```bash
.venv/bin/python tools/video_collect/collect.py "https://www.youtube.com/watch?v=<id>" \
    [--segments 4.4-9.4:pillowcase_off,321.6-342.8:pillowcase_on] \
    [--bed "x,y;x,y;x,y;x,y" --bed-length 2.0] [--res 480] [--remote gpu4070]
```

| Step | What | Where |
|---|---|---|
| download | yt-dlp, at most `--res` lines (480 default; 720 when hands are small in the frame) | `~/projects/bedmaking-videos/<id>/video/` |
| track | `track_hands.py` on the RTX 4070 PC over ssh (`--remote ""` runs it here instead, which needs the same torch + WiLoR-mini + ultralytics environment): YOLOv8m-pose body + WiLoR hands (YOLO hand detector at 1280 px plus boxes around pose wrists), 21 3D keypoints, MANO wrist rotation and finger joints per hand, background-difference score per hand | `<id>/out/<id>.<res>.hands.npz` |
| features | wrist position in metres (depth from the hand's size and the focal), keypoint wrist frame, 15 finger flexions, thumb-index aperture, grip label (pinch / fist / open / curled); drops false hands on static cloth, oversized pose-box hands, duplicates, and hands out of reach of the bed | in memory |
| segments | hand activity (a hand moving > 0.15 m/s or both within 0.35 m), or `--segments t0-t1:label` | `<id>/segments.json` |
| sheets | per segment, frames with skeletons, cropped to the person | `<id>/sheets/` |
| export | LeRobot v2.1 layout, 10 Hz, one episode per segment, "human motion, not robot data" in every task and in `meta/info.json` | `<id>/lerobot/` |

Videos and frames never go in the repo: copy only derived numbers and small images in (YouTube's standard licence).

## Bed frame

`--bed` takes the four mattress-top corners in pixels of the tracked video, in the order head-near, head-far, foot-far,
foot-near as seen from the camera. One view of a rectangle fixes the focal length (the two side directions must be
perpendicular); `--bed-length` sets the scale. Positions then come out in a bed frame: origin at the head-near corner,
x head to foot, z up, y = z x x across the bed. Without `--bed` they stay in the camera frame with an assumed 55 deg
horizontal field of view.

Hand depth comes from the hand's own size (WiLoR's metric keypoints against their 2D projection), so it is good to
about 10-15 % and worst along the camera's line of sight; image-plane directions are much better.

## The GPU PC

`ssh gpu4070` (Windows, PowerShell). The venv is `C:/r1ai/collect/.venv`, made by `setup_remote.ps1`: Python 3.12,
torch 2.5 + CUDA 12.4, WiLoR-mini (weights from Hugging Face on first use), ultralytics 8.1 with YOLOv8m-pose. Two
install traps: chumpy needs `--no-build-isolation`, and WiLoR-mini replaces the CUDA torch with a CPU one, so torch is
reinstalled from the CUDA index last. Run the tracker with the ssh session held open (a background Bash on the Mac):
Windows OpenSSH kills a session's processes when it closes; the tracker checkpoints every 600 samples.

Speed on the RTX 4070 at 720p: see `docs/pillowcase-hands.md` (tracking throughput and detection rates).
