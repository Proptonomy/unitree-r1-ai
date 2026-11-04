# Human demonstrations: hand and body poses (no video)

A person putting a pillowcase on and taking it off, recorded with `tools/demo_recorder` from two cameras and exported
with `tools/demo_recorder/export_dataset.py`. As far as docs/household-datasets.md found, no published dataset shows
a pillow going into its case. Findings: docs/human-demos.md. The videos stay on the recording Mac.

| Take | Episodes | Cameras | Objects |
|---|---|---|---|
| `20261104-004436-case_on` | 01 off, 02 on, 03 off, 04 on, 05 off, 06 on (7-35 s each, all succeeded) | `mac` (side view across the bed, 1920×1080), `cam-j07` (iPhone at the chest looking down: the robot's view, 1080×1920 portrait) | stiff foam pillow, cotton plaid case |

## Files

```
<take>/take.json                    task, start/stop (server ms), the episode list with their times
<take>/cameras.json                 per camera: role, resolution, frame rate, codec, recording start/stop (server ms), clock offset
<take>/episodes/<nn>-<task>/
  episode.json                      times (ref camera's video seconds and server ms), outcome, per camera its video's start
                                    offset and hand coverage of both trackers
  labels_vlm.json                   (put-ons) phases, and per hand at keyframes: state (visible / partly_inside_case /
                                    inside_case / out_of_frame), image position (x, y in 0..1, about +-0.1) and what it grips
  <cam>.pose.jsonl.gz               MediaPipe live, ~15 Hz: t (server ms), t_ep (s), hands [{side, score, lm 21x[x,y,z]
                                    normalised image, world 21x[x,y,z] m}], body {lm 33x[x,y,z,visibility], world}
  <cam>.wilor.npz                   WiLoR + YOLOv8-pose, every frame (30 Hz): t (video s), t_ep, pose (17,3) COCO px+conf,
                                    per hand [left, right]: src (0 none, 1 detector, 2 box from the pose wrist), conf, fg,
                                    box, kp2d (21,2) px, kp3d (21,3) m, cam_t, glob (MANO orient), hpose (15,3), betas (10);
                                    size = the tracked video's W, H (the phone's was scaled to 720×1280), focal_wilor
```

All times convert to one clock (the recorder server's): server ms = the camera's `rec_start_ms` + 1000 × its video
time, so the two cameras line up frame by frame. MediaPipe's `side` is named as in a mirror (from a camera facing the
person, "Left" is their right hand); WiLoR's index 0 is the person's left hand. When the hand is inside the case the
trackers mostly lose it: there the labels are the record (docs/human-demos.md compares them).
