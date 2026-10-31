# Vision models we might use: the Ultralytics task family (noted 2026-10-31)

Ultralytics (https://docs.ultralytics.com/tasks) ships one model family, YOLO26, for seven camera tasks, in five sizes each
(n, s, m, l, x). We already depend on it: `ultralytics` is in the `depth` extra for YOLO26n-depth, the live 3D default
(docs/depth-models.md). So any of the tasks below is one `YOLO("<file>")` away, with the same Python API, the same export
path (ONNX, CoreML, RKNN for the robot's RK3588 NPU, and more), and the same AGPL-3.0 licence (fine here: the robot isn't
commercial). **None of these is benchmarked in this repo yet**; the numbers are Ultralytics' own.

| task | output | weights | where it could fit here |
| --- | --- | --- | --- |
| [Detection](https://docs.ultralytics.com/tasks/detect) | boxes + class (COCO's 80) | `yolo26{n,s,m,l,x}.pt` | the viewer's Objects overlay and Follow use MediaPipe EfficientDet-Lite in the browser (`static/vision-overlay.js`); a laptop- or NPU-side detector would give the pilot and the memory map boxes without a browser tab open |
| [Instance segmentation](https://docs.ultralytics.com/tasks/segment) | a mask per object | `yolo26*-seg.pt` | object outlines for the memory map and obstacle footprints (a mask's floor contact gives its distance from the floor plane, like the stixels in `obstacle.py`) |
| [Semantic segmentation](https://docs.ultralytics.com/tasks/semantic) | a class per pixel (evaluated on Cityscapes) | `yolo26*-sem.pt` | floor vs wall vs obstacle per pixel: cleaner floor fits for the depth scaling and straighter floor-plan walls; needs an indoor-trained checkpoint, which Cityscapes (streets) is not |
| [Pose](https://docs.ultralytics.com/tasks/pose) | 2D body keypoints per person (COCO) | `yolo26*-pose.pt` | people's posture for Follow and the wave-back trigger; not a drop-in for `mimic/poses.py`, which uses MediaPipe's 3D world landmarks |
| [OBB](https://docs.ultralytics.com/tasks/obb) | rotated boxes | `yolo26*-obb.pt` | aerial/document use; little use on a walking robot |
| [Classification](https://docs.ultralytics.com/tasks/classify) | one label per image | `yolo26*-cls.pt` | coarse scene labels (corridor, room, door) for the pilot, if ever needed |
| [Depth](https://docs.ultralytics.com/tasks/depth) | metric depth per pixel | `yolo26*-depth.pt` | **in use**: YOLO26n-depth 512 is the live 3D default |

Also from Ultralytics: **YOLOE-26**, open-vocabulary detection and segmentation from a text prompt, an example image or no
prompt (https://docs.ultralytics.com/models/yolo26/). That matches "walk to the red chair": the pilot could prompt the
detector with the goal's words instead of relying on COCO's 80 classes or a VLM round trip.

Published speed for detection (COCO, 640 px): YOLO26n 40.9 mAP, 39 ms CPU ONNX, 2.4 M parameters; YOLO26s 48.6 mAP, 87 ms,
9.5 M. To try one, reuse `tools/depth_bench/new_models.py`'s pattern (fresh process per model, median of 20 after warm-up)
and `export_new.py` + `rknn/convert_any.py` for the NPU check; YOLO26n-depth's head built cleanly for the RK3588, and the
other heads share its backbone.
