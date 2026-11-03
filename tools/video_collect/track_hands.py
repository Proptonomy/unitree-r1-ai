"""Per-frame body pose and two 3D hands (21 keypoints, MANO wrist rotation and finger joints) from a video.

    python track_hands.py VIDEO OUT.npz [--segments 4-16,318-372] [--stride 1] [--hand-conf 0.2] [--det-size 1280]
        [--device cuda]

Runs where the GPU is (the collector copies it to the RTX 4070 PC and runs it there; see README.md). Needs torch,
opencv, ultralytics and WiLoR-mini (https://github.com/warmshao/WiLoR-mini, weights download from Hugging Face on
first use).

Per sample:
- body: YOLOv8m-pose, COCO-17 keypoints (x, y px, confidence) of the most confident person. It copes with a body cut
  by the frame edge or a head out of view, where MediaPipe Pose loses the person (43 % found on this kind of video).
- hands: WiLoR (ViT regressor to MANO) on the union of two kinds of hand boxes: its own YOLO hand detector over the
  full frame at 1280 px (boxes kept inside the person's reach, one per hand after a label-blind NMS), and a box around
  each pose wrist (extended along the forearm) that the detector missed, so a hand in cloth or motion blur still gets
  a regression when the arm is visible. Each hand also gets `fg`, the share of its box that differs from the static
  camera's +-10 s background: false hands on cloth folds or bed corners have fg near 0. Index 0 = the person's left hand, 1 = right
  (the detector's anatomical label; pose boxes take the side of their wrist; two boxes with the same label go to the
  nearer pose wrist).
  Stored: source (0 none, 1 detector, 2 pose box), box, 21 keypoints in 2D (px) and 3D (metres, camera axes, MANO
  origin; add cam_t for the camera-frame position), cam_t under WiLoR's assumed focal (`focal_wilor`), MANO
  global_orient and hand_pose (axis-angle, 1 + 15 joints) and betas.
Results are checkpointed every 600 samples, so a dropped ssh link loses at most that much.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import torch

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10


def parse_segments(s: str | None) -> list[tuple[float, float]]:
    if not s:
        return [(0.0, 1e9)]
    out = []
    for part in s.split(","):
        a, b = part.split("-")
        out.append((float(a), float(b)))
    return out


def pose_box(kp: np.ndarray, side: int, img_h: int) -> np.ndarray | None:
    """Hand box from the elbow -> wrist line, or None unless both are seen."""
    el, wr = (L_EL, L_WR) if side == 0 else (R_EL, R_WR)
    if kp[wr, 2] < 0.5 or kp[el, 2] < 0.5:
        return None
    w = kp[wr, :2]
    fore = w - kp[el, :2]
    L = float(np.clip(np.linalg.norm(fore), 30.0, 0.2 * img_h))  # a wild elbow must not make a 300 px "hand"
    fore = fore / max(np.linalg.norm(fore), 1e-6) * L
    c = w + 0.35 * fore
    h = 0.45 * L
    return np.array([c[0] - h, c[1] - h, c[0] + h, c[1] + h], np.float32)


def nms_any_label(boxes: list, iou_max: float = 0.4) -> list:
    """The detector can box one hand twice, once as left and once as right: keep the more confident box."""
    keep: list = []
    for b in sorted(boxes, key=lambda x: -x[2]):
        ok = True
        for k in keep:
            x0, y0 = np.maximum(b[0][:2], k[0][:2])
            x1, y1 = np.minimum(b[0][2:], k[0][2:])
            inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
            if inter / (area(b[0]) + area(k[0]) - inter + 1e-6) > iou_max:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


class Background:
    """Static-camera background: per-pixel median of grey frames, 1 per second within +-10 s, at quarter size.

    fg(box) = share of the box's pixels > 25 grey levels off that median. A real hand moves within 10 s, a cloth fold
    or bed corner the detector mistakes for a hand does not (fg near 0), so the analysis can drop those.
    """

    def __init__(self, path: str, fps: float, n_frames: int) -> None:
        cap = cv2.VideoCapture(path)
        self.samples: dict[int, np.ndarray] = {}
        step = int(round(fps))
        for i in range(n_frames):
            if not cap.grab():
                break
            if i % step == 0:
                ok, bgr = cap.retrieve()
                if ok:
                    self.samples[i // step] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25)
        cap.release()
        self.cache: dict[int, np.ndarray] = {}

    def fg(self, gray_q: np.ndarray, t: float, box: np.ndarray) -> float:
        s = int(t)
        if s not in self.cache:
            ks = [k for k in range(s - 10, s + 11) if k in self.samples]
            self.cache = {s: np.median(np.stack([self.samples[k] for k in ks]), axis=0).astype(np.int16)}
        x0, y0, x1, y1 = (np.clip(box, 0, None) * 0.25).astype(int)
        d = np.abs(gray_q[y0:y1 + 1, x0:x1 + 1].astype(np.int16) - self.cache[s][y0:y1 + 1, x0:x1 + 1])
        return float(np.mean(d > 25)) if d.size else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--segments", default=None, help="t0-t1,... seconds; default the whole video")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--hand-conf", type=float, default=0.2)
    ap.add_argument("--det-size", type=int, default=1280, help="hand detector input size (its default 640 halves a"
                    " 720p frame and loses most hands; 1920 adds false hands on cloth folds)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from ultralytics import YOLO
    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline

    dev = torch.device(a.device)
    pipe = WiLorHandPose3dEstimationPipeline(device=dev, dtype=torch.float16 if a.device == "cuda" else torch.float32,
                                             verbose=False)
    pose = YOLO("yolov8m-pose.pt")
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    segs = parse_segments(a.segments)
    focal_wilor = pipe.FOCAL_LENGTH / pipe.IMAGE_SIZE * max(W, H)

    t_bg = time.time()
    bg = Background(a.video, fps, n_frames)
    print(f"background model {time.time() - t_bg:.0f}s", flush=True)
    rec: dict[str, list] = {k: [] for k in ("t", "frame", "pose", "src", "conf", "fg", "box", "kp2d", "kp3d", "cam_t",
                                             "glob",
                                             "hpose", "betas")}

    def save(final: bool) -> None:
        arr = {k: np.asarray(v) for k, v in rec.items()}
        np.savez_compressed(a.out, **arr, fps=fps, size=np.array([W, H]), stride=a.stride, focal_wilor=focal_wilor,
                            segments=np.array(segs), complete=final)

    t_start = time.time()
    n = 0
    for t0, t1 in segs:
        f0 = max(0, int(round(t0 * fps)))
        f1 = min(n_frames - 1, int(round(t1 * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        for i in range(f0, f1 + 1):
            if not cap.grab():
                break
            if (i - f0) % a.stride:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray_q = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25)
            r = pose(bgr, verbose=False)[0]
            kp = np.full((17, 3), np.nan, np.float32)
            person = None  # union of person boxes, grown by half its size: a hand must be in reach of a body
            if r.keypoints is not None and len(r.boxes) and r.keypoints.data.shape[1] == 17:
                conf = r.boxes.conf.cpu().numpy()
                kp = r.keypoints.data[int(np.argmax(conf))].cpu().numpy().astype(np.float32)
                pb = r.boxes.xyxy.cpu().numpy()[conf >= 0.25]
                if len(pb):
                    x0, y0 = pb[:, :2].min(0)
                    x1, y1 = pb[:, 2:].max(0)
                    g = 0.5 * max(x1 - x0, y1 - y0)
                    person = (x0 - g, y0 - g, x1 + g, y1 + g)
            # hand boxes: detector first, then pose-wrist boxes for sides the detector missed
            det = pipe.hand_detector(rgb, conf=a.hand_conf, imgsz=a.det_size, verbose=False)[0]
            boxes = [(d.boxes.data[0, :4].cpu().numpy(), int(d.boxes.cls.item()), float(d.boxes.conf.item()))
                     for d in det]
            if person is not None:
                boxes = [b for b in boxes if person[0] <= (b[0][0] + b[0][2]) / 2 <= person[2]
                         and person[1] <= (b[0][1] + b[0][3]) / 2 <= person[3]]
            boxes = nms_any_label(boxes)
            chosen: dict[int, tuple[np.ndarray, int, float]] = {}
            pw = {s: (kp[w, :2] if not np.isnan(kp[w, 2]) and kp[w, 2] >= 0.3 else None)
                  for s, w in ((0, L_WR), (1, R_WR))}
            for b, side, c in sorted(boxes, key=lambda x: -x[2]):
                if side in chosen:
                    other = 1 - side
                    ctr = (b[:2] + b[2:]) / 2
                    if other not in chosen and pw[other] is not None and (
                            pw[side] is None or np.linalg.norm(ctr - pw[other]) < np.linalg.norm(ctr - pw[side])):
                        chosen[other] = (b, 1, c)
                    continue
                chosen[side] = (b, 1, c)
            for side in (0, 1):
                if side not in chosen and not np.isnan(kp[0, 2]):
                    pb = pose_box(kp, side, H)
                    if pb is not None:
                        chosen[side] = (pb, 2, 0.0)
            src = np.zeros(2, np.int8)
            dconf = np.zeros(2, np.float32)
            fg = np.zeros(2, np.float32)
            box = np.full((2, 4), np.nan, np.float32)
            kp2d = np.full((2, 21, 2), np.nan, np.float32)
            kp3d = np.full((2, 21, 3), np.nan, np.float32)
            cam_t = np.full((2, 3), np.nan, np.float32)
            glob = np.full((2, 3), np.nan, np.float32)
            hpose = np.full((2, 15, 3), np.nan, np.float32)
            betas = np.full((2, 10), np.nan, np.float32)
            if chosen:
                sides = sorted(chosen)
                bb = np.stack([chosen[s][0] for s in sides]).astype(np.float32)
                res = pipe.predict_with_bboxes(rgb, bb, [s for s in sides])
                for s, rr in zip(sides, res):
                    p = rr["wilor_preds"]
                    src[s] = chosen[s][1]
                    dconf[s] = chosen[s][2]
                    fg[s] = bg.fg(gray_q, i / fps, chosen[s][0])
                    box[s] = chosen[s][0]
                    kp2d[s] = p["pred_keypoints_2d"][0]
                    kp3d[s] = p["pred_keypoints_3d"][0]
                    cam_t[s] = p["pred_cam_t_full"][0]
                    glob[s] = p["global_orient"][0, 0]
                    hpose[s] = p["hand_pose"][0]
                    betas[s] = p["betas"][0]
            for k, v in (("t", i / fps), ("frame", i), ("pose", kp), ("src", src), ("conf", dconf), ("fg", fg),
                         ("box", box), ("kp2d", kp2d),
                         ("kp3d", kp3d), ("cam_t", cam_t), ("glob", glob), ("hpose", hpose), ("betas", betas)):
                rec[k].append(v)
            n += 1
            if n % 600 == 0:
                save(False)
                el = time.time() - t_start
                print(f"{n} samples, t={i / fps:.1f}s, {n / el:.1f} fps", flush=True)
    save(True)
    el = time.time() - t_start
    src = np.asarray(rec["src"])
    print(f"done {n} samples in {el:.0f}s = {n / max(el, 1e-6):.1f} fps; left {np.mean(src[:, 0] > 0):.0%} "
          f"right {np.mean(src[:, 1] > 0):.0%} both {np.mean((src > 0).all(1)):.0%} "
          f"(detector only: both {np.mean((src == 1).all(1)):.0%})", flush=True)


if __name__ == "__main__":
    main()
