"""Pillowcase removal and putting on, from UFO Daily's real-speed hotel bed change (YouTube dqhsllkLM0I): the tracked
two-hand data from collect.py joined with phase labels read off the frames, into
sim/household/data/pillowcase_human.json, a LeRobot-style export (sim/household/data/pillowcase_lerobot/) and two
contact sheets in docs/img/.

    .venv/bin/python tools/video_collect/pillowcase_human.py [--root ~/projects/bedmaking-videos]

Run collect.py on the video first (720p, with the bed corners below). Phase labels (which hand does what, grip, where on
the pillow or case) are human labels from 5-10 fps frame sheets; the numbers (apertures, separations, speeds, heights)
come from the tracking and are only reported for frames where that hand was measured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect as C  # noqa: E402

VID = "dqhsllkLM0I"
URL = f"https://www.youtube.com/watch?v={VID}"
RES = 720
BED = "100,287;560,237;1240,335;520,500"      # mattress-top corners at 55 s (bare protector), 720p pixels
REPO = Path(__file__).resolve().parents[2]

# (id, action, item, t0, t1, phases[(t0, t1, what, left hand, right hand)]) - read off 5-10 fps frame sheets. Left and
# right are the person's, as the tracker labels them: in the put-on, WiLoR's hand detector and the body pose agree
# (323.4 s, 345.6 s) that the hand at the case opening is the left one and the hand folding and holding the pillow the
# right one. In the removal the hands are mostly above the frame, so there the roles say "one hand" / "other hand".
SEGMENTS = [
    ("off1", "pillowcase_off", 1, 4.4, 9.4, [
        (4.4, 4.8, "reach, grab the top pillow by its near end", "-", "one hand: fingers round the pillow end"),
        (4.8, 6.2, "lift by that end and swing the pillow upright", "other hand joins at the upper end",
         "holds the end"),
        (6.2, 8.2, "pillow hangs vertical, both hands at the top (open) end, above the frame", "at the top end",
         "at the top end"),
        (8.2, 8.6, "one hand pulls the case down off the closed end; the case drops on the bed", "pulls the case down",
         "holds the bare pillow at its top end (through the opening)"),
        (8.6, 9.4, "bare pillow set aside, case left on the bed", "-", "carries the pillow"),
    ]),
    ("off2", "pillowcase_off", 2, 9.4, 14.0, [
        (9.4, 10.1, "grab the second pillow by one end, swing it up; the other hand open underneath",
         "open, under the pillow", "holds the end"),
        (10.1, 12.2, "pillow stood on its closed end on the bed, both hands at the top (open) end", "at the top end",
         "at the top end"),
        (12.2, 13.2, "pillow lifted out, the case pulled off and down", "pulls the case", "lifts the pillow"),
        (13.2, 14.0, "case tossed onto the first one", "-", "throws the case"),
    ]),
    ("gather", "pillowcases_gather", 0, 14.0, 15.9, [
        (14.0, 15.9, "both cases swept together and picked up in one fist", "-",
         "sweeps, then a full fist on the bundle"),
    ]),
    ("on1", "pillowcase_on", 1, 317.4, 342.8, [
        (317.4, 318.9, "fresh case flicked open onto the bed", "-", "flick"),
        (319.0, 319.8, "case flattened on the bed, opening towards the person", "flat open hand", "flat open hand"),
        (321.6, 322.0, "pillow brought in by one end and laid on the bed", "holds the near end", "-"),
        (322.0, 322.8, "far end pressed down and folded over: the pillow in half", "holds the near end",
         "flat hand pushes the far end over"),
        (322.8, 323.8, "folded pillow hugged against the body; the other hand goes to the case opening on the bed",
         "fingertips under the opening's top layer", "hand (and forearm) wrap the folded pillow, fold kept closed"),
        (323.8, 324.6, "opening lifted and pulled over the folded end; the pillow unfolds inside the case",
         "pinch on the opening edge, pulls it over", "feeds the fold in"),
        (324.6, 330.8, "pillow lifted high (above the frame) and shaken: the case slides down by its own weight",
         "at the top", "at the top"),
        (330.8, 336.0, "pillow stood on its end on the bed, hands at the top end straightening the case", "top end",
         "top end"),
        (336.4, 339.4, "laid flat, both hands smooth it; the flap at the open end tucked", "flat hand",
         "fingers tuck the flap"),
        (339.6, 342.8, "placed at the headboard and patted into shape", "flat hand", "flat hand"),
    ]),
    ("on2", "pillowcase_on", 2, 343.2, 363.6, [
        (343.2, 343.8, "second pillow brought in by one end", "holds the end", "-"),
        (343.8, 344.8, "laid on the bed, far end folded over: the pillow in half", "holds the near end",
         "pushes the far end over"),
        (344.8, 346.0, "folded pillow held upright against the body; the other hand opens the case on the bed",
         "fingers spread, tips under the opening's top layer", "wraps the folded pillow"),
        (346.0, 346.8, "opening pulled over the folded end; the pillow unfolds inside",
         "pinch on the opening edge, pulls it over", "pushes the fold in"),
        (346.8, 351.8, "pillow lifted high and shaken, the case slides down", "at the top", "at the top"),
        (352.0, 360.6, "stood on its end on the bed, hands at the top end straightening the corners", "top end",
         "top end"),
        (360.6, 363.6, "laid down and placed at the headboard, smoothed", "flat hand", "flat hand"),
    ]),
]
PILLOW_M = 0.70          # nominal pillow length for "pillow lengths" (hotel pillows are 0.5 x 0.7-0.75 m)


def r(x, k: int = 3):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def pct(a: np.ndarray) -> list | None:
    a = a[np.isfinite(a)]
    return [r(v) for v in np.percentile(a, [10, 50, 90])] if len(a) >= 3 else None


def phase_metrics(F: dict, t0: float, t1: float) -> dict:
    """Numbers for one phase, from the 30 Hz samples where the hand was measured."""
    m = (F["t"] >= t0) & (F["t"] < t1)
    out: dict = {"measured_share": {}}
    v = F["valid"][m]
    out["measured_share"] = {"left": r(v[:, 0].mean(), 2), "right": r(v[:, 1].mean(), 2), "both": r(v.all(1).mean(), 2)}
    for s, side in enumerate(C.SIDES):
        k = m & F["valid"][:, s]
        if k.sum() < 3:
            continue
        g = list(F["grip"][k, s])
        sp = np.linalg.norm(np.diff(F["wrist"][k, s], axis=0), axis=1) / np.maximum(np.diff(F["t"][k]), 1e-3)
        out[side] = {
            "wrist_height_above_mattress_m": pct(F["wrist"][k, s, 2]),
            "wrist_bed_xy_m_median": [r(v_) for v_ in np.median(F["wrist"][k, s, :2], 0)],
            "aperture_thumb_index_cm": [None if q is None else round(q * 100, 1) for q in pct(F["aperture"][k, s])],
            "aperture_thumb_to_fingertips_cm": [None if q is None else round(q * 100, 1)
                                                for q in pct(F["aperture5"][k, s])],
            "finger_bend_rad_median": {f: r(np.median(F["flex"][k, s, 3 * i:3 * i + 3].sum(1)), 2)
                                       for i, f in enumerate(C.FINGERS)},
            "grip_share": {lab: r(g.count(lab) / len(g), 2) for lab in sorted(set(g))},
            "wrist_speed_m_s": pct(sp[np.diff(F["t"][k]) < 0.1]) if (np.diff(F["t"][k]) < 0.1).sum() >= 3 else None,
        }
    b = m & F["valid"].all(1)
    if b.sum() >= 3:
        sep = np.linalg.norm(F["wrist"][b, 0] - F["wrist"][b, 1], axis=1)
        out["hand_separation_m"] = pct(sep)
        out["hand_separation_pillow_lengths"] = [r(q / PILLOW_M, 2) for q in pct(sep)]
        out["left_minus_right_m_median"] = [r(q) for q in np.median(F["wrist"][b, 0] - F["wrist"][b, 1], 0)]
    return out


def aperture_trace(F: dict, s: int, t0: float, t1: float) -> list:
    """10 Hz thumb-index aperture (cm) of one hand, None where not measured."""
    out = []
    for tc in np.arange(t0, t1 + 1e-9, 0.1):
        k = (F["t"] >= tc - 0.05) & (F["t"] < tc + 0.05) & F["valid"][:, s]
        out.append(round(float(np.median(F["aperture"][k, s])) * 100, 1) if k.any() else None)
    return out


def series(S: dict, every: int = 1) -> dict:
    """10 Hz series of one segment for the JSON (bed frame, metres / rad)."""
    out = {"t": [r(v, 2) for v in S["t"][::every]], "valid": {}, "wrist_m": {}, "wrist_quat_wxyz": {},
           "aperture_cm": {}, "grip": {}, "flex_rad": {}}
    for s, side in enumerate(C.SIDES):
        out["valid"][side] = [r(v, 1) for v in S["valid"][::every, s]]
        out["wrist_m"][side] = [[r(q) for q in w] for w in S["wrist"][::every, s]]
        out["wrist_quat_wxyz"][side] = [[r(q) for q in w] for w in S["quat"][::every, s]]
        out["aperture_cm"][side] = [None if not np.isfinite(a) else round(float(a) * 100, 1)
                                    for a in S["aperture"][::every, s]]
        out["grip"][side] = list(S["grip"][::every, s])
        out["flex_rad"][side] = [[r(q, 2) for q in f] for f in S["flex"][::every, s]]
    return out


def landmarks(S: dict, hz: float = 2.0) -> dict:
    """21 keypoints relative to the wrist (bed axes, cm), downsampled, only where measured."""
    step = int(round(C.FPS_OUT / hz))
    out: dict = {"t": [], "left": [], "right": []}
    for j in range(0, len(S["t"]), step):
        out["t"].append(r(S["t"][j], 2))
        for s, side in enumerate(C.SIDES):
            out[side].append([[round(float(q) * 100, 1) for q in p] for p in S["rel"][j, s]]
                             if S["valid"][j, s] == 1 else None)
    return out


def contact_sheet(video: Path, d: dict, F: dict, rows: list[tuple[str, list[float]]], out: Path,
                  box: tuple[int, int, int, int], tw: int = 300) -> None:
    """Rows of frames at the given times with the hand skeletons drawn, cropped to box (x0, y0, x1, y1)."""
    want = {}
    for ri, (_, times) in enumerate(rows):
        for ci, tq in enumerate(times):
            want[int(np.argmin(np.abs(d["t"] - tq)))] = (ri, ci)
    tiles: dict = {}
    cap = cv2.VideoCapture(str(video))
    for i in sorted(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(d["frame"][i]))
        ok, im = cap.read()
        if not ok:
            continue
        C.draw(im, d, i, F["valid"])
        x0, y0, x1, y1 = box
        im = cv2.resize(im[y0:y1, x0:x1], (tw, int(tw * (y1 - y0) / (x1 - x0))))
        g = " ".join(f"{'LR'[s]}:{F['grip'][i, s] or '-'}" for s in (0, 1))
        cv2.putText(im, f"{d['t'][i]:.1f}s {g}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles[want[i]] = im
    blank = np.zeros_like(next(iter(tiles.values())))
    grid = []
    for ri, (label, times) in enumerate(rows):
        row = [tiles.get((ri, ci), blank) for ci in range(len(times))]
        head = np.zeros((22, tw * len(times), 3), np.uint8)
        cv2.putText(head, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        grid += [head, np.hstack(row)]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "projects" / "bedmaking-videos"))
    a = ap.parse_args()
    root = Path(a.root).expanduser() / VID
    video = root / "video" / f"{VID}.{RES}.mp4"
    d = C.load(root / "out" / f"{VID}.{RES}.hands.npz")
    info = json.loads((root / "video" / f"{VID}.info.json").read_text())
    corners = np.array([[float(v) for v in p.split(",")] for p in BED.split(";")])
    calib = C.bed_calibration(corners, d["size"], 2.0)
    F = C.features(d, calib["K"], calib)
    segs_out, episodes = [], []
    for sid, action, item, t0, t1, phases in SEGMENTS:
        S = C.resample(F, t0, t1)
        seg = {"t0": t0, "t1": t1, "action": action, "label": sid}
        episodes.append((seg, S))
        segs_out.append({
            "id": sid, "action": action, "pillow": item, "t0": t0, "t1": t1, "dur_s": round(t1 - t0, 1),
            "phases": [{"t0": p0, "t1": p1, "dur_s": round(p1 - p0, 1), "what": what, "left": lh, "right": rh,
                        "measured": phase_metrics(F, p0, p1)} for p0, p1, what, lh, rh in phases],
            "series_10hz": series(S), "finger_landmarks_2hz": landmarks(S)})
    events = {
        "case_hand_aperture_cm_10hz": {
            "on1_left_322.8-324.6": aperture_trace(F, 0, 322.8, 324.6),
            "on2_left_344.8-346.8": aperture_trace(F, 0, 344.8, 346.8)},
        "pillow_hand_aperture_cm_10hz": {
            "on1_right_321.6-324.6": aperture_trace(F, 1, 321.6, 324.6),
            "on2_right_343.2-346.8": aperture_trace(F, 1, 343.2, 346.8)},
    }
    v = F["valid"]
    seg_mask = np.zeros(len(F["t"]), bool)
    for _, _, _, t0, t1, _ in SEGMENTS:
        seg_mask |= (F["t"] >= t0) & (F["t"] < t1)
    out = {
        "title": "Pillowcase removal and putting on by a hotel housekeeper: two-hand wrist paths, finger flexion, "
                 "apertures and grips from video (human motion, not robot data)",
        "made": "2026-11-03 by tools/video_collect/pillowcase_human.py from collect.py tracking (the video is not "
                "in the repo)",
        "source": {"url": URL, "title": info.get("title"), "channel": info.get("channel"),
                   "licence": "standard YouTube licence: only derived numbers and small annotated frames are kept",
                   "pace": "real speed, one take, fixed camera at the foot; the person is often cut by the left "
                           "frame edge and the pillow is often lifted above the frame"},
        "tracker": {"hands": "WiLoR (WiLoR-mini) on YOLO hand boxes at 1280 px and boxes around YOLOv8m-pose "
                             "wrists, 720p, every frame (29.97 fps), RTX 4070",
                    "filters": "background difference >= 15 %, pose-box hands forearm-sized, duplicates, depth "
                               "within 1.3 m of the body (torso size), depth median over +-0.3 s, within 1 m of "
                               "the mattress",
                    "measured_share_whole_video": {"left": r(v[:, 0].mean(), 2), "right": r(v[:, 1].mean(), 2),
                                                   "both": r(v.all(1).mean(), 2)},
                    "measured_share_pillow_segments": {"left": r(v[seg_mask, 0].mean(), 2),
                                                       "right": r(v[seg_mask, 1].mean(), 2),
                                                       "both": r(v[seg_mask].all(1).mean(), 2)}},
        "frame": "bed: origin at the mattress-top head-near corner, x head->foot (2.0 m), z up, y = z x x across the "
                 f"bed ({calib['y_axis']}); the person works at the near side by the head end",
        "calibration": {"focal_px": r(calib["focal_px"], 1), "bed_m": [2.0, r(calib["width_m"], 2)],
                        "camera_in_bed_m": [r(q, 2) for q in calib["camera_in_bed_m"]],
                        "corners_px_720p": corners.tolist(),
                        "note": "bed length assumed 2.0 m; the width follows from the corners (far-head corner hard "
                                "to see: 1.0-1.5 m). Hand depth from hand size: +-10-15 %, worst along the line of "
                                "sight (roughly the bed's x)"},
        "units": {"wrist_m": "bed frame, metres", "aperture_cm": "thumb tip to index tip",
                  "aperture_thumb_to_fingertips_cm": "thumb tip to the mean of the four fingertips",
                  "flex_rad": "15 per hand: thumb CMC/MCP/IP, then index, middle, ring, little MCP/PIP/DIP; 0 = "
                              "straight", "finger_bend_rad_median": "per finger, sum over its three joints",
                  "grip": C.grip_label.__doc__.strip().replace("\n", " "),
                  "pillow_lengths": f"metres / {PILLOW_M}", "valid": "1 measured, 0.5 interpolated, 0 held"},
        "segments": segs_out,
        "events": events,
    }
    dst = REPO / "sim" / "household" / "data" / "pillowcase_human.json"
    dst.write_text(json.dumps(out, separators=(",", ":")))
    C.export(REPO / "sim" / "household" / "data" / "pillowcase_lerobot", VID, URL, info, episodes, calib, RES)
    box = (0, 0, 820, 560)
    contact_sheet(video, d, F, [
        ("pillow 1 on: fold (R), L to the case opening, L pinches the edge and pulls it over",
         [322.1, 322.6, 323.0, 323.4, 323.7, 324.0, 324.3]),
        ("pillow 2 on: fold (R), L fingers on the flat case, L pinches the edge and pulls it over",
         [344.2, 344.6, 345.1, 345.5, 345.8, 346.2, 346.5])],
        REPO / "docs" / "img" / "pillowcase-on-hands.jpg", box, tw=260)
    contact_sheet(video, d, F, [
        ("pillow 1 off: grabbed by one end, swung upright, case pulled down off it (hands above the frame)",
         [4.6, 5.2, 5.6, 6.4, 7.4, 8.3, 8.6]),
        ("pillow 2 off: swung up, stood on its end, case pulled off; cases gathered in one fist",
         [9.9, 10.1, 10.9, 12.4, 13.1, 14.9, 15.4])],
        REPO / "docs" / "img" / "pillowcase-off-hands.jpg", box, tw=260)
    print(f"wrote {dst} ({dst.stat().st_size // 1024} kB), the LeRobot export and two sheets; measured share in the "
          f"pillow segments: {out['tracker']['measured_share_pillow_segments']}")


if __name__ == "__main__":
    main()
