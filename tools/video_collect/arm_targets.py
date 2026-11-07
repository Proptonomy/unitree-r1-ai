"""Arm targets for the pillowcase put-on, measured from tracked YouTube videos (tools/video_collect/collect.py).

collect.py leaves per video `<root>/<id>/out/<id>.480.hands.npz`: YOLOv8-pose body keypoints and WiLoR hands at
~17 fps. This script reads them over hand-labelled put-on phases (PHASES below, labelled from the contact sheets) and
measures what a robot arm controller needs: where the wrists are relative to the shoulders, how far apart the hands
are, how fast and how far they lift, how they shake (rate, size) and how they tug (count, length, direction), and
which grip the hand tracker saw.

Scale. The videos are not calibrated. Where the body is in view, lengths are in torso units (shoulder to hip in the
image) times 0.50 m, an adult's shoulder-to-hip; in first-person videos (no torso) the WiLoR wrists are used, metric
from the hand's own size (+-30 %). Times and counts (rates, how many shakes) need no scale.

Only derived numbers leave this script; the videos and frames stay in ~/projects/bedmaking-videos (never the repo).

    python tools/video_collect/arm_targets.py            # all phases, table + JSON to stdout
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path.home() / "projects" / "bedmaking-videos"
TORSO_M = 0.50
# COCO keypoints
SH, WR, HP, EL = (5, 6), (9, 10), (11, 12), (7, 8)

# hand-labelled from the contact sheets (sheets/seg*.jpg): (video, t0, t1, phase, what the person does)
PHASES = [
    ("EIfJFXNmdyo", 6.0, 17.0, "upright_pull", "pillow upright against the body, case pulled down over it"),
    ("EIfJFXNmdyo", 21.0, 33.0, "upright_pull", "second pillow, same"),
    ("EIfJFXNmdyo", 36.0, 54.0, "lay_tuck", "laid on the bed, loose end tucked, flattened"),
    ("EIfJFXNmdyo", 57.0, 69.0, "lay_tuck", "third pillow placed and smoothed"),
    ("mV_LghqhtWg", 64.0, 77.0, "corner_flip", "hands in the case's corners take the pillow's corners, flip"),
    ("mV_LghqhtWg", 77.0, 90.0, "upright_shake", "pillow held upright, case shaken and pulled down"),
    ("AMXcY-TLuNE", 7.0, 14.0, "end_over", "case's closed end put over the pillow's end on the bed"),
    ("AMXcY-TLuNE", 14.0, 30.0, "lift_slide", "pillow lifted by the covered end, case slides down"),
    ("AMXcY-TLuNE", 67.0, 76.0, "lift_slide", "second take: lift by the covered end, shake"),
    ("AMXcY-TLuNE", 76.0, 92.0, "lay_tuck", "laid down, mouth tugged, flattened"),
    ("UgBDZJU8GHs", 49.0, 66.0, "case_shake", "case held open by the top corners and shaken"),
]


def load(vid: str) -> dict:
    p = ROOT / vid / "out" / f"{vid}.480.hands.npz"
    return {k: v for k, v in np.load(p).items()}


def body_series(d: dict, t0: float, t1: float, cmin: float = 0.4):
    """Wrists relative to the shoulder midpoint in metres (x right, y UP), from the body pose; None if no torso."""
    m = (d["t"] >= t0) & (d["t"] <= t1)
    P = d["pose"][m].astype(float)
    t = d["t"][m]
    ok_t = (P[:, SH, 2].min(1) > cmin) & (P[:, HP, 2].min(1) > cmin)
    if ok_t.mean() < 0.3:
        return None
    sh = P[:, SH, :2].mean(1)
    torso = np.linalg.norm(sh - P[:, HP, :2].mean(1), axis=1)
    torso = np.where(ok_t, torso, np.nan)
    scale = TORSO_M / np.nanmedian(torso)          # one scale per phase: the person's distance changes little
    w = np.full((len(t), 2, 2), np.nan)
    for s, k in enumerate(WR):
        ok = ok_t & (P[:, k, 2] > cmin)
        rel = (P[:, k, :2] - sh) * scale
        rel[:, 1] *= -1                            # image y is down
        w[ok, s] = rel[ok]
    return t, w


def hand_series(d: dict, t0: float, t1: float):
    """WiLoR wrists in the camera frame (collect.features: depth from hand size, filtered), x right, y UP, z away."""
    import collect
    F = _FEATS.get(id(d))
    if F is None:
        F = _FEATS[id(d)] = collect.features(d, collect.default_K(tuple(d["size"])), None)
    m = (d["t"] >= t0) & (d["t"] <= t1)
    w = F["wrist"][m] * np.array([1, -1, 1])
    return d["t"][m], w


_FEATS: dict = {}


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        win = x[max(0, i - k):i + k + 1]
        win = win[~np.isnan(win)]
        if len(win) >= max(2, k):
            out[i] = np.median(win)
    return out


def oscillation(t: np.ndarray, y: np.ndarray, fps: float) -> dict | None:
    """Shakes: the part of a wrist's vertical motion faster than 1 s, its rate (zero crossings) and size."""
    ok = ~np.isnan(y)
    if ok.sum() < fps * 2:
        return None
    yi = np.interp(t, t[ok], y[ok])
    slow = _smooth(yi, int(fps * 0.5))
    fast = yi - np.where(np.isnan(slow), yi, slow)
    fast = _smooth(fast, 1)                          # 3-sample median kills single-frame jitter
    fast = np.nan_to_num(fast)
    zc = np.where(np.diff(np.sign(fast)) != 0)[0]
    dur = t[-1] - t[0]
    amp = float(np.percentile(np.abs(fast), 90))
    return {"rate_hz": round(len(zc) / 2 / dur, 2), "amp_m": round(amp, 3)}


def strokes(t: np.ndarray, y: np.ndarray, fps: float, vmin: float = 0.25, min_len: float = 0.08) -> list[dict]:
    """Up and down strokes of a wrist: runs where its smoothed vertical speed exceeds vmin m/s."""
    ok = ~np.isnan(y)
    if ok.sum() < 5:
        return []
    yi = _smooth(np.interp(t, t[ok], y[ok]), 2)
    yi = np.where(np.isnan(yi), np.interp(t, t[ok], y[ok]), yi)
    v = np.gradient(yi, t)
    out, i = [], 0
    while i < len(v):
        if abs(v[i]) > vmin:
            j = i
            while j + 1 < len(v) and np.sign(v[j + 1]) == np.sign(v[i]) and abs(v[j + 1]) > vmin * 0.5:
                j += 1
            dy = yi[j] - yi[i]
            if abs(dy) >= min_len:
                out.append({"t": round(float(t[i]), 2), "dy": round(float(dy), 3),
                            "dur": round(float(t[j] - t[i]), 2), "v": round(float(dy / max(t[j] - t[i], 1e-3)), 2)})
            i = j + 1
        else:
            i += 1
    return out


def grips(d: dict, t0: float, t1: float) -> dict:
    """Grip shapes from WiLoR: thumb-index aperture (cm) per hand, and how often it is a pinch (< 3 cm)."""
    m = (d["t"] >= t0) & (d["t"] <= t1)
    out = {}
    for s, name in ((0, "left"), (1, "right")):
        ok = (d["src"][m, s] > 0) & (d["fg"][m, s] >= 0.5)
        if ok.sum() < 5:
            continue
        k = d["kp3d"][m, s][ok].astype(float)
        ap = np.linalg.norm(k[:, 4] - k[:, 8], axis=1)
        out[name] = {"seen": round(float(ok.mean()), 2), "aperture_cm_med": round(float(np.median(ap) * 100), 1),
                     "pinch_share": round(float((ap < 0.03).mean()), 2)}
    return out


def measure(vid: str, t0: float, t1: float, phase: str, what: str, d: dict) -> dict:
    fps = float(d["fps"]) / max(int(d["stride"]), 1)
    r = {"video": vid, "t0": t0, "t1": t1, "phase": phase, "what": what}
    b = body_series(d, t0, t1)
    if b is not None:
        t, w = b
        r["frame"] = "body (shoulder midpoint, torso = 0.50 m)"
    else:
        t, w = hand_series(d, t0, t1)
        r["frame"] = "camera (WiLoR metric, first person)"
    both = ~np.isnan(w[:, :, 0]).any(1)
    r["both_seen"] = round(float(both.mean()), 2)
    if both.sum() >= 5:
        sep = np.linalg.norm(w[both, 0] - w[both, 1], axis=1)
        r["hand_sep_m"] = [round(float(np.percentile(sep, q)), 2) for q in (10, 50, 90)]
        dz = (w[both, 0, 1] - w[both, 1, 1])
        r["hand_height_diff_m_med"] = round(float(np.median(np.abs(dz))), 2)
    for s, name in ((0, "left"), (1, "right")):
        y = w[:, s, 1]
        if (~np.isnan(y)).sum() < 5:
            continue
        h = {"height_m": [round(float(np.nanpercentile(y, q)), 2) for q in (10, 50, 90)],
             "reach_fwd_m": None}
        if w.shape[2] == 2:
            h["side_m_med"] = round(float(np.nanmedian(w[:, s, 0])), 2)
        osc = oscillation(t, y, fps)
        if osc:
            h["shake"] = osc
        st = strokes(t, y, fps)
        h["up_strokes"] = [s_ for s_ in st if s_["dy"] > 0]
        h["down_strokes"] = [s_ for s_ in st if s_["dy"] < 0]
        h.pop("reach_fwd_m")
        r[name] = h
    r["grips"] = grips(d, t0, t1)
    return r


def summary_line(r: dict) -> str:
    def hs(n):
        h = r.get(n)
        if not h:
            return f"{n[0].upper()}: -"
        up = h["up_strokes"]
        dn = h["down_strokes"]
        sh = h.get("shake", {})
        return (f"{n[0].upper()}: z {h['height_m'][0]:+.2f}..{h['height_m'][2]:+.2f}, "
                f"{len(up)} up (med {np.median([s['dy'] for s in up]) if up else 0:.2f} m, "
                f"{np.median([s['v'] for s in up]) if up else 0:.2f} m/s), {len(dn)} down (med "
                f"{np.median([s['dy'] for s in dn]) if dn else 0:.2f} m), shake {sh.get('rate_hz', '-')} Hz "
                f"+-{sh.get('amp_m', '-')}")
    sep = r.get("hand_sep_m", ["-"] * 3)
    return (f"{r['video'][:5]} {r['t0']:5.1f}-{r['t1']:5.1f} {r['phase']:13s} both {r['both_seen']:.0%} "
            f"sep {sep}\n    {hs('left')}\n    {hs('right')}\n    grips {r['grips']}")


def main():
    cache, rows = {}, []
    for vid, t0, t1, phase, what in PHASES:
        if vid not in cache:
            cache[vid] = load(vid)
        rows.append(measure(vid, t0, t1, phase, what, cache[vid]))
    for r in rows:
        print(summary_line(r), file=sys.stderr)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
