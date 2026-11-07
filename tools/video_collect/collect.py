"""One command from a YouTube video of a person working with their hands to labelled, replayable human-motion data.

    python tools/video_collect/collect.py URL [--segments 4.4-9.4:pillowcase_off,...] [--res 480] [--remote gpu4070]
        [--bed "x,y;x,y;x,y;x,y" --bed-length 2.0] [--root ~/projects/bedmaking-videos] [--retrack]

Steps (each one is skipped when its output already exists, so re-running only redoes what changed):
1. download: yt-dlp, at most --res lines (default 480), into ROOT/<id>/video/<id>.<res>.mp4 (+ info.json for the
   licence and title). Videos and frames stay outside the repo.
2. track: track_hands.py (body pose + both hands, 21 3D keypoints, MANO wrist rotation and finger joints) on the GPU PC
   over ssh (--remote, default gpu4070; the video is copied once, only the small .npz comes back) or here (--remote "").
3. features: per sample and hand, the wrist position in metres (depth from the hand's own size, WiLoR keypoints in
   metres against their 2D projection, with a focal from the bed corners or a 55 deg field of view), a wrist frame
   built from the keypoints (x along the hand to the middle knuckle, z out of the palm, y = z x x, the same for both
   hands), finger flexion per joint, thumb-to-index aperture and a grip label; false hands on static cloth (less than
   15 % of the box differs from the +-10 s background) are dropped. With --bed the positions go to a bed frame.
4. segments: stretches where a tracked hand moves (> 0.15 m/s) or both hands work close together (< 0.35 m), merged
   over 1.5 s gaps, at least 2 s long; --segments t0-t1:label replaces them with hand-picked ones.
5. sheets: one contact sheet per segment (frames with the hand skeletons and the body drawn, cropped to the person) in
   ROOT/<id>/sheets/, for quick human labelling.
6. export: a LeRobot v2.1-style dataset in ROOT/<id>/lerobot/ (data/chunk-000/episode_XXXXXX.parquet, meta/info.json,
   episodes.jsonl, tasks.jsonl), one episode per segment, 10 Hz. observation.state = per hand (left, right) wrist
   position (3), wrist quaternion w,x,y,z (4), 15 finger joint flexions in rad (thumb..little x MCP, PIP, DIP),
   thumb-index aperture (1) and the 21 keypoints relative to the wrist in the same frame (63) = 86 per hand, 172 in all;
   action = the next step's wrist pose, flexions and aperture (2 x 23); observation.valid = per hand 1 measured,
   0.5 interpolated (gap <= 0.5 s), 0 missing (held). Human motion, not robot data: say so wherever it is used.

Bed frame (--bed, four mattress-top corners in pixels of the tracked video, in the order head-near, head-far, foot-far,
foot-near as seen from the camera; --bed-length the head-to-foot length in metres): origin at the head-near corner,
x along the near side from head to foot, z up, y = z cross x across the bed (near->far or far->near, whichever makes z
point up; meta/info.json says which). The focal length comes from the same
four corners (a rectangle in one view fixes it), the scale from the length.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FPS_OUT = 10.0
FINGERS = ["thumb", "index", "middle", "ring", "little"]
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
BONES = [(c[k], c[k + 1]) for c in CHAINS for k in range(4)]
COCO_BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
              (14, 16)]
FG_MIN = 0.15
SIDES = ("left", "right")


# ---------------------------------------------------------------------------------------------------------- download
def video_id(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    return m.group(1) if m else url


def download(url: str, vdir: Path, vid: str, res: int) -> Path:
    out = vdir / f"{vid}.{res}.mp4"
    if out.exists():
        return out
    vdir.mkdir(parents=True, exist_ok=True)
    fmt = f"bv*[height<={res}][ext=mp4]/b[height<={res}][ext=mp4]/b[height<={res}]"
    subprocess.run(["yt-dlp", "-f", fmt, "--write-info-json", "--no-playlist", "-o", str(vdir / f"{vid}.{res}.%(ext)s"),
                    f"https://www.youtube.com/watch?v={vid}"], check=True)
    info = vdir / f"{vid}.{res}.info.json"
    if info.exists():
        info.rename(vdir / f"{vid}.info.json")
    return out


# ------------------------------------------------------------------------------------------------------------- track
def run_ssh(host: str, cmd: str, timeout: int | None = None) -> str:
    r = subprocess.run(["ssh", host, cmd], capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr


def track(video: Path, out: Path, remote: str, rdir: str, segments: str | None, retrack: bool) -> None:
    if out.exists() and not retrack and bool(np.load(out)["complete"]):
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    seg_arg = ["--segments", segments] if segments else []
    if not remote:
        subprocess.run([sys.executable, str(HERE / "track_hands.py"), str(video), str(out), *seg_arg], check=True)
        return
    # Windows host, PowerShell over ssh: copy the tracker, copy the video once (same size = same file), run, fetch
    rd = rdir.replace("/", "\\")
    subprocess.run(["scp", "-q", str(HERE / "track_hands.py"), f"{remote}:{rdir}/track_hands.py"], check=True)
    size = run_ssh(remote, f"(Get-Item '{rd}\\{video.name}' -ErrorAction SilentlyContinue).Length").strip()
    if size != str(video.stat().st_size):
        subprocess.run(["scp", "-q", str(video), f"{remote}:{rdir}/{video.name}"], check=True)
    seg = f" --segments {segments}" if segments else ""
    cmd = (f"cd {rd}; .venv\\Scripts\\python.exe track_hands.py {video.name} {out.name}{seg} 2>&1 | "
           f"Select-String -NotMatch 'Warning|warn|torch.load'")
    print(run_ssh(remote, cmd))
    subprocess.run(["scp", "-q", f"{remote}:{rdir}/{out.name}", str(out)], check=True)


# ---------------------------------------------------------------------------------------------------------- geometry
def bed_calibration(corners: np.ndarray, size: tuple[int, int], length: float) -> dict:
    """Focal length and camera pose from the four mattress-top corners (head-near, head-far, foot-far, foot-near).

    The image of a rectangle gives a homography whose first two columns are K r1 and K r2 (times the side lengths);
    r1 . r2 = 0 fixes f (principal point at the image centre, square pixels). The side ratio follows, and the
    head-to-foot length sets the scale; solvePnP then gives the camera pose in the bed frame.
    """
    W, H = size
    sq = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], float)   # (x = head->foot, y = near->far) per corner
    Hm, _ = cv2.findHomography(sq, corners)
    T = np.array([[1, 0, -W / 2], [0, 1, -H / 2], [0, 0, 1]])
    g1, g2 = T @ Hm[:, 0], T @ Hm[:, 1]
    f2 = -(g1[0] * g2[0] + g1[1] * g2[1]) / (g1[2] * g2[2])
    if f2 <= 0:
        raise SystemExit("bed corners do not look like a rectangle in perspective; check their order")
    f = float(np.sqrt(f2))
    Ki = np.diag([1 / f, 1 / f, 1.0])
    width = length * np.linalg.norm(Ki @ g2) / np.linalg.norm(Ki @ g1)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    # z = x cross y must point up (the camera is above the mattress): y runs near->far or far->near, whichever does
    for sign in (1.0, -1.0):
        obj = np.array([[0, 0, 0], [0, sign * width, 0], [length, sign * width, 0], [length, 0, 0]], float)
        ok, rv, tv = cv2.solvePnP(obj, corners.astype(float), K, None, flags=cv2.SOLVEPNP_IPPE)
        R, _ = cv2.Rodrigues(rv)
        t = tv.ravel()
        cam = -R.T @ t
        if cam[2] > 0:
            break
    rep = cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2)
    return {"K": K, "R_cb": R, "t_cb": t, "width_m": float(width), "length_m": length, "focal_px": f,
            "y_axis": "near->far" if sign > 0 else "far->near (toward the camera's side)",
            "camera_in_bed_m": cam.tolist(), "reprojection_px": float(np.abs(rep - corners).max())}


def default_K(size: tuple[int, int], hfov_deg: float = 55.0) -> np.ndarray:
    W, H = size
    f = W / 2 / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def hand_translation(kp3d: np.ndarray, kp2d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Camera-frame offset t with K (X + t) ~ x for the 21 keypoints: linear least squares (depth from hand size)."""
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    u, v = kp2d[:, 0] - cx, kp2d[:, 1] - cy
    X, Y, Z = kp3d[:, 0], kp3d[:, 1], kp3d[:, 2]
    A = np.zeros((42, 3))
    b = np.zeros(42)
    A[:21, 0], A[:21, 2], b[:21] = f, -u, u * Z - f * X
    A[21:, 1], A[21:, 2], b[21:] = f, -v, v * Z - f * Y
    return np.linalg.lstsq(A, b, rcond=None)[0]


def wrist_frame(kp: np.ndarray, side: int) -> np.ndarray:
    """3x3 columns x (wrist -> middle knuckle), y = z x x, z out of the palm; same meaning for both hands."""
    x = kp[9] - kp[0]
    x /= np.linalg.norm(x) + 1e-9
    n = np.cross(kp[5] - kp[0], kp[17] - kp[0])          # right hand: palm side
    n = n if side == 1 else -n
    z = n - x * (n @ x)
    z /= np.linalg.norm(z) + 1e-9
    return np.stack([x, np.cross(z, x), z], 1)


def flexions(kp: np.ndarray) -> np.ndarray:
    """15 bend angles (rad): per finger the angle between consecutive bones at its three joints (0 = straight)."""
    out = np.zeros(15)
    for fi, c in enumerate(CHAINS):
        for k in range(3):
            a = kp[c[k + 1]] - kp[c[k]]
            b = kp[c[k + 2]] - kp[c[k + 1]]
            cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
            out[3 * fi + k] = np.arccos(np.clip(cos, -1, 1))
    return out


def grip_label(kp: np.ndarray, flex: np.ndarray) -> str:
    """pinch: thumb and index tips together (< 3.5 cm); fist: the four fingers curled (mean bend > 1.6 rad over
    MCP+PIP+DIP) with tips near the palm; open: fingers nearly straight (< 0.6 rad) and the thumb away (> 6 cm);
    else curled (a partial wrap, typical when fingers hold cloth)."""
    palm = kp[[0, 5, 9, 13, 17]].mean(0)
    tips = kp[[8, 12, 16, 20]]
    bend = flex[3:].reshape(4, 3).sum(1).mean()
    ti = np.linalg.norm(kp[4] - kp[8])
    if ti < 0.035:
        return "pinch"
    if bend > 1.6 and np.linalg.norm(tips - palm, axis=1).mean() < 0.07:
        return "fist"
    if bend < 0.6 and ti > 0.06:
        return "open"
    return "curled"


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    if w > 1e-3:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w),
                         (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = s / 4
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def features(d: dict, K: np.ndarray, calib: dict | None) -> dict:
    """Per sample and hand: valid, wrist (3), R (3x3), keypoints rel. wrist (21x3), flex (15), aperture, grip."""
    n = len(d["t"])
    R_wc = np.eye(3) if calib is None else calib["R_cb"].T     # camera -> bed rotation
    t_c = np.zeros(3) if calib is None else calib["t_cb"]
    valid = (d["src"] > 0) & (d["fg"] >= FG_MIN)
    hl = np.linalg.norm(d["kp2d"][:, :, 9] - d["kp2d"][:, :, 0], axis=2)          # wrist -> middle knuckle, px
    # a box around a pose wrist makes WiLoR fill it with a hand whatever is there: keep it only when the hand it found
    # is forearm-sized (wrist->knuckle 0.15-0.6 of elbow->wrist in the image; a real one is about 0.4)
    for s, (el, wr) in enumerate(((7, 9), (8, 10))):
        fore = np.linalg.norm(d["pose"][:, wr, :2] - d["pose"][:, el, :2], axis=1)
        ok = (hl[:, s] > 0.15 * fore) & (hl[:, s] < 0.6 * fore)
        valid[:, s] &= (d["src"][:, s] != 2) | ok
    # one hand boxed twice (detector + pose box, or two labels): keep the detector's / the more confident one
    both = valid.all(1) & (np.linalg.norm(d["kp2d"][:, 0, 0] - d["kp2d"][:, 1, 0], axis=1) < 0.6 * hl.max(1))
    for i in np.where(both)[0]:
        drop = int(np.argmax(d["src"][i])) if d["src"][i, 0] != d["src"][i, 1] else int(np.argmin(d["conf"][i]))
        valid[i, drop] = False
    wrist = np.full((n, 2, 3), np.nan)
    rot = np.full((n, 2, 3, 3), np.nan)
    rel = np.full((n, 2, 21, 3), np.nan)
    flex = np.full((n, 2, 15), np.nan)
    ap = np.full((n, 2), np.nan)
    ap5 = np.full((n, 2), np.nan)
    grip = np.full((n, 2), "", dtype=object)
    # depth from hand size jitters by tens of cm from frame to frame (a partly hidden hand looks small); the direction
    # to the wrist pixel does not. So: per sample the wrist depth, then per hand a running median of depth over +-0.3 s
    # of measured samples, and the wrist put on its pixel's ray at that depth (the hand's shape rides along)
    zc = np.full((n, 2), np.nan)
    for i in range(n):
        for s in (0, 1):
            if valid[i, s]:
                k3, k2 = d["kp3d"][i, s].astype(float), d["kp2d"][i, s].astype(float)
                zc[i, s] = (k3[0] + hand_translation(k3, k2, K))[2]
    valid &= (zc > 0.3) & (zc < 8.0)
    tt = d["t"]
    # the hand must be within reach of the body along the line of sight: 1.3 m (arm plus both estimates' error). Body
    # depth from the image torso (shoulder->hip about 0.5 m), median over +-10 s of frames that show it, else the
    # video's median (then 1.6 m): a cloth fold or pillow corner read as a hand comes out 3x too big, i.e. well over a
    # metre in front of the person
    P = d["pose"]
    tor = np.full(n, np.nan)
    for sh, hp in ((5, 11), (6, 12)):
        ok = (P[:, sh, 2] > 0.5) & (P[:, hp, 2] > 0.5)
        L = np.linalg.norm(P[:, sh, :2] - P[:, hp, :2], axis=1)
        tor = np.where(ok & ~(tor >= L), L, tor)
    zb_s = K[0, 0] * 0.5 / tor
    have = np.where(~np.isnan(zb_s))[0]
    if len(have):
        zb_all = float(np.median(zb_s[have]))
        lo = np.searchsorted(tt[have], tt - 10)
        hi = np.searchsorted(tt[have], tt + 10, side="right")
        zb = np.array([np.median(zb_s[have[a:b]]) if b > a else zb_all for a, b in zip(lo, hi)])
        tol = np.where(hi > lo, 1.3, 1.6)
        valid &= ~(np.abs(zc - zb[:, None]) > tol[:, None])
    Kinv = np.linalg.inv(K)
    ys = None
    if calib is not None:
        ys = sorted((0.0, calib["width_m"] * (1 if calib["y_axis"] == "near->far" else -1)))
    for s in (0, 1):
        idx = np.where(valid[:, s])[0]
        lz = np.log(zc[idx, s])
        lo = np.searchsorted(tt[idx], tt[idx] - 0.3)
        hi = np.searchsorted(tt[idx], tt[idx] + 0.3, side="right")
        for q, i in enumerate(idx):
            win = lz[lo[q]:hi[q]]
            # a lone sample, or a depth 40 % off its neighbours'
            if len(win) < 3 or abs(lz[q] - np.median(win)) > 0.35:
                valid[i, s] = False
                continue
            z = float(np.exp(np.median(win)))
            k3, k2 = d["kp3d"][i, s].astype(float), d["kp2d"][i, s].astype(float)
            ray = Kinv @ np.array([k2[0, 0], k2[0, 1], 1.0])
            kc = k3 - k3[0] + ray * z                                 # camera frame, metres
            kb = (kc - t_c) @ R_wc.T                                  # bed (or camera) frame
            if ys is not None:   # a hand is within reach of the mattress: 1 m around it, floor to 1.5 m above
                if not (-1 < kb[0, 0] < calib["length_m"] + 1 and ys[0] - 1 < kb[0, 1] < ys[1] + 1
                        and -0.7 < kb[0, 2] < 1.5):
                    valid[i, s] = False
                    continue
            wrist[i, s] = kb[0]
            rel[i, s] = kb - kb[0]
            rot[i, s] = wrist_frame(kb, s)
            flex[i, s] = flexions(k3)
            ap[i, s] = np.linalg.norm(k3[4] - k3[8])
            ap5[i, s] = np.linalg.norm(k3[4] - k3[[8, 12, 16, 20]].mean(0))
            grip[i, s] = grip_label(k3, flex[i, s])
    for arr in (wrist, rel, flex):
        arr[~valid] = np.nan
    rot[~valid] = np.nan
    ap[~valid] = np.nan
    ap5[~valid] = np.nan
    grip[~valid] = ""
    return {"t": d["t"], "valid": valid, "wrist": wrist, "rot": rot, "rel": rel, "flex": flex, "aperture": ap,
            "aperture5": ap5, "grip": grip}


# ----------------------------------------------------------------------------------------------------- 10 Hz series
def resample(F: dict, t0: float, t1: float) -> dict:
    """10 Hz bins: median of the valid samples in each 0.1 s bin; gaps <= 0.5 s interpolated (valid 0.5), longer
    gaps hold the last value (valid 0)."""
    tt = np.arange(t0, t1 + 1e-9, 1 / FPS_OUT)
    m = len(tt)
    out = {"t": tt, "valid": np.zeros((m, 2)), "wrist": np.full((m, 2, 3), np.nan), "quat": np.full((m, 2, 4), np.nan),
           "flex": np.full((m, 2, 15), np.nan), "aperture": np.full((m, 2), np.nan),
           "aperture5": np.full((m, 2), np.nan),
           "rel": np.full((m, 2, 21, 3), np.nan), "grip": np.full((m, 2), "", dtype=object)}
    for j, tc in enumerate(tt):
        sel = (F["t"] >= tc - 0.05) & (F["t"] < tc + 0.05)
        for s in (0, 1):
            k = np.where(sel & F["valid"][:, s])[0]
            if not len(k):
                continue
            out["valid"][j, s] = 1
            out["wrist"][j, s] = np.median(F["wrist"][k, s], 0)
            out["flex"][j, s] = np.median(F["flex"][k, s], 0)
            out["aperture"][j, s] = np.median(F["aperture"][k, s])
            out["aperture5"][j, s] = np.median(F["aperture5"][k, s])
            mid = k[len(k) // 2]
            out["rel"][j, s] = F["rel"][mid, s]
            out["quat"][j, s] = quat_wxyz(F["rot"][mid, s])
            labels = list(F["grip"][k, s])
            out["grip"][j, s] = max(set(labels), key=labels.count)
    for s in (0, 1):
        v = out["valid"][:, s] > 0
        idx = np.where(v)[0]
        if not len(idx):
            continue
        for j in range(m):
            if v[j]:
                continue
            prev = idx[idx < j]
            nxt = idx[idx > j]
            if len(prev) and len(nxt) and (nxt[0] - prev[-1]) / FPS_OUT <= 0.5 + 1e-9:
                a, b = prev[-1], nxt[0]
                w = (j - a) / (b - a)
                for key in ("wrist", "flex", "aperture", "aperture5", "rel"):
                    out[key][j, s] = (1 - w) * out[key][a, s] + w * out[key][b, s]
                qa, qb = out["quat"][a, s], out["quat"][b, s]
                qb = qb if qa @ qb >= 0 else -qb
                q = (1 - w) * qa + w * qb
                out["quat"][j, s] = q / np.linalg.norm(q)
                out["grip"][j, s] = out["grip"][a, s]
                out["valid"][j, s] = 0.5
            else:
                src = prev[-1] if len(prev) else nxt[0]
                for key in ("wrist", "flex", "aperture", "aperture5", "rel", "quat", "grip"):
                    out[key][j, s] = out[key][src, s]
    return out


# ---------------------------------------------------------------------------------------------------------- segments
def auto_segments(F: dict) -> list[dict]:
    S = resample(F, float(F["t"][0]), float(F["t"][-1]))
    meas = S["valid"] == 1
    sp = np.zeros_like(S["valid"])
    sp[1:] = np.linalg.norm(np.diff(S["wrist"], axis=0), axis=2) * FPS_OUT
    moving = (meas & (sp > 0.15)).any(1)
    close = meas.all(1) & (np.linalg.norm(S["wrist"][:, 0] - S["wrist"][:, 1], axis=1) < 0.35)
    act = np.convolve((moving | close).astype(float), np.ones(10) / 10, "same") >= 0.3
    segs, start, last = [], None, None
    for j, a in enumerate(act):
        if a:
            if start is None:
                start = j
            elif last is not None and (j - last) / FPS_OUT > 1.5:
                segs.append((start, last))
                start = j
            last = j
    if start is not None:
        segs.append((start, last))
    tt = S["t"]
    return [{"t0": round(float(tt[a]), 2), "t1": round(float(tt[b]), 2), "action": "auto"} for a, b in segs
            if (b - a) / FPS_OUT >= 2.0]


def parse_segments(s: str) -> list[dict]:
    out = []
    for part in s.split(","):
        rng, _, lab = part.partition(":")
        a, b = rng.split("-")
        out.append({"t0": float(a), "t1": float(b), "action": lab or "unlabelled"})
    return out


# ------------------------------------------------------------------------------------------------------------ sheets
def draw(im: np.ndarray, d: dict, i: int, valid: np.ndarray) -> None:
    kp = d["pose"][i]
    for a, b in COCO_BONES:
        if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
            cv2.line(im, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])), (60, 200, 60), 2)
    for s, col in ((0, (255, 140, 0)), (1, (0, 0, 255))):
        if not valid[i, s]:
            continue
        p = d["kp2d"][i, s]
        for a, b in BONES:
            cv2.line(im, tuple(map(int, p[a])), tuple(map(int, p[b])), col, 2)
        for j in (4, 8, 12, 16, 20):
            cv2.circle(im, tuple(map(int, p[j])), 3, (255, 255, 255), -1)


def sheet(video: Path, d: dict, F: dict, seg: dict, out: Path, n_tiles: int = 24, cols: int = 6) -> None:
    """Frames of one segment with skeletons, cropped to the area the person's hands and body used."""
    sel = (d["t"] >= seg["t0"]) & (d["t"] <= seg["t1"])
    idx = np.where(sel)[0]
    if not len(idx):
        return
    W, H = d["size"]
    pts = [d["kp2d"][i, s] for i in idx for s in (0, 1) if F["valid"][i, s]]
    pts += [d["pose"][i][d["pose"][i][:, 2] > 0.3, :2] for i in idx if not np.isnan(d["pose"][i, 0, 2])]
    if pts:
        P = np.concatenate(pts)
        x0, y0 = np.percentile(P, 2, 0) - 60
        x1, y1 = np.percentile(P, 98, 0) + 60
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    pick = set(idx[np.linspace(0, len(idx) - 1, min(n_tiles, len(idx))).astype(int)].tolist())
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(d["frame"][idx[0]]))
    want = {int(d["frame"][i]): i for i in pick}
    f = int(d["frame"][idx[0]])
    tiles = []
    tw = 320
    while want and f <= int(d["frame"][idx[-1]]):
        if not cap.grab():
            break
        if f in want:
            i = want.pop(f)
            _, im = cap.retrieve()
            draw(im, d, i, F["valid"])
            im = im[int(y0):int(y1), int(x0):int(x1)]
            im = cv2.resize(im, (tw, max(1, int(tw * im.shape[0] / im.shape[1]))))
            g = " ".join(f"{'LR'[s]}:{F['grip'][i, s] or '-'}" for s in (0, 1))
            cv2.putText(im, f"{d['t'][i]:.1f}s {g}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(im)
        f += 1
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


# ------------------------------------------------------------------------------------------------------------ export
def state_names() -> list[str]:
    names = []
    for side in SIDES:
        names += [f"{side}.wrist.{a}" for a in "xyz"] + [f"{side}.wrist.q{a}" for a in "wxyz"]
        names += [f"{side}.flex.{f}.{j}" for f in FINGERS for j in ("mcp", "pip", "dip")]
        names += [f"{side}.aperture"] + [f"{side}.kp{k}.{a}" for k in range(21) for a in "xyz"]
    return names


def action_names() -> list[str]:
    return [n for n in state_names() if ".kp" not in n]


def episode_arrays(S: dict) -> tuple[np.ndarray, np.ndarray]:
    m = len(S["t"])
    st = []
    for s in (0, 1):
        st += [S["wrist"][:, s], S["quat"][:, s], S["flex"][:, s], S["aperture"][:, s, None],
               S["rel"][:, s].reshape(m, 63)]
    state = np.nan_to_num(np.concatenate(st, 1)).astype(np.float32)
    keep = [i for i, n in enumerate(state_names()) if ".kp" not in n]
    act = np.concatenate([state[1:, keep], state[-1:, keep]], 0)
    return state, act


def export(ds: Path, vid: str, url: str, info: dict, episodes: list[tuple[dict, dict]], calib: dict | None,
           res: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (ds / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (ds / "meta").mkdir(parents=True, exist_ok=True)
    tasks: dict[str, int] = {}
    ep_meta = []
    gi = 0
    for e, (seg, S) in enumerate(episodes):
        task = f"{seg['action']} (human motion from video, not robot data)"
        ti = tasks.setdefault(task, len(tasks))
        state, act = episode_arrays(S)
        m = len(state)
        tbl = pa.table({
            "observation.state": pa.array(list(state), type=pa.list_(pa.float32())),
            "observation.valid": pa.array(list(S["valid"].astype(np.float32)), type=pa.list_(pa.float32())),
            "observation.grip": pa.array([list(g) for g in S["grip"]], type=pa.list_(pa.string())),
            "action": pa.array(list(act), type=pa.list_(pa.float32())),
            "timestamp": pa.array((np.arange(m) / FPS_OUT).astype(np.float32)),
            "video_time": pa.array(S["t"].astype(np.float32)),
            "frame_index": pa.array(np.arange(m, dtype=np.int64)),
            "episode_index": pa.array(np.full(m, e, np.int64)),
            "index": pa.array(np.arange(gi, gi + m, dtype=np.int64)),
            "task_index": pa.array(np.full(m, ti, np.int64)),
        })
        pq.write_table(tbl, ds / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
        gi += m
        ep_meta.append({"episode_index": e, "tasks": [task], "length": m, "video_t0": seg["t0"], "video_t1": seg["t1"],
                        "label": seg.get("label", ""), "measured_share": {
                            side: float(np.mean(S["valid"][:, s] == 1)) for s, side in enumerate(SIDES)}})
    frame = ("bed: origin at the mattress-top head-near corner, x head->foot along the near side, z up, y = z x x "
             f"({calib['y_axis']}), metres" if calib
             else "camera: x right, y down, z forward, metres (no bed calibration given)")
    info_out = {
        "codebase_version": "v2.1", "robot_type": "human (two hands, video)", "fps": FPS_OUT,
        "total_episodes": len(episodes), "total_frames": gi, "total_tasks": len(tasks), "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [len(state_names())], "names": state_names()},
            "observation.valid": {"dtype": "float32", "shape": [2], "names": list(SIDES)},
            "observation.grip": {"dtype": "string", "shape": [2], "names": list(SIDES)},
            "action": {"dtype": "float32", "shape": [len(action_names())], "names": action_names()},
            "timestamp": {"dtype": "float32", "shape": [1]}, "video_time": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]}, "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]}, "task_index": {"dtype": "int64", "shape": [1]}},
        "note": "HUMAN MOTION, NOT ROBOT DATA. Tracked from a public video with WiLoR (hands) and YOLOv8-pose (body); "
                "positions are estimates (hand depth from hand size, about +-10-15 %). action = the next step's wrist "
                "pose, finger flexions and aperture. observation.valid: 1 measured, 0.5 interpolated, 0 held.",
        "frame": frame,
        "wrist_frame": "x wrist->middle knuckle, z out of the palm, y = z cross x (same for both hands)",
        "flexion": "rad, angle between consecutive bones: thumb CMC/MCP/IP, fingers MCP/PIP/DIP; 0 = straight",
        "source": {"url": url, "video_id": vid, "title": info.get("title"), "channel": info.get("channel"),
                   "licence": info.get("license") or "standard YouTube licence: video not redistributed, derived "
                   "numbers only", "tracked_resolution": res},
        "calibration": None if calib is None else {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                   for k, v in calib.items()},
    }
    (ds / "meta" / "info.json").write_text(json.dumps(info_out, indent=1))
    (ds / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_meta))
    (ds / "meta" / "tasks.jsonl").write_text("".join(json.dumps({"task_index": i, "task": t}) + "\n"
                                                     for t, i in tasks.items()))


# -------------------------------------------------------------------------------------------------------------- main
def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["size"] = tuple(int(v) for v in d["size"])
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url")
    ap.add_argument("--segments", help="t0-t1[:label],... seconds; default: detected hand activity")
    ap.add_argument("--track-segments", help="track only these t0-t1,... (default the whole video)")
    ap.add_argument("--res", type=int, default=480, help="max video height to download (default 480)")
    ap.add_argument("--remote", default="gpu4070", help='ssh host with the tracker venv; "" = run here')
    ap.add_argument("--remote-dir", default="C:/r1ai/collect")
    ap.add_argument("--root", default=str(Path.home() / "projects" / "bedmaking-videos"))
    ap.add_argument("--bed", help='mattress-top corners "x,y;x,y;x,y;x,y": head-near, head-far, foot-far, foot-near')
    ap.add_argument("--bed-length", type=float, default=2.0)
    ap.add_argument("--retrack", action="store_true")
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()

    vid = video_id(a.url)
    root = Path(os.path.expanduser(a.root)) / vid
    video = download(a.url, root / "video", vid, a.res)
    info_p = root / "video" / f"{vid}.info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    hands = root / "out" / f"{vid}.{a.res}.hands.npz"
    track(video, hands, a.remote, a.remote_dir, a.track_segments, a.retrack)
    d = load(hands)
    calib = None
    if a.bed:
        corners = np.array([[float(v) for v in p.split(",")] for p in a.bed.split(";")])
        calib = bed_calibration(corners, d["size"], a.bed_length)
        print(f"bed: f={calib['focal_px']:.0f}px, {calib['length_m']:.2f} x {calib['width_m']:.2f} m, camera at "
              f"{np.round(calib['camera_in_bed_m'], 2).tolist()} m in the bed frame")
    K = calib["K"] if calib else default_K(d["size"])
    F = features(d, K, calib)
    v = F["valid"]
    print(f"{len(d['t'])} samples: left {v[:, 0].mean():.0%}, right {v[:, 1].mean():.0%}, both {v.all(1).mean():.0%}")
    segs = parse_segments(a.segments) if a.segments else auto_segments(F)
    (root / "segments.json").write_text(json.dumps(segs, indent=1))
    episodes = []
    for k, seg in enumerate(segs):
        S = resample(F, seg["t0"], seg["t1"])
        episodes.append((seg, S))
        both = float(np.mean((S["valid"] == 1).all(1)))
        print(f"segment {k}: {seg['t0']:.1f}-{seg['t1']:.1f} s {seg['action']}: both hands measured {both:.0%}")
        if not a.no_sheets:
            sheet(video, d, F, seg, root / "sheets" / f"seg{k:02d}_{seg['action']}.jpg")
    try:
        import pyarrow  # noqa: F401
    except ImportError:   # the hands file and the sheets are already written; only the LeRobot dataset needs it
        print(f"no pyarrow: LeRobot export skipped (uv pip install pyarrow); sheets: {root / 'sheets'}")
        return
    export(root / "lerobot", vid, f"https://www.youtube.com/watch?v={vid}", info, episodes, calib, a.res)
    print(f"dataset: {root / 'lerobot'}; sheets: {root / 'sheets'}")


if __name__ == "__main__":
    main()
