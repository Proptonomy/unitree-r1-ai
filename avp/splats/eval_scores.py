"""Score Brush's held-out renders against the photos they were never trained on.

    sim/household/.venv/bin/python avp/splats/eval_scores.py DATA EVAL_DIR [--sheet OUT.jpg]

DATA is prep_scan.py's folder, EVAL_DIR Brush's eval_<step>/ (one PNG per held-out photo). Prints PSNR as it stands and after a per-channel gain
to the photo (a photo's auto exposure isn't something a viewer can reproduce, so the second number is the fairer one for geometry).
The pipeline's own best on another home was 23.1 dB held out (aligned), judged not photoreal: these numbers aren't a claim of photorealism either.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def psnr(a: np.ndarray, b: np.ndarray, keep: np.ndarray) -> float:
    return float(-10 * np.log10(np.mean(((a - b) ** 2)[keep]) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("--sheet", type=Path)
    a = ap.parse_args()
    raw, aligned, rows, names = [], [], [], []
    for f in sorted(a.eval_dir.glob("*.png")):
        photo = a.data / "images" / (f.stem + ".jpg")
        if not photo.exists():
            continue
        r = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0
        p = np.asarray(Image.open(photo).convert("RGB").resize((r.shape[1], r.shape[0])), np.float32) / 255.0
        mask = a.data / "masks" / (f.stem + ".png")  # people are not scored: they were left out of training on purpose
        keep = np.ones(r.shape[:2], bool)
        if mask.exists():
            keep = np.asarray(Image.open(mask).convert("L").resize((r.shape[1], r.shape[0]))) > 128
        raw.append(psnr(r, p, keep))
        g = (r[keep] * p[keep]).sum(0) / np.maximum((r[keep] * r[keep]).sum(0), 1e-6)
        aligned.append(psnr(np.clip(r * g, 0, 1), p, keep))
        names.append(f.stem)
        rows.append((p, r))
    print(f"{len(raw)} held-out photos: PSNR {np.mean(raw):.2f} dB raw, {np.mean(aligned):.2f} dB gain-aligned; worst {np.min(aligned):.2f}, best {np.max(aligned):.2f}")
    if a.sheet and rows:
        pick = np.argsort(aligned)
        chosen = [pick[0], pick[len(pick) // 4], pick[len(pick) // 2], pick[3 * len(pick) // 4], pick[-1]]
        cols = []
        for i in chosen:
            p, r = rows[i]
            pair = np.concatenate([p, r], 0)  # photo above, render below
            cols.append(pair[::2, ::2])
        Image.fromarray((np.concatenate(cols, 1) * 255).astype(np.uint8)).save(a.sheet, quality=90)
        print("sheet (photo above render; worst to best):", a.sheet, [names[i] for i in chosen])


if __name__ == "__main__":
    main()
