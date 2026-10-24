#!/usr/bin/env python3
"""Make the simulator's people sprites: AI-generated full-body people who don't exist, keyed out.

    uv run python scripts/sim_people.py                 # generate what's missing (needs the generator, see below)
    uv run python scripts/sim_people.py --looks p01 p02 --views front
    uv run python scripts/sim_people.py --key-only      # re-key the raw images already downloaded

Each look in r1ai/simworld/people.py LOOKS (and each animal in ANIMALS) is generated per view (front, back, side) on a plain green
backdrop, then keyed to RGBA, cropped from head to soles and saved as
~/.cache/r1ai/sim-assets/people/<look>_<view>.png (R1AI_SIM_ASSETS overrides the root). The raw image
and its prompt stay next to it under raw/. Nothing here goes into git.

Generator: Gemini 2.5 Flash Image on Vertex AI with the application-default credentials the vision
panel already uses (`gcloud auth application-default login`; about $0.039 per image, billed to the
Google Cloud project). No key is stored anywhere. Without the cache, the simulator draws procedural
people instead.
Never use photos of real people (e.g. crops from robot frames) as sprites.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from r1ai.simworld.people import ANIMALS, CACHE, LOOKS, VIEWS  # noqa: E402

MODEL = os.environ.get("R1AI_IMAGE_MODEL", "gemini-2.5-flash-image")
COST_PER_IMAGE = 0.039  # USD, 1290 output tokens at $30 per million (Vertex list price, 2026-10)
VIEW_TEXT = {
    "front": "standing upright facing the camera, looking slightly to the side",
    "back": "standing upright seen from directly behind, facing away from the camera, back of the head visible",
    "side": "standing upright seen exactly in profile from the side, facing to the left of the frame",
}
SPRITE_H = 720  # px, head to sole


ANIMAL_VIEW = {
    "front": "standing on all four legs facing the camera",
    "back": "standing on all four legs seen from directly behind, facing away from the camera",
    "side": "standing on all four legs seen exactly from the side, facing to the left of the frame",
}


def prompt(look: str, view: str) -> str:
    if look in ANIMALS:
        return (
            "Generate a photograph of a %s, %s. The whole dog from ears to paws and tail is visible with space around it. "
            "Studio shot on a plain, evenly lit, uniform pure green chroma-key background, no floor visible, no shadow on the "
            "background, sharp focus, photorealistic, 50mm lens." % (ANIMALS[look]["desc"], ANIMAL_VIEW[view])
        )
    return (
        "Generate a photograph of a full-body %s, %s, at a business conference. The whole body from the top of the head "
        "to the shoes is visible with space around it, arms relaxed, natural pose. Studio shot on a plain, evenly lit, "
        "uniform pure green chroma-key background, no floor visible, no shadow on the background, sharp focus, realistic "
        "skin and fabric, photorealistic, 50mm lens." % (LOOKS[look]["desc"], VIEW_TEXT[view])
    )


def client():
    from google import genai

    from r1ai.vision import LOCATION, _project

    return genai.Client(vertexai=True, project=_project(), location=LOCATION)


def generate(c, look: str, view: str, raw_dir: Path) -> Path:
    from google.genai import types

    out = raw_dir / ("%s_%s.png" % (look, view))
    if out.exists():
        return out
    p = prompt(look, view)
    r = c.models.generate_content(
        model=MODEL, contents=p,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"], image_config=types.ImageConfig(aspect_ratio="4:3" if look in ANIMALS else "9:16")),
    )
    for part in r.candidates[0].content.parts:
        if part.inline_data:
            out.write_bytes(part.inline_data.data)
            out.with_suffix(".prompt").write_text(p)
            return out
    raise RuntimeError("%s %s: no image in the answer" % (look, view))


def key(raw: Path, dst: Path) -> None:
    """Green-screen key: alpha from how much greener than red/blue a pixel is, then despill and crop."""
    a = np.asarray(Image.open(raw).convert("RGB"), np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    # how much greener than red/blue the backdrop is (from the image border; the backdrop has a gradient,
    # so key on green dominance, not on one backdrop colour)
    green = g - np.maximum(r, b)
    border = np.concatenate([green[:8].ravel(), green[-8:].ravel(), green[:, :8].ravel(), green[:, -8:].ravel()])
    bg_green = float(np.median(border))
    alpha = np.clip((bg_green * 0.6 - green) / (bg_green * 0.4 + 1e-6), 0, 1)
    # despill: no channel-green halo on hair and edges
    g2 = np.minimum(g, np.maximum(r, b) + 0.03)
    rgb = np.stack([r, np.where(alpha < 0.98, g2, g), b], -1)
    # keep only the biggest blob's rows/cols (drop stray specks)
    mask = alpha > 0.5
    ys, xs = np.nonzero(mask)
    if len(ys) < 1000:
        raise RuntimeError("keying found no person in %s" % raw)
    y0, y1 = np.percentile(ys, 0.05), np.percentile(ys, 99.98)
    x0, x1 = np.percentile(xs, 0.1), np.percentile(xs, 99.9)
    y0, y1, x0, x1 = int(y0), int(y1) + 1, max(int(x0) - 4, 0), min(int(x1) + 5, a.shape[1])
    rgba = np.concatenate([rgb, alpha[..., None]], -1)[y0:y1, x0:x1]
    im = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
    im = im.resize((max(1, round(im.width * SPRITE_H / im.height)), SPRITE_H), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--looks", nargs="*", default=sorted(LOOKS) + sorted(ANIMALS))
    ap.add_argument("--views", nargs="*", default=list(VIEWS))
    ap.add_argument("--key-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    raw_dir = CACHE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    todo = [(lk, v) for lk in args.looks for v in args.views]
    if not args.key_only:
        missing = [(lk, v) for lk, v in todo if not (raw_dir / ("%s_%s.png" % (lk, v))).exists()]
        print("generating %d images with %s (~$%.2f)" % (len(missing), MODEL, COST_PER_IMAGE * len(missing)), flush=True)
        c = client() if missing else None  # one client, created before the threads share it
        with ThreadPoolExecutor(args.jobs) as ex:
            for fut in [ex.submit(generate, c, lk, v, raw_dir) for lk, v in missing]:
                try:
                    print("ok", fut.result().name, flush=True)
                except Exception as e:
                    print("FAILED", e, flush=True)
    for lk, v in todo:
        raw = raw_dir / ("%s_%s.png" % (lk, v))
        if raw.exists():
            try:
                key(raw, CACHE / ("%s_%s.png" % (lk, v)))
                print("keyed", lk, v)
            except Exception as e:
                print("key failed", lk, v, e)


if __name__ == "__main__":
    main()
