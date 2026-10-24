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


WAVE_TEXT = {
    "wave1": ("raised, upper arm out to the side at shoulder height, forearm tilted about 35 degrees OUTWARD away from the head, "
              "so the open hand is well outside the line of the shoulder"),
    "wave2": ("raised, upper arm out to the side at shoulder height, forearm tilted about 30 degrees INWARD toward the head, "
              "so the open hand is right above the top of the head"),
}


def wave_prompt(view: str) -> str:
    return (
        "Edit this photograph. Keep exactly the same person, face, hair, clothes, shoes, the same plain green background, "
        "the same camera, framing and size of the person. Change only the pose: the person waves hello at the camera with "
        "their right hand (on the left side of the picture): right arm %s, hand above the head, open palm facing the camera. "
        "The left arm hangs relaxed. Photorealistic." % WAVE_TEXT[view]
    )


def generate_wave(c, look: str, view: str, raw_dir: Path) -> Path:
    """A waving frame of an existing look, made by editing its front photo (same person, same scale)."""
    from google.genai import types

    out = raw_dir / ("%s_%s.png" % (look, view))
    if out.exists():
        return out
    src = raw_dir / ("%s_front.png" % look)
    p = wave_prompt(view)
    r = c.models.generate_content(
        model=MODEL, contents=[types.Part.from_bytes(data=src.read_bytes(), mime_type="image/png"), p],
        config=types.GenerateContentConfig(response_modalities=["IMAGE"], image_config=types.ImageConfig(aspect_ratio="9:16")),
    )
    for part in r.candidates[0].content.parts:
        if part.inline_data:
            out.write_bytes(part.inline_data.data)
            out.with_suffix(".prompt").write_text(p)
            return out
    raise RuntimeError("%s %s: no image in the answer" % (look, view))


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


def _alpha(raw: Path) -> np.ndarray:
    a = np.asarray(Image.open(raw).convert("RGB"), np.float32) / 255.0
    green = a[..., 1] - np.maximum(a[..., 0], a[..., 2])
    border = np.concatenate([green[:8].ravel(), green[-8:].ravel(), green[:, :8].ravel(), green[:, -8:].ravel()])
    bg = float(np.median(border))
    return np.clip((bg * 0.6 - green) / (bg * 0.4 + 1e-6), 0, 1)


def _body_px(raw: Path) -> float:
    """Nose-to-ankle height in pixels (MediaPipe pose): the person's scale, whatever the arms do."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    from r1ai.mimic.run import model_path

    rgb = np.asarray(Image.open(raw).convert("RGB"))
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path("full"))), running_mode=vision.RunningMode.IMAGE))
    k = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).pose_landmarks[0]
    return ((k[27].y + k[28].y) / 2 - k[0].y) * rgb.shape[0]


def key_wave(raw: Path, front_raw: Path, dst: Path) -> None:
    """Key a waving frame like key(), but at the person's own scale (the raised hand makes the box taller, not
    the person bigger) and centred on the legs, so the body stays put while the arm moves. The image editor
    may rescale the person a little, so the scale comes from the pose (nose to ankles) in both photos.
    The sidecar <dst>.json records the box height relative to the person's height."""
    import json

    key(raw, dst, keep_box=True)
    fa = _alpha(front_raw) > 0.5
    fys = np.nonzero(fa.any(1))[0]
    front_h = (fys[-1] - fys[0] + 1) * _body_px(raw) / _body_px(front_raw)  # the person's height in this photo
    wa = _alpha(raw) > 0.5
    wys = np.nonzero(wa.any(1))[0]
    y0, y1 = wys[0], wys[-1] + 1
    legs = wa[int(y1 - 0.3 * front_h):y1]
    xs = np.nonzero(legs.any(0))[0]
    cx = (xs[0] + xs[-1]) / 2.0
    cols = np.nonzero(wa.any(0))[0]
    half = max(cx - cols[0], cols[-1] - cx) + 4
    im = Image.open(dst)  # full-size keyed RGBA from key(keep_box=True)
    im = im.crop((int(cx - half), int(y0), int(cx + half), int(y1)))
    h_px = round(SPRITE_H * (y1 - y0) / front_h)
    im = im.resize((max(1, round(im.width * h_px / im.height)), h_px), Image.LANCZOS)
    im.save(dst)
    dst.with_suffix(".json").write_text(json.dumps({"height_ratio": round((y1 - y0) / front_h, 4)}))


def key(raw: Path, dst: Path, keep_box: bool = False) -> None:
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
    rgba = np.concatenate([rgb, alpha[..., None]], -1)
    if keep_box:  # the caller crops and scales
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA").save(dst)
        return
    rgba = rgba[y0:y1, x0:x1]
    im = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
    im = im.resize((max(1, round(im.width * SPRITE_H / im.height)), SPRITE_H), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--looks", nargs="*", default=sorted(LOOKS) + sorted(ANIMALS))
    ap.add_argument("--views", nargs="*", default=list(VIEWS))
    ap.add_argument("--key-only", action="store_true")
    ap.add_argument("--waves", nargs="*", default=[], help="also make waving frames (wave1, wave2) of these looks, from their front photo")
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
    waves = [(lk, v) for lk in args.waves for v in ("wave1", "wave2")]
    if waves and not args.key_only:
        missing = [(lk, v) for lk, v in waves if not (raw_dir / ("%s_%s.png" % (lk, v))).exists()]
        print("editing %d waving frames (~$%.2f)" % (len(missing), COST_PER_IMAGE * len(missing)), flush=True)
        c = client() if missing else None
        for lk, v in missing:
            try:
                print("ok", generate_wave(c, lk, v, raw_dir).name, flush=True)
            except Exception as e:
                print("FAILED", e, flush=True)
    for lk, v in waves:
        raw = raw_dir / ("%s_%s.png" % (lk, v))
        if raw.exists():
            key_wave(raw, raw_dir / ("%s_front.png" % lk), CACHE / ("%s_%s.png" % (lk, v)))
            print("keyed", lk, v)
    for lk, v in todo:
        if args.waves and lk not in args.waves and not args.looks:
            continue
        raw = raw_dir / ("%s_%s.png" % (lk, v))
        if raw.exists():
            try:
                key(raw, CACHE / ("%s_%s.png" % (lk, v)))
                print("keyed", lk, v)
            except Exception as e:
                print("key failed", lk, v, e)


if __name__ == "__main__":
    main()
