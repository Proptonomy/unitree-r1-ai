"""Procedural textures for the venue: polished marble, wood panels, stone cladding, curtains, a city facade.

All are generated once from a fixed seed (no image files, nothing copyrighted). Values are linear-ish
RGB floats in 0..1 (emissive surfaces like the outside go above 1 and are tone-mapped later).
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MARBLE_M = 4.8  # metres covered by one repeat of the marble texture
MARBLE_PX = 1024


def _noise(rng: np.random.Generator, size: int, octaves: int, base: int = 4, persistence: float = 0.55) -> np.ndarray:
    """Fractal value noise, tileable, in roughly 0..1."""
    out = np.zeros((size, size), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        if n > size:
            break
        g = rng.random((n, n)).astype(np.float32)
        g = np.pad(g, 1, mode="wrap")  # tileable: resize the wrapped grid, then crop
        img = Image.fromarray(g).resize(((n + 2) * size // n,) * 2, Image.BICUBIC)
        a = np.asarray(img)[size // n: size // n + size, size // n: size // n + size]
        out += amp * a
        total += amp
        amp *= persistence
    out /= total
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


def _blur_wrap(a: np.ndarray, r: int) -> np.ndarray:
    """Box blur (twice, so roughly Gaussian) that wraps around: keeps the texture tileable."""
    for _ in range(2):
        for ax in (0, 1):
            a = sum(np.roll(a, k, axis=ax) for k in range(-r, r + 1)) / (2 * r + 1)
    return a


@functools.lru_cache(maxsize=None)
def marble() -> List[np.ndarray]:
    """Cream marble ('crema marfil'-like) with soft clouds and thin veins, as a mip pyramid [full, 1/2, ...]."""
    rng = np.random.default_rng(7)
    n = MARBLE_PX
    clouds = _noise(rng, n, 7, base=4)
    warp = _noise(rng, n, 6, base=2)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    # veins: thin lines where a warped diagonal sine crosses zero
    v = np.sin((xx * 3 + yy * 5) * 2 * np.pi + warp * 9.0)
    veins = np.exp(-(v / 0.1) ** 2) * (0.15 + 0.45 * _noise(rng, n, 5, base=8))
    veins = _blur_wrap(veins, 2)
    fine = _noise(rng, n, 8, base=32)
    base = np.array([0.80, 0.72, 0.58], np.float32)  # warm beige
    light = np.array([0.90, 0.85, 0.74], np.float32)
    vein = np.array([0.62, 0.50, 0.36], np.float32)
    t = np.clip(clouds * 1.4 - 0.2, 0, 1)[..., None]
    rgb = base * (1 - t) + light * t
    blotch = _noise(rng, n, 6, base=16)[..., None]  # the small fossil-like mottling of crema marble
    rgb *= 0.95 + 0.1 * blotch
    rgb = rgb * (1 - 0.3 * veins[..., None]) + vein * 0.3 * veins[..., None]
    rgb *= (0.96 + 0.05 * fine)[..., None]
    return _mips(rgb.astype(np.float32), 5)


def _mips(rgb: np.ndarray, levels: int) -> List[np.ndarray]:
    out = [rgb]
    for _ in range(levels - 1):
        a = out[-1]
        h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        a = a[:h, :w]
        out.append(((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * 0.25).astype(np.float32))
    return out


WOOD_M = (2.4, 3.6)  # one repeat: width x height in metres


@functools.lru_cache(maxsize=None)
def wood() -> np.ndarray:
    """Warm orange-brown veneer panels (1.2 m wide, as on the venue walls and pillars), 200 px/m."""
    rng = np.random.default_rng(11)
    w, h = int(WOOD_M[0] * 200), int(WOOD_M[1] * 200)
    grain_n = _noise(rng, 512, 6, base=4)
    g = np.asarray(Image.fromarray(grain_n).resize((w, h), Image.BICUBIC))
    xx = np.arange(w, dtype=np.float32)[None, :] / 200.0
    yy = np.arange(h, dtype=np.float32)[:, None] / 200.0
    rings = 0.5 + 0.5 * np.sin(xx * 25 + g * 10 + np.sin(yy * 1.3) * 2)
    base = np.array([0.56, 0.3, 0.15], np.float32)
    rgb = base[None, None, :] * (0.92 + 0.08 * rings[..., None]) * (0.9 + 0.15 * g[..., None])
    panel = np.floor(xx / 1.2)
    rgb *= (0.93 + 0.07 * ((panel * 37 % 5) / 4.0))[..., None]  # each panel a slightly different veneer
    seam = (np.abs(((xx + 0.6) % 1.2) - 0.6) > 0.596) | (np.abs(((yy + 0.6) % 1.2) - 0.6) > 0.597)
    rgb = np.where(np.broadcast_to(seam[..., None], rgb.shape), rgb * 0.45, rgb)
    return rgb.astype(np.float32)


STONE_M = (2.4, 1.2)


@functools.lru_cache(maxsize=None)
def stone() -> np.ndarray:
    """Light grey-beige stone cladding (lower part of the pillars and walls), 200 px/m."""
    rng = np.random.default_rng(13)
    w, h = int(STONE_M[0] * 200), int(STONE_M[1] * 200)
    n = np.asarray(Image.fromarray(_noise(rng, 512, 7, base=4)).resize((w, h), Image.BICUBIC))
    base = np.array([0.7, 0.67, 0.6], np.float32)
    rgb = base[None, None, :] * (0.9 + 0.14 * n[..., None])
    xx = np.arange(w)[None, :] / 200.0
    yy = np.arange(h)[:, None] / 200.0
    seam = (np.abs(((xx + 0.3) % 0.6) - 0.3) > 0.296) | (yy > 1.19)
    rgb = np.where(np.broadcast_to(seam[..., None], rgb.shape), rgb * 0.6, rgb)
    return rgb.astype(np.float32)


@functools.lru_cache(maxsize=None)
def facade() -> np.ndarray:
    """What is seen through the glass: a pale modern office block with window rows, sky above, plaza below.

    Covers 40 m x 30 m at 20 px/m; z = 0 (outside ground) is at row FACADE_Z0_ROW (z runs 20 m at the top to -10 m at the bottom).
    Emissive: values up to ~2 so it blows out like the real window views.
    """
    rng = np.random.default_rng(17)
    w, h = 800, 600
    img = np.zeros((h, w, 3), np.float32)
    zz = 20.0 - (np.arange(h, dtype=np.float32) + 0.5) / 20.0  # metres above outside ground
    xx = (np.arange(w, dtype=np.float32) + 0.5) / 20.0
    sky = np.array([1.5, 1.55, 1.7], np.float32)
    img[:] = sky
    # building: 0..14 m high, white concrete floor bands and long window rows, mullions every 1.6 m
    bld = (zz < 14.0)[:, None] & np.ones((1, w), bool)
    concrete = np.array([1.25, 1.25, 1.3], np.float32)
    glass_c = np.array([0.55, 0.6, 0.72], np.float32)
    win = ((zz % 3.2) > 0.9)[:, None] & ((xx % 1.6) > 0.12)[None, :]
    bimg = np.where(win[..., None], glass_c, concrete)
    bimg *= (0.9 + 0.15 * rng.random((1, w, 1))).astype(np.float32)
    img = np.where(bld[..., None], bimg, img)
    ground = (zz < 0.0)[:, None]
    plaza = np.array([0.95, 0.95, 1.0], np.float32)
    img = np.where(np.broadcast_to(ground[..., None], img.shape), plaza, img)
    # round shrubs in planters along the building's foot
    cx = np.round(xx / 6.0) * 6.0
    shrub = ((xx[None, :] - cx[None, :]) ** 2 / 1.4 ** 2 + (zz[:, None] - 0.9) ** 2 / 1.1 ** 2) < 1.0
    img = np.where(shrub[..., None], np.array([0.32, 0.42, 0.36], np.float32), img)
    planter = (zz[:, None] < 0.5) & (zz[:, None] > 0.0) & (np.abs(xx[None, :] - cx[None, :]) < 1.6)
    img = np.where(planter[..., None], np.array([0.6, 0.6, 0.62], np.float32), img)
    return img.astype(np.float32)


FACADE_PX_M = 20.0
FACADE_Z0_ROW = 400  # row of z = 0


@functools.lru_cache(maxsize=None)
def curtain() -> np.ndarray:
    """Heavy dark-navy curtain folds, 1D profile across 1 m (200 px)."""
    x = np.arange(200, dtype=np.float32) / 200.0
    fold = 0.6 + 0.4 * np.sin(x * 2 * np.pi * 6) ** 2
    base = np.array([0.07, 0.08, 0.14], np.float32)
    return (base[None, :] * fold[:, None]).astype(np.float32)


@functools.lru_cache(maxsize=None)
def banner(seed: int, w_px: int = 170, h_px: int = 384) -> np.ndarray:
    """A made-up roll-up banner: colour block, headline bars, a QR-like square, small print. No real brands."""
    rng = np.random.default_rng(seed)
    palettes = [
        ((236, 92, 40), (255, 255, 255), (30, 30, 40)),
        ((255, 255, 255), (20, 90, 200), (25, 25, 30)),
        ((25, 55, 120), (255, 255, 255), (250, 200, 40)),
        ((245, 245, 245), (210, 40, 60), (40, 40, 40)),
        ((30, 30, 35), (90, 200, 220), (255, 255, 255)),
    ]
    bg, fg, ac = palettes[seed % len(palettes)]
    im = Image.new("RGB", (w_px, h_px), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w_px, 40], fill=ac)
    d.ellipse([10, 8, 34, 32], fill=fg)
    y = 70
    for _ in range(3):  # headline: thick bars like big letters
        ww = int(w_px * rng.uniform(0.55, 0.85))
        d.rectangle([12, y, 12 + ww, y + 16], fill=fg)
        y += 26
    y += 10
    for _ in range(6):
        ww = int(w_px * rng.uniform(0.4, 0.8))
        d.rectangle([12, y, 12 + ww, y + 5], fill=ac)
        y += 13
    q = 56
    qx, qy = w_px - q - 14, h_px - q - 70
    d.rectangle([qx, qy, qx + q, qy + q], fill=(255, 255, 255))
    cells = rng.random((7, 7)) > 0.5
    for i in range(7):
        for j in range(7):
            if cells[i, j]:
                d.rectangle([qx + 4 + j * 7, qy + 4 + i * 7, qx + 10 + j * 7, qy + 10 + i * 7], fill=(0, 0, 0))
    d.rectangle([0, h_px - 46, w_px, h_px], fill=ac)
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    return (np.asarray(im, np.float32) / 255.0) ** 2.2 * 1.1  # printed banners are lit: a little bright


# -- outdoors (the plaza) ---------------------------------------------------------------------
OUTDOOR_CACHE = Path(os.environ.get("R1AI_SIM_ASSETS", Path.home() / ".cache" / "r1ai" / "sim-assets")) / "outdoor"

# Our own defaults; scripts/sim_outdoor_palette.py can replace them with colours sampled from empty
# surfaces of a reference photo (kept in the cache, out of git).
OUTDOOR_DEFAULTS: Dict[str, Tuple[float, float, float]] = {
    "paving": (0.56, 0.57, 0.58),  # grey granite setts
    "stone": (0.86, 0.79, 0.68),  # beige stone cladding on pillars and walls
    "plinth": (0.55, 0.53, 0.5),  # darker granite base
    "hedge": (0.22, 0.32, 0.14),
    "planter": (0.3, 0.25, 0.2),
    "bollard": (0.24, 0.25, 0.26),
    "chair_white": (0.9, 0.9, 0.88),
    "shop_glass": (0.12, 0.14, 0.15),
    "bar_interior": (0.55, 0.38, 0.22),
}


@functools.lru_cache(maxsize=None)
def outdoor_palette() -> Dict[str, Tuple[float, float, float]]:
    pal = dict(OUTDOOR_DEFAULTS)
    p = OUTDOOR_CACHE / "palette.json"
    if p.exists():
        try:
            for k, v in json.loads(p.read_text()).items():
                if k in pal:
                    pal[k] = tuple(float(c) for c in v["mean"])  # type: ignore[assignment]
        except (OSError, ValueError, KeyError):
            pass
    return pal


GRANITE_M = 1.0  # one repeat of the speckle texture
SETT = (0.32, 0.16)  # m, granite setts (long side along x), laid in running rows with joints


@functools.lru_cache(maxsize=None)
def granite() -> List[np.ndarray]:
    """Speckled grey granite (black, white and grey grains) as a mip pyramid, 512 px per metre."""
    rng = np.random.default_rng(23)
    n = 512
    base = np.array(outdoor_palette()["paving"], np.float32)
    grain = rng.random((n, n)).astype(np.float32)
    dark = (grain < 0.12).astype(np.float32)
    light = (grain > 0.9).astype(np.float32)
    dark = _blur_wrap(dark, 1)
    light = _blur_wrap(light, 1)
    cloud = _noise(rng, n, 5, base=4)
    rgb = base[None, None, :] * (0.94 + 0.1 * cloud[..., None])
    rgb = rgb * (1 - 0.55 * dark[..., None]) + 0.25 * light[..., None]
    return _mips(np.clip(rgb, 0, 1.2).astype(np.float32), 6)


@functools.lru_cache(maxsize=None)
def stone_clad() -> np.ndarray:
    """Beige limestone cladding: 1.2 x 0.6 m panels with thin joints, 200 px/m, 2.4 x 1.2 m repeat."""
    rng = np.random.default_rng(29)
    w, h = 480, 240
    base = np.array(outdoor_palette()["stone"], np.float32)
    n = np.asarray(Image.fromarray(_noise(rng, 256, 6, base=4)).resize((w, h), Image.BICUBIC))
    rgb = base[None, None, :] * (0.95 + 0.07 * n[..., None])
    xx = np.arange(w)[None, :] / 200.0
    yy = np.arange(h)[:, None] / 200.0
    panel = (np.floor(xx / 1.2) + 2 * np.floor(yy / 0.6)) % 3
    rgb *= (0.97 + 0.02 * panel)[..., None]
    seam = (np.abs(((xx + 0.6) % 1.2) - 0.6) > 0.594) | (np.abs(((yy + 0.3) % 0.6) - 0.3) > 0.295)
    rgb = np.where(np.broadcast_to(seam[..., None], rgb.shape), rgb * 0.78, rgb)
    return rgb.astype(np.float32)


STONE_CLAD_M = (2.4, 1.2)


@functools.lru_cache(maxsize=None)
def hedge() -> np.ndarray:
    """Clipped hedge: small leaves, light tips and dark holes, 300 px/m, 1 m repeat."""
    rng = np.random.default_rng(31)
    n = 300
    base = np.array(outdoor_palette()["hedge"], np.float32)
    a = _noise(rng, n, 6, base=12)
    b = _noise(rng, n, 4, base=40)
    leaf = np.clip(a * 0.6 + b * 0.6 - 0.1, 0, 1)
    rgb = base[None, None, :] * (0.45 + 1.0 * leaf[..., None])
    rgb += np.array([0.05, 0.08, 0.02], np.float32) * (b > 0.75)[..., None]
    return rgb.astype(np.float32)


@functools.lru_cache(maxsize=None)
def office_facade() -> np.ndarray:
    """Upper floors of the office blocks: beige spandrels, window bands reflecting the sky, slim railings.

    3.5 m per floor, mullions every 1.5 m; 40 px/m, a 6 x 7 m repeat (two floors).
    """
    w, h = 240, 280
    pal = outdoor_palette()
    stone = np.array(pal["stone"], np.float32)
    glass_top = np.array([0.58, 0.68, 0.76], np.float32)
    glass_bot = np.array([0.32, 0.4, 0.44], np.float32)
    zz = 7.0 - (np.arange(h) + 0.5) / 40.0  # metres within the repeat, top = 7
    xx = (np.arange(w) + 0.5) / 40.0
    fz = zz % 3.5
    win = (fz > 1.0) & (fz < 3.25)
    t = np.clip((fz - 1.0) / 2.25, 0, 1)[:, None, None]
    glass = glass_bot * (1 - t) + glass_top * t
    img = np.where(win[:, None, None], glass * np.ones((1, w, 1), np.float32), stone * np.ones((h, w, 1), np.float32))
    mull = ((xx % 1.5) < 0.06)[None, :] & win[:, None]
    img = np.where(mull[..., None], np.array([0.28, 0.3, 0.3], np.float32), img)
    rail = (np.abs(fz - 1.05) < 0.04)[:, None] & np.ones((1, w), bool)
    img = np.where(rail[..., None], np.array([0.75, 0.78, 0.8], np.float32), img)
    return img.astype(np.float32)


OFFICE_M = (6.0, 7.0)


@functools.lru_cache(maxsize=None)
def interior(kind: str) -> np.ndarray:
    """What is seen through a shop window, as a backdrop 3 m behind the glass (8 x 4 m, 50 px/m).

    "bar": warm, lit: vertical wood slats, shelves of bottles, pendant lights, dark tables.
    "shop": a dimmer interior with grey shelving.
    """
    w, h = 400, 200
    rng = np.random.default_rng(37 if kind == "bar" else 41)
    zz = 4.0 - (np.arange(h) + 0.5) / 50.0
    xx = (np.arange(w) + 0.5) / 50.0
    if kind == "bar":
        base = np.array(outdoor_palette()["bar_interior"], np.float32) * 1.15
        slat = 0.75 + 0.25 * (np.sin(xx * 2 * np.pi / 0.12) > 0)[None, :]
        img = base[None, None, :] * slat[..., None] * np.ones((h, 1, 1), np.float32)
        shelf = ((zz > 1.2) & (zz < 2.2))[:, None] & (((xx % 2.6) < 1.6))[None, :]
        bottles = rng.random((h, w)) > 0.55
        img = np.where((shelf & bottles)[..., None], np.array([0.9, 0.62, 0.3], np.float32), img)
        lamps = ((zz > 2.7) & (zz < 2.85))[:, None] & ((xx % 1.6) < 0.18)[None, :]
        img = np.where(lamps[..., None], np.array([2.6, 2.0, 1.2], np.float32), img)
        tables = (zz < 1.0)[:, None] & ((xx % 1.8) < 0.9)[None, :]
        img = np.where(tables[..., None], img * 0.35, img)
    else:
        base = np.array([0.36, 0.38, 0.4], np.float32)
        img = base[None, None, :] * np.ones((h, w, 1), np.float32)
        shelf = ((zz % 0.5) < 0.05)[:, None] & ((xx % 3.0) < 2.2)[None, :] & (zz < 2.2)[:, None]
        img = np.where(shelf[..., None], img * 0.5, img)
        lights = ((zz > 3.3) & (zz < 3.4))[:, None] & ((xx % 2.0) < 0.8)[None, :]
        img = np.where(lights[..., None], np.array([1.6, 1.6, 1.55], np.float32), img)
    return img.astype(np.float32)


INTERIOR_M = (8.0, 4.0)


@functools.lru_cache(maxsize=None)
def sign_blue() -> np.ndarray:
    """A dark-blue wayfinding panel on a pillar (made-up pictograms, no real logos)."""
    w, h = 120, 360
    im = Image.new("RGB", (w, h), (20, 32, 78))
    d = ImageDraw.Draw(im)
    for i in range(3):  # pictogram circles near the top
        cx = 22 + i * 38
        d.ellipse([cx - 13, 18, cx + 13, 44], outline=(235, 235, 240), width=3)
        d.line([cx - 8, 38, cx + 8, 24], fill=(235, 235, 240), width=3)
    d.rectangle([14, 70, w - 14, 74], fill=(235, 235, 240))
    for k in range(4):
        y = 100 + k * 26
        d.rectangle([16, y, 16 + 50 + 20 * (k % 2), y + 7], fill=(220, 224, 232))
        d.polygon([(w - 30, y - 2), (w - 16, y + 4), (w - 30, y + 10)], fill=(220, 224, 232))
    return np.asarray(im, np.float32) / 255.0


def sky(el: np.ndarray) -> np.ndarray:
    """Daylight sky by elevation (radians): pale and bright at the horizon, deeper blue higher up."""
    t = np.clip(el / 0.9, 0, 1)[..., None]
    horizon = np.array([0.86, 0.9, 0.97], np.float32)
    zenith = np.array([0.42, 0.58, 0.86], np.float32)
    return (horizon * (1 - t) + zenith * t).astype(np.float32)
