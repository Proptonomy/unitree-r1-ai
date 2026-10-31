"""What the real R1 AIR head camera and its video link do to a frame, on top of the sim's Sensor.

Sensor.develop() (render.py) already gives auto exposure, the soft highlight shoulder, vignetting, the robot's
shoulders at the edges and per-pixel noise. Compared side by side with real frames (WebRTC session 20261030-163451,
the videohub grabs in tools/depth_bench/robot/run1|run2, the lobby autowalk 20261024-171834), the sim still
differed in five ways, which CameraFx adds (numbers measured on those real frames and on sim frames):

- less fine grain: the camera's MJPG and the H.264 link smooth per-pixel noise away (high-pass luma in flat dark
  areas: real 0.4-0.9, sim 1.2-1.6). The sim's Sensor is run with SENSOR_NOISE_SIGMA instead of its 2.2 (no blur
  pass: that cost ~9 ms a frame and the sim's edges are already as soft as the real ones);
- blotchy colour noise: real chroma noise is coarse and stronger than the luma noise (frame-to-frame chroma
  std ~2.5-3.8 in a still scene, sim 0.6-1.2), so it is drawn at a quarter of the resolution and upsampled
  (with a little coarse luma noise too: real frame-to-frame luma std is 1-3 while its fine grain is low);
- a blue cast in the shadows: B-G is +7..+18 in the darker half of every real frame, the sim's are neutral/warm;
- the violet band along the lens rim at the top-left (strong, about (60, 28, 250) in a dark room and in a lit one)
  and down the left edge (faint), in every real frame;
- H.264 macroblocks: the WebRTC frames show a 16 px block grid (luma jumps at 16 px boundaries 1.6x the average
  after the bridge's JPEG, against 1.3 for the sim and the near-lossless videohub grab); flat 16x16 blocks lose
  their fine detail and step against their neighbours, most visibly in dark, smooth areas.

Not added, because the recorded real frames don't show them: dropped or repeated frames, macroblock smearing or
extra blur while moving (no real frames were recorded while walking or turning yet; the sim already blurs turns). Everything random comes from the
generator CameraFx is given, so a seeded sim gives the same frames; `--sim-camera-clean` turns it all off.
Cost: ~5 ms per 1280x720 frame on the Mac (masks, lookup table and noise bank are precomputed).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

BLOCK = 16  # H.264 macroblock
NOISE_BANK = 6

# the leak's path at 1280x720, traced on the real frames (top arc is a saturated violet band, lower arc faint)
_LEAK_TOP = [(150, -10), (126, 0), (108, 20), (88, 40), (70, 60), (50, 80), (31, 100), (4, 122), (-10, 132)]
_LEAK_LOW = [(-6, 250), (2, 300), (4, 400), (10, 450), (18, 520), (40, 600), (62, 660), (86, 700), (100, 730)]
_LEAK_RGB = (60, 28, 250)  # the band's colour; it covers what is behind it (darker than a lit wall in run1), so blended
_LEAK_TOP_ALPHA = 0.8
_LEAK_LOW_ALPHA = 0.25


def _upsample(field: np.ndarray, w: int, h: int) -> np.ndarray:
    """A float field at low resolution -> (h, w) float32, bilinear."""
    return np.asarray(Image.fromarray(field.astype(np.float32)).resize((w, h), Image.BILINEAR), dtype=np.float32)


class CameraFx:
    """Adds the real camera's artifacts to a developed uint8 RGB frame: `apply(frame) -> frame`, same shape and dtype.

    Every per-frame step is a Pillow operation in C (the masks, the lookup table and the noise bank are built once),
    so it costs a few ms at 1280x720; numpy reductions over 16x16 blocks were ~10x slower.
    """

    SENSOR_NOISE_SIGMA = 1.0  # Sensor's per-pixel grain to use under CameraFx (its default 2.2 is for the clean camera)

    def __init__(self, width: int = 1280, height: int = 720, rng: Optional[np.random.Generator] = None,
                 chroma_sigma: float = 3.3, luma_sigma: float = 1.2, shadow_blue: float = 16.0, leak: float = 1.0,
                 block_strength: float = 0.5) -> None:
        self.w, self.h = int(width), int(height)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.block_strength = float(block_strength)
        sx, sy = self.w / 1280.0, self.h / 720.0
        # coarse noise, mostly colour: Y/Cb/Cr drawn at 1/4 resolution and upsampled, stored as RGB offsets + 128
        # (ImageChops.add with offset -128 adds them signed); a small bank, one picked at random per frame
        self._noise: List[Image.Image] = []
        lw, lh = max(self.w // 4, 1), max(self.h // 4, 1)
        for _ in range(NOISE_BANK):
            cb = _upsample(self.rng.normal(0.0, chroma_sigma, (lh, lw)), self.w, self.h)
            cr = _upsample(self.rng.normal(0.0, chroma_sigma, (lh, lw)), self.w, self.h)
            yy = _upsample(self.rng.normal(0.0, luma_sigma, (lh, lw)), self.w, self.h)
            rgb = np.stack([yy + 1.402 * cr, yy - 0.344 * cb - 0.714 * cr, yy + 1.772 * cb], -1)
            self._noise.append(Image.fromarray(np.clip(np.round(rgb) + 128, 0, 255).astype(np.uint8)))
        # blue lift in the shadows (indexed by the blue channel itself, a close stand-in for luma in dark areas):
        # none on pure black, full from ~12 to ~80, gone by ~170
        v = np.arange(256, dtype=np.float32)
        lift = shadow_blue * np.clip(v / 12.0, 0, 1) * np.clip((170.0 - v) / 90.0, 0, 1)
        blue = np.clip(np.round(v + lift), 0, 255).astype(int)
        self._lut = list(range(256)) + list(range(256)) + [int(b) for b in blue]
        # light leak: a violet band along the lens rim, blended over the image in a strip at the left edge
        self._leak_x = max(1, min(self.w, int(round(200 * sx))))
        alpha = np.zeros((self.h, self._leak_x), np.float32)
        for path, peak, width, radius in ((_LEAK_TOP, _LEAK_TOP_ALPHA, 10, 6), (_LEAK_LOW, _LEAK_LOW_ALPHA, 8, 7)):
            im = Image.new("L", (self._leak_x, self.h), 0)
            ImageDraw.Draw(im).line([(px * sx, py * sy) for px, py in path], fill=255, width=max(1, int(width * sx)))
            m = np.asarray(im.filter(ImageFilter.GaussianBlur(radius * sx)), dtype=np.float32)
            alpha = np.maximum(alpha, m / max(float(m.max()), 1e-6) * peak * min(max(leak, 0.0), 1.0))
        self._leak_alpha = Image.fromarray(np.round(255 * alpha).astype(np.uint8)) if leak > 0 else None
        self._leak_rgb = Image.new("RGB", (self._leak_x, self.h), _LEAK_RGB)
        # the macroblock grid covers whole blocks; a partial strip at the bottom/right is left as is
        self._bw, self._bh = self.w // BLOCK, self.h // BLOCK

    def apply(self, img: np.ndarray) -> np.ndarray:
        """`img`: HxWx3 uint8, as Sensor.develop() returns it. Returns a new array; `img` is not changed."""
        if img.shape != (self.h, self.w, 3) or img.dtype != np.uint8:
            raise ValueError("CameraFx wants %dx%dx3 uint8, got %s %s" % (self.h, self.w, img.shape, img.dtype))
        im = Image.fromarray(img)
        im = ImageChops.add(im, self._noise[int(self.rng.integers(len(self._noise)))], 1.0, -128)
        im = im.point(self._lut)
        if self._leak_alpha is not None:
            im.paste(self._leak_rgb, (0, 0), self._leak_alpha)
        if self.block_strength > 0 and self._bw and self._bh:
            im = self._blocks(im)
        return np.array(im)  # writable, like Sensor.develop()'s

    def _blocks(self, im: Image.Image) -> Image.Image:
        """H.264-like loss of detail per 16x16 macroblock: smooth blocks are pulled toward their mean colour (fine
        detail and noise gone, a small step to the next block), busy blocks keep theirs."""
        bw, bh = self._bw, self._bh
        box = (0, 0, bw * BLOCK, bh * BLOCK)
        whole = im if (bw * BLOCK, bh * BLOCK) == im.size else im.crop(box)
        means = whole.reduce(BLOCK).resize(whole.size, Image.NEAREST)
        y = np.asarray(whole.convert("L"), dtype=np.float32)
        m = np.asarray(Image.fromarray(y).reduce(BLOCK), dtype=np.float32)
        m2 = np.asarray(Image.fromarray(y * y).reduce(BLOCK), dtype=np.float32)
        sd = np.sqrt(np.maximum(m2 - m * m, 0.0))
        # luma std under ~2 levels: pulled block_strength of the way to the mean; above ~10: kept as is
        a = 255.0 * self.block_strength * np.clip((10.0 - sd) / 8.0, 0.0, 1.0)
        alpha = Image.fromarray(np.round(a).astype(np.uint8)).resize(whole.size, Image.NEAREST)
        if whole is im:
            return Image.composite(means, im, alpha)
        out = im.copy()
        out.paste(Image.composite(means, whole, alpha), (0, 0))
        return out
