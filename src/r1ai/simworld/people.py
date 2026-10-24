"""People for the simulator, drawn as camera-facing billboards.

Sprites come from the asset cache (`~/.cache/r1ai/sim-assets/people/<look>_<view>.png`, RGBA, cropped
from the top of the head to the soles; made by `scripts/sim_people.py` from AI-generated images of
people who don't exist). Without the cache, a procedural figure with clothes, skin and hair is drawn
instead, so tests and CI need no assets. Never put photos of real people in the cache.

Views: "front" (facing the camera), "back", "side" (facing image-left; mirrored for image-right).
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CACHE = Path(os.environ.get("R1AI_SIM_ASSETS", Path.home() / ".cache" / "r1ai" / "sim-assets")) / "people"
VIEWS = ("front", "back", "side")

# The cast: what each look is, used for the generation prompts and the procedural fallback.
# (skin, hair, hair style, top, top style, bottom, shoes, height m)
LOOKS: Dict[str, Dict[str, object]] = {
    "p01": {"desc": "man in his 30s with a dark beard, navy blazer over a white shirt, beige chinos, brown shoes, conference lanyard",
            "skin": (0.78, 0.6, 0.48), "hair": (0.12, 0.09, 0.07), "style": "short", "top": (0.12, 0.16, 0.3), "kind": "blazer",
            "shirt": (0.95, 0.95, 0.95), "bottom": (0.72, 0.64, 0.5), "shoes": (0.35, 0.2, 0.1), "h": 1.82},
    "p02": {"desc": "woman in her 20s with long brown hair, white blouse, black trousers, white sneakers, conference lanyard",
            "skin": (0.88, 0.72, 0.62), "hair": (0.3, 0.18, 0.1), "style": "long", "top": (0.93, 0.93, 0.92), "kind": "shirt",
            "shirt": (0.93, 0.93, 0.92), "bottom": (0.08, 0.08, 0.1), "shoes": (0.95, 0.95, 0.95), "h": 1.66},
    "p03": {"desc": "man in his 40s, short grey hair, light grey suit, light blue shirt, black shoes",
            "skin": (0.85, 0.68, 0.58), "hair": (0.55, 0.55, 0.55), "style": "short", "top": (0.55, 0.56, 0.58), "kind": "blazer",
            "shirt": (0.7, 0.8, 0.92), "bottom": (0.55, 0.56, 0.58), "shoes": (0.05, 0.05, 0.05), "h": 1.78},
    "p04": {"desc": "woman in her 30s with black hair in a bun, red polo shirt with a small logo, dark jeans, black flats",
            "skin": (0.62, 0.44, 0.32), "hair": (0.05, 0.04, 0.04), "style": "bun", "top": (0.75, 0.12, 0.12), "kind": "shirt",
            "shirt": (0.75, 0.12, 0.12), "bottom": (0.12, 0.15, 0.25), "shoes": (0.05, 0.05, 0.05), "h": 1.64},
    "p05": {"desc": "young man with short curly black hair, white t-shirt under an open grey hoodie, black jeans, white sneakers, backpack straps",
            "skin": (0.42, 0.28, 0.2), "hair": (0.04, 0.03, 0.03), "style": "short", "top": (0.45, 0.45, 0.47), "kind": "blazer",
            "shirt": (0.95, 0.95, 0.95), "bottom": (0.07, 0.07, 0.08), "shoes": (0.95, 0.95, 0.95), "h": 1.8},
    "p06": {"desc": "woman in her 50s with shoulder-length blonde hair, dark green dress to the knee, black tights, black shoes",
            "skin": (0.92, 0.77, 0.67), "hair": (0.8, 0.68, 0.45), "style": "long", "top": (0.1, 0.3, 0.2), "kind": "dress",
            "shirt": (0.1, 0.3, 0.2), "bottom": (0.08, 0.08, 0.08), "shoes": (0.05, 0.05, 0.05), "h": 1.68},
    "p07": {"desc": "man in his 30s with short brown hair, white shirt with rolled sleeves, light grey trousers, white sneakers, lanyard with badge",
            "skin": (0.86, 0.68, 0.56), "hair": (0.28, 0.18, 0.1), "style": "short", "top": (0.96, 0.96, 0.96), "kind": "shirt",
            "shirt": (0.96, 0.96, 0.96), "bottom": (0.7, 0.7, 0.68), "shoes": (0.95, 0.95, 0.95), "h": 1.84},
    "p08": {"desc": "woman in her 40s with dark hair to the shoulders, black blazer, leopard-print midi skirt, black heels, tote bag",
            "skin": (0.75, 0.56, 0.44), "hair": (0.08, 0.06, 0.05), "style": "long", "top": (0.08, 0.08, 0.09), "kind": "blazer",
            "shirt": (0.08, 0.08, 0.09), "bottom": (0.55, 0.4, 0.22), "shoes": (0.05, 0.05, 0.05), "h": 1.7, "skirt": True},
    "p09": {"desc": "older man, bald with a white beard, dark brown sweater, dark trousers, brown shoes",
            "skin": (0.84, 0.66, 0.55), "hair": (0.85, 0.85, 0.85), "style": "bald", "top": (0.3, 0.2, 0.14), "kind": "shirt",
            "shirt": (0.3, 0.2, 0.14), "bottom": (0.15, 0.15, 0.17), "shoes": (0.3, 0.18, 0.1), "h": 1.75},
    "p10": {"desc": "woman in her 30s, East Asian, short black bob, beige trench coat, blue jeans, white sneakers",
            "skin": (0.9, 0.76, 0.64), "hair": (0.05, 0.05, 0.05), "style": "bob", "top": (0.78, 0.68, 0.5), "kind": "blazer",
            "shirt": (0.95, 0.95, 0.95), "bottom": (0.3, 0.42, 0.6), "shoes": (0.95, 0.95, 0.95), "h": 1.63},
    "p11": {"desc": "man in his 20s with a short black beard, black suit, white shirt, no tie, black shoes, walking",
            "skin": (0.68, 0.5, 0.38), "hair": (0.04, 0.04, 0.04), "style": "short", "top": (0.06, 0.06, 0.07), "kind": "blazer",
            "shirt": (0.96, 0.96, 0.96), "bottom": (0.06, 0.06, 0.07), "shoes": (0.04, 0.04, 0.04), "h": 1.79},
    "p12": {"desc": "woman in her 20s with long red hair, mustard yellow sweater, black skirt, black boots, walking",
            "skin": (0.93, 0.8, 0.72), "hair": (0.55, 0.22, 0.1), "style": "long", "top": (0.8, 0.6, 0.15), "kind": "shirt",
            "shirt": (0.8, 0.6, 0.15), "bottom": (0.07, 0.07, 0.08), "shoes": (0.07, 0.07, 0.07), "h": 1.69, "skirt": True},
    # outdoors (the plaza): casual, for terraces and passers-by
    "o01": {"desc": "man in his 30s with short dark hair, light blue denim jacket over a grey t-shirt, black jeans, white sneakers",
            "skin": (0.8, 0.62, 0.5), "hair": (0.1, 0.08, 0.06), "style": "short", "top": (0.45, 0.58, 0.75), "kind": "blazer",
            "shirt": (0.6, 0.6, 0.6), "bottom": (0.08, 0.08, 0.09), "shoes": (0.95, 0.95, 0.95), "h": 1.8},
    "o02": {"desc": "woman in her 40s with brown hair in a ponytail, olive green parka, dark blue jeans, brown ankle boots, crossbody bag",
            "skin": (0.86, 0.7, 0.58), "hair": (0.3, 0.2, 0.12), "style": "long", "top": (0.33, 0.36, 0.2), "kind": "blazer",
            "shirt": (0.33, 0.36, 0.2), "bottom": (0.15, 0.2, 0.32), "shoes": (0.35, 0.22, 0.12), "h": 1.67},
    "o03": {"desc": "young man with short black hair, plain white t-shirt, navy knee-length shorts, white sneakers, holding a phone",
            "skin": (0.55, 0.38, 0.27), "hair": (0.04, 0.03, 0.03), "style": "short", "top": (0.95, 0.95, 0.95), "kind": "shirt",
            "shirt": (0.95, 0.95, 0.95), "bottom": (0.12, 0.15, 0.3), "shoes": (0.95, 0.95, 0.95), "h": 1.77},
    "o04": {"desc": "woman in her 20s with long black hair, black leather jacket, white top, wide beige trousers, white sneakers",
            "skin": (0.9, 0.74, 0.62), "hair": (0.05, 0.04, 0.04), "style": "long", "top": (0.06, 0.06, 0.07), "kind": "blazer",
            "shirt": (0.95, 0.95, 0.95), "bottom": (0.78, 0.7, 0.56), "shoes": (0.95, 0.95, 0.95), "h": 1.65},
    "o05": {"desc": "man in his 50s with grey hair and glasses, beige knit cardigan, white shirt, grey trousers, brown loafers",
            "skin": (0.84, 0.66, 0.55), "hair": (0.6, 0.6, 0.6), "style": "short", "top": (0.75, 0.66, 0.5), "kind": "blazer",
            "shirt": (0.95, 0.95, 0.95), "bottom": (0.45, 0.46, 0.48), "shoes": (0.35, 0.22, 0.12), "h": 1.76},
    "o06": {"desc": "woman in her 60s with short grey hair, long red wool coat, black trousers, black shoes, right hand held a little forward as if holding a leash",
            "skin": (0.9, 0.75, 0.66), "hair": (0.7, 0.7, 0.7), "style": "bob", "top": (0.6, 0.1, 0.1), "kind": "blazer",
            "shirt": (0.6, 0.1, 0.1), "bottom": (0.06, 0.06, 0.07), "shoes": (0.05, 0.05, 0.05), "h": 1.63},
}

# Animals: drawn the same way (billboards); `h` is the height to the top of the head, `l` nose to tail.
ANIMALS: Dict[str, Dict[str, object]] = {
    "dog1": {"desc": "small white curly-haired dog, a bichon frise and poodle mix with a fluffy coat and a thin black collar",
             "coat": (0.93, 0.92, 0.88), "h": 0.42, "l": 0.55},
}


class Sprite:
    """RGBA float image (premultiplied-free, 0..1) and its mip levels; height_m is head-to-sole."""

    def __init__(self, rgba: np.ndarray, height_m: float, height_scale: float = 1.0) -> None:
        self.height_m = height_m
        self.height_scale = height_scale  # sprite box height / person height (a raised hand reaches above the head)
        self.aspect = rgba.shape[1] / rgba.shape[0]
        self.levels: List[np.ndarray] = [rgba]
        while self.levels[-1].shape[0] > 48:
            im = Image.fromarray((self.levels[-1] * 255).astype(np.uint8), "RGBA")
            im = im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BOX)
            self.levels.append(np.asarray(im, np.float32) / 255.0)

    @property
    def width_m(self) -> float:
        return self.height_m * self.aspect


def _to_sprite(im: Image.Image, height_m: float, height_scale: float = 1.0) -> Sprite:
    rgba = np.asarray(im.convert("RGBA"), np.float32) / 255.0  # display-referred, like the textures
    return Sprite(rgba, height_m, height_scale)


@functools.lru_cache(maxsize=None)
def sprite(look: str, view: str) -> Sprite:
    if look in ANIMALS:
        return animal_sprite(look, view)
    info = LOOKS.get(look, LOOKS["p01"])
    h = float(info["h"])  # type: ignore[arg-type]
    p = CACHE / ("%s_%s.png" % (look, view))
    if not p.exists() and view == "side":
        p = CACHE / ("%s_front.png" % look)
    if view.startswith("wave") and p.exists() and not (CACHE / ("%s_front.png" % look)).exists():
        p = CACHE / "missing"  # a generated wave next to a drawn body would look odd: draw both
    if p.exists():
        scale = 1.0
        meta = p.with_suffix(".json")
        if meta.exists():
            import json

            scale = float(json.loads(meta.read_text()).get("height_ratio", 1.0))
        return _to_sprite(Image.open(p), h, scale)
    return _to_sprite(draw_person(dict(info, _frame=view), view), h)


def have_generated() -> bool:
    return CACHE.is_dir() and any(CACHE.glob("*_front.png"))


def pick_view(facing: float, to_camera: float) -> Tuple[str, bool]:
    """Which view to show for a person facing `facing` seen from direction `to_camera` (both radians):
    (view, mirrored). Side views face image-left; mirrored when the person faces image-right."""
    d = (facing - to_camera + np.pi) % (2 * np.pi) - np.pi  # 0: looking at the camera
    if abs(d) < np.radians(55):
        return "front", False
    if abs(d) > np.radians(125):
        return "back", False
    # d > 0: the person faces the camera's right, so the left-facing side view is mirrored
    return "side", d > 0


# -- procedural fallback ---------------------------------------------------------------
def _c(rgb, k: float = 1.0) -> Tuple[int, int, int, int]:
    return (int(min(1, rgb[0] * k) * 255), int(min(1, rgb[1] * k) * 255), int(min(1, rgb[2] * k) * 255), 255)


def draw_person(info: Dict[str, object], view: str = "front", px_per_m: float = 360.0) -> Image.Image:
    """A simple but human-proportioned figure: head with hair, neck, torso with clothes, arms with hands,
    legs, shoes. Shaded like a cylinder so it reads as a body, not a cut-out."""
    hm = float(info["h"])  # type: ignore[arg-type]
    H = int(hm * px_per_m)
    W = int(H * 0.36)
    cx = W // 2
    u = H / 7.6  # one head height
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    skin, hair, top, shirt = info["skin"], info["hair"], info["top"], info["shirt"]
    bottom, shoes = info["bottom"], info["shoes"]
    wave = view.startswith("wave")
    if wave:
        view = "front"
    side = view == "side"
    back = view == "back"
    sw = u * (0.55 if side else 1.0)  # half shoulder width
    hipw = u * (0.45 if side else 0.78)
    y_chin, y_sh, y_waist, y_crotch, y_knee, y_ankle = u, u * 1.35, u * 3.0, u * 3.75, u * 5.6, H - u * 0.28
    skirt = bool(info.get("skirt")) or info.get("kind") == "dress"
    # legs
    leg_w = u * 0.36
    if side:
        legs = [(cx - leg_w / 2 - u * 0.12, cx + leg_w / 2 - u * 0.12), (cx - leg_w / 2 + u * 0.12, cx + leg_w / 2 + u * 0.12)]
    else:
        legs = [(cx - hipw * 0.95, cx - hipw * 0.95 + leg_w * 1.3), (cx + hipw * 0.95 - leg_w * 1.3, cx + hipw * 0.95)]
    leg_col = info.get("legs", (0.1, 0.1, 0.11) if skirt else bottom)
    for (a, b) in legs:
        d.polygon([(a, y_crotch - u * 0.3), (b, y_crotch - u * 0.3), (b - u * 0.05, y_ankle), (a + u * 0.05, y_ankle)], fill=_c(leg_col))
        # shoes
        if side:
            d.rounded_rectangle([a - u * 0.25, y_ankle - u * 0.05, b + u * 0.05, H - 1], radius=u * 0.12, fill=_c(shoes))
        else:
            d.rounded_rectangle([a - u * 0.04, y_ankle - u * 0.05, b + u * 0.04, H - 1], radius=u * 0.12, fill=_c(shoes))
    # torso (and skirt/dress)
    d.polygon([(cx - sw, y_sh), (cx + sw, y_sh), (cx + hipw, y_crotch), (cx - hipw, y_crotch)], fill=_c(top))
    if skirt:
        sk = bottom if info.get("kind") != "dress" else top
        d.polygon([(cx - hipw, y_waist), (cx + hipw, y_waist), (cx + hipw * 1.25, y_knee + u * 0.2), (cx - hipw * 1.25, y_knee + u * 0.2)], fill=_c(sk))
    if info.get("kind") == "blazer" and view == "front":  # open jacket: shirt in a V
        d.polygon([(cx - u * 0.28, y_sh), (cx + u * 0.28, y_sh), (cx + u * 0.12, y_waist + u * 0.3), (cx - u * 0.12, y_waist + u * 0.3)], fill=_c(shirt))
        d.line([(cx, y_waist), (cx, y_crotch)], fill=_c(top, 0.6), width=2)
    if view == "front" and info.get("kind") != "dress":
        d.line([(cx - hipw, y_crotch - u * 0.62), (cx + hipw, y_crotch - u * 0.62)], fill=_c(bottom, 0.5), width=3)  # belt line
        d.line([(cx - u * 0.18, y_sh), (cx, y_sh + u * 1.1), (cx + u * 0.18, y_sh)], fill=(220, 40, 40, 255), width=3)  # lanyard
        d.rectangle([cx - u * 0.16, y_sh + u * 1.1, cx + u * 0.16, y_sh + u * 1.5], fill=(245, 245, 245, 255))  # badge
    # arms
    arm_w = u * 0.34
    hand_y = y_crotch + u * 0.15
    arm_xs = [cx - u * 0.05] if side else [cx - sw - arm_w * 0.15, cx + sw + arm_w * 0.15 - arm_w]
    if wave:  # the right arm (image left) raised beside the head, forearm swinging out (wave1) or in (wave2)
        sx0 = cx - sw - arm_w * 0.15
        lean = -0.35 if info.get("_frame") == "wave1" else 0.0
        ex, ey = sx0 - u * 0.35, y_sh - u * 0.2
        hx, hy = ex + lean * u + u * 0.15, y_sh - u * 1.45
        d.line([(sx0 + arm_w / 2, y_sh + u * 0.1), (ex, ey)], fill=_c(top, 0.92), width=int(arm_w))
        d.line([(ex, ey), (hx, hy + u * 0.25)], fill=_c(top, 0.92), width=int(arm_w * 0.9))
        d.ellipse([hx - arm_w * 0.5, hy - u * 0.05, hx + arm_w * 0.5, hy + u * 0.35], fill=_c(skin, 0.95))
        arm_xs = arm_xs[1:]
    for ax in arm_xs:
        x0 = ax if not side else ax - arm_w / 2
        d.polygon([(x0, y_sh + u * 0.05), (x0 + arm_w, y_sh + u * 0.05), (x0 + arm_w * 0.9, hand_y - u * 0.3), (x0 + arm_w * 0.1, hand_y - u * 0.3)],
                  fill=_c(top, 0.92))
        d.ellipse([x0 + arm_w * 0.05, hand_y - u * 0.4, x0 + arm_w * 0.95, hand_y], fill=_c(skin, 0.95))
    # neck and head
    d.rectangle([cx - u * 0.17, y_chin - u * 0.15, cx + u * 0.17, y_sh + u * 0.05], fill=_c(skin, 0.85))
    hw_ = u * (0.42 if not side else 0.46)
    d.ellipse([cx - hw_, 0.02 * u, cx + hw_, y_chin], fill=_c(skin))
    style = info.get("style")
    if style != "bald":
        if back:
            d.ellipse([cx - hw_ * 1.05, 0, cx + hw_ * 1.05, y_chin * 0.95], fill=_c(hair))
        else:
            d.chord([cx - hw_ * 1.05, 0, cx + hw_ * 1.05, y_chin * 0.8], 180, 360, fill=_c(hair))
        if style == "long":
            d.rectangle([cx - hw_ * 1.08, y_chin * 0.35, cx - hw_ * 0.7, y_sh + u * 0.6], fill=_c(hair))
            d.rectangle([cx + hw_ * 0.7, y_chin * 0.35, cx + hw_ * 1.08, y_sh + u * 0.6], fill=_c(hair))
            if back:
                d.rectangle([cx - hw_ * 1.05, y_chin * 0.5, cx + hw_ * 1.05, y_sh + u * 0.7], fill=_c(hair))
        elif style == "bob":
            d.rectangle([cx - hw_ * 1.08, y_chin * 0.35, cx + (hw_ * 1.08 if back else -hw_ * 0.75), y_chin * 1.05], fill=_c(hair))
            d.rectangle([cx + hw_ * 0.75, y_chin * 0.35, cx + hw_ * 1.08, y_chin * 1.05], fill=_c(hair))
        elif style == "bun":
            d.ellipse([cx - u * 0.2, -u * 0.05, cx + u * 0.2, u * 0.3], fill=_c(hair))
    if view == "front":  # eyes, brows, mouth: small, but they make a face a face
        ey = y_chin * 0.5
        for sx in (-1, 1):
            d.ellipse([cx + sx * u * 0.16 - u * 0.05, ey - u * 0.03, cx + sx * u * 0.16 + u * 0.05, ey + u * 0.04], fill=(40, 30, 25, 255))
            d.line([(cx + sx * u * 0.08, ey - u * 0.09), (cx + sx * u * 0.25, ey - u * 0.1)], fill=_c(hair, 0.8), width=2)
        d.line([(cx - u * 0.1, y_chin * 0.78), (cx + u * 0.1, y_chin * 0.78)], fill=(150, 70, 60, 255), width=2)
        d.line([(cx, ey + u * 0.05), (cx - u * 0.03, y_chin * 0.66)], fill=_c(skin, 0.75), width=2)
    elif side:
        d.polygon([(cx - hw_, y_chin * 0.45), (cx - hw_ - u * 0.1, y_chin * 0.62), (cx - hw_, y_chin * 0.66)], fill=_c(skin))  # nose
    # cylinder shading: darker toward the silhouette edges, a little light from above
    a = np.asarray(im, np.float32)
    xs = (np.arange(W) - cx) / max(W / 2, 1)
    shade = 0.78 + 0.22 * np.cos(np.clip(xs, -1, 1) * np.pi / 2) ** 0.7
    vert = 1.03 - 0.1 * (np.arange(H) / H)
    a[..., :3] *= shade[None, :, None] * vert[:, None, None]
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA").filter(ImageFilter.GaussianBlur(0.7))
    return out


def animal_sprite(look: str, view: str) -> Sprite:
    info = ANIMALS[look]
    h = float(info["h"])  # type: ignore[arg-type]
    p = CACHE / ("%s_%s.png" % (look, view))
    if p.exists():
        return _to_sprite(Image.open(p), h)
    return _to_sprite(draw_dog(info, view), h)


def draw_dog(info: Dict[str, object], view: str = "side", px_per_m: float = 600.0) -> Image.Image:
    """A small fluffy dog: body, head, ears, legs and tail made of soft lumps, white coat, dark eyes and nose."""
    hm, lm = float(info["h"]), float(info["l"])  # type: ignore[arg-type]
    H = int(hm * px_per_m)
    W = int((lm if view == "side" else 0.3) * px_per_m) + 10
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    coat = _c(info["coat"])
    shade = _c(info["coat"], 0.85)
    if view == "side":  # facing image-left
        d.ellipse([W * 0.22, H * 0.32, W * 0.92, H * 0.72], fill=coat)  # body
        for lx in (0.3, 0.42, 0.7, 0.82):
            d.rounded_rectangle([W * lx - 9, H * 0.6, W * lx + 9, H - 2], radius=8, fill=shade)
        d.ellipse([W * 0.82, H * 0.22, W * 0.99, H * 0.45], fill=coat)  # tail
        d.ellipse([W * 0.02, H * 0.02, W * 0.36, H * 0.44], fill=coat)  # head
        d.ellipse([W * 0.18, H * 0.1, W * 0.34, H * 0.5], fill=shade)  # ear
        d.ellipse([W * 0.06, H * 0.18, W * 0.1, H * 0.23], fill=(20, 15, 12, 255))
        d.ellipse([W * 0.0, H * 0.27, W * 0.05, H * 0.32], fill=(20, 15, 12, 255))
    else:
        cx = W / 2
        d.ellipse([cx - W * 0.42, H * 0.35, cx + W * 0.42, H * 0.8], fill=coat)
        for lx in (-0.22, 0.22):
            d.rounded_rectangle([cx + W * lx - 10, H * 0.62, cx + W * lx + 10, H - 2], radius=8, fill=shade)
        d.ellipse([cx - W * 0.36, H * 0.0, cx + W * 0.36, H * 0.48], fill=coat)
        for ex in (-1, 1):
            d.ellipse([cx + ex * W * 0.32 - 14, H * 0.12, cx + ex * W * 0.32 + 14, H * 0.5], fill=shade)
        if view == "front":
            for ex in (-1, 1):
                d.ellipse([cx + ex * W * 0.12 - 5, H * 0.2, cx + ex * W * 0.12 + 5, H * 0.26], fill=(20, 15, 12, 255))
            d.ellipse([cx - 7, H * 0.3, cx + 7, H * 0.36], fill=(20, 15, 12, 255))
    return im.filter(ImageFilter.GaussianBlur(1.2))
