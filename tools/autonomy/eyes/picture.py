"""The lens, the flat view of the floor, and broken pictures: the part of ground.py that needs no model."""
import math
import numpy as np
F, UP, W, H, VIEW, PITCH, CAM = 1.02 * 640 / math.radians(73), 1.115, 518, 392, 250.0, 34.0, 17.16      # my lens, eye height; the flat view: size, focal length, degrees down; how far my eyes look down when I am upright
u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)); X, Y = (u - W / 2) / VIEW, (v - H / 2) / VIEW; pr = math.radians(PITCH)
def geometry(pitch, roll):                                                          # for each pixel of the flat view: where to look in my picture, and the floor there (ahead, left)
    A, D = np.cos(pr) - Y * np.sin(pr), np.sin(pr) + Y * np.cos(pr); p, r, c = math.radians(pitch), math.radians(roll), math.radians(CAM)
    about_y = lambda q: np.array([[math.cos(q), 0, math.sin(q)], [0, 1, 0], [-math.sin(q), 0, math.cos(q)]]); C = about_y(p) @ np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]]) @ about_y(c)      # my tilt, then the angle of my eyes
    w = np.stack([A, -X, -D], -1) @ C; z, x, y = w[..., 0], -w[..., 1], -w[..., 2]; h = np.hypot(x, y) + 1e-9; t = np.arctan2(h, z); k = np.where(D > .05, UP / np.maximum(D, .05), np.inf)
    return (640 + F * t * x / h).astype(np.float32), (360 + F * t * y / h).astype(np.float32), A * k, -X * k
def torn(im):                                                                       # a broken picture: green, or from some row down (always after 16 rows more) black or in wrong colours. One in sixty on 31.12.2026
    if im is None or im.shape[:2] != (720, 1280) or float((np.abs(im[::8, ::8].astype(int) - (0, 136, 0)).max(2) < 14).mean()) > .03: return True
    r = im[:, ::4].astype(np.float32).mean(1); j = np.abs(np.diff(r, axis=0)).max(1); p = np.pad(j, 6, mode="edge"); return bool((j - np.median(np.lib.stride_tricks.sliding_window_view(p, 13), axis=1))[15::16].max() > 16)
