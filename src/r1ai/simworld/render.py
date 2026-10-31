"""Fisheye camera renderer for a Scene, in numpy.

How: everything in the scene is a vertical extrusion (walls, pillars, furniture, billboard people and
animals) on a flat floor, under per-region ceilings or the open sky. In an equirectangular panorama
(column = azimuth, row = elevation) every column is a vertical plane through the camera, so one 2D ray
per column finds what the column sees, exactly (classic raycasting, without its "no looking up or down"
limit). Walls have heights, so a column keeps its three nearest wall hits (an arcade's overhanging upper
floors, the shop fronts behind it). See-through glass is a separate pass that tints and frames whatever
lies behind it. The panorama is then remapped through a fixed fisheye table (equidistant model, the
camera's tilt baked in) to the image. Floor reflections on the lobby marble resample the panorama at the
mirrored elevation, using the depth of what is there.

Light: surfaces are lit by their region (indoor 1, arcade shade, open sun ~3x, sky brighter still), so
walking out through the door changes the scene brightness the way it does for the real camera, and the
Sensor's auto exposure has to catch up. Output is display-referred RGB (above 1 = brighter than white).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import people as people_mod
from . import textures as tx
from .scene import Region, Scene, Solid

MARBLE_TILE = (1.2, 0.6)  # m, floor tiles (x, y)
LIGHT_R = 0.09  # downlight radius, m
FACADE_DIST = 22.0  # m from an opaque window to the painted building outside (lobby-only scenes)
INTERIOR_DEPTH = 3.0  # m from a shop window to its painted interior
LIGHT = {"indoor": 1.0, "shade": 1.7, "sun": 3.2}
SKY_LIGHT = 3.4
SHADOW = 0.5  # sunlit floor in a shadow keeps this much light (the sky still lights it)
WALL_LAYERS = 3


@dataclass(frozen=True)
class FisheyeModel:
    """The R1 head camera: 1280x720, fisheye ~146 deg horizontal, ~1.05 m up, tilted ~20 deg down."""

    width: int = 1280
    height: int = 720
    hfov_deg: float = 146.0
    pitch_down_deg: float = 20.0
    height_m: float = 1.05

    @property
    def f(self) -> float:  # px per radian at the image centre (equidistant: r = f * theta)
        return (self.width / 2) / math.radians(self.hfov_deg / 2)


def fisheye_rays(width: int, height: int, f: float, pitch_down: float, roll: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(azimuth, elevation, theta) per pixel; azimuth positive to the left, relative to the body heading."""
    u = np.arange(width, dtype=np.float32) + 0.5 - width / 2
    v = np.arange(height, dtype=np.float32) + 0.5 - height / 2
    uu, vv = np.meshgrid(u, v)
    r = np.hypot(uu, vv)
    theta = r / f
    phi = np.arctan2(vv, uu)
    st = np.sin(theta)
    xc, yc, zc = st * np.cos(phi), st * np.sin(phi), np.cos(theta)  # camera: x right, y down, z forward
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        xc, yc = c * xc - s * yc, s * xc + c * yc
    p = pitch_down
    # body frame (forward, left, up): F = (cos p, 0, -sin p), R = (0, -1, 0), D = (-sin p, 0, -cos p)
    fwd = zc * math.cos(p) - yc * math.sin(p)
    left = -xc
    up = -zc * math.sin(p) - yc * math.cos(p)
    az = np.arctan2(left, fwd)
    el = np.arctan2(up, np.hypot(fwd, left))
    return az.astype(np.float32), el.astype(np.float32), theta.astype(np.float32)


@dataclass
class PersonView:
    look: str
    x: float
    y: float
    facing: float
    height: float
    frame: Optional[str] = None  # a pose frame shown instead of the front view, e.g. "wave1"


@dataclass
class AnimalView:
    look: str
    x: float
    y: float
    facing: float
    height: float
    hand: Optional[Tuple[float, float]] = None  # where the holder's hand is (x, y), for the leash


class Renderer:
    def __init__(self, scene: Scene, cam: FisheyeModel = FisheyeModel(), internal_scale: float = 0.5, ppr_scale: float = 0.85) -> None:
        self.scene, self.cam = scene, cam
        self.iw, self.ih = int(cam.width * internal_scale), int(cam.height * internal_scale)
        self.f_int = cam.f * internal_scale
        self.h = cam.height_m
        az, el, theta = fisheye_rays(self.iw, self.ih, self.f_int, math.radians(cam.pitch_down_deg))
        self.theta = theta
        self.ppr = self.f_int * ppr_scale
        margin = math.radians(4.0)  # room for walking sway
        self.az_max = float(np.abs(az).max()) + margin
        self.el_hi = float(el.max()) + margin
        self.el_lo = max(float(el.min()) - margin, -math.radians(89.0))
        self.cols = int(math.ceil(2 * self.az_max * self.ppr))
        self.rows = int(math.ceil((self.el_hi - self.el_lo) * self.ppr))
        self.col_az = (self.az_max - (np.arange(self.cols) + 0.5) / self.ppr).astype(np.float32)
        row_el = (self.el_hi - (np.arange(self.rows) + 0.5) / self.ppr).astype(np.float64)
        self.row_el = row_el.astype(np.float32)
        self.row_tan = np.tan(row_el).astype(np.float32)
        self.row_sin = np.abs(np.sin(row_el)).astype(np.float32)
        with np.errstate(divide="ignore"):
            rf = np.where(self.row_tan < -1e-5, self.h / -self.row_tan, np.inf)
        self.rfloor = rf.astype(np.float32)  # horizontal distance at which each row's ray meets the floor
        self.lower = self.row_tan < -1e-5
        self.upper = self.row_tan > 1e-5
        self.horizon_row = int(np.argmin(np.abs(row_el)))
        self.map_r = ((self.el_hi - el) * self.ppr - 0.5).astype(np.float32)
        self.map_c = ((self.az_max - az) * self.ppr - 0.5).astype(np.float32)
        self._prep_scene()
        foot = self.rfloor / self.ppr * np.sqrt(1.0 / np.maximum(self.row_sin, 0.02))
        self.floor_foot = np.maximum(np.where(np.isfinite(foot), foot, 1.0), 1e-4).astype(np.float32)
        self.floor_fresnel = (0.07 + 0.5 * (1 - np.clip(self.row_sin, 0, 1)) ** 4).astype(np.float32)
        # which panorama pixels the fisheye image actually samples (plus room for walking sway)
        used = np.zeros((self.rows, self.cols), bool)
        used[np.clip(self.map_r.astype(np.int64), 0, self.rows - 1), np.clip(self.map_c.astype(np.int64), 0, self.cols - 1)] = True
        pad_r, pad_c = int(math.radians(2.5) * self.ppr) + 2, int(math.radians(2.5) * self.ppr) + 2
        cs = np.cumsum(np.cumsum(np.pad(used, ((pad_r + 1, pad_r), (pad_c + 1, pad_c))).astype(np.int32), 0), 1)
        win = cs[2 * pad_r + 1:, 2 * pad_c + 1:] - cs[:-2 * pad_r - 1, 2 * pad_c + 1:] - cs[2 * pad_r + 1:, :-2 * pad_c - 1] + cs[:-2 * pad_r - 1, :-2 * pad_c - 1]
        self.used = win > 0
        r0 = np.clip(self.map_r, 0, self.rows - 1.001)
        c0 = np.clip(self.map_c, 0, self.cols - 1.001)
        ri, ci = r0.astype(np.int64), c0.astype(np.int64)
        self._idx = (ri * self.cols + ci).astype(np.int64)
        fr, fc = (r0 - ri).astype(np.float32)[..., None], (c0 - ci).astype(np.float32)[..., None]
        self._w = [(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc]

    # -- scene preparation ---------------------------------------------------------
    def _prep_scene(self) -> None:
        sc = self.scene
        self.regions: List[Region] = list(sc.regions) + [sc.default_region]
        nreg = len(self.regions)
        self.r_rect = np.array([r.rect if r.rect else (0, 0, 0, 0) for r in self.regions], np.float32)
        self.r_has_rect = np.array([r.rect is not None for r in self.regions])
        self.r_ceil = np.array([r.ceiling if r.ceiling is not None else np.inf for r in self.regions], np.float32)
        self.r_light = np.array([LIGHT.get(r.light, 1.0) for r in self.regions], np.float32)
        self.r_marble = np.array([r.floor == "marble" for r in self.regions])
        self.r_wood = np.array([r.floor == "wood" for r in self.regions])
        self.r_sun = np.array([r.light == "sun" for r in self.regions])
        self.r_spacing = np.array([r.lights if r.lights else (0.0, 0.0) for r in self.regions], np.float32)
        self.default_region = nreg - 1

        def arrays(ws):
            return (np.array([w.p1[0] for w in ws], np.float32), np.array([w.p1[1] for w in ws], np.float32),
                    np.array([w.p2[0] - w.p1[0] for w in ws], np.float32), np.array([w.p2[1] - w.p1[1] for w in ws], np.float32),
                    np.array([w.z0 for w in ws], np.float32), np.array([w.z1 for w in ws], np.float32))

        self.opaque = [w for w in sc.walls if not w.transparent]
        self.glass = [w for w in sc.walls if w.transparent]
        (self.w_x1, self.w_y1, self.w_ex, self.w_ey, self.w_z0, self.w_z1) = arrays(self.opaque)
        self.w_len = np.hypot(self.w_ex, self.w_ey)
        self.w_u0 = np.array([w.u0 for w in self.opaque], np.float32)
        mats = sorted({w.mat for w in self.opaque})
        self.w_matnames = mats
        self.w_mat = np.array([mats.index(w.mat) for w in self.opaque])
        nx, ny = self.w_ey / np.maximum(self.w_len, 1e-6), -self.w_ex / np.maximum(self.w_len, 1e-6)
        self.w_shade = (0.86 + 0.14 * np.abs(nx * 0.4 + ny * 0.9)).astype(np.float32)
        self.w_full = (self.w_z0 <= 0.01) & (self.w_z1 >= 3.5)
        (self.g_x1, self.g_y1, self.g_ex, self.g_ey, self.g_z0, self.g_z1) = arrays(self.glass)
        self.g_len = np.hypot(self.g_ex, self.g_ey)
        self.s_cx = np.array([s.cx for s in sc.solids], np.float64)
        self.s_cy = np.array([s.cy for s in sc.solids], np.float64)
        self.s_br = np.array([s.bound_r() for s in sc.solids], np.float64)
        # per solid: its region's light and the height it can reach (a ceiling cuts it)
        self.s_light, self.s_z1 = [], []
        for s in sc.solids:
            reg = self.regions[self._region_of_point(s.cx, s.cy)]
            self.s_light.append(LIGHT.get(reg.light, 1.0))
            self.s_z1.append(min(s.z1, reg.ceiling) if reg.ceiling is not None else s.z1)
        b = sc.bounds
        self.ao_res = 0.05
        self.ao_x0, self.ao_y0 = b[0] - 1.0, b[2] - 1.0
        nx_, ny_ = int((b[1] - b[0] + 2) / self.ao_res), int((b[3] - b[2] + 2) / self.ao_res)
        self.ao = self._static_ao(nx_, ny_)

    def _region_of_point(self, x: float, y: float) -> int:
        for i, r in enumerate(self.regions):
            if r.contains(x, y):
                return i
        return self.default_region

    def region_index(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Region per point (the first region whose rectangle contains it, else the default)."""
        idx = np.full(x.shape, self.default_region, np.int16)
        for i in range(len(self.regions) - 2, -1, -1):
            x0, x1, y0, y1 = self.r_rect[i]
            idx[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = i
        return idx

    def _static_ao(self, nx: int, ny: int) -> np.ndarray:
        """Floor light map at 5 cm: darkening near walls and around furniture (contact shadows), and the
        sun's shadows of buildings, pillars and furniture on sunlit ground."""
        res = self.ao_res
        out = np.ones((ny, nx), np.float32)

        def window(xmin, xmax, ymin, ymax):
            i0, i1 = max(int((xmin - self.ao_x0) / res), 0), min(int((xmax - self.ao_x0) / res) + 1, nx)
            j0, j1 = max(int((ymin - self.ao_y0) / res), 0), min(int((ymax - self.ao_y0) / res) + 1, ny)
            if i0 >= i1 or j0 >= j1:
                return None
            xs = self.ao_x0 + (np.arange(i0, i1) + 0.5) * res
            ys = self.ao_y0 + (np.arange(j0, j1) + 0.5) * res
            X, Y = np.meshgrid(xs, ys)
            return (slice(j0, j1), slice(i0, i1)), X, Y

        for w in self.scene.walls:
            if w.z0 > 0.5:
                continue
            (ax, ay), (bx, by) = w.p1, w.p2
            win = window(min(ax, bx) - 0.8, max(ax, bx) + 0.8, min(ay, by) - 0.8, max(ay, by) + 0.8)
            if win is None:
                continue
            sl, X, Y = win
            ex, ey = bx - ax, by - ay
            t = np.clip(((X - ax) * ex + (Y - ay) * ey) / max(ex * ex + ey * ey, 1e-9), 0, 1)
            d = np.hypot(X - (ax + t * ex), Y - (ay + t * ey))
            out[sl] = np.minimum(out[sl], 1 - 0.25 * np.exp(-(d / 0.35) ** 2))
        for s in self.scene.solids:
            if s.z0 > 1.2:
                continue
            br = s.bound_r()
            win = window(s.cx - br - 0.8, s.cx + br + 0.8, s.cy - br - 0.8, s.cy + br + 0.8)
            if win is None:
                continue
            sl, X, Y = win
            if s.kind == "circle":
                d = np.maximum(np.hypot(X - s.cx, Y - s.cy) - s.r, 0)
            else:
                c, sn = math.cos(s.yaw), math.sin(s.yaw)
                lx = c * (X - s.cx) + sn * (Y - s.cy)
                ly = -sn * (X - s.cx) + c * (Y - s.cy)
                d = np.hypot(np.maximum(np.abs(lx) - s.hw, 0), np.maximum(np.abs(ly) - s.hd, 0))
            k = 0.55 if s.z0 < 0.05 else 0.3
            reach = 0.12 + 0.15 * min(br, 1.0)
            out[sl] *= 1 - k * np.exp(-(d / reach) ** 2)
        self.sun_map = self._sun_shadows(nx, ny) if self.r_sun.any() else None
        return out.astype(np.float32)

    def _sun_shadows(self, nx: int, ny: int) -> np.ndarray:
        """1 in the sun, SHADOW in the shade of a caster; soft edges. Each caster's shadow is the convex
        hull of its footprint moved along the sun direction from its bottom to its top height."""
        az, elev = self.scene.sun
        if elev <= 0.05:
            return np.ones((ny, nx), np.float32)
        gx, gy = -math.cos(az), -math.sin(az)  # shadows fall away from the sun
        k = 1.0 / math.tan(elev)
        shade = np.zeros((ny, nx), bool)
        res = self.ao_res
        casters: List[Tuple[np.ndarray, float, float]] = []
        for w in self.scene.walls:
            (ax, ay), (bx, by) = w.p1, w.p2
            L = math.hypot(bx - ax, by - ay) or 1.0
            px, py = -(by - ay) / L * 0.05, (bx - ax) / L * 0.05
            casters.append((np.array([[ax + px, ay + py], [bx + px, by + py], [bx - px, by - py], [ax - px, ay - py]]), w.z0, min(w.z1, 30.0)))
        for s, z1 in zip(self.scene.solids, self.s_z1):
            if not s.obstacle and s.z1 - s.z0 < 0.3:
                continue
            if s.kind == "circle":
                a = np.linspace(0, 2 * math.pi, 12, endpoint=False)
                pts = np.stack([s.cx + s.r * np.cos(a), s.cy + s.r * np.sin(a)], 1)
            else:
                c, sn = math.cos(s.yaw), math.sin(s.yaw)
                loc = np.array([[-s.hw, -s.hd], [s.hw, -s.hd], [s.hw, s.hd], [-s.hw, s.hd]])
                pts = np.stack([s.cx + c * loc[:, 0] - sn * loc[:, 1], s.cy + sn * loc[:, 0] + c * loc[:, 1]], 1)
            casters.append((pts, s.z0, min(z1, 30.0)))
        for pts, z0, z1 in casters:
            if z1 <= 0.05:
                continue
            a0, a1 = z0 * k, z1 * k
            hull = _convex_hull(np.concatenate([pts + [gx * a0, gy * a0], pts + [gx * a1, gy * a1]]))
            xmin, ymin = hull.min(0)
            xmax, ymax = hull.max(0)
            i0, i1 = max(int((xmin - self.ao_x0) / res), 0), min(int((xmax - self.ao_x0) / res) + 1, nx)
            j0, j1 = max(int((ymin - self.ao_y0) / res), 0), min(int((ymax - self.ao_y0) / res) + 1, ny)
            if i0 >= i1 or j0 >= j1:
                continue
            X, Y = np.meshgrid(self.ao_x0 + (np.arange(i0, i1) + 0.5) * res, self.ao_y0 + (np.arange(j0, j1) + 0.5) * res)
            inside = np.ones(X.shape, bool)
            for q in range(len(hull)):
                (x0, y0), (x1, y1) = hull[q], hull[(q + 1) % len(hull)]
                inside &= (x1 - x0) * (Y - y0) - (y1 - y0) * (X - x0) >= 0
            shade[j0:j1, i0:i1] |= inside
        m = 1.0 - (1.0 - SHADOW) * shade.astype(np.float32)
        for _ in range(2):  # soft penumbra, ~15 cm
            for ax_ in (0, 1):
                m = sum(np.roll(m, d, axis=ax_) for d in (-2, -1, 0, 1, 2)) / 5.0
        return m

    # -- the panorama ---------------------------------------------------------------
    def panorama(self, ox: float, oy: float, yaw: float, persons: Sequence[PersonView] = (),
                 animals: Sequence[AnimalView] = (), buttons_lit: Sequence[bool] = ()) -> Tuple[np.ndarray, np.ndarray]:
        """buttons_lit: one flag per scene button (missing ones are unlit)."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self._panorama(ox, oy, yaw, persons, animals, buttons_lit)

    def _panorama(self, ox, oy, yaw, persons, animals, buttons_lit=()) -> Tuple[np.ndarray, np.ndarray]:
        R, C, h = self.rows, self.cols, self.h
        ang = yaw + self.col_az
        dx, dy = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        used = self.used

        # ceilings and sky: for every region with a ceiling, where would each upward ray meet it, and is that
        # point inside the region? The nearest such hit is the ceiling; no hit is open sky.
        D = np.where(self.lower[:, None], self.rfloor[:, None], np.inf).astype(np.float32)
        D = np.broadcast_to(D, (R, C)).copy()
        creg = np.full((R, C), -1, np.int16)
        up_rows = np.nonzero(self.upper & used.any(1))[0]
        if len(up_rows):
            tau = self.row_tan[up_rows]
            for ri in range(len(self.regions)):
                c = self.r_ceil[ri]
                if not np.isfinite(c) or c <= h:
                    continue
                d = ((c - h) / tau).astype(np.float32)
                x = ox + d[:, None] * dx[None, :]
                y = oy + d[:, None] * dy[None, :]
                if self.r_has_rect[ri]:
                    x0, x1, y0, y1 = self.r_rect[ri]
                    inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                else:
                    inside = self.region_index(x, y) == ri
                sub = D[up_rows]
                closer = inside & (d[:, None] < sub)
                D[up_rows] = np.where(closer, d[:, None], sub)
                creg[up_rows] = np.where(closer, ri, creg[up_rows])

        # opaque walls: the WALL_LAYERS nearest hits per column, each covering only its own height band
        P = np.zeros((R, C, 3), np.float32)
        wseg = np.full((R, C), -1, np.int32)
        t_full = np.full(C, np.inf, np.float32)
        ss = None
        if len(self.opaque):
            denom = dx[:, None] * self.w_ey[None, :] - dy[:, None] * self.w_ex[None, :]
            wx, wy = self.w_x1 - ox, self.w_y1 - oy
            tt = (wx * self.w_ey - wy * self.w_ex)[None, :] / denom
            ss = (wx[None, :] * dy[:, None] - wy[None, :] * dx[:, None]) / denom
            ok = (np.abs(denom) > 1e-9) & (tt > 1e-3) & (ss >= 0) & (ss <= 1)
            tt = np.where(ok, tt, np.inf).astype(np.float32)
            K = min(WALL_LAYERS, tt.shape[1])
            part = np.argpartition(tt, K - 1, axis=1)[:, :K] if tt.shape[1] > K else np.tile(np.arange(tt.shape[1]), (C, 1))
            tk = np.take_along_axis(tt, part, 1)
            order = np.argsort(tk, 1)
            part, tk = np.take_along_axis(part, order, 1), np.take_along_axis(tk, order, 1)
            full = self.w_full[part] & np.isfinite(tk)
            t_full = np.where(full.any(1), np.where(full, tk, np.inf).min(1), np.inf).astype(np.float32)
            for layer in range(K - 1, -1, -1):
                t = tk[:, layer]
                seg = part[:, layer]
                z = h + self.row_tan[:, None] * t[None, :]
                m = used & np.isfinite(t)[None, :] & (z >= self.w_z0[seg][None, :]) & (z <= self.w_z1[seg][None, :]) & (t[None, :] < D)
                D = np.where(m, t[None, :], D)
                wseg = np.where(m, seg[None, :], wseg)
            ii, jj = np.nonzero(wseg >= 0)
            if len(ii):
                seg = wseg[ii, jj]
                t = D[ii, jj]
                z = h + self.row_tan[ii] * t
                u = ss[jj, seg] * self.w_len[seg] + self.w_u0[seg]
                light = self.r_light[self.region_index(ox + (t - 0.05) * dx[jj], oy + (t - 0.05) * dy[jj])]
                L = np.maximum(self.w_len[seg], 1e-6)
                cosi = np.abs(dx[jj] * self.w_ey[seg] - dy[jj] * self.w_ex[seg]) / L
                if self.r_sun.any():  # sunlit walls: bright when they face the sun, shaded when they don't
                    sunny = light >= LIGHT["sun"]
                    if sunny.any():
                        nxw, nyw = self.w_ey[seg] / L, -self.w_ex[seg] / L
                        flip = np.where(dx[jj] * nxw + dy[jj] * nyw > 0, -1.0, 1.0)  # the face toward the camera
                        sax, say = math.cos(self.scene.sun[0]), math.sin(self.scene.sun[0])
                        lam = 0.42 + 0.58 * np.clip(flip * (nxw * sax + nyw * say), 0, 1) * math.cos(self.scene.sun[1])
                        light = np.where(sunny, light * lam, light)
                self._foot = t / self.ppr / np.maximum(cosi, 0.2)  # metres of wall per pixel, for texture filtering
                mat = self.w_mat[seg]
                for mi, name in enumerate(self.w_matnames):
                    k = np.nonzero(mat == mi)[0]
                    if len(k) == 0:
                        continue
                    self._kfoot = self._foot[k]
                    rgb = self._wall_material(name, u[k], z[k], seg[k], ii[k], jj[k], t[k], dx, dy, ox, oy)
                    P[ii[k], jj[k]] = rgb * (self.w_shade[seg[k]] * light[k])[:, None]

        # ceilings that no wall hides, and the sky
        cm = (creg >= 0) & (wseg < 0) & used
        ii, jj = np.nonzero(cm)
        if len(ii):
            d = D[ii, jj]
            P[ii, jj] = self._ceiling(ox + d * dx[jj], oy + d * dy[jj], creg[ii, jj])
        sm = np.isinf(D) & used
        ii, jj = np.nonzero(sm)
        if len(ii):
            P[ii, jj] = tx.sky(self.row_el[ii]) * SKY_LIGHT

        # furniture and pillars, then people and animals (depth-tested against D)
        if len(self.scene.solids):  # only those inside the camera's field of view
            vx, vy = self.s_cx - ox, self.s_cy - oy
            dist = np.hypot(vx, vy)
            rel = (np.arctan2(vy, vx) - yaw + np.pi) % (2 * np.pi) - np.pi
            half = np.arcsin(np.clip(self.s_br / np.maximum(dist, 1e-6), 0, 1))
            seen = (np.abs(rel) - half < self.az_max) & (dist > self.s_br + 0.02)
            for i in np.nonzero(seen)[0]:
                self._solid(self.scene.solids[i], self.s_z1[i], self.s_light[i], P, D, ox, oy, yaw, dx, dy, t_full)
        for bi, b in enumerate(self.scene.buttons):
            self._button(b, bi < len(buttons_lit) and bool(buttons_lit[bi]), P, D, ox, oy, yaw, dx, dy)
        movers: List[Tuple[float, object]] = [(math.hypot(p.x - ox, p.y - oy), p) for p in list(persons) + list(animals)]
        for _, p in sorted(movers, key=lambda q: -q[0]):
            self._billboard(p, P, D, ox, oy, yaw, dx, dy)  # type: ignore[arg-type]
        for a in animals:
            if a.hand is not None:
                self._leash(a, P, D, ox, oy, yaw)

        # floor last: marble (with reflections of what is already in P) or granite setts
        fm = self.lower[:, None] & (D >= self.rfloor[:, None] - 1e-4) & used
        self._floor(P, D, fm, ox, oy, dx, dy, persons, animals)

        # see-through glass: tint and frame whatever lies behind it
        if len(self.glass):
            self._glass_pass(P, D, ox, oy, dx, dy)
        return P, D

    # -- materials ---------------------------------------------------------------------
    def _wall_material(self, name: str, u, z, seg, ii, jj, t_w, dx, dy, ox, oy) -> np.ndarray:
        foot = self._kfoot
        if name == "wood_wall":
            return _wood_stone(u, z, 0.95, foot)
        if name == "dark_wood":  # dark stained oak panelling and beams (scanned office scenes)
            return _dark_wood(u, z, foot)
        if name == "window":  # a window in a painted wall: sill below 0.85 m, head above 2.3 m
            out = np.empty((len(u), 3), np.float32)
            out[:] = (0.91, 0.89, 0.85)
            out[z < 0.08] = (0.76, 0.74, 0.70)
            g = (z >= 0.85) & (z <= 2.3)
            if g.any():
                gk = np.nonzero(g)[0]
                out[gk] = self._painted_window(name, u[gk], z[gk] + 0.75, seg[gk], ii[gk], jj[gk], t_w[gk], dx, dy, ox, oy)
                L = self.w_len[seg[gk]]
                frame = (u[gk] < 0.06) | (u[gk] > L - 0.06) | (np.abs(u[gk] - L / 2) < 0.03) | (z[gk] < 0.9) | (z[gk] > 2.25) | (np.abs(z[gk] - 1.95) < 0.025)
                out[gk[frame]] = (0.12, 0.12, 0.13)  # dark window frames, a mullion and a transom
            return out
        if name == "stone_wall":
            return _sample_wrap(tx.stone(), u, z, tx.STONE_M, foot)
        if name == "painted":  # painted indoor drywall with an 8 cm skirting board at the floor (scanned office scenes)
            out = np.empty((len(u), 3), np.float32)
            out[:] = (0.91, 0.89, 0.85)
            out[z < 0.08] = (0.76, 0.74, 0.70)
            return out
        if name == "stone_clad":
            out = _sample_wrap(tx.stone_clad(), u, z, tx.STONE_CLAD_M, foot)
            low = z < 0.3
            out[low] = np.array(tx.outdoor_palette()["plinth"], np.float32)
            return out
        if name == "office_facade":
            return _sample_wrap(tx.office_facade(), u, z, tx.OFFICE_M, foot)
        if name in ("shopfront", "bar_front"):
            return self._shopfront(name, u, z, seg, ii, jj, t_w, dx, dy, ox, oy)
        if name == "door_frame":
            return np.full((len(u), 3), (0.14, 0.14, 0.16), np.float32)
        if name == "elevator_door":  # closed brushed-steel lift doors with a centre seam, a frame, and a floor display above
            L = self.w_len[seg]
            out = np.empty((len(u), 3), np.float32)
            streak = 0.62 + 0.035 * np.sin(u * 211.0) * np.sin(u * 37.0) + 0.05 * np.clip(1.0 - z / 2.1, 0, 1)
            out[:] = streak[:, None] * np.array((0.97, 0.99, 1.03), np.float32)
            out[np.abs(u - L / 2) < 0.006] = (0.08, 0.08, 0.09)  # the seam between the two leaves
            frame = (u < 0.07) | (u > L - 0.07) | ((z > 2.1) & (z < 2.18)) | (z < 0.02)
            out[frame] = (0.38, 0.39, 0.41)
            above = z >= 2.18
            out[above] = (0.91, 0.89, 0.85)
            disp = above & (z > 2.24) & (z < 2.36) & (np.abs(u - L / 2) < 0.12)
            out[disp] = (0.03, 0.03, 0.035)
            out[disp & (np.abs(u - L / 2) < 0.025) & (np.abs(z - 2.3) < 0.04)] = (1.6, 0.45, 0.1)  # the floor number
            return out
        if name == "curtain":
            c = tx.curtain()
            idx = ((u % 1.0) * c.shape[0]).astype(np.int64) % c.shape[0]
            return c[idx] * (0.9 + 0.1 * np.clip(z / 3.6, 0, 1))[:, None]
        if name in ("glass", "glass_door"):
            return self._painted_window(name, u, z, seg, ii, jj, t_w, dx, dy, ox, oy)
        if name == "dark_door":  # tinted glass doors in a dark frame, as on the venue's side walls
            out = np.empty((len(u), 3), np.float32)
            out[:] = (0.1, 0.11, 0.15)
            seg_len = self.w_len[seg]
            frame = (u < 0.07) | (u > seg_len - 0.07) | (np.abs(u - seg_len / 2) < 0.03) | (z < 0.1) | ((z > 2.2) & (z < 2.3))
            out[frame] = (0.2, 0.2, 0.22)
            out[(np.abs(z - 1.05) < 0.02) & ~frame] = (0.55, 0.55, 0.57)  # push bars
            above = z > 2.3
            out[above] = _wood_stone(u[above], z[above], 1.0)
            return out
        return np.full((len(u), 3), 0.6, np.float32)

    def _behind(self, seg, ii, jj, t_w, dx, dy, ox, oy, depth):
        """Follow the ray through a window to a backdrop `depth` behind it: (position along, height) there."""
        ex, ey, L = self.w_ex[seg], self.w_ey[seg], np.maximum(self.w_len[seg], 1e-6)
        nx, ny = ey / L, -ex / L
        dn = np.abs(dx[jj] * nx + dy[jj] * ny)
        t2 = t_w + depth / np.maximum(dn, 0.15)
        hx, hy = ox + dx[jj] * t2, oy + dy[jj] * t2
        uf = ((hx - self.w_x1[seg]) * ex + (hy - self.w_y1[seg]) * ey) / L
        zf = self.h + self.row_tan[ii] * t2
        return uf, zf

    def _painted_window(self, name, u, z, seg, ii, jj, t_w, dx, dy, ox, oy) -> np.ndarray:
        """An opaque window onto a painted building (where the scene has nothing outside)."""
        uf, zf = self._behind(seg, ii, jj, t_w, dx, dy, ox, oy, FACADE_DIST)
        img = tx.facade()
        col = ((uf * tx.FACADE_PX_M).astype(np.int64)) % img.shape[1]
        row = np.clip((tx.FACADE_Z0_ROW - zf * tx.FACADE_PX_M).astype(np.int64), 0, img.shape[0] - 1)
        out = img[row, col] * np.array([0.7, 0.76, 1.1], np.float32)  # daylight through indoor white balance: blue
        frame = (u < 0.05) | (u > self.w_len[seg] - 0.05) | (z < 0.06) | ((z > 2.9) & (z < 3.0))
        if name == "glass_door":
            frame |= np.abs(u - self.w_len[seg] / 2) < 0.04
            frame |= (np.abs(z - 1.0) < 0.025)
        out[frame] = (0.13, 0.13, 0.15)
        out[z >= 3.0] = (0.12, 0.12, 0.14)  # dark bulkhead above the glass
        return out

    def _shopfront(self, name, u, z, seg, ii, jj, t_w, dx, dy, ox, oy) -> np.ndarray:
        """Shop windows under the arcade: an interior a few metres behind dark glass, mullions, a fascia."""
        uf, zf = self._behind(seg, ii, jj, t_w, dx, dy, ox, oy, INTERIOR_DEPTH)
        img = tx.interior("bar" if name == "bar_front" else "shop")
        hh, ww = img.shape[:2]
        col = ((uf / tx.INTERIOR_M[0]) * ww).astype(np.int64) % ww
        row = np.clip(((1 - zf / tx.INTERIOR_M[1]) * hh).astype(np.int64), 0, hh - 1)
        inside = img[row, col]
        glass = np.array(tx.outdoor_palette()["shop_glass"], np.float32)
        # interiors are lit from inside: divide by the arcade light so they don't brighten with the sun
        out = inside * (0.55 / LIGHT["shade"]) + glass * 0.6
        L = self.w_len[seg]
        frame = (np.abs(((u + 1.0) % 2.0) - 1.0) < 0.04) | (u < 0.05) | (u > L - 0.05) | (z < 0.08) | (np.abs(z - 3.0) < 0.05)
        out[frame] = (0.16, 0.16, 0.17)
        out[z > 3.6] = (0.2, 0.2, 0.21)  # fascia band up to the arcade ceiling
        return out

    def _ceiling(self, x, y, reg) -> np.ndarray:
        out = np.empty((len(x), 3), np.float32)
        for ri in np.unique(reg):
            m = reg == ri
            light = self.r_light[ri]
            sx, sy = self.r_spacing[ri]
            if self.regions[ri].light == "indoor":
                base = np.full(int(m.sum()), 0.5, np.float32)
                tint = np.array([0.98, 0.97, 0.93], np.float32)
            else:  # an arcade soffit: pale, lit by daylight bouncing off the plaza
                base = np.full(int(m.sum()), 0.42, np.float32) * light
                tint = np.array([0.95, 0.95, 0.96], np.float32)
            if sx > 0 and sy > 0:
                lx = (x[m] - sx / 2) % sx - sx / 2
                ly = (y[m] - sy / 2) % sy - sy / 2
                d2 = lx * lx + ly * ly
                base = base + 7.0 * (d2 < LIGHT_R ** 2) + 0.3 * np.exp(-d2 / 0.08)
            out[m] = base[:, None] * tint
        return out

    def _floor(self, P, D, fm, ox, oy, dx, dy, persons, animals) -> None:
        ii, jj = np.nonzero(fm)
        if len(ii) == 0:
            return
        r = self.rfloor[ii]
        x = ox + r * dx[jj]
        y = oy + r * dy[jj]
        reg = self.region_index(x, y)
        foot = self.floor_foot[ii]
        marble, wood = self.r_marble[reg], self.r_wood[reg]
        rgb = np.empty((len(ii), 3), np.float32)
        mi, gi, wi = np.nonzero(marble)[0], np.nonzero(~marble & ~wood)[0], np.nonzero(wood)[0]
        if len(mi):
            rgb[mi] = _marble(x[mi], y[mi], foot[mi])
        if len(gi):
            rgb[gi] = _granite(x[gi], y[gi], foot[gi])
        if len(wi):
            rgb[wi] = _wood(x[wi], y[wi], foot[wi])
        fx, fy = (x - self.ao_x0) / self.ao_res - 0.5, (y - self.ao_y0) / self.ao_res - 0.5
        ao = _bilinear(self._ao_with(persons, animals), fx, fy)
        if self.sun_map is not None:  # sun shadows only where the sun shines
            sunlit = self.r_sun[reg]
            if sunlit.any():
                ao[sunlit] *= _bilinear(self.sun_map, fx[sunlit], fy[sunlit])
        rgb *= (ao * self.r_light[reg])[:, None]
        glossy = np.nonzero(marble | wood)[0]
        if len(glossy):  # lacquered oak is satin: a weaker, blurrier reflection than polished marble
            self._reflect(P, D, rgb, glossy, ii, jj, r, x, y, dx, dy, reg, gloss=np.where(wood[glossy], 0.35, 1.0).astype(np.float32))
        P[ii, jj] = rgb

    def _reflect(self, P, D, rgb, mi, ii, jj, r, x, y, dx, dy, reg, gloss=None) -> None:
        """Polished marble (gloss 1) or satin wood: a reflection of what stands on it, and highlights of the downlights."""
        ii, jj, r, x, y, reg = ii[mi], jj[mi], r[mi], x[mi], y[mi], reg[mi]
        tau = -self.row_tan[ii]  # > 0
        dh = D[self.horizon_row, jj]
        d = np.maximum(np.where(np.isfinite(dh), dh, 60.0), r + 0.05)
        for _ in range(2):
            s2 = tau - 2 * self.h / d
            row = np.clip(((self.el_hi - np.arctan(s2)) * self.ppr - 0.5).astype(np.int32), 0, self.rows - 1)
            dd = D[row, jj]
            d = np.maximum(np.where(np.isfinite(dd), dd, 60.0), r + 0.05)
        s2 = tau - 2 * self.h / d
        rowf = (self.el_hi - np.arctan(s2)) * self.ppr - 0.5
        g = np.ones(len(ii), np.float32) if gloss is None else gloss
        refl = _blurred_rows(P, rowf, jj, spread=(1.5 + 0.08 * (d - r) * self.ppr / np.maximum(d, 1.0)) / np.sqrt(g))
        fres = self.floor_fresnel[ii] * np.clip((d - r) / 0.3, 0, 1) * g  # nothing to reflect right at an object's foot
        out = rgb[mi] * (0.92 * (1 - fres))[:, None] + refl * (fres * 0.85)[:, None]
        # glossy highlights of the downlights: where the mirrored ray meets the ceiling, if no wall is nearer
        H = self.r_ceil[reg]
        k = np.where(np.isfinite(H), H, 0.0) / np.maximum(tau, 1e-3)  # floor point -> ceiling, horizontally
        sxy = self.r_spacing[reg]
        lit = np.isfinite(H) & ((r + k) < np.where(np.isfinite(dh), dh, 1e9)) & (sxy[:, 0] > 0)
        if lit.any():
            kl = k[lit]
            cxp, cyp = x[lit] + dx[jj[lit]] * kl, y[lit] + dy[jj[lit]] * kl
            sx, sy = sxy[lit, 0], sxy[lit, 1]
            lx = (cxp - sx / 2) % sx - sx / 2
            ly = (cyp - sy / 2) % sy - sy / 2
            spread = 0.02 + 0.004 * kl  # polished, not a mirror: the highlight widens with distance
            spec = np.exp(-(lx * lx + ly * ly) / spread)
            out[lit] += ((0.35 + 0.6 * fres[lit]) * spec)[:, None] * np.array([1.0, 0.97, 0.9], np.float32)
        rgb[mi] = out

    def _ao_with(self, persons: Sequence[PersonView], animals: Sequence[AnimalView] = ()) -> np.ndarray:
        if not persons and not animals:
            return self.ao
        ao = self.ao.copy()
        for group, rad_m, var, k in ((persons, 0.6, 0.07, 0.5), (animals, 0.4, 0.03, 0.45)):
            rad = int(rad_m / self.ao_res)
            g = np.arange(-rad, rad + 1, dtype=np.float32) * self.ao_res
            blob = 1 - k * np.exp(-(g[:, None] ** 2 + g[None, :] ** 2) / var)
            for p in group:
                ci = int(round((p.x - self.ao_x0) / self.ao_res - 0.5))
                cj = int(round((p.y - self.ao_y0) / self.ao_res - 0.5))
                j0, j1, i0, i1 = cj - rad, cj + rad + 1, ci - rad, ci + rad + 1
                if j0 < 0 or i0 < 0 or j1 > ao.shape[0] or i1 > ao.shape[1]:
                    continue
                ao[j0:j1, i0:i1] *= blob
        return ao

    def _glass_pass(self, P, D, ox, oy, dx, dy) -> None:
        denom = dx[:, None] * self.g_ey[None, :] - dy[:, None] * self.g_ex[None, :]
        wx, wy = self.g_x1 - ox, self.g_y1 - oy
        tt = (wx * self.g_ey - wy * self.g_ex)[None, :] / denom
        ss = (wx[None, :] * dy[:, None] - wy[None, :] * dx[:, None]) / denom
        ok = (np.abs(denom) > 1e-9) & (tt > 1e-3) & (ss >= 0) & (ss <= 1)
        tt = np.where(ok, tt, np.inf)
        k = np.argmin(tt, 1)
        ar = np.arange(len(k))
        tg = tt[ar, k].astype(np.float32)
        u_col = ss[ar, k] * self.g_len[k]
        z = self.h + self.row_tan[:, None] * tg[None, :]
        m = self.used & np.isfinite(tg)[None, :] & (z >= self.g_z0[k][None, :]) & (z <= self.g_z1[k][None, :]) & (D > tg[None, :])
        ii, jj = np.nonzero(m)
        if len(ii) == 0:
            return
        zz = z[ii, jj]
        u = u_col[jj]
        L = self.g_len[k[jj]]
        light = self.r_light[self.region_index(ox + (tg[jj] - 0.05) * dx[jj], oy + (tg[jj] - 0.05) * dy[jj])]
        frame = (u < 0.05) | (u > L - 0.05) | (zz < 0.06) | (zz > 2.95)
        cur = P[ii, jj]
        tinted = cur * np.array([0.5, 0.56, 0.68], np.float32) + 0.03 * light[:, None]  # tinted solar-control glass
        tinted[frame] = np.array([0.13, 0.13, 0.15], np.float32) * light[frame, None]
        P[ii, jj] = tinted
        D[ii[frame], jj[frame]] = tg[jj[frame]]

    def _solid(self, s: Solid, z1: float, light: float, P, D, ox, oy, yaw, dx, dy, wall_far) -> None:
        vx, vy = s.cx - ox, s.cy - oy
        dist = math.hypot(vx, vy)
        br = s.bound_r()
        if dist <= br + 0.02:
            return
        rel = (math.atan2(vy, vx) - yaw + math.pi) % (2 * math.pi) - math.pi
        half = math.asin(min(br / dist, 1.0))
        c0 = int(math.floor((self.az_max - (rel + half)) * self.ppr))
        c1 = int(math.ceil((self.az_max - (rel - half)) * self.ppr)) + 1
        c0, c1 = max(c0, 0), min(c1, self.cols)
        if c0 >= c1:
            return
        if dist - br > float(wall_far[c0:c1].max()):
            return
        cdx, cdy = dx[c0:c1], dy[c0:c1]
        if s.kind == "circle":
            b = cdx * vx + cdy * vy
            disc = b * b - (dist * dist - s.r * s.r)
            hit = disc > 0
            sq = np.sqrt(np.maximum(disc, 0))
            t_in, t_out = b - sq, b + sq
            hx, hy = ox + cdx * t_in - s.cx, oy + cdy * t_in - s.cy
            u = (np.arctan2(hy, hx) + math.pi) * s.r
            nxl, nyl = hx / s.r, hy / s.r
            front = np.zeros(c1 - c0, bool)
        else:
            c, sn = math.cos(s.yaw), math.sin(s.yaw)
            olx, oly = -(c * vx + sn * vy), -(-sn * vx + c * vy)
            dlx, dly = c * cdx + sn * cdy, -sn * cdx + c * cdy
            with np.errstate(divide="ignore", invalid="ignore"):
                ax1, ax2 = (-s.hw - olx) / dlx, (s.hw - olx) / dlx
                ay1, ay2 = (-s.hd - oly) / dly, (s.hd - oly) / dly
            tminx, tmaxx = np.minimum(ax1, ax2), np.maximum(ax1, ax2)
            tminy, tmaxy = np.minimum(ay1, ay2), np.maximum(ay1, ay2)
            t_in, t_out = np.maximum(tminx, tminy), np.minimum(tmaxx, tmaxy)
            hit = (t_in < t_out) & (t_out > 0)
            xface = tminx > tminy
            lxh, lyh = olx + dlx * t_in, oly + dly * t_in
            u = np.where(xface, lyh + s.hd, s.hw - lxh)
            nxl = np.where(xface, -np.sign(dlx), 0.0)
            nyl = np.where(xface, 0.0, -np.sign(dly))
            front = (~xface) & (nyl > 0)
            # world-frame normal for shading
            nxl, nyl = c * nxl - sn * nyl, sn * nxl + c * nyl
        hit &= (t_in > 0.02) & (t_in < wall_far[c0:c1])
        if not hit.any():
            return
        tmin, tmax = float(t_in[hit].min()), float(t_out[hit].max())
        h = self.h
        els = [math.atan2(z - h, t) for z in (s.z0, z1) for t in (tmin, tmax)]
        r0 = max(int(math.floor((self.el_hi - max(els)) * self.ppr)) - 1, 0)
        r1 = min(int(math.ceil((self.el_hi - min(els)) * self.ppr)) + 2, self.rows)
        if r0 >= r1:
            return
        tau = self.row_tan[r0:r1, None]
        safe = np.where(np.abs(tau) < 1e-6, 1e-6, tau)
        za, zb = (s.z0 - h) / safe, (z1 - h) / safe
        te = np.where(tau > 0, za, zb)
        tx_ = np.where(tau > 0, zb, za)
        t_lo = np.maximum(t_in[None, :], te)
        t_hi = np.minimum(t_out[None, :], tx_)
        Dsub = D[r0:r1, c0:c1]
        m = hit[None, :] & (t_lo <= t_hi) & (t_lo < Dsub)
        if not m.any():
            return
        side = t_in[None, :] >= te
        ii, jj = np.nonzero(m)
        sd = side[ii, jj]
        z = h + self.row_tan[r0 + ii] * t_lo[ii, jj]
        if light > 1.0:  # in daylight: the sun side is much brighter than the far side
            sax, say = math.cos(self.scene.sun[0]), math.sin(self.scene.sun[0])
            lam = (0.55 + 0.45 * np.clip(nxl[jj] * sax + nyl[jj] * say, 0, 1)).astype(np.float32)
        else:
            lam = (0.8 + 0.2 * (nxl[jj] * -0.3 + nyl[jj] * 0.95)).astype(np.float32)  # light from the facade side
        rgb = np.empty((len(ii), 3), np.float32)
        si = np.nonzero(sd)[0]
        if len(si):
            fr = front[jj[si]]
            rgb[si] = _solid_material(s.mat, u[jj[si]], z[si], s) * lam[si, None]
            if s.front and fr.any():
                fi = si[fr]
                rgb[fi] = _front_material(s.front, u[jj[fi]] / (2 * s.hw), (z[fi] - s.z0) / (z1 - s.z0))
        ci = np.nonzero(~sd)[0]
        if len(ci):
            top = self.row_tan[r0 + ii[ci]] < 0
            capm = s.cap or s.mat
            base = _solid_material(capm, np.zeros(len(ci), np.float32), np.full(len(ci), z1, np.float32), s)
            rgb[ci] = base * np.where(top, 1.08, 0.45)[:, None]
        P[r0 + ii, c0 + jj] = rgb * light
        D[r0 + ii, c0 + jj] = t_lo[ii, jj]

    def _button(self, b, lit: bool, P, D, ox, oy, yaw, dx, dy) -> None:
        """A push button on a wall plate: steel face with an up arrow, a light ring (dark grey, or glowing blue-white
        with a halo when lit), drawn on the plane of its face. Only the columns and rows the plate covers are touched."""
        nx, ny = b.normal
        vx, vy = b.x - ox, b.y - oy
        if nx * -vx + ny * -vy <= 0.02:  # the camera is behind (or level with) the face
            return
        tx_, ty_ = -ny, nx  # along the face (the same sideways axis as Button.local)
        pw, ph = b.panel[0] / 2 + 0.03, b.panel[1] / 2 + 0.03  # the plate plus room for the halo
        rels = []
        for k in (-pw, pw):
            ax, ay = vx + tx_ * k, vy + ty_ * k
            rels.append((math.atan2(ay, ax) - yaw + math.pi) % (2 * math.pi) - math.pi)
        lo_rel, hi_rel = min(rels), max(rels)
        if hi_rel - lo_rel > math.pi:
            return
        c0 = max(int(math.floor((self.az_max - hi_rel) * self.ppr)) - 1, 0)
        c1 = min(int(math.ceil((self.az_max - lo_rel) * self.ppr)) + 2, self.cols)
        if c0 >= c1:
            return
        cdx, cdy = dx[c0:c1], dy[c0:c1]
        den = nx * cdx + ny * cdy
        t = np.where(den < -1e-6, (nx * vx + ny * vy) / np.where(den < -1e-6, den, -1.0), np.inf).astype(np.float32)
        s_ = (ox + t * cdx - b.x) * tx_ + (oy + t * cdy - b.y) * ty_  # sideways on the face
        okc = np.isfinite(t) & (np.abs(s_) <= pw)
        if not okc.any():
            return
        tmin, tmax = float(t[okc].min()), float(t[okc].max())
        zc = b.z + b.panel_dz
        h = self.h
        els = [math.atan2(z - h, tt) for z in (zc - ph, zc + ph) for tt in (tmin, tmax)]
        r0 = max(int(math.floor((self.el_hi - max(els)) * self.ppr)) - 1, 0)
        r1 = min(int(math.ceil((self.el_hi - min(els)) * self.ppr)) + 2, self.rows)
        if r0 >= r1:
            return
        tt = t[None, :]
        z = h + self.row_tan[r0:r1, None] * tt
        v = z - b.z
        sv = np.broadcast_to(s_[None, :], v.shape)
        Dsub = D[r0:r1, c0:c1]
        front = okc[None, :] & (tt <= Dsub + 0.03)  # the wall behind is at about the same depth: allow for it
        plate = front & (np.abs(sv) <= b.panel[0] / 2) & (np.abs(z - zc) <= b.panel[1] / 2)
        r = np.hypot(sv, v)
        sub = P[r0:r1, c0:c1]
        if plate.any():
            edge = (np.abs(sv) > b.panel[0] / 2 - 0.006) | (np.abs(z - zc) > b.panel[1] / 2 - 0.006)
            col = np.where(edge[..., None], np.float32(0.42), (0.66 + 0.03 * np.sin(sv * 400.0))[..., None] * np.array((0.98, 0.99, 1.02), np.float32))
            sub[plate] = col[plate]
        ring = front & (r <= b.ring) & (r > b.radius)
        face = front & (r <= b.radius)
        if lit:
            sub[ring] = (0.75, 1.7, 3.8)  # glowing: a bright light blue in the camera
            halo = front & (r > b.ring) & (r < b.ring + 0.045)
            if halo.any():
                g = np.exp(-(r[halo] - b.ring) / 0.012)[:, None].astype(np.float32)
                sub[halo] = sub[halo] * (1 - 0.5 * g) + g * np.array((0.3, 0.9, 2.4), np.float32)
        else:
            sub[ring] = (0.16, 0.16, 0.17)
        if face.any():
            # up arrow: a triangle on the face, dark on the steel
            arrow = (v > -0.4 * b.radius) & (v < 0.55 * b.radius) & (np.abs(sv) < (0.55 * b.radius - v) * 0.75)
            stem = (np.abs(sv) < 0.12 * b.radius) & (v <= -0.4 * b.radius + 1e-6) & (v > -0.7 * b.radius)
            fc = np.empty(v.shape + (3,), np.float32)
            fc[:] = (0.84, 0.85, 0.87)
            fc[arrow | stem] = (0.1, 0.1, 0.11)
            fc[r > b.radius - 0.003] = (0.5, 0.5, 0.52)  # the button's rim
            sub[face] = fc[face]
        drawn = plate | ring | face
        Dsub[drawn] = np.broadcast_to(tt, Dsub.shape)[drawn]

    def _billboard(self, p, P, D, ox, oy, yaw, dx, dy) -> None:
        """A person or animal: its sprite on an upright plane facing the camera, depth-tested."""
        vx, vy = p.x - ox, p.y - oy
        dist = math.hypot(vx, vy)
        if dist < 0.15:
            return
        to_cam = math.atan2(-vy, -vx)
        view, mirror = people_mod.pick_view(p.facing, to_cam)
        if getattr(p, "frame", None) and view == "front":
            view = p.frame
        spr = people_mod.sprite(p.look, view)
        Hm = p.height * spr.height_scale
        Wm = Hm * spr.aspect
        nx, ny = -vx / dist, -vy / dist  # plane normal, toward the camera
        ax, ay = -ny, nx  # the camera's right along the plane
        rel = (math.atan2(vy, vx) - yaw + math.pi) % (2 * math.pi) - math.pi
        half = math.atan2(Wm / 2, dist)
        c0 = max(int(math.floor((self.az_max - (rel + half)) * self.ppr)), 0)
        c1 = min(int(math.ceil((self.az_max - (rel - half)) * self.ppr)) + 1, self.cols)
        if c0 >= c1:
            return
        cdx, cdy = dx[c0:c1], dy[c0:c1]
        dn = cdx * nx + cdy * ny
        t = (vx * nx + vy * ny) / np.where(np.abs(dn) < 1e-6, -1e-6, dn)
        sx = (ox + cdx * t - p.x) * ax + (oy + cdy * t - p.y) * ay
        uu = 0.5 + sx / Wm
        okc = (t > 0.05) & (uu >= 0) & (uu < 1)
        if not okc.any():
            return
        tmin, tmax = float(t[okc].min()), float(t[okc].max())
        els = [math.atan2(z - self.h, tt) for z in (0.0, Hm) for tt in (tmin, tmax)]
        r0 = max(int(math.floor((self.el_hi - max(els)) * self.ppr)) - 1, 0)
        r1 = min(int(math.ceil((self.el_hi - min(els)) * self.ppr)) + 2, self.rows)
        if r0 >= r1:
            return
        # mip level: sprite pixels per panorama pixel
        ratio = (spr.levels[0].shape[0] / Hm) / (self.ppr / dist)
        lvl = int(np.clip(math.floor(math.log2(max(ratio, 1.0))), 0, len(spr.levels) - 1))
        img = spr.levels[lvl]
        sh, sw = img.shape[:2]
        z = self.h + self.row_tan[r0:r1, None] * t[None, :]
        vv = 1.0 - z / Hm
        m = okc[None, :] & (vv >= 0) & (vv < 1) & (t[None, :] < D[r0:r1, c0:c1])
        if not m.any():
            return
        ii, jj = np.nonzero(m)
        col = (uu[jj] * sw).astype(np.int64)
        if mirror:
            col = sw - 1 - col
        row = (vv[ii, jj] * sh).astype(np.int64)
        px = img[np.clip(row, 0, sh - 1), np.clip(col, 0, sw - 1)]
        a = px[:, 3:4]
        keep = a[:, 0] > 0.02
        ii, jj, px, a = ii[keep], jj[keep], px[keep], a[keep]
        light = self.r_light[self._region_of_point(p.x, p.y)]
        cur = P[r0 + ii, c0 + jj]
        P[r0 + ii, c0 + jj] = cur * (1 - a) + px[:, :3] * (0.95 * light) * a
        solid = a[:, 0] > 0.5
        D[r0 + ii[solid], c0 + jj[solid]] = t[jj[solid]]

    def _leash(self, a: AnimalView, P, D, ox, oy, yaw) -> None:
        """A thin dark leash from the holder's hand down to the dog's collar, sagging a little."""
        hx, hy = a.hand  # type: ignore[misc]
        cx, cy = a.x + 0.22 * math.cos(a.facing), a.y + 0.22 * math.sin(a.facing)
        n = 80
        s = np.linspace(0, 1, n, dtype=np.float32)
        x = hx + (cx - hx) * s
        y = hy + (cy - hy) * s
        z = 0.85 + (0.33 - 0.85) * s - 0.12 * np.sin(np.pi * s)
        vx, vy = x - ox, y - oy
        d = np.hypot(vx, vy)
        az = (np.arctan2(vy, vx) - yaw + np.pi) % (2 * np.pi) - np.pi
        el = np.arctan2(z - self.h, d)
        col = ((self.az_max - az) * self.ppr).astype(np.int64)
        row = ((self.el_hi - el) * self.ppr).astype(np.int64)
        light = self.r_light[self._region_of_point(a.x, a.y)]
        for dr, dc in ((0, 0), (1, 0)):
            r, c = row + dr, col + dc
            ok = (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)
            r, c, dd = r[ok], c[ok], d[ok]
            vis = dd < D[r, c]
            P[r[vis], c[vis]] = np.array([0.05, 0.05, 0.06], np.float32) * light

    # -- fisheye image -----------------------------------------------------------------------
    def to_fisheye(self, P: np.ndarray, d_row: float = 0.0, d_col: float = 0.0) -> np.ndarray:
        """Bilinear remap of the panorama into the internal-resolution fisheye image (sway: whole-pixel shifts)."""
        C = self.cols
        flat = P.reshape(-1, 3)
        idx = self._idx + int(round(d_row)) * C + int(round(d_col))
        np.clip(idx, 0, flat.shape[0] - C - 2, out=idx)
        w00, w01, w10, w11 = self._w
        out = flat[idx] * w00
        out += flat[idx + 1] * w01
        out += flat[idx + C] * w10
        out += flat[idx + C + 1] * w11
        return out


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull (monotone chain)."""
    p = sorted(set(map(tuple, np.round(pts, 4))))
    if len(p) < 3:
        return np.array(p, np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper: List[Tuple[float, float]] = []
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1], np.float64)


def _mip_sample(levels: List[np.ndarray], fx, fy, size_m: float, foot) -> np.ndarray:
    """Sample a tiling texture (size_m per repeat) at the mip level that matches each pixel's footprint."""
    n0 = levels[0].shape[0]
    lvl = np.clip(np.log2(np.maximum(foot * n0 / size_m, 1e-6)), 0, len(levels) - 1).astype(np.int32)
    out = np.empty((len(fx), 3), np.float32)
    for L in np.unique(lvl):
        m = lvl == L
        tex = levels[L]
        n = tex.shape[0]
        k = np.float32(n / size_m)
        out[m] = tex[(fy[m] * k).astype(np.int32) % n, (fx[m] * k).astype(np.int32) % n]
    return out


def _marble(x, y, foot) -> np.ndarray:
    """Cream marble tiles, a different patch of veins per tile, with grout lines."""
    tile_x = np.floor(x * (1.0 / MARBLE_TILE[0])).astype(np.int32)
    tile_y = np.floor(y * (1.0 / MARBLE_TILE[1])).astype(np.int32)
    hsh = (tile_x * 7919 + tile_y * 104729) & 1023
    fx = x - tile_x * np.float32(MARBLE_TILE[0]) + (hsh % 37) * np.float32(0.13)
    fy = y - tile_y * np.float32(MARBLE_TILE[1]) + (hsh % 23) * np.float32(0.21)
    rgb = _mip_sample(tx.marble(), fx, fy, tx.MARBLE_M, foot)
    rgb *= (0.95 + 0.05 / 6.0 * (hsh % 7)).astype(np.float32)[:, None]
    gx = np.abs(((x + MARBLE_TILE[0] / 2) % MARBLE_TILE[0]) - MARBLE_TILE[0] / 2)
    gy = np.abs(((y + MARBLE_TILE[1] / 2) % MARBLE_TILE[1]) - MARBLE_TILE[1] / 2)
    g = np.minimum(gx, gy)  # distance to the nearest grout line
    grout = np.clip(1 - g / foot, 0, 1) * np.clip(0.004 / foot, 0.15, 1)
    return rgb * (1 - 0.35 * grout)[:, None]


WOOD_PLANK = (0.19, 2.0)  # m, oak floor planks (width across x, length along y)


def _wood(x, y, foot) -> np.ndarray:
    """Oak planks running along y, joints staggered, a tone and a grain per plank (colour from the Framdrift scan)."""
    w, ln = WOOD_PLANK
    col = np.floor(x / w).astype(np.int32)
    shift = ((col * 40503 + 977) & 1023).astype(np.float32) / 1023.0 * ln
    ys = y + shift
    row = np.floor(ys / ln).astype(np.int32)
    hsh = (col * 7919 + row * 104729) & 1023
    tone = (0.82 + 0.36 / 1023.0 * hsh).astype(np.float32)
    fx = x - col * np.float32(w)
    grain = np.sin(fx * 90.0 + np.sin(ys * 1.7 + hsh) * 2.5 + hsh) * np.sin(fx * 23.0 + hsh * 0.37)
    fade = np.clip(0.012 / np.maximum(foot, 1e-4), 0, 1)  # grain averages out where a pixel covers several lines
    k = tone * (1.0 + 0.10 * grain * fade)
    rgb = np.array([0.36, 0.25, 0.18], np.float32)[None, :] * k[:, None]
    jx = np.minimum(fx, w - fx)
    jy = np.abs(((ys + ln / 2) % ln) - ln / 2)
    f = np.maximum(foot, 1e-3) * 1.5
    cover = np.clip((0.002 - np.minimum(jx, jy)) / f + 0.5, 0, 1) * np.minimum(1.0, 0.004 / f + 0.2)
    return rgb * (1 - 0.5 * cover)[:, None]


def _dark_wood(u, z, foot) -> np.ndarray:
    """Dark stained oak, vertical grain."""
    grain = np.sin(u * 70.0 + np.sin(z * 2.3 + u * 5.0) * 3.0) * np.sin(u * 17.0)
    fade = np.clip(0.01 / np.maximum(foot, 1e-4), 0, 1)
    k = 1.0 + 0.12 * grain * fade
    return np.array([0.24, 0.15, 0.10], np.float32)[None, :] * k[:, None].astype(np.float32)


def _granite(x, y, foot) -> np.ndarray:
    """Grey granite setts in running rows (each row shifted), dark joints, a little tone per sett."""
    sx, sy = tx.SETT
    row = np.floor(y / sy).astype(np.int32)
    shift = ((row * 40503 + 12345) & 1023).astype(np.float32) / 1023.0 * sx
    xs = x + shift
    col = np.floor(xs / sx).astype(np.int32)
    hsh = (col * 7919 + row * 104729) & 1023
    rgb = _mip_sample(tx.granite(), x, y, tx.GRANITE_M, foot)
    rgb *= (0.93 + 0.12 / 9.0 * (hsh % 10)).astype(np.float32)[:, None]
    jx = np.abs(((xs + sx / 2) % sx) - sx / 2)
    jy = np.abs(((y + sy / 2) % sy) - sy / 2)
    g = np.minimum(jx, jy)  # distance to the nearest joint
    f = np.maximum(foot, 1e-3) * 1.5  # filter over ~1.5 pixels, so thin lines don't break up when resampled
    half = 0.006  # joints ~12 mm wide
    cover = np.clip((half - g) / f + 0.5, 0, 1) * np.minimum(1.0, 2 * half / f + 0.3)
    return rgb * (1 - 0.65 * np.clip(cover, 0, 1))[:, None]


def _bilinear(img: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    h, w = img.shape
    fx = np.clip(fx, 0, w - 1.001)
    fy = np.clip(fy, 0, h - 1.001)
    x0, y0 = fx.astype(np.int64), fy.astype(np.int64)
    ax, ay = fx - x0, fy - y0
    top = img[y0, x0] * (1 - ax) + img[y0, x0 + 1] * ax
    bot = img[y0 + 1, x0] * (1 - ax) + img[y0 + 1, x0 + 1] * ax
    return top * (1 - ay) + bot * ay


def _blurred_rows(P: np.ndarray, rowf: np.ndarray, jj: np.ndarray, spread) -> np.ndarray:
    """Average of a few panorama samples around rowf in each column: a glossy, not mirror, reflection."""
    acc = np.zeros((len(jj), 3), np.float32)
    rows = P.shape[0]
    for k in (-0.6, 0.6):
        r = np.clip((rowf + k * spread).astype(np.int32), 0, rows - 1)
        acc += P[r, jj]
    return acc * 0.5


_MIPS: Dict[int, List[np.ndarray]] = {}


def _sample_wrap(tex: np.ndarray, u, z, size_m, foot=None) -> np.ndarray:
    """Sample a wall texture (size_m per repeat); with `foot` (metres per pixel), from the matching mip level,
    so a far facade's mullions blur instead of turning into moire stripes."""
    if foot is None:
        levels = [tex]
        lvl = np.zeros(len(u), np.int32)
    else:
        levels = _MIPS.get(id(tex))
        if levels is None:
            levels = _MIPS[id(tex)] = tx._mips(tex, 6)
        lvl = np.clip(np.log2(np.maximum(foot * tex.shape[1] / size_m[0], 1e-6)), 0, len(levels) - 1).astype(np.int32)
    out = np.empty((len(u), 3), np.float32)
    for L in np.unique(lvl):
        m = lvl == L
        t = levels[L]
        hpx, wpx = t.shape[:2]
        cu = ((u[m] / size_m[0]) * wpx).astype(np.int64) % wpx
        cz = ((1 - (z[m] / size_m[1]) % 1.0) * hpx).astype(np.int64) % hpx
        out[m] = t[cz, cu]
    return out


def _wood_stone(u, z, base_h: float, foot=None) -> np.ndarray:
    out = _sample_wrap(tx.wood(), u, z - base_h, tx.WOOD_M, foot)
    low = z < base_h
    if low.any():
        out[low] = _sample_wrap(tx.stone(), u[low], z[low], tx.STONE_M, None if foot is None else foot[low])
    return out


_FLAT: Dict[str, Tuple[float, float, float]] = {
    "white": (0.88, 0.88, 0.86),
    "desk_white": (0.86, 0.86, 0.83),  # office furniture (Framdrift scan photos)
    "chair_mesh": (0.36, 0.22, 0.19),
    "monitor_back": (0.72, 0.73, 0.75),
    "black": (0.06, 0.06, 0.07),
    "cloth_black": (0.07, 0.07, 0.08),
    "chrome": (0.7, 0.7, 0.72),
    "steel": (0.6, 0.6, 0.62),
    "bag": (0.18, 0.15, 0.13),
    "dark_grey": (0.2, 0.21, 0.22),
    "dark_green": (0.1, 0.16, 0.12),
}


def _solid_material(mat: str, u, z, s: Solid) -> np.ndarray:
    n = len(u)
    if mat == "wood_pillar":
        return _wood_stone(u, z, 1.15)
    if mat == "stone_pillar":  # outdoor pillar: beige cladding on a darker plinth
        out = _sample_wrap(tx.stone_clad(), u, z, tx.STONE_CLAD_M)
        out[z < 0.3] = np.array(tx.outdoor_palette()["plinth"], np.float32)
        return out
    if mat == "hedge":
        return _sample_wrap(tx.hedge(), u, z, (1.0, 1.0))
    if mat in tx.OUTDOOR_DEFAULTS:  # a sampled outdoor colour (planter, bollard, chair_white, ...)
        rgb = np.array(tx.outdoor_palette()[mat], np.float32)
        if mat == "bollard" and s.kind == "circle":
            k = 0.8 + 0.4 * np.cos(u / max(s.r, 1e-3) * 2.0) ** 6
            return (rgb[None, :] * k[:, None]).astype(np.float32)
        return np.broadcast_to(rgb, (n, 3)).copy()
    if mat in ("chrome", "steel"):  # brushed metal: vertical highlight streaks around the cylinder
        base = np.array(_FLAT[mat], np.float32)
        k = 0.75 + 0.45 * np.cos(u / max(s.r, 1e-3) * 2.0) ** 8 if s.kind == "circle" else 1.0
        return (base[None, :] * np.asarray(k, np.float32).reshape(-1, 1) * np.ones((n, 1), np.float32)).astype(np.float32)
    if mat == "cloth_black":  # folds of a table cloth
        k = 0.85 + 0.15 * np.sin(u * 40.0) ** 2
        return np.array(_FLAT[mat], np.float32)[None, :] * k[:, None]
    if mat.startswith("rgb:"):
        rgb = np.array([float(c) for c in mat[4:].split(",")], np.float32)
        return np.broadcast_to(rgb, (n, 3)).copy()
    rgb = np.array(_FLAT.get(mat, (0.6, 0.6, 0.6)), np.float32)
    return np.broadcast_to(rgb, (n, 3)).copy()


def _front_material(front: str, u, v) -> np.ndarray:
    """u, v in 0..1 across the face (u left to right as seen from the front, v from the bottom)."""
    if front.startswith("banner:"):
        img = tx.banner(int(front.split(":")[1]))
    elif front == "sign_blue":
        img = tx.sign_blue()
    elif front == "monitor":  # a computer screen: dark bezel, a desktop with a window on it
        out = np.empty((len(u), 3), np.float32)
        out[:] = (0.18, 0.24, 0.42)
        out[(v > 0.3) & (v < 0.85) & (u > 0.15) & (u < 0.75)] = (0.85, 0.86, 0.88)
        out[(u < 0.025) | (u > 0.975) | (v < 0.05) | (v > 0.97)] = (0.03, 0.03, 0.035)
        return out
    elif front == "screen":  # a lit slide: bright blue-white with a dark frame
        out = np.empty((len(u), 3), np.float32)
        out[:] = (1.1, 1.15, 1.3)
        out[(v > 0.55) & (v < 0.75) & (u > 0.1) & (u < 0.7)] = (0.2, 0.3, 0.7)
        out[(u < 0.03) | (u > 0.97) | (v < 0.05) | (v > 0.95)] = (0.04, 0.04, 0.05)
        return out
    else:
        return np.full((len(u), 3), 0.6, np.float32)
    hh, ww = img.shape[:2]
    return img[np.clip(((1 - v) * hh).astype(np.int64), 0, hh - 1), np.clip((u * ww).astype(np.int64), 0, ww - 1)]


def motion_blur_columns(P: np.ndarray, width_px: float) -> np.ndarray:
    """Box blur along the panorama's azimuth: what a turning camera's exposure smears."""
    k = int(round(width_px))
    if k < 2:
        return P
    cs = np.cumsum(np.pad(P, ((0, 0), (k // 2 + 1, k - k // 2), (0, 0)), mode="edge"), axis=1, dtype=np.float32)
    return (cs[:, k:k + P.shape[1]] - cs[:, :P.shape[1]]) / k


class Sensor:
    """What the camera and the video link do to the rendered light: auto exposure with lag, a soft
    shoulder, lens vignetting and the robot's own shoulders at the image edges, upscaling to the
    stream size, and sensor noise."""

    GAIN_RANGE = (0.12, 2.5)  # wide enough for the lobby and the sunlit plaza

    def __init__(self, renderer: Renderer, rng: np.random.Generator, noise_sigma: float = 2.2, vignette: float = 0.6,
                 target: float = 0.40) -> None:
        self.r = renderer
        self.out_w, self.out_h = renderer.cam.width, renderer.cam.height
        th = renderer.theta / float(renderer.theta.max())
        vig = 1.0 - vignette * th ** 3.2
        ih, iw = th.shape
        yy, xx = np.mgrid[0:ih, 0:iw].astype(np.float32)
        xn, yn = xx / iw, yy / ih
        # dark, out-of-focus robot body creeping in at the far left and the bottom-right corner (seen in the real frames)
        body = 1 - 0.85 * np.exp(-((xn - 0.0) / 0.035) ** 2) * np.clip((yn - 0.15) / 0.5, 0, 1)
        body *= 1 - 0.6 * np.exp(-(((xn - 1.0) / 0.06) ** 2 + ((yn - 1.0) / 0.35) ** 2))
        self.vig = (vig * body).astype(np.float32)[..., None]
        self.gain = 1.0
        self.target = target
        self.noise = [np.clip(rng.normal(0, noise_sigma, (self.out_h, self.out_w, 1)) + rng.normal(0, noise_sigma * 0.5, (self.out_h, self.out_w, 3)),
                              -20, 20).astype(np.int16) for _ in range(4)]
        self._k = 0

    def develop(self, img: np.ndarray, adapt: float = 0.25) -> np.ndarray:
        from PIL import Image

        x = img * self.gain
        y = np.where(x < 0.7, x, 0.7 + 0.3 * (1 - np.exp(-(x - 0.7) / 0.3)))  # soft shoulder: windows blow out gently
        y *= self.vig
        sample = y[::4, ::4]
        lum = float(np.mean(sample))
        if lum > 1e-4:  # auto exposure, with a lag, like a real camera: mean-based, but keeping highlights in range
            want = self.gain * (self.target / lum) ** 0.8
            p95 = float(np.percentile(sample.mean(-1), 95))
            if p95 > 0.9:
                want = min(want, self.gain * (0.9 / p95) ** 1.5)
            self.gain = float(np.clip(self.gain + adapt * (want - self.gain), *self.GAIN_RANGE))
        u8 = (np.clip(y, 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(u8).resize((self.out_w, self.out_h), Image.BILINEAR)
        out = np.asarray(im).astype(np.int16) + self.noise[self._k % len(self.noise)]
        self._k += 1
        return np.clip(out, 0, 255).astype(np.uint8)
