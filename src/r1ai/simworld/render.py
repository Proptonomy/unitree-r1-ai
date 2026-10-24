"""Fisheye camera renderer for a Scene, in numpy.

How: everything in the scene is a vertical extrusion (walls, pillars, furniture, billboard people) on a
flat floor under a flat ceiling. In an equirectangular panorama (column = azimuth, row = elevation)
every column is a vertical plane through the camera, so one 2D ray per column finds what the column
sees, exactly (classic raycasting, without its "no looking up or down" limit). The panorama is then
remapped through a fixed fisheye table (equidistant model, the camera's tilt baked in) to the image.
Floor reflections resample the panorama at the mirrored elevation, using the depth of what is there.

Output is display-referred RGB in 0..1 (emissive surfaces above 1 before tone mapping).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import people as people_mod
from . import textures as tx
from .scene import Scene, Solid

MARBLE_TILE = (1.2, 0.6)  # m, floor tiles (x, y)
LIGHT_R = 0.09  # downlight radius, m
FACADE_DIST = 22.0  # m from the glass to the building outside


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


class Renderer:
    def __init__(self, scene: Scene, cam: FisheyeModel = FisheyeModel(), internal_scale: float = 0.5, ppr_scale: float = 1.0) -> None:
        self.scene, self.cam = scene, cam
        self.iw, self.ih = int(cam.width * internal_scale), int(cam.height * internal_scale)
        self.f_int = cam.f * internal_scale
        self.h = cam.height_m
        self.H = scene.ceiling_h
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
        self.row_tan = np.tan(row_el).astype(np.float32)
        self.row_sin = np.abs(np.sin(row_el)).astype(np.float32)
        with np.errstate(divide="ignore"):
            rfc = np.where(self.row_tan < -1e-5, self.h / -self.row_tan, np.where(self.row_tan > 1e-5, (self.H - self.h) / self.row_tan, np.inf))
        self.rfc = rfc.astype(np.float32)  # horizontal distance at which each row's ray meets the floor/ceiling
        self.horizon_row = int(np.argmin(np.abs(row_el)))
        self.map_r = ((self.el_hi - el) * self.ppr - 0.5).astype(np.float32)
        self.map_c = ((self.az_max - az) * self.ppr - 0.5).astype(np.float32)
        self._prep_scene()
        self._floor_mip = self._floor_levels()
        foot = self.rfc / self.ppr * np.sqrt(1.0 / np.maximum(self.row_sin, 0.02))
        self.floor_foot = np.maximum(np.where(np.isfinite(foot), foot, 1.0), 1e-4).astype(np.float32)
        lvl = np.clip(np.log2(np.maximum(self.floor_foot * tx.MARBLE_PX / tx.MARBLE_M, 1e-6)), 0, len(self._floor_mip) - 1).astype(np.int64)
        lvl = np.where(self.row_tan < 0, lvl, len(self._floor_mip) - 1)
        # floor rows run from far (coarse level) to near (fine): row index where each level starts, coarse first
        order = list(range(len(self._floor_mip) - 1, -1, -1))
        first_floor = int(np.argmax(self.row_tan < 0))
        self.mip_row_bounds = np.array([first_floor] + [int(np.argmax((lvl <= L) & (np.arange(self.rows) >= first_floor))) for L in order[1:]] + [self.rows])
        self._floor_mip = [self._floor_mip[L] for L in order]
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
        ws = self.scene.walls
        self.w_x1 = np.array([w.p1[0] for w in ws], np.float32)
        self.w_y1 = np.array([w.p1[1] for w in ws], np.float32)
        self.w_ex = np.array([w.p2[0] - w.p1[0] for w in ws], np.float32)
        self.w_ey = np.array([w.p2[1] - w.p1[1] for w in ws], np.float32)
        self.w_len = np.hypot(self.w_ex, self.w_ey)
        self.w_u0 = np.array([w.u0 for w in ws], np.float32)
        mats = sorted({w.mat for w in ws})
        self.w_matnames = mats
        self.w_mat = np.array([mats.index(w.mat) for w in ws])
        # light falling on each wall: walls facing the facade (south-facing normals) a bit brighter
        nx, ny = self.w_ey / np.maximum(self.w_len, 1e-6), -self.w_ex / np.maximum(self.w_len, 1e-6)
        self.w_shade = (0.86 + 0.14 * np.abs(nx * 0.4 + ny * 0.9)).astype(np.float32)
        b = self.scene.bounds
        self.ao_res = 0.05
        self.ao_x0, self.ao_y0 = b[0] - 1.0, b[2] - 1.0
        nx_, ny_ = int((b[1] - b[0] + 2) / self.ao_res), int((b[3] - b[2] + 2) / self.ao_res)
        self.ao = self._static_ao(nx_, ny_)

    def _static_ao(self, nx: int, ny: int) -> np.ndarray:
        """Floor darkening near walls and under/around furniture (contact shadows), at 10 cm."""
        xs = self.ao_x0 + (np.arange(nx) + 0.5) * self.ao_res
        ys = self.ao_y0 + (np.arange(ny) + 0.5) * self.ao_res
        X, Y = np.meshgrid(xs, ys)  # (ny, nx)
        dark = np.zeros_like(X, dtype=np.float32)
        for w in self.scene.walls:
            ax, ay = w.p1
            ex, ey = w.p2[0] - ax, w.p2[1] - ay
            L2 = ex * ex + ey * ey
            t = np.clip(((X - ax) * ex + (Y - ay) * ey) / max(L2, 1e-9), 0, 1)
            d = np.hypot(X - (ax + t * ex), Y - (ay + t * ey))
            dark = np.maximum(dark, 0.25 * np.exp(-(d / 0.35) ** 2))
        for s in self.scene.solids:
            if s.z0 > 1.2:
                continue
            if s.kind == "circle":
                d = np.maximum(np.hypot(X - s.cx, Y - s.cy) - s.r, 0)
            else:
                c, sn = math.cos(s.yaw), math.sin(s.yaw)
                lx = c * (X - s.cx) + sn * (Y - s.cy)
                ly = -sn * (X - s.cx) + c * (Y - s.cy)
                d = np.hypot(np.maximum(np.abs(lx) - s.hw, 0), np.maximum(np.abs(ly) - s.hd, 0))
            k = 0.55 if s.z0 < 0.05 else 0.3
            reach = 0.12 + 0.15 * min(s.bound_r(), 1.0)
            dark = 1 - (1 - dark) * (1 - k * np.exp(-(d / reach) ** 2))
        return (1 - dark).astype(np.float32)

    def _floor_levels(self) -> List[np.ndarray]:
        return tx.marble()

    # -- the panorama ---------------------------------------------------------------
    def panorama(self, ox: float, oy: float, yaw: float, persons: Sequence[PersonView] = ()) -> Tuple[np.ndarray, np.ndarray]:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self._panorama(ox, oy, yaw, persons)

    def _panorama(self, ox: float, oy: float, yaw: float, persons: Sequence[PersonView]) -> Tuple[np.ndarray, np.ndarray]:
        R, C, h = self.rows, self.cols, self.h
        ang = yaw + self.col_az
        dx, dy = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        # walls: nearest hit per column
        denom = dx[:, None] * self.w_ey[None, :] - dy[:, None] * self.w_ex[None, :]
        wx, wy = self.w_x1 - ox, self.w_y1 - oy
        tt = (wx * self.w_ey - wy * self.w_ex)[None, :] / denom
        ss = (wx[None, :] * dy[:, None] - wy[None, :] * dx[:, None]) / denom
        ok = (np.abs(denom) > 1e-9) & (tt > 1e-3) & (ss >= 0) & (ss <= 1)
        tt = np.where(ok, tt, np.inf)
        k = np.argmin(tt, axis=1)
        ar = np.arange(C)
        t_w = tt[ar, k]
        s_w = ss[ar, k]
        t_w = np.where(np.isfinite(t_w), t_w, 80.0).astype(np.float32)

        wall_hit = t_w[None, :] < self.rfc[:, None]
        D = np.where(wall_hit, t_w[None, :], self.rfc[:, None]).astype(np.float32)
        wall_px = wall_hit & self.used
        P = np.zeros((R, C, 3), np.float32)

        # walls, per material
        u_col = (s_w * self.w_len[k] + self.w_u0[k]).astype(np.float32)
        mat_col = self.w_mat[k]
        for mi, name in enumerate(self.w_matnames):
            m = wall_px & (mat_col == mi)[None, :]
            if not m.any():
                continue
            ii, jj = np.nonzero(m)
            z = h + self.row_tan[ii] * t_w[jj]
            u = u_col[jj]
            seg = k[jj]
            rgb = self._wall_material(name, u, z, seg, ii, jj, t_w, dx, dy, ox, oy)
            P[ii, jj] = rgb * self.w_shade[seg][:, None]

        # ceiling
        cm = (~wall_hit) & (self.row_tan > 0)[:, None] & self.used
        ii, jj = np.nonzero(cm)
        r = self.rfc[ii]
        P[ii, jj] = self._ceiling(ox + r * dx[jj], oy + r * dy[jj])

        # furniture and pillars, then people (both depth-tested against D)
        wall_far = t_w
        for s in self.scene.solids:
            self._solid(s, P, D, ox, oy, yaw, dx, dy, wall_far)
        for p in sorted(persons, key=lambda q: -math.hypot(q.x - ox, q.y - oy)):
            self._person(p, P, D, ox, oy, yaw, dx, dy)

        # floor last: marble, contact shadows, and reflections of what is already in P
        fm = (self.row_tan < 0)[:, None] & (D >= self.rfc[:, None] - 1e-4) & self.used
        self._floor(P, D, fm, ox, oy, dx, dy, persons)
        return P, D

    # -- materials ---------------------------------------------------------------------
    def _wall_material(self, name: str, u, z, seg, ii, jj, t_w, dx, dy, ox, oy) -> np.ndarray:
        if name == "wood_wall":
            return _wood_stone(u, z, 0.95)
        if name == "stone_wall":
            return _sample_wrap(tx.stone(), u, z, tx.STONE_M)
        if name == "curtain":
            c = tx.curtain()
            idx = ((u % 1.0) * c.shape[0]).astype(np.int64) % c.shape[0]
            return c[idx] * (0.9 + 0.1 * (z / self.H))[:, None]
        if name in ("glass", "glass_door"):
            return self._glass(name, u, z, seg, ii, jj, t_w, dx, dy, ox, oy)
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

    def _glass(self, name, u, z, seg, ii, jj, t_w, dx, dy, ox, oy) -> np.ndarray:
        # follow the ray through the glass to a building FACADE_DIST behind it
        ex, ey, L = self.w_ex[seg], self.w_ey[seg], np.maximum(self.w_len[seg], 1e-6)
        nx, ny = ey / L, -ex / L
        dn = np.abs(dx[jj] * nx + dy[jj] * ny)
        t2 = t_w[jj] + FACADE_DIST / np.maximum(dn, 0.15)
        hx, hy = ox + dx[jj] * t2, oy + dy[jj] * t2
        uf = ((hx - self.w_x1[seg]) * ex + (hy - self.w_y1[seg]) * ey) / L
        zf = self.h + self.row_tan[ii] * t2
        img = tx.facade()
        col = ((uf * tx.FACADE_PX_M).astype(np.int64)) % img.shape[1]
        row = np.clip((tx.FACADE_Z0_ROW - zf * tx.FACADE_PX_M).astype(np.int64), 0, img.shape[0] - 1)
        out = img[row, col] * np.array([0.7, 0.76, 1.1], np.float32)  # daylight through indoor white balance: blue
        frame = (u < 0.05) | (u > self.w_len[seg] - 0.05) | (z < 0.06) | ((z > 2.9) & (z < 3.0))
        if name == "glass_door":
            frame |= np.abs(u - self.w_len[seg] / 2) < 0.04
            frame |= (np.abs(z - 1.0) < 0.025)
        out[frame] = (0.13, 0.13, 0.15)
        above = z >= 3.0
        out[above] = (0.12, 0.12, 0.14)  # dark bulkhead above the glass
        return out

    def _ceiling(self, x, y) -> np.ndarray:
        sx, sy = self.scene.light_spacing
        lx = (x - sx / 2) % sx - sx / 2
        ly = (y - sy / 2) % sy - sy / 2
        d2 = lx * lx + ly * ly
        base = np.float32(0.5)
        glow = 7.0 * (d2 < LIGHT_R ** 2) + 0.3 * np.exp(-d2 / 0.08)
        v = base + glow
        return np.stack([v * 0.98, v * 0.97, v * 0.93], axis=-1).astype(np.float32)

    def _floor(self, P, D, fm, ox, oy, dx, dy, persons) -> None:
        ii, jj = np.nonzero(fm)  # row-major: ii is sorted, which the mip split below relies on
        if len(ii) == 0:
            return
        r = self.rfc[ii]
        x = ox + r * dx[jj]
        y = oy + r * dy[jj]
        # marble, a different patch of veins per tile
        tile_x = np.floor(x * (1.0 / MARBLE_TILE[0])).astype(np.int32)
        tile_y = np.floor(y * (1.0 / MARBLE_TILE[1])).astype(np.int32)
        hsh = (tile_x * 7919 + tile_y * 104729) & 1023
        fx = x - tile_x * np.float32(MARBLE_TILE[0]) + (hsh % 37) * np.float32(0.13)
        fy = y - tile_y * np.float32(MARBLE_TILE[1]) + (hsh % 23) * np.float32(0.21)
        # mip level from the pixel's ground footprint, which depends on the row only (and falls row by row)
        foot = self.floor_foot[ii]
        rgb = np.empty((len(ii), 3), np.float32)
        bounds = np.searchsorted(ii, self.mip_row_bounds)
        for L, tex in enumerate(self._floor_mip):
            a, b = bounds[L], bounds[L + 1]
            if a >= b:
                continue
            n = tex.shape[0]
            k = np.float32(n / tx.MARBLE_M)
            cx_ = (fx[a:b] * k).astype(np.int32) % n
            cy_ = (fy[a:b] * k).astype(np.int32) % n
            rgb[a:b] = tex[cy_, cx_]
        rgb *= (0.95 + 0.05 / 6.0 * (hsh % 7)).astype(np.float32)[:, None]
        # grout lines, faded where a pixel covers more ground than the line is wide
        gx = np.abs(((x + MARBLE_TILE[0] / 2) % MARBLE_TILE[0]) - MARBLE_TILE[0] / 2)
        gy = np.abs(((y + MARBLE_TILE[1] / 2) % MARBLE_TILE[1]) - MARBLE_TILE[1] / 2)
        g = np.minimum(MARBLE_TILE[0] / 2 - gx, MARBLE_TILE[1] / 2 - gy)
        grout = np.clip(1 - g / foot, 0, 1) * np.clip(0.004 / foot, 0.15, 1)
        # contact shadows: furniture (static map) and people (stamped into a copy each frame)
        ao = _bilinear(self._ao_with(persons), (x - self.ao_x0) / self.ao_res - 0.5, (y - self.ao_y0) / self.ao_res - 0.5)
        rgb *= ((1 - 0.35 * grout) * ao)[:, None]
        # reflections: the mirrored ray, aimed by the depth of what it meets (two refinement steps)
        tau = -self.row_tan[ii]  # > 0
        d = np.maximum(D[self.horizon_row, jj], r + 0.05)
        for _ in range(2):
            s2 = tau - 2 * self.h / d
            row = np.clip(((self.el_hi - np.arctan(s2)) * self.ppr - 0.5).astype(np.int32), 0, self.rows - 1)
            d = np.maximum(D[row, jj], r + 0.05)
        s2 = tau - 2 * self.h / d
        rowf = (self.el_hi - np.arctan(s2)) * self.ppr - 0.5
        refl = _blurred_rows(P, rowf, jj, spread=1.5 + 0.08 * (d - r) * self.ppr / np.maximum(d, 1.0))
        fres = self.floor_fresnel[ii] * np.clip((d - r) / 0.3, 0, 1)  # nothing to reflect right at an object's foot
        out = rgb * (0.92 * (1 - fres))[:, None] + refl * (fres * 0.85)[:, None]
        # glossy highlights of the downlights: where the mirrored ray meets the ceiling, if no wall is nearer
        k = self.H / np.maximum(tau, 1e-3)  # floor point -> ceiling, horizontally
        lit = (r + k) < D[self.horizon_row, jj]
        if lit.any():
            kl = k[lit]
            cxp, cyp = x[lit] + dx[jj[lit]] * kl, y[lit] + dy[jj[lit]] * kl
            sx, sy = self.scene.light_spacing
            lx = (cxp - sx / 2) % sx - sx / 2
            ly = (cyp - sy / 2) % sy - sy / 2
            spread = 0.02 + 0.004 * kl  # polished, not a mirror: the highlight widens with distance
            spec = np.exp(-(lx * lx + ly * ly) / spread)
            out[lit] += ((0.35 + 0.6 * fres[lit]) * spec)[:, None] * np.array([1.0, 0.97, 0.9], np.float32)
        P[ii, jj] = out

    def _ao_with(self, persons: Sequence[PersonView]) -> np.ndarray:
        if not persons:
            return self.ao
        ao = self.ao.copy()
        rad = int(0.6 / self.ao_res)
        g = np.arange(-rad, rad + 1, dtype=np.float32) * self.ao_res
        blob = 1 - 0.5 * np.exp(-(g[:, None] ** 2 + g[None, :] ** 2) / 0.07)
        for p in persons:
            ci = int(round((p.x - self.ao_x0) / self.ao_res - 0.5))
            cj = int(round((p.y - self.ao_y0) / self.ao_res - 0.5))
            j0, j1, i0, i1 = cj - rad, cj + rad + 1, ci - rad, ci + rad + 1
            if j0 < 0 or i0 < 0 or j1 > ao.shape[0] or i1 > ao.shape[1]:
                continue
            ao[j0:j1, i0:i1] *= blob
        return ao

    def _solid(self, s: Solid, P, D, ox, oy, yaw, dx, dy, wall_far) -> None:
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
        els = [math.atan2(z - h, t) for z in (s.z0, min(s.z1, self.H)) for t in (tmin, tmax)]
        r0 = max(int(math.floor((self.el_hi - max(els)) * self.ppr)) - 1, 0)
        r1 = min(int(math.ceil((self.el_hi - min(els)) * self.ppr)) + 2, self.rows)
        if r0 >= r1:
            return
        tau = self.row_tan[r0:r1, None]
        safe = np.where(np.abs(tau) < 1e-6, 1e-6, tau)
        za, zb = (s.z0 - h) / safe, (min(s.z1, self.H) - h) / safe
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
        lam = (0.8 + 0.2 * (nxl[jj] * -0.3 + nyl[jj] * 0.95)).astype(np.float32)  # light from the facade side
        rgb = np.empty((len(ii), 3), np.float32)
        si = np.nonzero(sd)[0]
        if len(si):
            fr = front[jj[si]]
            rgb[si] = _solid_material(s.mat, u[jj[si]], z[si], s) * lam[si, None]
            if s.front and fr.any():
                fi = si[fr]
                rgb[fi] = _front_material(s.front, u[jj[fi]] / (2 * s.hw), (z[fi] - s.z0) / (s.z1 - s.z0))
        ci = np.nonzero(~sd)[0]
        if len(ci):
            top = self.row_tan[r0 + ii[ci]] < 0
            capm = s.cap or s.mat
            base = _solid_material(capm, np.zeros(len(ci), np.float32), np.full(len(ci), s.z1, np.float32), s)
            rgb[ci] = base * np.where(top, 1.08, 0.45)[:, None]
        P[r0 + ii, c0 + jj] = rgb
        D[r0 + ii, c0 + jj] = t_lo[ii, jj]

    def _person(self, p: PersonView, P, D, ox, oy, yaw, dx, dy) -> None:
        vx, vy = p.x - ox, p.y - oy
        dist = math.hypot(vx, vy)
        if dist < 0.15:
            return
        to_cam = math.atan2(-vy, -vx)
        view, mirror = people_mod.pick_view(p.facing, to_cam)
        spr = people_mod.sprite(p.look, view)
        Hm = p.height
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
        cur = P[r0 + ii, c0 + jj]
        P[r0 + ii, c0 + jj] = cur * (1 - a) + px[:, :3] * 0.95 * a
        solid = a[:, 0] > 0.5
        D[r0 + ii[solid], c0 + jj[solid]] = t[jj[solid]]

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


def _sample_wrap(tex: np.ndarray, u, z, size_m) -> np.ndarray:
    hpx, wpx = tex.shape[:2]
    cu = ((u / size_m[0]) * wpx).astype(np.int64) % wpx
    cz = ((1 - (z / size_m[1]) % 1.0) * hpx).astype(np.int64) % hpx
    return tex[cz, cu]


def _wood_stone(u, z, base_h: float) -> np.ndarray:
    out = _sample_wrap(tx.wood(), u, z - base_h, tx.WOOD_M)
    low = z < base_h
    if low.any():
        out[low] = _sample_wrap(tx.stone(), u[low], z[low], tx.STONE_M)
    return out


_FLAT: Dict[str, Tuple[float, float, float]] = {
    "white": (0.88, 0.88, 0.86),
    "black": (0.06, 0.06, 0.07),
    "cloth_black": (0.07, 0.07, 0.08),
    "chrome": (0.7, 0.7, 0.72),
    "steel": (0.6, 0.6, 0.62),
    "bag": (0.18, 0.15, 0.13),
}


def _solid_material(mat: str, u, z, s: Solid) -> np.ndarray:
    n = len(u)
    if mat == "wood_pillar":
        return _wood_stone(u, z, 1.15)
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
        hh, ww = img.shape[:2]
        return img[np.clip(((1 - v) * hh).astype(np.int64), 0, hh - 1), np.clip((u * ww).astype(np.int64), 0, ww - 1)]
    if front == "screen":  # a lit slide: bright blue-white with a dark frame
        out = np.empty((len(u), 3), np.float32)
        out[:] = (1.1, 1.15, 1.3)
        out[(v > 0.55) & (v < 0.75) & (u > 0.1) & (u < 0.7)] = (0.2, 0.3, 0.7)
        out[(u < 0.03) | (u > 0.97) | (v < 0.05) | (v > 0.95)] = (0.04, 0.04, 0.05)
        return out
    return np.full((len(u), 3), 0.6, np.float32)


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
        lum = float(np.mean(y[::4, ::4]))
        if lum > 1e-4:  # auto exposure, slowly, like a real camera
            want = self.gain * (self.target / lum) ** 0.8
            self.gain = float(np.clip(self.gain + adapt * (want - self.gain), 0.55, 2.2))
        u8 = (np.clip(y, 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(u8).resize((self.out_w, self.out_h), Image.BILINEAR)
        out = np.asarray(im).astype(np.int16) + self.noise[self._k % len(self.noise)]
        self._k += 1
        return np.clip(out, 0, 255).astype(np.uint8)
