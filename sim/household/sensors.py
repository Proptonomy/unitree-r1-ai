"""The robot's own sensors in the household simulation: a head camera (RGB + depth) and a 360-degree lidar, both
from the robot's pose in MuJoCo, so a task can drive on what the robot would see instead of the layout.

    s = Sensors(sim); scan = s.lidar(); img = s.camera()

Mounts, in the robot's torso_link frame (the head is part of that link on both models):

  G1  lidar   Livox MID-360 at (0.0003, 0, 0.416), Unitree's g1_29dof URDF `mid360_joint`; modelled upside down (the
              real G1 carries it inverted so it sees the floor around its feet: the MID-360 covers -7..+52 deg about
              its own axis, inverted that is -52..+7 deg about the horizon)
      camera  Intel RealSense D435 at (0.058, 0.018, 0.430), pitched 0.83 rad (48 deg) down, URDF `d435_joint`;
              87 x 58 deg (the D435's depth field of view), pinhole, RGB + depth
  R1  camera  the head camera as src/r1ai/simworld/render.py's FisheyeModel has it: ~1.05 m up, ~20 deg down,
              ~146 deg horizontal, equidistant fisheye (rendered pinhole, remapped)
      lidar   none on our R1 AIR (docs/robot.md: the mainboard's lidar connector is empty). Simulated as the same
              MID-360 on top of the head, inverted, as a hypothetical add-on.

Both sensors see the world only: the robot's own geoms are moved to geom group 5 for the moment of a ray cast or a
render (robot and world share groups 0-3, so a group mask alone cannot separate them), and back.

Lidar: rays in rings (azimuth step x elevations), the azimuths shifted a little every scan (the MID-360's pattern
is non-repetitive, so the gaps fill in over a few scans), 2 cm range noise (MID-360 spec), 0.1..40 m. Cast with
mj_multiRay against the world's collision geoms (groups 0 and 3: walls, furniture hulls, floor).
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass

import mujoco
import numpy as np

ROBOT_GROUP = 5


@dataclass(frozen=True)
class Mount:
    body: str
    pos: tuple                 # in the body frame, m
    pitch: float               # rad, positive = tilted down
    hfov: float = 87.0         # deg (camera)
    vfov: float = 58.0         # deg (pinhole camera; the fisheye's follows from hfov and the image's aspect)
    fisheye: bool = False


MOUNTS = {
    "g1": {"lidar": Mount("torso_link", (0.0002835, 0.00003, 0.41618), 0.0401),
           "camera": Mount("torso_link", (0.0576235, 0.01753, 0.42987), 0.8308, 87.0, 58.0)},
    "r1": {"lidar": Mount("torso_link", (0.0, 0.0, 0.45), 0.0),
           "camera": Mount("torso_link", (0.085, 0.0, 0.27), math.radians(20.0), 146.0, 0.0, fisheye=True)},
}
# lidar rings, deg about the horizon (inverted MID-360: -52..+7); azimuth step deg
ELEVATIONS = (-50.0, -38.0, -27.0, -18.0, -10.0, -3.0)
AZ_STEP = 2.0
RANGE = (0.1, 40.0)
RANGE_SIGMA = 0.02


class Sensors:
    def __init__(self, sim, cam_size=(320, 180), elevations=ELEVATIONS, az_step: float = AZ_STEP, seed: int = 0):
        self.sim, self.m, self.d = sim, sim.m, sim.d
        m = self.m
        root = m.body_rootid
        self.robot_geom = root[m.geom_bodyid] == root[sim.r.pelvis]
        self.robot_body = root == root[sim.r.pelvis]
        self.rng = np.random.default_rng(seed)
        mounts = MOUNTS[sim.robot]
        self.lmount, self.cmount = mounts["lidar"], mounts["camera"]
        self.lbody = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.lmount.body)
        self.cbody = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.cmount.body)
        az = np.radians(np.arange(0.0, 360.0, az_step))
        el = np.radians(np.asarray(elevations, float))
        A, E = np.meshgrid(az, el)
        self.az_step = math.radians(az_step)
        self.ray_az, self.ray_el = A.ravel(), E.ravel()
        self.n = len(self.ray_az)
        self._gid = np.zeros(self.n, np.int32)
        self._dist = np.zeros(self.n)
        self.lidar_mask = np.array([1, 0, 0, 1, 0, 0], np.uint8)     # world collision geoms: groups 0 and 3
        self.floor = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("floor", "bath_floor")} - {-1}
        # camera
        self.w, self.h = cam_size
        self._renderer = None
        self._opt = mujoco.MjvOption()
        for g in range(6):
            self._opt.geomgroup[g] = 1 if g < 3 else 0
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if self.cmount.fisheye:
            self._fisheye_table()
        else:
            hx, hy = math.tan(math.radians(self.cmount.hfov / 2)), math.tan(math.radians(self.cmount.vfov / 2))
            self.h = int(round(self.w * hy / hx / 2)) * 2          # square pixels
            self.pw, self.ph = self.w, self.h
            self.p_half = (hx, hy)
        self.scans = 0
        self.frames = 0

    # ---- self-exclusion ---------------------------------------------------------------------------------------
    def _hide_robot(self):
        self._groups = self.m.geom_group[self.robot_geom].copy()
        self.m.geom_group[self.robot_geom] = ROBOT_GROUP

    def _show_robot(self):
        self.m.geom_group[self.robot_geom] = self._groups

    def pose(self, body: int, mount: Mount) -> tuple[np.ndarray, np.ndarray]:
        """The sensor's position and rotation (columns: forward, left, up) in the world."""
        R = self.d.xmat[body].reshape(3, 3)
        p = self.d.xpos[body] + R @ np.asarray(mount.pos)
        c, s = math.cos(mount.pitch), math.sin(mount.pitch)
        Rp = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])      # pitch down about the left axis
        return p, R @ Rp

    # ---- lidar ------------------------------------------------------------------------------------------------
    def lidar(self) -> dict:
        """One scan: origin, unit directions, ranges (inf = no return) and hit points in the world, the hit geom
        (for measurements only; navigation uses the points)."""
        p, R = self.pose(self.lbody, self.lmount)
        az = self.ray_az + self.rng.uniform(0, self.az_step)
        el = self.ray_el
        local = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
        vec = local @ R.T
        self._hide_robot()
        try:
            mujoco.mj_multiRay(self.m, self.d, p, vec.ravel(), self.lidar_mask, 1, -1, self._gid, self._dist, None,
                               self.n, RANGE[1])
        finally:
            self._show_robot()
        r = self._dist.copy()
        hit = (self._gid >= 0) & (r >= RANGE[0])
        r[~hit] = np.inf
        r[hit] += self.rng.normal(0, RANGE_SIGMA, hit.sum())
        pts = p + vec * np.where(hit, r, 0.0)[:, None]
        self.scans += 1
        return {"t": self.sim.t, "origin": p, "dirs": vec, "range": r, "hit": hit, "points": pts,
                "geom": self._gid.copy()}

    # ---- camera -----------------------------------------------------------------------------------------------
    def _fisheye_table(self):
        """Equidistant fisheye (r = f * theta) at the output size, sampled from a wider pinhole render. Pixels more
        than 78 deg off axis are left black (a pinhole cannot reach the fisheye's corners)."""
        w, h = self.w, self.h
        f = (w / 2) / math.radians(self.cmount.hfov / 2)
        u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        theta = np.hypot(u, v) / f
        phi = np.arctan2(v, u)
        self.fish_ok = theta < math.radians(78)
        t = np.tan(np.minimum(theta, math.radians(78)))
        x, y = t * np.cos(phi), t * np.sin(phi)            # pinhole plane, x right, y down
        hx, hy = float(np.abs(x[self.fish_ok]).max()), float(np.abs(y[self.fish_ok]).max())
        fp = f * 0.55                                       # pinhole px per unit tan (render cost vs detail)
        self.pw, self.ph = int(2 * hx * fp) // 2 * 2, int(2 * hy * fp) // 2 * 2
        self.p_half = (hx, hy)
        self.fish_x = np.clip((x / hx * 0.5 + 0.5) * self.pw, 0, self.pw - 1).astype(np.int32)
        self.fish_y = np.clip((y / hy * 0.5 + 0.5) * self.ph, 0, self.ph - 1).astype(np.int32)
        # a pinhole depth is along the axis; along the ray it is depth * sqrt(1 + x^2 + y^2)
        self.fish_raylen = np.sqrt(1 + x * x + y * y)

    def _render(self, depth: bool) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, self.ph, self.pw)
        r = self._renderer
        if depth:
            r.enable_depth_rendering()
        else:
            r.disable_depth_rendering()
        p, R = self.pose(self.cbody, self.cmount)
        self._hide_robot()
        try:
            r.update_scene(self.d, self._cam, self._opt)
            for fl in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SKYBOX):
                r.scene.flags[fl] = 0
            # the Renderer turns the depth buffer into metres with the model's own clip planes: keep them
            near, far = self.m.vis.map.znear * self.m.stat.extent, self.m.vis.map.zfar * self.m.stat.extent
            for gc in r.scene.camera:            # mono render: both eyes at the sensor
                gc.pos[:] = p
                gc.forward[:] = R[:, 0]
                gc.up[:] = R[:, 2]
                gc.frustum_near, gc.frustum_far = near, far
                gc.frustum_center = 0.0
                gc.frustum_width = near * self.p_half[0]
                gc.frustum_bottom, gc.frustum_top = -near * self.p_half[1], near * self.p_half[1]
            img = r.render()
        finally:
            self._show_robot()
        return img

    def camera(self, depth: bool = True) -> dict:
        """RGB (h, w, 3) uint8 and, if asked, depth along each pixel's ray (m) plus the pinhole depth's world points
        (every 4th pixel) for mapping."""
        p, R = self.pose(self.cbody, self.cmount)
        rgb = self._render(False)
        out = {"t": self.sim.t, "origin": p, "R": R}
        dep = self._render(True) if depth else None
        if self.cmount.fisheye:
            out["rgb"] = np.where(self.fish_ok[..., None], rgb[self.fish_y, self.fish_x], 0).astype(np.uint8)
            if dep is not None:
                out["depth"] = np.where(self.fish_ok, dep[self.fish_y, self.fish_x] * self.fish_raylen, np.inf)
        else:
            out["rgb"] = rgb
            if dep is not None:
                out["depth"] = dep
        if dep is not None:
            k = 4
            ys, xs = np.mgrid[k // 2:self.ph:k, k // 2:self.pw:k]
            z = dep[ys, xs].ravel()
            tx = ((xs.ravel() + 0.5) / self.pw * 2 - 1) * self.p_half[0]
            ty = ((ys.ravel() + 0.5) / self.ph * 2 - 1) * self.p_half[1]
            ok = (z > 0.1) & (z < 8.0)
            # camera frame: forward, left, up; image x right (= -left), image y down (= -up)
            local = np.stack([z, -tx * z, -ty * z], -1)[ok]
            out["points"] = p + local @ R.T
        self.frames += 1
        return out

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def jpeg_b64(rgb: np.ndarray, quality: int = 60) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def png_b64(img: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
