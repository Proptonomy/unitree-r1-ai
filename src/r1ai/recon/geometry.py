"""Camera models, rectification and poses for 3D from the head camera (numpy only).

Frames:
- map/body: x forward, y left, z up (memory.py's map frame; z = 0 is the floor under the start pose).
- camera: OpenCV, x right, y down, z along the optical axis.

The R1 AIR head camera is a wide fisheye. We model it as **equidistant** (r = f * theta, theta = angle from the
optical axis) with a 146 degree horizontal field of view across the full image width and the principal point at the
image centre: f = (W / 2) / radians(73), i.e. 502 px at 1280 x 720, 314 px at 800 x 450. Mounted 1.05 m above the
floor, pitched 20 degrees down (the URDF camera_joint, same as the simulator). These are estimates, not a
calibration: rectified door frames and window mullions come out straight with them, and the floor/wall line sits
where 20 degrees of pitch puts it.

Depth networks and MapAnything expect pinhole images, so frames are first rectified to a centred pinhole view
(110 degrees wide by default; the outer fisheye rim with the lens housing is dropped).

The simulator renders a level pinhole (100 degrees) with the principal point shifted up by f * tan(20 deg) (its
"shear" pitch), which is exactly a perspective camera; rectifying it into the same pitched virtual camera makes the
two cases identical downstream.

Body tilt and height: keyframes carry the IMU's roll and pitch and the odometry's body height when the robot reports
them (memory.py). 1.05 m and 20 degrees are the camera while the robot stands upright; a keyframe's own pose tilts and
lowers that by how far its roll, pitch and body height differ from the session's upright frames (keyframe_tilt), about
the pelvis (the camera sits CAM_ABOVE_PELVIS_M above it, an estimate from the URDF). The AIR's head is part of the
pelvis link, so the camera turns with the body. Without those fields every frame is upright, as before.
"""

from __future__ import annotations

import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

CAM_HEIGHT_M = 1.05  # the simulators' head camera (simworld/render.py renders at these); also the generic default
CAM_PITCH_DEG = 20.0
# the real R1 AIR's head camera, measured 2026-11-03 (~/.r1ai/robot-checks/depth-gt-20261103): height 1.115 m from
# the floor to the lens by tape (robot standing in 830, pelvis z 0.713); pitch 17.16 deg below level at body pitch 0,
# fitted on a flat wall at tape distances 0.96 / 1.50 / 2.00 / 2.50 / 3.00 m (the floor-wall line's row on the centre
# column, the IMU body pitch added): 0.97 / 1.49 / 2.02 / 2.51 / 2.97 m, 0.9 % rms. The old 20 deg / 1.05 m gave
# 0.82 / 1.26 / 1.70 / 2.08 m, so the viewer's "2 m" ring was drawn at about 2.4 m. The body leans 0-8 deg forward
# while standing: add the IMU pitch (the floor-ring endpoint does).
R1_CAM_HEIGHT_M = 1.115
R1_CAM_PITCH_DEG = 17.16
FISHEYE_HFOV_DEG = 146.0
SIM_HFOV_DEG = 100.0
RECT_HFOV_DEG = 110.0
CAM_ABOVE_PELVIS_M = 0.32  # head camera above the pelvis (IMU) origin: 1.05 m camera, about 0.73 m pelvis when standing
# a keyframe's tilt and height change are trusted within these bounds (beyond them it is a bad reading, or a fall)
MAX_TILT_RAD = (0.5, 0.9)  # roll, pitch
MAX_DZ_M = (-0.45, 0.10)
# below these a keyframe counts as upright: the walking gait bobs the body by about 1 degree, and over Wi-Fi the IMU
# reading is up to a second old, so small tilts are as likely noise as truth; a crouch or a lean is well above them
TILT_DEADBAND_RAD = 0.05
DZ_DEADBAND_M = 0.03


_CACHE: dict = {}  # per-camera arrays (rays, floor depth) that every frame needs


@dataclass
class CameraModel:
    """A source camera: 'equidistant' fisheye or 'pinhole'. pitch_deg is the optical axis' tilt below level."""

    kind: str
    width: int
    height: int
    f: float
    cx: float
    cy: float
    pitch_deg: float = CAM_PITCH_DEG
    height_m: float = CAM_HEIGHT_M

    def scaled(self, width: int, height: int) -> "CameraModel":
        """The same lens at another image size (frames saved at 800 px wide, say)."""
        sx, sy = width / self.width, height / self.height
        return CameraModel(self.kind, width, height, self.f * sx, self.cx * sx, self.cy * sy, self.pitch_deg, self.height_m)

    def project(self, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Camera-frame directions (..., 3) -> pixel u, v and a validity mask."""
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        if self.kind == "equidistant":
            theta = np.arctan2(np.hypot(x, y), z)
            phi = np.arctan2(y, x)
            r = self.f * theta
            u, v = self.cx + r * np.cos(phi), self.cy + r * np.sin(phi)
            ok = theta < math.radians(95)
        elif self.kind == "pinhole":
            zs = np.where(z > 1e-6, z, 1e-6)
            u, v = self.cx + self.f * x / zs, self.cy + self.f * y / zs
            ok = z > 1e-6
        else:
            raise ValueError("unknown camera kind %r" % self.kind)
        ok = ok & (u >= 0) & (u <= self.width - 1) & (v >= 0) & (v <= self.height - 1)
        return u, v, ok

    def as_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def r1_fisheye(width: int = 1280, height: int = 720, hfov_deg: float = FISHEYE_HFOV_DEG, sim: bool = False) -> CameraModel:
    """The R1's fisheye head camera: the real robot's measured height and pitch, or (sim=True) the r1air simulator's,
    which renders the same lens at CAM_PITCH_DEG / CAM_HEIGHT_M."""
    f = (width / 2) / math.radians(hfov_deg / 2)
    pitch, h = (CAM_PITCH_DEG, CAM_HEIGHT_M) if sim else (R1_CAM_PITCH_DEG, R1_CAM_HEIGHT_M)
    return CameraModel("equidistant", width, height, f, width / 2, height / 2, pitch, h)


def sim_pinhole(width: int = 1280, height: int = 800, hfov_deg: float = SIM_HFOV_DEG) -> CameraModel:
    f = (width / 2) / math.tan(math.radians(hfov_deg / 2))
    return CameraModel("pinhole", width, height, f, width / 2, height / 2 - f * math.tan(math.radians(CAM_PITCH_DEG)), 0.0, CAM_HEIGHT_M)


@dataclass
class Pinhole:
    """The rectified (virtual) camera: centred pinhole, pitched pitch_deg down, height_m above the floor."""

    width: int
    height: int
    f: float
    pitch_deg: float = CAM_PITCH_DEG
    height_m: float = CAM_HEIGHT_M

    @property
    def cx(self) -> float:
        return self.width / 2

    @property
    def cy(self) -> float:
        return self.height / 2

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1]], dtype=np.float64)

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / 2 / self.f))

    def rays(self) -> np.ndarray:
        """(H, W, 3) camera-frame directions with z = 1 (so depth_z * ray is the 3D point). Cached per camera:
        treat it as read-only."""
        key = ("rays", self.width, self.height, self.f)
        if key not in _CACHE:
            u, v = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
            r = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)], -1)
            r.flags.writeable = False
            _CACHE[key] = r
        return _CACHE[key]

    def as_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "f": round(self.f, 3), "cx": self.cx, "cy": self.cy,
                "hfov_deg": round(self.hfov_deg, 2), "pitch_deg": self.pitch_deg, "height_m": self.height_m}


def make_pinhole(width: int, height: int, hfov_deg: float = RECT_HFOV_DEG, src: Optional[CameraModel] = None) -> Pinhole:
    f = (width / 2) / math.tan(math.radians(hfov_deg / 2))
    # a fisheye source carries its real pitch (the R1 measured at 16.9 deg); the pinhole simulator encodes its 20 deg as
    # a shifted principal point with pitch_deg 0, so the rectified view takes the default pitch there
    pitch = src.pitch_deg if src is not None and src.kind == "equidistant" else CAM_PITCH_DEG
    return Pinhole(width, height, f, pitch, src.height_m if src else CAM_HEIGHT_M)


# -- rotations ----------------------------------------------------------------------------------------------------
def body_from_camera(pitch_deg: float) -> np.ndarray:
    """Columns: the camera's x (right), y (down), z (optical axis) in body axes, for a camera pitched down."""
    p = math.radians(pitch_deg)
    fwd = [math.cos(p), 0.0, -math.sin(p)]
    down = [-math.sin(p), 0.0, -math.cos(p)]
    right = [0.0, -1.0, 0.0]
    return np.array([right, down, fwd], dtype=np.float64).T


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    """About the body's y (left) axis: positive tips the nose down (the IMU's pitch convention)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_x(a: float) -> np.ndarray:
    """About the body's x (forward) axis: positive lifts the left side (the IMU's roll convention)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def camera_to_map(x: float, y: float, yaw: float, pitch_deg: float = CAM_PITCH_DEG, height_m: float = CAM_HEIGHT_M,
                  roll: float = 0.0, pitch: float = 0.0, dz: float = 0.0) -> np.ndarray:
    """4x4 cam-to-map pose of the head camera when the robot stands at (x, y) with heading yaw (rad, left positive).

    roll, pitch (rad) and dz (m): how far the body is tilted and lowered from standing upright (keyframe_tilt). The body
    turns about the pelvis, CAM_ABOVE_PELVIS_M below the camera, so leaning forward also moves the camera forward and
    down."""
    R_body = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
    lever = np.array([0.0, 0.0, CAM_ABOVE_PELVIS_M])
    T = np.eye(4)
    T[:3, :3] = R_body @ body_from_camera(pitch_deg)
    T[:3, 3] = np.array([x, y, height_m - CAM_ABOVE_PELVIS_M + dz]) + R_body @ lever
    return T


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def keyframe_tilt(frames: list) -> dict:
    """The upright reference of a session: median roll, pitch and body height of its highest frames (body height
    within 3 cm of the 90th percentile; all frames when there is no height). Keys missing when no frame has them."""
    z = np.array([v for v in (_num(k.get("z")) for k in frames) if v is not None])
    top = float(np.percentile(z, 90)) if len(z) else None
    up = [k for k in frames if top is None or ((_num(k.get("z")) or -1e9) >= top - 0.03)]
    ref = {}
    for key in ("roll", "pitch", "z"):
        vals = [v for v in (_num(k.get(key)) for k in up) if v is not None]
        if vals:
            ref[key] = float(np.median(vals))
    return ref


def keyframe_c2w(k: dict, ref: Optional[dict] = None, pitch_deg: float = CAM_PITCH_DEG, height_m: float = CAM_HEIGHT_M) -> np.ndarray:
    """camera_to_map for one keyframe (poses.jsonl line) with its own tilt and height relative to `ref`
    (keyframe_tilt of its session). Out-of-range or missing values, and tilts or height changes inside the deadband
    (gait bob, a stale IMU reading), count as upright."""
    ref = ref or {}

    def rel(key: str, lo: float, hi: float, dead: float) -> float:
        v, r = _num(k.get(key)), _num(ref.get(key))
        if v is None or r is None or not lo <= v - r <= hi or abs(v - r) < dead:
            return 0.0
        return v - r

    return camera_to_map(k["x"], k["y"], k["yaw"], pitch_deg, height_m,
                         roll=rel("roll", -MAX_TILT_RAD[0], MAX_TILT_RAD[0], TILT_DEADBAND_RAD),
                         pitch=rel("pitch", -MAX_TILT_RAD[1], MAX_TILT_RAD[1], TILT_DEADBAND_RAD),
                         dz=rel("z", *MAX_DZ_M, DZ_DEADBAND_M))


def floor_ring(model: CameraModel, radius_m: float, n: int = 361) -> list:
    """Where a circle on the floor, radius_m around the spot below the camera, shows in the image: a list of visible
    runs, each a list of [u / width, v / height]. Assumes the robot stands on a flat floor (model.height_m above it)."""
    th = np.linspace(0, 2 * math.pi, n)
    p_body = np.stack([radius_m * np.cos(th), radius_m * np.sin(th), np.full(n, -model.height_m)], -1)
    d_cam = p_body @ body_from_camera(model.pitch_deg)  # rows: body -> camera axes (the matrix is orthonormal)
    u, v, ok = model.project(d_cam)
    ok = ok & (d_cam[:, 2] > 0.05 * np.linalg.norm(d_cam, axis=1)) if model.kind == "pinhole" else ok
    runs, cur = [], []
    for i in range(n):
        if ok[i]:
            cur.append([round(float(u[i] / model.width), 4), round(float(v[i] / model.height), 4)])
        elif cur:
            runs.append(cur); cur = []
    if cur:
        runs.append(cur)
    if len(runs) > 1 and ok[0] and ok[-1]:  # the circle wrapped around the image: join its ends
        runs[0] = runs.pop() + runs[0]
    return [r for r in runs if len(r) > 1]


# -- rectification --------------------------------------------------------------------------------------------------
def rectify_maps(src: CameraModel, dst: Pinhole) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every pixel of the virtual pinhole, where to sample the source image (u, v, valid)."""
    d = dst.rays()
    R = body_from_camera(src.pitch_deg).T @ body_from_camera(dst.pitch_deg)  # virtual camera -> source camera
    return src.project(d @ R.T)


def remap(img: np.ndarray, u: np.ndarray, v: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Bilinear sampling of img (H, W, C) at float pixel coordinates; invalid pixels are black."""
    h, w = img.shape[:2]
    uu = np.clip(u - 0.5, 0, w - 1.001)
    vv = np.clip(v - 0.5, 0, h - 1.001)
    x0, y0 = uu.astype(np.int64), vv.astype(np.int64)
    ax, ay = (uu - x0)[..., None], (vv - y0)[..., None]
    im = img.astype(np.float32)
    out = (im[y0, x0] * (1 - ax) * (1 - ay) + im[y0, x0 + 1] * ax * (1 - ay)
           + im[y0 + 1, x0] * (1 - ax) * ay + im[y0 + 1, x0 + 1] * ax * ay)
    out[~ok] = 0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


class _Sampler:
    """remap() for fixed maps, prepared once: OpenCV's fixed-point remap when it is installed (a few ms per frame),
    else the four neighbours' flat indices and weights, so a frame costs four gathers of the output's pixels only
    (no float copy of the whole source image)."""

    def __init__(self, u: np.ndarray, v: np.ndarray, ok: np.ndarray, w: int, h: int) -> None:
        self.ok = ok
        try:
            import cv2  # the camera extra

            self.cv2 = cv2
            self.m1, self.m2 = cv2.convertMaps((u - 0.5).astype(np.float32), (v - 0.5).astype(np.float32), cv2.CV_16SC2)
        except ImportError:
            self.cv2 = None
            uu, vv = np.clip(u - 0.5, 0, w - 1.001), np.clip(v - 0.5, 0, h - 1.001)
            x0, y0 = uu.astype(np.int64), vv.astype(np.int64)
            ax, ay = (uu - x0).astype(np.float32), (vv - y0).astype(np.float32)
            i00 = (y0 * w + x0).reshape(-1)
            self.idx = (i00, i00 + 1, i00 + w, i00 + w + 1)
            self.wts = tuple(x.reshape(-1, 1) for x in ((1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay))

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.cv2 is not None:
            out = self.cv2.remap(img, self.m1, self.m2, self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REPLICATE)
        else:
            flat = img.reshape(-1, img.shape[2])
            acc = flat[self.idx[0]] * self.wts[0]
            for i, wt in zip(self.idx[1:], self.wts[1:]):
                acc += flat[i] * wt
            out = np.clip(acc + 0.5, 0, 255).astype(np.uint8).reshape(self.ok.shape + (img.shape[2],))
        out[~self.ok] = 0
        return out


class Rectifier:
    """Caches the sampling maps per source image size."""

    def __init__(self, model: CameraModel, out_w: int = 640, out_h: int = 400, hfov_deg: float = RECT_HFOV_DEG) -> None:
        self.model = model
        self.pinhole = make_pinhole(out_w, out_h, hfov_deg, model)
        self._maps: dict = {}

    def __call__(self, rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        if (w, h) not in self._maps:
            u, v, ok = rectify_maps(self.model.scaled(w, h), self.pinhole)
            self._maps[(w, h)] = _Sampler(u, v, ok, w, h)
        sampler = self._maps[(w, h)]
        return sampler(np.ascontiguousarray(rgb)), sampler.ok


# -- points ---------------------------------------------------------------------------------------------------------
def floor_depth(pin: Pinhole, c2w: Optional[np.ndarray] = None) -> np.ndarray:
    """Depth (along the optical axis) at which each pixel's ray meets a flat floor; inf above the horizon. Without
    c2w the camera stands upright (pin.pitch_deg, pin.height_m; cached per camera: treat it as read-only); with c2w
    (keyframe_c2w) the floor is z = 0 of that pose's map frame, so a tilted or lowered body is taken into account."""
    if c2w is not None:
        dz = pin.rays() @ c2w[2, :3]
        with np.errstate(divide="ignore"):
            return np.where(dz < -1e-6, c2w[2, 3] / -dz, np.inf)
    key = ("floor", pin.width, pin.height, pin.f, pin.pitch_deg, pin.height_m)
    if key not in _CACHE:
        d = pin.rays() @ body_from_camera(pin.pitch_deg).T  # body-frame directions (z component < 0 looks down)
        dz = d[..., 2]
        with np.errstate(divide="ignore"):
            out = np.where(dz < -1e-6, pin.height_m / -dz, np.inf)
        out.flags.writeable = False
        _CACHE[key] = out
    return _CACHE[key]


def below_horizon(pin: Pinhole, c2w: Optional[np.ndarray] = None, min_deg: float = 30.0) -> np.ndarray:
    """Pixels whose ray points at least min_deg below the horizontal (gravity, not image rows): where to look for the
    floor. Upright, 30 degrees is the lower 40 % of the 110-degree view, the old row rule; leaning or crouched it
    follows the body (cf. the Codex walkthrough work: a fixed "bottom of the image is floor" rule broke on crouched
    views)."""
    c2w = camera_to_map(0.0, 0.0, 0.0, pin.pitch_deg, pin.height_m) if c2w is None else c2w
    r = pin.rays()
    return (r @ c2w[2, :3]) / np.linalg.norm(r, axis=-1) <= -math.sin(math.radians(min_deg))


def backproject(depth: np.ndarray, pin: Pinhole) -> np.ndarray:
    """(H, W) z-depth -> (H, W, 3) camera-frame points."""
    return pin.rays() * depth[..., None]


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def voxel_keys(pts: np.ndarray, voxel: float) -> np.ndarray:
    """One int64 key per point for its voxel (handles +-50 km per axis at 1 cm voxels)."""
    q = np.floor(pts / voxel).astype(np.int64) + (1 << 20)
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel: float) -> Tuple[np.ndarray, np.ndarray]:
    """Keep the first point per voxel (cheap; colours stay real pixel colours)."""
    if len(pts) == 0:
        return pts, cols
    _, idx = np.unique(voxel_keys(pts, voxel), return_index=True)
    return pts[idx], cols[idx]


# -- PLY --------------------------------------------------------------------------------------------------------------
def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    rec = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(pts))
    Path(path).write_bytes(head.encode() + rec.tobytes())


def read_ply(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Reads the binary xyz + rgb PLY that write_ply (and the pod script) write."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode()
    n = int(next(l.split()[2] for l in head.splitlines() if l.startswith("element vertex")))
    rec = np.frombuffer(data, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")], count=n, offset=end)
    pts = np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float32)
    cols = np.stack([rec["red"], rec["green"], rec["blue"]], 1).astype(np.uint8)
    return pts, cols


def pack_points(pts: np.ndarray, cols: np.ndarray) -> bytes:
    """The page's point format: uint32 count, count*3 float32 xyz, count*3 uint8 rgb, zero padding to 4 bytes.

    Chunks can be concatenated; the padding keeps every chunk's floats 4-byte aligned for a JS Float32Array."""
    pts = np.ascontiguousarray(pts, dtype="<f4")
    cols = np.ascontiguousarray(cols, dtype=np.uint8)
    return struct.pack("<I", len(pts)) + pts.tobytes() + cols.tobytes() + b"\0" * (-3 * len(pts) % 4)


def unpack_points(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    pts_all, cols_all, off = [], [], 0
    while off < len(data):
        (n,) = struct.unpack_from("<I", data, off)
        off += 4
        pts_all.append(np.frombuffer(data, "<f4", n * 3, off).reshape(n, 3))
        off += n * 12
        cols_all.append(np.frombuffer(data, np.uint8, n * 3, off).reshape(n, 3))
        off += n * 3 + (-3 * n % 4)
    if not pts_all:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    return np.concatenate(pts_all), np.concatenate(cols_all)
