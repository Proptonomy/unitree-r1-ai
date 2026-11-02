"""Camera sources for the bridge. All return JPEG bytes of the latest frame."""

from __future__ import annotations

import io
import math
import threading
import time
from typing import Optional, Union

import numpy as np
from PIL import Image


def encode_jpeg(rgb: np.ndarray, width: Optional[int] = None, quality: int = 80) -> bytes:
    img = Image.fromarray(rgb)
    if width and img.width > width:
        img = img.resize((width, round(img.height * width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def crop_box(rgb: np.ndarray, x: float, y: float, w: float, h: float, pad: float = 0.15, min_px: int = 48) -> np.ndarray:
    """The part of a frame inside a box given in 0..1 image coordinates, padded by `pad` of its size per side
    (some surroundings help a vision model name the thing) and at least min_px on each side."""
    H, W = rgb.shape[:2]
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    hw = max(w * W * (1 + 2 * pad), min_px) / 2
    hh = max(h * H * (1 + 2 * pad), min_px) / 2
    x0, x1 = max(0, int(cx - hw)), min(W, int(math.ceil(cx + hw)))
    y0, y1 = max(0, int(cy - hh)), min(H, int(math.ceil(cy + hh)))
    return rgb[y0:y1, x0:x1]


class Camera:
    def frame(self) -> Optional[np.ndarray]:
        """Latest RGB frame, or None if there is none yet."""
        raise NotImplementedError

    def frame_age(self) -> Optional[float]:
        """Seconds since the newest frame arrived, or None when the camera doesn't know (then it counts as current)."""
        return None

    def jpeg(self, width: Optional[int] = None, quality: int = 80) -> Optional[bytes]:
        rgb = self.frame()
        return None if rgb is None else encode_jpeg(rgb, width, quality)

    def close(self) -> None:
        pass


class SimCamera(Camera):
    def __init__(self, sim, width: int = 640, height: int = 400) -> None:
        self.sim = sim
        self.width, self.height = width, height

    def frame(self) -> Optional[np.ndarray]:
        video = getattr(self.sim, "video_frame", None)
        if video is not None:  # the realistic profile: its own size, frame rate and latency, like the robot's stream
            return video()
        return self.sim.render(self.width, self.height)


class OpenCVCamera(Camera):
    """Reads a V4L2 device (e.g. /dev/video0), an index, or a GStreamer pipeline in a background thread.

    The R1's head camera is binocular. If the device delivers both eyes side by
    side in one frame, use split="left" or "right" to keep one eye.
    """

    def __init__(self, source: Union[int, str], split: str = "none", width: Optional[int] = None, height: Optional[int] = None) -> None:
        try:
            import cv2
        except ImportError:  # pragma: no cover
            raise SystemExit("OpenCV is not installed: pip install 'r1ai[camera]'")
        self._cv2 = cv2
        if isinstance(source, str) and "!" in source:
            self.cap = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(source)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise SystemExit("could not open camera %r" % (source,))
        self.split = split
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._t = 0.0
        self._stop = threading.Event()
        threading.Thread(target=self._run, name="camera", daemon=True).start()

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, bgr = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            if self.split != "none":
                half = bgr.shape[1] // 2
                bgr = bgr[:, :half] if self.split == "left" else bgr[:, half:]
            rgb = bgr[:, :, ::-1].copy()
            with self._lock:
                self._frame, self._t = rgb, time.monotonic()

    def frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame is None or time.monotonic() - self._t > 2.0:
                return None  # stale frames are worse than none: the AI would act on an old view
            return self._frame

    def frame_age(self) -> Optional[float]:
        with self._lock:
            return None if self._frame is None else time.monotonic() - self._t

    def close(self) -> None:
        self._stop.set()
        self.cap.release()


def open_camera(spec: str, backend, split: str = "none") -> Optional[Camera]:
    """`spec`: "sim", "webrtc", "none", a device index ("0"), a path ("/dev/video0") or a GStreamer pipeline."""
    if spec == "none":
        return None
    if spec == "webrtc":
        from .backends.webrtc import UnitreeR1WebRTC, WebRTCCamera

        if not isinstance(backend, UnitreeR1WebRTC):
            raise SystemExit("--camera webrtc needs --backend webrtc")
        return WebRTCCamera(backend)
    if spec == "sim":
        if not hasattr(backend, "render"):
            raise SystemExit("--camera sim needs --backend sim")
        return SimCamera(backend)
    return OpenCVCamera(int(spec) if spec.isdigit() else spec, split=split)
