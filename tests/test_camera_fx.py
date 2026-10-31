"""The r1air camera's real-camera artifacts (simworld/camera_fx.py) and the switch that turns them off."""

import numpy as np
import pytest

from r1ai.backends.sim import make_sim
from r1ai.backends.sim_r1air import R1AirSim
from r1ai.simworld.camera_fx import CameraFx


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _frame(w=1280, h=720, seed=0):
    """A stand-in for a developed frame: smooth gradients (where blocks show) plus some busy texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([40 + 120 * xx / w, 30 + 90 * yy / h, 50 + 0 * xx], -1)
    base[h // 2:, w // 2:] += rng.normal(0, 25, (h - h // 2, w - w // 2, 3))
    return np.clip(base, 0, 255).astype(np.uint8)


def _sim_frame(seed, **kw):
    c = Clock()
    s = R1AirSim(seed=seed, clock=c, sleep=c.sleep, start_thread=False, **kw)
    frames = []
    for _ in range(3):
        c.t += 0.1
        s.advance(0.1, c.t)
        frames.append(s.video_frame().copy())
    return s, frames


def test_same_seed_same_output_and_shape_dtype_kept():
    img = _frame()
    a = [CameraFx(rng=np.random.default_rng(5)).apply(img) for _ in range(2)]
    assert np.array_equal(a[0], a[1])
    assert a[0].shape == img.shape and a[0].dtype == np.uint8 and a[0].flags.writeable
    b = CameraFx(rng=np.random.default_rng(6)).apply(img)
    assert not np.array_equal(a[0], b)
    assert not np.array_equal(a[0], img)  # it does something
    assert np.array_equal(img, _frame())  # and leaves its input alone


def test_artifacts_are_the_ones_measured_on_the_real_frames():
    img = _frame()
    fx = CameraFx(rng=np.random.default_rng(1))
    out = fx.apply(img).astype(np.float32)
    src = img.astype(np.float32)
    # violet band at the top-left lens rim, nothing like it on the right
    assert out[40, 88, 2] - out[40, 88, 1] > 150
    assert abs((out[40, 1190, 2] - out[40, 1190, 1]) - (src[40, 1190, 2] - src[40, 1190, 1])) < 20
    # shadows go blue: B-G up in the dark smooth area, on average
    dark = (slice(200, 340), slice(300, 600))
    assert (out[dark][..., 2] - out[dark][..., 1]).mean() > (src[dark][..., 2] - src[dark][..., 1]).mean() + 8
    # macroblocks: smooth regions step at 16 px boundaries more than inside a block
    y = out[: 352, 320:620] @ np.array([0.299, 0.587, 0.114], np.float32)
    dx = np.abs(np.diff(y, axis=1)).mean(0)
    at_edges = dx[15::16].mean()
    assert at_edges > 1.3 * dx.mean()
    # the busy quadrant keeps its texture (a busy block is not flattened)
    busy = (slice(400, 700), slice(700, 1200))
    assert out[busy].std() > 0.8 * src[busy].std()


def test_other_sizes_work_and_wrong_input_is_refused():
    fx = CameraFx(1000, 600, rng=np.random.default_rng(2))  # not whole macroblocks: the remainder is left as is
    out = fx.apply(_frame(1000, 600))
    assert out.shape == (600, 1000, 3) and out.dtype == np.uint8
    with pytest.raises(ValueError):
        fx.apply(_frame())
    with pytest.raises(ValueError):
        fx.apply(_frame(1000, 600).astype(np.float32))


def test_sim_frames_are_deterministic_for_a_seed():
    _, a = _sim_frame(7)
    _, b = _sim_frame(7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[0].shape == (720, 1280, 3) and a[0].dtype == np.uint8


def test_clean_camera_is_the_untouched_frame(monkeypatch):
    calls = []
    orig = CameraFx.apply
    monkeypatch.setattr(CameraFx, "apply", lambda self, img: calls.append(1) or orig(self, img))
    s, clean = _sim_frame(7, camera_clean=True)
    assert calls == [] and s._camera_fx is None
    _, fx = _sim_frame(7)
    assert calls and not np.array_equal(clean[0], fx[0])
    assert clean[0].shape == fx[0].shape and clean[0].dtype == fx[0].dtype


def test_camera_fx_does_not_change_the_sims_seeded_motion():
    # the artifacts draw from their own generator: walking with or without them goes the same way
    poses = []
    for clean in (True, False):
        s, _ = _sim_frame(3, camera_clean=clean)
        assert s.walk(0.4, 0.0, 0.0, 1.0) == 0
        c = s.clock
        for _ in range(100):
            c.t += 0.02
            s.advance(0.02, c.t)
            if _ % 10 == 0:
                s.video_frame()
        poses.append((s.x, s.y, s.heading))
    assert poses[0] == poses[1]


def test_make_sim_and_cli_pass_the_flag(monkeypatch):
    from r1ai import cli

    for kw, want in (({"camera_clean": True}, True), ({}, False)):
        be = make_sim("r1air", seed=1, **kw)
        try:
            assert be.camera_clean is want
        finally:
            be.close()
    seen = {}
    monkeypatch.setattr(cli, "_bridge", lambda args: seen.update(vars(args)))
    cli.main(["bridge", "--backend", "sim", "--sim-camera-clean"])
    assert seen["sim_camera_clean"] is True
    cli.main(["bridge", "--backend", "sim"])
    assert seen["sim_camera_clean"] is False


def test_a_scene_switch_keeps_the_clean_camera():
    from fastapi.testclient import TestClient

    from r1ai.bridge.app import create_app
    from r1ai.camera import SimCamera
    from r1ai.safety import Limits

    be = make_sim("r1air", battery_pct=100.0, scene="lobby", camera_clean=True)
    c = TestClient(create_app(be, SimCamera(be), Limits(), analyzer=False))
    assert c.post("/api/sim/scene", json={"name": "framdrift_3etg"}).json()["switched"]
    assert c.app.state.backend is not be and c.app.state.backend.camera_clean is True
