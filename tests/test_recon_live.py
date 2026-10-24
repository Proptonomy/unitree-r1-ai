import numpy as np
import pytest

from r1ai.recon.geometry import floor_depth, make_pinhole
from r1ai.recon.live import LiveCloud, floor_scale
from recon_data import make_session


def test_floor_scale_recovers_the_metric_factor_and_the_disparity_fit():
    pin = make_pinhole(259, 168, 110)
    fd = floor_depth(pin)
    truth = np.where(np.isfinite(fd), fd, 5.0)
    valid = np.ones_like(truth, bool)
    depth, info = floor_scale(truth / 0.4, valid, pin, "metric")  # the network thinks things are 2.5x further
    assert info["scale"] == pytest.approx(0.4, rel=1e-6) and info["floor_inliers"] == 1.0
    assert np.allclose(depth, truth)
    disparity = 3.0 / truth + 0.5
    depth, info = floor_scale(disparity, valid, pin, "relative")
    assert info["a"] == pytest.approx(3.0, rel=1e-3) and info["b"] == pytest.approx(0.5, abs=1e-3)
    assert np.allclose(depth, truth, rtol=1e-3)
    nothing, info = floor_scale(truth, np.zeros_like(valid), pin, "metric")
    assert nothing is None


def test_live_cloud_keeps_one_point_per_voxel_across_frames(tmp_path):
    s = make_session(tmp_path)
    cloud = LiveCloud(s, voxel=0.1)
    pts = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [1.0, 0.0, 0.0]], np.float32)
    cols = np.zeros((3, 3), np.uint8)
    assert cloud.add(1, pts, cols) == 2
    assert cloud.add(2, pts + [0.02, 0, 0], cols) == 0  # same voxels again
    assert cloud.add(3, pts + [0.5, 0, 0], cols) == 2
    again = LiveCloud(s, voxel=0.1)  # a restarted worker picks up where it was
    assert again.done == {1, 2, 3} and again.points == 4 and again.add(4, pts, cols) == 0
