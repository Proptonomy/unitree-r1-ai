import numpy as np
import pytest

from r1ai import native
from r1ai.obstacle import DenseVoxelGrid


def _frame(rng, n=4000):
    origin = np.array([3.0, -2.0, 21.0], np.float32)  # voxel units
    d = rng.normal(size=(n, 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    s_to = rng.integers(0, 90, n).astype(np.int64)
    s_from = np.minimum(rng.integers(0, 20, n), s_to).astype(np.int64)
    hits = np.floor(origin + d * s_to[:, None].astype(np.float32)).astype(np.int64)
    return origin, d, s_from, s_to, hits


@pytest.mark.skipif(native.lib() is None, reason="native kernels not built (scripts/build_native.sh)")
def test_native_carving_gives_the_numpy_grid(monkeypatch):
    rng = np.random.default_rng(3)
    a = DenseVoxelGrid(0.05, (-2.0, -2.0, -0.5), (4.0, 4.0, 2.0))  # small, so rays also leave the grid
    b = DenseVoxelGrid(0.05, (-2.0, -2.0, -0.5), (4.0, 4.0, 2.0))
    lib = native.lib()
    for _ in range(130):  # past the 127-frame wrap of the native stamps
        f = _frame(rng)
        a.carve(*f)  # native
        monkeypatch.setattr(native, "_LIB", None)
        b.carve(*f)  # NumPy
        monkeypatch.setattr(native, "_LIB", lib)
    assert a._stamp is not None and getattr(b, "_stamp", None) is None  # each took its own path
    assert np.array_equal(a.grid, b.grid)
    assert (a.grid < 0).any() and (a.grid > 0).any()
