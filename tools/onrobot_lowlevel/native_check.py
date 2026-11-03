"""On the robot: Rust carving kernel vs NumPy, and timing (Python 3.8)."""
import time, numpy as np
from r1ai import native
from r1ai.obstacle import DenseVoxelGrid

def frame(rng, n=4000):
    origin = np.array([3.0, -2.0, 21.0], np.float32)
    d = rng.normal(size=(n, 3)).astype(np.float32); d /= np.linalg.norm(d, axis=1, keepdims=True)
    s_to = rng.integers(0, 90, n).astype(np.int64)
    s_from = np.minimum(rng.integers(0, 20, n), s_to).astype(np.int64)
    hits = np.floor(origin + d * s_to[:, None].astype(np.float32)).astype(np.int64)
    return origin, d, s_from, s_to, hits

lib = native.lib(); print("native lib:", lib)
assert lib is not None, "library did not load"
rng = np.random.default_rng(3)
a = DenseVoxelGrid(0.05, (-2.0, -2.0, -0.5), (4.0, 4.0, 2.0)); b = DenseVoxelGrid(0.05, (-2.0, -2.0, -0.5), (4.0, 4.0, 2.0))
tn = tp = 0.0
for _ in range(130):
    f = frame(rng)
    t = time.perf_counter(); a.carve(*f); tn += time.perf_counter() - t
    native._LIB = None
    t = time.perf_counter(); b.carve(*f); tp += time.perf_counter() - t
    native._LIB = lib
print("identical:", np.array_equal(a.grid, b.grid), "native stamp used:", a._stamp is not None)
print("per frame: rust %.2f ms, numpy %.2f ms (x%.1f)" % (tn / 130 * 1e3, tp / 130 * 1e3, tp / tn))
