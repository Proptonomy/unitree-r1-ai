"""Optional native kernels (native/r1map, Rust, a plain C ABI loaded with ctypes) for the live map's hot loops.

Build once with `scripts/build_native.sh` (cargo; `robot` builds the robot's, in Docker); the library lands in
src/r1ai/_native/. Without it everything runs on the NumPy path, with the same results (tests/test_native.py compares
the two). R1AI_NATIVE=0 turns it off, and R1AI_NATIVE_LIB points at a library elsewhere (e.g. the robot's).
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_LIB: Optional[ctypes.CDLL] = None
_TRIED = False


def lib() -> Optional[ctypes.CDLL]:
    """The loaded kernel library, or None (not built, or switched off)."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("R1AI_NATIVE", "1") == "0":
        return None
    name = "libr1map.dylib" if sys.platform == "darwin" else "libr1map.so"
    path = Path(os.environ.get("R1AI_NATIVE_LIB") or Path(__file__).resolve().parent / "_native" / name)
    if not path.exists():
        return None
    try:
        L = ctypes.CDLL(str(path))
    except OSError:
        return None
    p = ctypes.c_void_p
    L.r1map_carve.argtypes = [p, p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, p, p, p, p, p, ctypes.c_int64, p,
                              ctypes.c_int64, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                              ctypes.c_uint8, ctypes.c_uint8]
    L.r1map_carve.restype = ctypes.c_int64
    _LIB = L
    return L


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(a.ctypes.data)


def carve(grid: np.ndarray, stamp: np.ndarray, lo: np.ndarray, origin_vox: np.ndarray, dirs: np.ndarray,
          s_from: np.ndarray, s_to: np.ndarray, hits: np.ndarray, lv_free: float, lv_occ: float, l_min: float,
          l_max: float, mark_free: int, mark_hit: int) -> int:
    """r1map_carve on contiguous arrays of the right types (see native/r1map/src/lib.rs); returns voxels changed."""
    L = lib()
    assert L is not None
    s0, s1, s2 = grid.shape
    lo = np.ascontiguousarray(lo, np.int64)
    origin_vox = np.ascontiguousarray(origin_vox, np.float32)
    dirs = np.ascontiguousarray(dirs, np.float32)
    s_from = np.ascontiguousarray(s_from, np.int32)
    s_to = np.ascontiguousarray(s_to, np.int32)
    hits = np.ascontiguousarray(hits, np.int64)
    assert grid.flags.c_contiguous and grid.dtype == np.float32 and stamp.shape == grid.shape and stamp.dtype == np.uint8
    return int(L.r1map_carve(_ptr(grid), _ptr(stamp), s0, s1, s2, _ptr(lo), _ptr(origin_vox), _ptr(dirs), _ptr(s_from),
                             _ptr(s_to), len(s_from), _ptr(hits), len(hits), lv_free, lv_occ, l_min, l_max, mark_free, mark_hit))
