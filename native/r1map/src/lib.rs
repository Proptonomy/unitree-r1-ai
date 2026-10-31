//! Native kernels for the live map, called from Python through ctypes (r1ai/native.py): a plain C ABI, so it needs
//! no Python headers and the same library works with any Python on the machine (the robot runs 3.8).
//!
//! `r1map_carve` is FusedMap.integrate's grid update in one pass: every voxel step along every ray lowers the voxel's
//! log-odds, then every hit raises its voxel. A voxel crossed by several rays of the same frame changes once, as in
//! the NumPy version (`grid[flat] = clip(grid[flat] + lv)` with repeated indices), which a per-voxel stamp enforces.

use std::slice;

/// Lower the log-odds along rays and raise them at the hits.
///
/// grid: s0*s1*s2 f32 (C order); stamp: s0*s1*s2 u8, the last mark written per voxel (callers pass new marks per frame).
/// lo: the grid's lowest voxel key (3 i64). origin: the camera in voxel units (3 f32).
/// dirs: n*3 f32, a ray's step per voxel of length, in voxels; s_from/s_to: n i32, the steps [from, to) to carve.
/// hits: m*3 i64 voxel keys. Voxel of step s on ray i: floor(origin + dirs[i] * s), per axis, in f32.
#[no_mangle]
pub unsafe extern "C" fn r1map_carve(
    grid: *mut f32, stamp: *mut u8, s0: i64, s1: i64, s2: i64, lo: *const i64,
    origin: *const f32, dirs: *const f32, s_from: *const i32, s_to: *const i32, n: i64,
    hits: *const i64, m: i64,
    lv_free: f32, lv_occ: f32, l_min: f32, l_max: f32, mark_free: u8, mark_hit: u8,
) -> i64 {
    let size = (s0 * s1 * s2) as usize;
    let grid = slice::from_raw_parts_mut(grid, size);
    let stamp = slice::from_raw_parts_mut(stamp, size);
    let lo = slice::from_raw_parts(lo, 3);
    let o = slice::from_raw_parts(origin, 3);
    let dirs = slice::from_raw_parts(dirs, (n * 3) as usize);
    let s_from = slice::from_raw_parts(s_from, n as usize);
    let s_to = slice::from_raw_parts(s_to, n as usize);
    let hits = slice::from_raw_parts(hits, (m * 3) as usize);
    let (u0, u1, u2) = (s0 as u64, s1 as u64, s2 as u64);
    let mut touched: i64 = 0;
    let mut apply = |k0: i64, k1: i64, k2: i64, lv: f32, mark: u8| {
        let (a, b, c) = ((k0 - lo[0]) as u64, (k1 - lo[1]) as u64, (k2 - lo[2]) as u64);
        if a < u0 && b < u1 && c < u2 {  // negatives wrap to huge: one compare per axis
            let f = ((a * u1 + b) * u2 + c) as usize;
            if stamp[f] != mark {
                stamp[f] = mark;
                grid[f] = (grid[f] + lv).max(l_min).min(l_max);
                touched += 1;
            }
        }
    };
    for i in 0..n as usize {
        let (dx, dy, dz) = (dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2]);
        for s in s_from[i]..s_to[i] {
            let t = s as f32;
            // the same float32 arithmetic as the NumPy path: product first, then the origin
            apply((o[0] + dx * t).floor() as i64, (o[1] + dy * t).floor() as i64, (o[2] + dz * t).floor() as i64,
                  lv_free, mark_free);
        }
    }
    for j in 0..m as usize {
        apply(hits[3 * j], hits[3 * j + 1], hits[3 * j + 2], lv_occ, mark_hit);
    }
    touched
}
