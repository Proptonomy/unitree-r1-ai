import json
import math

import numpy as np
import pytest

from r1ai.recon.align import align_cameras, apply_to_poses, umeyama
from r1ai.recon.geometry import camera_to_map, read_ply, transform, write_ply
from r1ai.recon.metric import finish, pick_views
from recon_data import make_session, rot, similarity


# -- alignment -----------------------------------------------------------------------------------------------------
def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(30, 3))
    R = rot(2, 0.7) @ rot(0, -0.3)
    dst = 1.8 * src @ R.T + [1.0, -2.0, 0.5]
    s, R2, t = umeyama(src, dst)
    assert s == pytest.approx(1.8, rel=1e-9) and np.allclose(R2, R) and np.allclose(t, [1.0, -2.0, 0.5])


def straight_walk_then_turn():
    """Map-frame cameras like the autowalk session: 7 frames along x, then 4 turned 35 degrees right on the spot."""
    poses = [camera_to_map(0.3 * i, 0.0, 0.0) for i in range(7)] + [camera_to_map(1.8, 0.0, math.radians(-35))] * 4
    return np.stack(poses)


def test_alignment_with_collinear_centres_needs_the_orientation_points():
    dst = straight_walk_then_turn()
    # a reconstruction frame: rotated about the walking direction (x) among others, scaled, shifted
    G = similarity(1.0, rot(0, 0.6) @ rot(2, 1.1) @ rot(1, -0.4), np.array([3.0, -1.0, 2.0]))
    src = apply_to_poses(np.linalg.inv(G), dst)
    src[:, :3, 3] *= 1 / 1.25  # and MapAnything's metric scale is 1/1.25 of dead reckoning's
    al = align_cameras(src, dst)
    assert al["s"] == pytest.approx(1.25, rel=1e-6)
    assert al["rms_m"] < 1e-6 and al["rot_err_deg"] < 1e-4
    # floor normal comes out vertical: the aligned cameras' up axes are the map's
    aligned = apply_to_poses(al["T"], src)
    assert np.allclose(aligned, dst, atol=1e-6)
    # centres alone (plain Umeyama) can't fix the roll about the walking line: the camera orientations stay wrong
    s, R, t = umeyama(src[:, :3, 3], dst[:, :3, 3])
    Ra = np.einsum("ij,njk->nik", R, src[:, :3, :3])
    err = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Ra, dst[:, :3, :3]) - 1) / 2, -1, 1)))
    assert err.max() > 5


def test_alignment_of_a_turn_on_the_spot_keeps_the_metric_scale():
    dst = np.stack([camera_to_map(0.0, 0.0, math.radians(a)) for a in (0, 30, 60, 90)])
    src = apply_to_poses(similarity(1.0, rot(2, 0.5), np.array([0.2, 0.0, 0.0])), dst)
    al = align_cameras(src, dst)
    assert al["s"] == 1.0 and al["rot_err_deg"] < 1e-4 and al["rms_m"] < 1e-6


def test_alignment_tolerates_noisy_dead_reckoning():
    rng = np.random.default_rng(1)
    dst = np.stack([camera_to_map(0.25 * i, 0.05 * i * i, math.radians(5 * i)) for i in range(12)])
    G = similarity(0.8, rot(0, 0.3) @ rot(2, -0.9), np.array([1.0, 2.0, 3.0]))
    src = apply_to_poses(G, dst)
    src[:, :3, :3] *= 1  # rotations stay rigid
    noisy = dst.copy()
    noisy[:, :2, 3] += rng.normal(scale=0.05, size=(12, 2))
    al = align_cameras(src, noisy)
    assert al["s"] == pytest.approx(1 / 0.8, rel=0.05)
    assert al["rms_m"] < 0.08 and al["rot_err_deg"] < 2.0


def test_alignment_drops_views_the_reconstruction_misplaced():
    dst = np.stack([camera_to_map(0.25 * i, 0.03 * i * i, math.radians(6 * i)) for i in range(14)])
    G = similarity(0.7, rot(0, 0.2) @ rot(2, 0.8), np.array([0.3, -0.2, 1.0]))
    src = apply_to_poses(G, dst)
    src[11, :3, 3] += [1.0, 0.0, 0.0]  # two views put somewhere else (as on the simulator's blank walls)
    src[12, :3, :3] = src[12, :3, :3] @ rot(1, 0.6)
    al = align_cameras(src, dst)
    assert al["inliers"].tolist() == [True] * 11 + [False, False, True]
    assert al["s"] == pytest.approx(1 / 0.7, rel=1e-6) and al["rms_m"] < 1e-6
    assert align_cameras(src, dst, robust=False)["rms_m"] > 0.05


def test_pick_views_keeps_ends():
    kfs = [{"i": i} for i in range(1, 501)]
    v = pick_views(kfs, 200)
    assert len(v) == 200 and v[0]["i"] == 1 and v[-1]["i"] == 500


# -- metric (MapAnything) result handling -------------------------------------------------------------------------------
def test_finish_aligns_a_reconstruction_into_the_map_frame(tmp_path):
    s = make_session(tmp_path, n=5)
    kfs = s.keyframes()
    dst = np.stack([camera_to_map(k["x"], k["y"], k["yaw"]) for k in kfs])
    G = similarity(1 / 1.1, rot(0, 0.4) @ rot(2, -1.2), np.array([0.5, 0.1, -0.3]))  # map -> MapAnything frame
    src = apply_to_poses(G, dst)
    raw = tmp_path / "raw"
    raw.mkdir()
    np.savez(raw / "raw.npz", cams2world=src.astype(np.float32), K=np.tile(np.eye(3), (5, 1, 1)).astype(np.float32),
             files=np.array(["%06d.jpg" % k["i"] for k in kfs]), proc_w=518, proc_h=336)
    wall = np.array([[3.0, y, z] for y in np.linspace(-1, 1, 21) for z in np.linspace(0, 2, 21)])  # map frame
    write_ply(raw / "points.ply", transform(G, wall).astype(np.float32), np.full((len(wall), 3), 128, np.uint8))
    (raw / "meta.json").write_text(json.dumps({"model": "facebook/map-anything-apache"}))
    prep = {"rectified": {"pitch_deg": 20.0, "height_m": 1.05}, "camera": {}}
    meta = finish(s, raw, prep, {"cost_usd_est": 0.05}, voxel_m=0.001)
    assert meta["alignment"]["scale"] == pytest.approx(1.1, rel=1e-3) and meta["alignment"]["rms_m"] < 1e-3
    pts, _ = read_ply(s.path / "recon" / "points.ply")
    assert len(pts) == len(wall) and np.allclose(np.sort(pts[:, 0]), 3.0, atol=1e-3)
    cams = json.loads((s.path / "recon" / "cameras.json").read_text())
    assert len(cams["cameras"]) == 5 and max(c["err_m"] for c in cams["cameras"]) < 1e-3
