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


def test_depth_image_colours_near_red_far_blue_and_marks_missing():
    from r1ai.recon.live import depth_image
    d = np.array([[0.4, 2.0, 4.0, np.nan]])
    img = np.asarray(depth_image(d, np.ones((1, 4), bool)))
    near, mid, far, none = img[0].astype(int)
    assert near[0] > 100 and near[2] < 60  # red
    assert mid[1] > mid[0] and mid[1] > mid[2]  # green
    assert far[2] > far[0] and far[2] > far[1]  # blue
    assert tuple(none) == (40, 40, 46)
    assert tuple(np.asarray(depth_image(d, np.zeros((1, 4), bool)))[0, 0]) == (40, 40, 46)  # outside the lens


def test_live_cloud_saves_one_depth_png_per_keyframe(tmp_path):
    s = make_session(tmp_path)
    cloud = LiveCloud(s, voxel=0.1)
    cloud.save_depth(3, np.full((4, 6), 2.0), np.ones((4, 6), bool))
    from PIL import Image
    p = s.path / "live" / "depth" / "000003.png"
    assert p.exists() and Image.open(p).size == (6, 4)
    assert not list((s.path / "live" / "depth").glob("*.tmp*"))


def test_moved_enough_skips_keyframes_from_the_same_spot():
    from r1ai.recon.live import moved_enough
    a = {"x": 1.0, "y": 2.0, "yaw": 3.13}
    assert moved_enough(None, a)
    assert not moved_enough(a, {"x": 1.02, "y": 2.0, "yaw": -3.13})  # 2 cm, and the yaw wraps: 0.7 deg
    assert moved_enough(a, {"x": 1.1, "y": 2.0, "yaw": 3.13})
    assert moved_enough(a, {"x": 1.0, "y": 2.0, "yaw": 3.13 - 0.1})  # 5.7 deg turn on the spot


def test_fused_map_carves_noise_and_keeps_the_wall(tmp_path):
    from r1ai.recon.geometry import camera_to_map, make_pinhole, unpack_points
    from r1ai.recon.live import FusedMap
    s = make_session(tmp_path)
    (s.path / "live").mkdir(exist_ok=True)
    pin = make_pinhole(518, 336, 110)  # the live worker's size: the top-down pools evidence at this ray density
    fd = floor_depth(pin)
    T = camera_to_map(0.0, 0.0, 0.0, pin.pitch_deg, pin.height_m)
    # a vertical wall 3 m ahead (map x = 3), floor in front of it: per pixel, the camera depth where its ray meets x = 3
    v, u = np.mgrid[0:pin.height, 0:pin.width]
    dir_x = (np.stack([(u + 0.5 - pin.cx) / pin.f, (v + 0.5 - pin.cy) / pin.f, np.ones(u.shape)], -1) @ T[:3, :3].T)[..., 0]
    to_wall = np.where(dir_x > 1e-6, (3.0 - T[0, 3]) / np.maximum(dir_x, 1e-6), np.inf)
    wall = np.minimum(np.where(np.isfinite(fd), fd, np.inf), to_wall)
    rgb = np.full((pin.height, pin.width, 3), 200, np.uint8)
    valid = np.isfinite(wall)
    f = FusedMap(s)
    noisy = wall.copy()
    noisy[80:120, 200:280] = 1.2  # one frame sees a phantom 1.2 m away
    f.integrate(noisy, valid, rgb, pin, T)
    for _ in range(3):
        f.integrate(wall, valid, rgb, pin, T)  # three clean looks carve through the phantom
    n = f.snapshot()
    pts, cols = unpack_points((s.path / "live" / "fused.bin").read_bytes())
    assert n == len(pts) > 100 and cols.shape == (n, 3) and (cols == 200).all()
    ahead = pts[(np.abs(pts[:, 1]) < 0.5) & (pts[:, 2] > 0.3)]
    assert len(ahead) and ahead[:, 0].min() > 2.0  # nothing left of the phantom at ~1.1 m
    import json
    from PIL import Image
    meta = json.loads((s.path / "live" / "topdown.json").read_text())
    img = np.asarray(Image.open(s.path / "live" / "topdown.png"))
    assert img.shape == (meta["h"], meta["w"], 4) and meta["obstacle_cells"] > 0
    # the wall 3 m ahead: obstacle pixels near the top of the image (map +x up), on the centre column (y = 0)
    row = int(round((meta["top_x"] - 3.0) / meta["res"]))
    col = int(round((meta["left_y"] - 0.0) / meta["res"]))
    # it is a straight wall across the view (map y), at x = 3 m, in the JSON
    across = [w for w in meta["walls"] if abs(w[0] - 3.0) < 0.2 and abs(w[2] - 3.0) < 0.2]
    assert sum(abs(w[3] - w[1]) for w in across) > 2.0, meta["walls"]
    assert img[-3:, col - 2:col + 3, 3].max() < 240  # right in front of the robot: floor, not obstacle


def test_load_frame_decodes_a_full_size_jpeg_at_half_size(tmp_path):
    from PIL import Image
    from r1ai.recon.live import load_frame
    Image.new("RGB", (1280, 720), (90, 120, 150)).save(tmp_path / "a.jpg")
    Image.new("RGB", (800, 450), (90, 120, 150)).save(tmp_path / "b.jpg")
    Image.new("RGB", (1280, 720), (90, 120, 150)).save(tmp_path / "c.png")
    assert load_frame(tmp_path / "a.jpg").shape == (360, 640, 3)
    assert load_frame(tmp_path / "a.jpg", half=False).shape == (720, 1280, 3)
    assert load_frame(tmp_path / "b.jpg").shape == (450, 800, 3)  # the sim's smaller frames stay as they are
    assert load_frame(tmp_path / "c.png").shape == (720, 1280, 3)


def test_fused_map_carves_the_same_voxels_with_fewer_rays_near_the_camera(tmp_path):
    from r1ai.recon.geometry import camera_to_map, make_pinhole
    from r1ai.recon.live import FusedMap
    s = make_session(tmp_path)
    (s.path / "live").mkdir(exist_ok=True)
    pin = make_pinhole(518, 336, 110)
    fd = floor_depth(pin)
    depth = np.where(np.isfinite(fd), np.minimum(fd, 3.0), 3.0)
    rgb, valid = np.full((pin.height, pin.width, 3), 200, np.uint8), np.ones((pin.height, pin.width), bool)
    T = camera_to_map(0.0, 0.0, 0.0, pin.pitch_deg, pin.height_m)
    grids, n = {}, {}
    for thin in (False, True):
        f = FusedMap(s)
        steps = []
        carve = f.g.carve
        f.g.carve = lambda o, d, s_from, s_to, *a: (steps.append(int((s_to - s_from).sum())), carve(o, d, s_from, s_to, *a))
        f.integrate(depth, valid, rgb, pin, T, thin_near=thin)
        grids[thin], n[thin] = f.g.grid.copy(), steps[0]  # free-space steps carved
    assert n[True] < 0.85 * n[False]
    free_full, free_thin = grids[False] < 0, grids[True] < 0
    assert (free_full & ~free_thin).sum() < 0.005 * free_full.sum()  # (almost) every voxel still carved
    assert np.array_equal(grids[False] > 0, grids[True] > 0)  # the same hits


def test_run_writes_the_last_frames_into_the_map_although_outputs_are_throttled(tmp_path, monkeypatch):
    import json
    from r1ai.recon import live
    from r1ai.recon.geometry import unpack_points

    class FlatDepth:  # every pixel 2 m away: no torch in the tests
        device = "cpu"

        def __init__(self, *a, **k):
            pass

        def __call__(self, rgb):
            return np.full(rgb.shape[:2], 2.0, np.float32)

    monkeypatch.setattr(live, "Depth", FlatDepth)
    s = make_session(tmp_path, n=6)
    out = live.run(s.path, kind="yolo", out_every_s=3600.0, chunks=False)  # one output while running, at the first frame
    assert out["frames_done"] == 6 and out["points"] == 0  # no chunks
    status = json.loads((s.path / "live" / "status.json").read_text())
    assert status["state"] == "done" and status["fused_frames"] == 6
    pts, _ = unpack_points((s.path / "live" / "fused.bin").read_bytes())
    assert pts[:, 0].max() > 1.5 + 1.0  # the last keyframe is 1.5 m along x, and it looks 2 m further


def test_edge_mask_on_kept_pixels_equals_the_full_mask_subsampled():
    from r1ai.recon.live import edge_mask, edge_mask_sub
    rng = np.random.default_rng(1)
    for shape in ((336, 518), (335, 517), (7, 9)):
        d = rng.uniform(0.5, 5, shape)
        d[rng.random(shape) < 0.05] = np.nan
        d[rng.random(shape) < 0.1] *= 1.5
        for s in (1, 2, 3):
            assert np.array_equal(edge_mask(d)[::s, ::s], edge_mask_sub(d, s))


@pytest.mark.parametrize("overlap", [True, False])
def test_run_fuses_every_keyframe_with_and_without_overlap(tmp_path, monkeypatch, overlap):
    import json
    from r1ai.recon import live

    class FlatDepth:
        device = "cpu"

        def __init__(self, *a, **k):
            pass

        def __call__(self, rgb):
            return np.full(rgb.shape[:2], 2.0, np.float32)

    monkeypatch.setattr(live, "Depth", FlatDepth)
    s = make_session(tmp_path, n=6)
    out = live.run(s.path, kind="yolo", overlap=overlap)
    assert out["frames_done"] == 6
    status = json.loads((s.path / "live" / "status.json").read_text())
    assert status["fused_frames"] == 6 and out["points"] > 0


def test_a_crouched_leaning_keyframe_is_placed_with_its_own_tilt_and_height():
    from r1ai.recon.geometry import below_horizon, camera_to_map, keyframe_c2w, keyframe_tilt

    pin = make_pinhole(259, 168, 110)
    upright = {"x": 1.0, "y": 0.5, "yaw": 0.3, "roll": 0.01, "pitch": 0.02, "z": 0.73}
    frames = [dict(upright, i=i) for i in range(10)] + [dict(upright, i=10, pitch=0.42, z=0.55)]
    ref = keyframe_tilt(frames)
    assert ref == pytest.approx({"roll": 0.01, "pitch": 0.02, "z": 0.73})
    assert np.allclose(keyframe_c2w(frames[0], ref), camera_to_map(1.0, 0.5, 0.3))  # upright: as before
    assert np.allclose(keyframe_c2w({"x": 1.0, "y": 0.5, "yaw": 0.3}, ref), camera_to_map(1.0, 0.5, 0.3))  # no tilt fields
    assert np.allclose(keyframe_c2w(dict(upright, pitch=2.0), ref), camera_to_map(1.0, 0.5, 0.3))  # a bad reading is ignored
    assert np.allclose(keyframe_c2w(dict(upright, pitch=0.04, z=0.71), ref), camera_to_map(1.0, 0.5, 0.3))  # gait bob
    T = keyframe_c2w(frames[-1], ref)
    axis = T[:3, 2]
    assert np.degrees(np.arcsin(-axis[2])) == pytest.approx(20 + np.degrees(0.4), abs=1e-6)  # 20 deg mount + 0.4 rad lean
    assert T[2, 3] == pytest.approx(1.05 - 0.18 - 0.32 * (1 - np.cos(0.4)), abs=1e-6)  # lowered, and the lean swings it down
    # the floor of that view, as the depth network would see it: scaled right only with the keyframe's own pose
    fd = floor_depth(pin, T)
    truth = np.where(np.isfinite(fd), fd, 5.0)
    valid = np.ones_like(truth, bool)
    depth, info = floor_scale(truth / 0.4, valid, pin, "metric", T)
    assert info["scale"] == pytest.approx(0.4, rel=1e-6) and info["floor_inliers"] == 1.0
    # assumed upright, the scale is half again too large, and the inlier check doesn't notice (the error looks like scale)
    _, wrong = floor_scale(truth / 0.4, valid, pin, "metric")
    assert abs(wrong["scale"] / 0.4 - 1) > 0.4 and wrong["floor_inliers"] > 0.9
    # leaning, much more of the image counts as floor than in the upright lower 40 %
    assert below_horizon(pin, T).mean() > below_horizon(pin).mean() + 0.15


def test_bending_down_on_the_spot_is_a_new_view():
    from r1ai.recon.live import moved_enough

    a = {"x": 0.0, "y": 0.0, "yaw": 0.0, "z": 0.73, "pitch": 0.02}
    assert not moved_enough(a, dict(a, z=0.72))
    assert moved_enough(a, dict(a, z=0.6))  # crouched
    assert moved_enough(a, dict(a, pitch=0.2))  # leaned forward
    assert not moved_enough({"x": 0.0, "y": 0.0, "yaw": 0.0}, a)  # older keyframes without the fields: as before


def test_a_power_law_floor_fit_straightens_a_bent_prediction():
    pin = make_pinhole(259, 168, 110)
    fd = floor_depth(pin)
    truth = np.where(np.isfinite(fd), fd, 5.0)
    valid = np.ones_like(truth, bool)
    bent = 2.0 * truth ** (1 / 0.8)  # a network whose depth grows faster than the truth
    depth, info = floor_scale(bent, valid, pin, "yolo", power=True)
    assert info["exp"] == pytest.approx(0.8, abs=1e-3) and np.allclose(depth, truth, rtol=1e-3)
    # one scale fits the floor it sees (0.9-2 m) well enough to pass the inlier share, and then puts the walls 5 m away
    # 45 % too far
    flat, single = floor_scale(bent, valid, pin, "yolo")
    wall = ~np.isfinite(fd)  # above the horizon: 5 m in this scene
    assert single["floor_inliers"] > 0.9 and np.median(flat[wall] / truth[wall]) > 1.3
    assert np.allclose(depth[wall], 5.0, rtol=1e-3)
    same, info = floor_scale(truth / 0.4, valid, pin, "yolo", power=True)  # straight: the same as one scale
    assert info["exp"] == pytest.approx(1.0, abs=1e-6) and np.allclose(same, truth, rtol=1e-6)


def test_session_keyframes_keep_tilt_height_and_frame_age(tmp_path):
    # the recorder writes them; the session reader must hand them on (keyframe_c2w), finite only
    import json

    s = make_session(tmp_path, n=2)
    lines = (s.path / "poses.jsonl").read_text().splitlines()
    k = json.loads(lines[0])
    k.update(roll=0.01, pitch=0.4, z=0.55, frame_age_s=0.2)
    lines[0] = json.dumps(k)
    k2 = json.loads(lines[1])
    lines[1] = json.dumps(dict(k2, pitch="NaN", z=None))
    (s.path / "poses.jsonl").write_text("\n".join(lines) + "\n")
    a, b = s.keyframes()
    assert (a["roll"], a["pitch"], a["z"], a["frame_age_s"]) == (0.01, 0.4, 0.55, 0.2)
    assert "pitch" not in b and "z" not in b
