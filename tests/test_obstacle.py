import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.obstacle import (
    MAX_SCAN_M,
    N_BINS,
    DenseVoxelGrid,
    MogeHost,
    ObstacleScanner,
    OccupancyGrid,
    PolarScan,
    azimuth_centers,
    build_polar_scan,
    head_depth,
    inflate_ranges,
    locate_box_3d,
    plan_avoidance,
    robust_floor_scale,
)
from r1ai.pilot import PilotRunner, decide, parse_compound_goal
from r1ai.recon.geometry import camera_to_map, floor_depth, make_pinhole
from r1ai.safety import Limits


def test_inflate_ranges_casts_robot_width_shadow():
    centers = azimuth_centers(N_BINS)
    raw = np.full(N_BINS, MAX_SCAN_M, dtype=np.float32)
    mid = N_BINS // 2  # 0 deg
    raw[mid] = 1.10
    safe = inflate_ranges(raw, centers, safe_radius_m=0.38)
    # At 1.10 m, arcsin(0.38 / 1.10) = 20.2 deg -> bins within +-20 deg are shadowed down to 1.10 m
    assert safe[mid] == pytest.approx(1.10)
    assert safe[mid - 3] == pytest.approx(1.10)
    assert safe[mid + 3] == pytest.approx(1.10)
    assert safe[0] == pytest.approx(MAX_SCAN_M)
    assert safe[-1] == pytest.approx(MAX_SCAN_M)


def test_robust_floor_scale_handles_occluded_midfield_wall():
    pin = make_pinhole(259, 168, 110)
    fd = floor_depth(pin)
    valid = np.ones_like(fd, dtype=bool)
    # Simulate a vertical wall at z = 1.15 m covering all pixels where fd > 1.15 m
    true_depth = np.minimum(fd, 1.15)
    disparity = 3.2 / true_depth
    depth, info = robust_floor_scale(disparity, valid, pin, "relative")
    assert depth is not None
    assert info.get("near_anchor") is True
    # Near-toe floor and wall distance are recovered accurately
    near_row = int(pin.height * 0.80)
    assert np.median(np.abs(depth[near_row:] - true_depth[near_row:])) < 0.05


def test_camera_stixel_scanner_detects_sim_obstacles_and_open_floor():
    scanner = ObstacleScanner(mode="fast")
    # 1. Facing yellow box at (0.6, -0.4), r=0.3 -> surface at 1.2 m ahead from (-0.9, -0.4)
    sr = SimRobot(x=-0.9, y=-0.4, heading=0.0, start_thread=False)
    scan_box = scanner.scan(sr.render(640, 400), camera_kind="pinhole")
    assert 0.95 <= scan_box.forward_clear_m <= 1.35
    assert scan_box.left_clear_m >= 2.5
    assert scan_box.right_clear_m >= 2.0

    # 2. Facing red pillar at (2.6, 1.6), r=0.25 -> surface at 1.45 m ahead from (0.9, 1.6)
    sr.x, sr.y, sr.heading = 0.9, 1.6, 0.0
    scan_pillar = scanner.scan(sr.render(640, 400), camera_kind="pinhole")
    assert 1.15 <= scan_pillar.forward_clear_m <= 1.60
    assert scan_pillar.right_clear_m > scan_pillar.left_clear_m  # more room toward room centre (right) than north wall (left)


def test_decide_vetoes_vlm_collision_and_bypasses_obstacle_without_oscillating():
    raw = np.full(N_BINS, MAX_SCAN_M, dtype=np.float32)
    raw[N_BINS // 2] = 0.85  # obstacle at 0.85 m dead ahead
    raw[:6] = 2.5  # right side slightly closer than left (4.5 m), so left (+az) is chosen
    scan = build_polar_scan(raw)

    # 1. Person safety stop still takes priority over obstacle avoidance
    a_person = {
        "action": "forward",
        "goal_bearing": "ahead",
        "goal_bearing_deg": 0.0,
        "goal_distance_m": 3.0,
        "nearest_person_m": 1.1,
        "path_ahead_clear_m": 3.5,
        "obstacle_scan": scan,
    }
    move, why, done = decide(a_person, 3.0, 1.0)
    assert move is None and "person" in why and not done

    # 2. Step 1: obstacle at 0.85 m ahead while goal is at 3.0 m -> turns left toward open tangent gap instead of waiting
    a1 = {
        "action": "forward",
        "goal_bearing": "ahead",
        "goal_bearing_deg": 0.0,
        "goal_distance_m": 3.0,
        "nearest_person_m": None,
        "path_ahead_clear_m": 3.5,
        "obstacle_scan": scan,
    }
    move1, why1, done1 = decide(a1, 3.0, 1.0)
    assert not done1 and move1 is not None and move1.get("turn_deg", 0) > 0
    side1 = a1["_avoid_side"]
    assert side1 == 2.0  # marked as just turned left

    # 3. Step 2: after turning left (+38 deg), goal is at -38 deg (blocked by obstacle at -38 deg), ahead is clear -> steps forward!
    raw2 = np.full(N_BINS, MAX_SCAN_M, dtype=np.float32)
    raw2[2] = 0.95  # obstacle now at -38 deg on the right
    scan2 = build_polar_scan(raw2)
    a2 = {
        "action": "turn_right",
        "goal_bearing": "right",
        "goal_bearing_deg": -38.0,
        "goal_distance_m": 3.0,
        "turn_deg": 38.0,
        "nearest_person_m": None,
        "path_ahead_clear_m": 3.5,
        "obstacle_scan": scan2,
    }
    move2, why2, done2 = decide(a2, 3.0, 1.0, avoid_side=side1)
    assert not done2 and move2 is not None and "forward_m" in move2
    assert "bypassing obstacle" in why2


def test_closed_loop_sim_bypasses_yellow_box_and_red_pillar():
    scanner = ObstacleScanner(mode="fast")
    sr = SimRobot(start_thread=False)
    try:
        for start, goal in [((-0.9, -0.4, 0.0), (2.3, -0.4)), ((0.9, 1.6, 0.0), (3.6, 1.6))]:
            sr.x, sr.y, sr.heading = start
            sr.bumped = False
            avoid_side = 0.0
            fwd_left = 8.0
            reached = False
            for _ in range(20):
                dx, dy = goal[0] - sr.x, goal[1] - sr.y
                g_dist = math.hypot(dx, dy)
                g_bear = (math.degrees(math.atan2(dy, dx) - sr.heading) + 180.0) % 360.0 - 180.0
                if g_dist <= 0.78:
                    reached = True
                    break
                scan = scanner.scan(sr.render(640, 400), camera_kind="pinhole")
                action = "forward" if abs(g_bear) <= 12.0 else ("turn_left" if g_bear > 0 else "turn_right")
                a = {
                    "action": action,
                    "goal_visible": True,
                    "goal_bearing": "ahead" if abs(g_bear) <= 12.0 else ("left" if g_bear > 0 else "right"),
                    "goal_bearing_deg": g_bear,
                    "goal_distance_m": g_dist,
                    "turn_deg": abs(g_bear),
                    "path_ahead_clear_m": 3.5,
                    "obstacle_scan": scan,
                }
                move, _, done = decide(a, fwd_left, 1.0, max_step=0.6, avoid_side=avoid_side)
                avoid_side = float(a.get("_avoid_side", 0.0))
                if done or move is None:
                    break
                if "turn_deg" in move:
                    sr.heading = (sr.heading + math.radians(move["turn_deg"]) + math.pi) % (2 * math.pi) - math.pi
                elif "forward_m" in move:
                    dist = move["forward_m"]
                    fwd_left -= dist
                    for _ in range(20):
                        nx = sr.x + (dist / 20) * math.cos(sr.heading)
                        ny = sr.y + (dist / 20) * math.sin(sr.heading)
                        if sr._collides(nx, ny):
                            sr.bumped = True
                            break
                        sr.x, sr.y = nx, ny
            assert reached is True and sr.bumped is False
    finally:
        sr.close()


def test_bridge_obstacle_endpoint_updates_occupancy_grid():
    sr = SimRobot(x=-0.9, y=-0.4, heading=0.0, start_thread=False)
    try:
        app = create_app(sr, SimCamera(sr, 640, 400), Limits(), analyzer=False, start_threads=False)
        client = TestClient(app)
        r = client.get("/api/obstacle?mode=fast")
        assert r.status_code == 200
        body = r.json()
        assert "scan" in body and len(body["scan"]["azimuths_deg"]) == N_BINS
        assert body["scan"]["forward_clear_m"] < 1.5  # yellow box ahead
        assert len(body["obstacles"]) > 0
        mem = client.get("/api/memory").json()
        assert mem["obstacle_scan"] is not None and len(mem["obstacles"]) > 0
    finally:
        sr.close()


def test_moge_head_depth_and_dense_voxel_grid_and_locate_box_3d():
    pin = make_pinhole(518, 336, 110.0)
    # 1. Synthetic MoGe head output: z_aff = 1.5, x = a * z, y = b * z with shift s = 0.5 and scale = 1.0 -> true depth = 2.0 m
    h_net, w_net = 70, 105
    fx, fy = pin.f * w_net / 518, pin.f * h_net / 336
    v, u = np.mgrid[0:h_net, 0:w_net]
    a = ((u + 0.5) - w_net / 2.0) / fx
    b = ((v + 0.5) - h_net / 2.0) / fy
    z_aff = np.full((h_net, w_net), 1.5, dtype=np.float32)
    z_true = z_aff + 0.5
    head = np.stack([a * (z_true / z_aff), b * (z_true / z_aff), np.log(z_aff)], axis=0)
    d_rec = head_depth(head, np.array([1.0], dtype=np.float32), pin.f, 518, 336)
    assert np.allclose(d_rec, 2.0, atol=1e-3)

    # 2. DenseVoxelGrid integrates a floor + obstacle at 1.8 m ahead and projects to 2D costmap
    fd = floor_depth(pin)
    depth = np.where(np.isfinite(fd) & (fd < 4.5), fd, 4.5).astype(np.float32)
    # Add an obstacle box in the middle of the image at 1.6 m depth
    depth[110:210, 220:290] = 1.60
    valid = np.ones_like(depth, dtype=bool)
    vg = DenseVoxelGrid(vox_m=0.10)
    n_rays = vg.integrate_depth(depth, valid, pin, camera_to_map(0.0, 0.0, 0.0), stride=3)
    assert n_rays > 500
    cells = vg.costmap_2d()
    assert any(1.2 <= c["x"] <= 2.0 and abs(c["y"]) <= 0.6 for c in cells)

    # 3. locate_box_3d recovers 3D distance, bearing and height from depth map
    rgb_dummy = np.zeros((336, 518, 3), dtype=np.uint8)
    loc = locate_box_3d({"x": 0.44, "y": 0.35, "w": 0.12, "h": 0.25}, rgb_dummy, depth_map=depth)
    assert 1.35 <= loc["distance_m"] <= 1.75
    assert abs(loc["bearing_deg"]) <= 6.0


def test_framdrift_3etg_lidar_scene_loads_and_renders():
    from r1ai.backends.sim_r1air import R1AirSim
    from r1ai.simworld import scene as sc

    loaded = sc.load("framdrift_3etg")
    assert len(loaded.walls) >= 50 and len(loaded.solids) >= 140
    r1 = R1AirSim(scene=loaded, seed=1, start_thread=False)
    frame = r1.render()
    assert frame.shape == (720, 1280, 3) and frame.mean() > 20.0


def test_compound_goal_walk_then_find_and_take_photo():
    w_goal, f_goal, photo = parse_compound_goal("go to the thing in the corner and take a photo of the coffee machine")
    assert w_goal == "the thing in the corner"
    assert f_goal == "the coffee machine"
    assert photo is True

    sr = SimRobot(start_thread=False)
    try:
        from test_pilot import ScriptedAnalyzer, look, seen, wait_done

        looks = [
            look("forward", path_ahead_clear_m=2.0),
            look("done", goal_reached=True),  # reaches 'the thing in the corner' -> switches to find 'the coffee machine'
            dict(seen("left", 25.0), action="turn_left"),
            dict(seen("ahead", 0.0), action="forward"),  # faces 'the coffee machine' -> snaps photo!
        ]
        an = ScriptedAnalyzer(looks)
        app = create_app(sr, SimCamera(sr, 320, 200), Limits(), analyzer=an, start_threads=False, pilot_settle_s=0.0)
        client = TestClient(app)
        resp = client.post("/api/pilot", json={"goal": "go to the thing in the corner and take a photo of the coffee machine", "engine": "gemini"})
        assert resp.status_code == 200
        st = wait_done(client, timeout=8)
        assert "found: facing it; photo saved" == st["result"]
        assert st["photo"] is not None and st["photo"]["target"] == "the coffee machine"
        assert [c[0] for c in an.calls] == [
            "the thing in the corner",
            "the thing in the corner",
            "the coffee machine",
            "the coffee machine",
        ]
        ph_resp = client.get("/api/pilot/photo.jpg")
        assert ph_resp.status_code == 200 and ph_resp.headers["content-type"] == "image/jpeg" and len(ph_resp.content) > 500
    finally:
        sr.close()


def test_astar_planner_reaches_desk_5_and_roams_framdrift_3etg():
    from r1ai.backends.sim_r1air import R1AirSim
    from r1ai.planner import plan_to_target, plan_walk_around
    from r1ai.simworld import scene as sc

    scene = sc.load("framdrift_3etg")
    r1 = R1AirSim(scene=scene, seed=1, start_thread=False)
    w = scene.world()
    desk5 = next(b for b in w["boxes"] if b["name"] == "desk 5")
    gx, gy = desk5["pos"]

    fwd_left = 20.0
    reached = False
    for _ in range(40):  # ~7 m around the desk island and its chairs, in 0.3-0.8 m steps and turns
        look = plan_to_target(r1.x, r1.y, math.degrees(r1.heading), gx, gy, "desk 5", world=w)
        assert len(look["planned_path"]) >= 2
        move, _, done = decide(look, fwd_left, 1.0, max_step=0.8)
        if done:
            reached = True
            break
        if move and "turn_deg" in move:
            r1.heading = (r1.heading + math.radians(move["turn_deg"]) + math.pi) % (2 * math.pi) - math.pi
        elif move and "forward_m" in move:
            dist = move["forward_m"]
            fwd_left -= dist
            for _ in range(20):
                nx = r1.x + (dist / 20) * math.cos(r1.heading)
                ny = r1.y + (dist / 20) * math.sin(r1.heading)
                if sc.collides(r1.scene, nx, ny, 0.25, []):
                    r1.bumped = True
                    break
                r1.x, r1.y = nx, ny
    # a desk island is 1.6 m deep with chairs around it: "reached" means standing within 1 m of its edge
    edge = min(sc.solid_dist(s, r1.x, r1.y) for s in scene.solids if s.name == "desk 5")
    assert reached is True and r1.bumped is False and edge < 1.0

    # Walk-around 5-10s lookahead planner
    r1.x, r1.y, r1.heading = scene.start
    visited = [[r1.x, r1.y, r1.heading]]
    frontier = None
    walked_m = 0.0
    for _ in range(40):
        look, frontier = plan_walk_around(r1.x, r1.y, math.degrees(r1.heading), visited, frontier, world=w)
        move, _, _ = decide(look, 50.0, 1.0, max_step=0.8)
        if move and "turn_deg" in move:
            r1.heading = (r1.heading + math.radians(move["turn_deg"]) + math.pi) % (2 * math.pi) - math.pi
        elif move and "forward_m" in move:
            dist = move["forward_m"]
            for _ in range(20):
                nx = r1.x + (dist / 20) * math.cos(r1.heading)
                ny = r1.y + (dist / 20) * math.sin(r1.heading)
                if sc.collides(r1.scene, nx, ny, 0.25, []):
                    r1.bumped = True
                    break
                r1.x, r1.y = nx, ny
            walked_m += dist
        visited.append([r1.x, r1.y, r1.heading])
    assert r1.bumped is False and walked_m > 4.0

    # Walk all the way to the desk island in the western room (through the northern doorway)
    desk2 = next(b for b in w["boxes"] if b["name"] == "desk 2")
    gx2, gy2 = desk2["pos"]
    r1.x, r1.y, r1.heading = scene.start
    fwd_left = 25.0
    reached_west = False
    for _ in range(60):
        look = plan_to_target(r1.x, r1.y, math.degrees(r1.heading), gx2, gy2, "desk 2", world=w)
        move, _, done = decide(look, fwd_left, 1.0, max_step=0.8)
        if done:
            reached_west = True
            break
        if move and "turn_deg" in move:
            r1.heading = (r1.heading + math.radians(move["turn_deg"]) + math.pi) % (2 * math.pi) - math.pi
        elif move and "forward_m" in move:
            dist = move["forward_m"]
            fwd_left -= dist
            for _ in range(20):
                nx = r1.x + (dist / 20) * math.cos(r1.heading)
                ny = r1.y + (dist / 20) * math.sin(r1.heading)
                if sc.collides(r1.scene, nx, ny, 0.25, []):
                    r1.bumped = True
                    break
                r1.x, r1.y = nx, ny
    edge2 = min(sc.solid_dist(s, r1.x, r1.y) for s in scene.solids if s.name == "desk 2")
    assert reached_west is True and r1.bumped is False and edge2 < 1.0


def test_mid_step_depth_reflex_stops_on_unexpected_object(tmp_path):
    import time
    from r1ai.planner import check_unexpected_obstacle, fused_obstacles_from_session
    from r1ai.recon.geometry import pack_points

    # 1. Write a synthetic live/fused.bin with an unexpected obstacle column at (0.55, 0.0, z=0.3..0.6 m)
    live_dir = tmp_path / "live"
    live_dir.mkdir(parents=True)
    pts = np.array([[0.55, 0.0, 0.30], [0.55, 0.0, 0.45], [0.55, 0.0, 0.60]], dtype=np.float32)
    cols = np.zeros((3, 3), dtype=np.uint8)
    (live_dir / "fused.bin").write_bytes(pack_points(pts, cols))

    occ = fused_obstacles_from_session(tmp_path)
    assert len(occ) == 1
    reason = check_unexpected_obstacle(0.0, 0.0, 0.0, occ_cells=occ, goal_xy=(3.0, 0.0))
    assert reason is not None and "unexpected depth obstacle" in reason

    # 2. Verify PilotRunner._reflex aborts a 1.5 s walk command mid-stride in ~100 ms when an obstacle appears
    stops_called = []
    moves_sent = []
    looks = [
        {"action": "forward", "goal_bearing": "ahead", "goal_distance_m": 3.0, "path_ahead_clear_m": 4.0},
        {"action": "done", "goal_reached": True},
    ]
    runner = PilotRunner(
        lambda g, h: {"analysis": looks.pop(0)},
        lambda m: moves_sent.append(m) or 1.5,
        lambda: stops_called.append(True),
        lambda: True,
        settle_s=0.0,
        reflex=lambda: check_unexpected_obstacle(0.0, 0.0, 0.0, occ_cells=occ, goal_xy=(3.0, 0.0)),
    )
    t0 = time.monotonic()
    runner.start("the far wall", max_steps=3, max_forward_m=5.0)
    while runner.status()["running"] and time.monotonic() - t0 < 3.0:
        time.sleep(0.02)
    elapsed = time.monotonic() - t0
    st = runner.status()
    assert elapsed < 0.6  # aborted mid-stride in ~0.1 s instead of sleeping 3 x 1.5 s = 4.5 s!
    assert len(stops_called) == 1
    assert len(moves_sent) == 1  # aborted after the first chunk instead of sending all 3 chunks
    assert any("unexpected depth obstacle" in (e.get("decision") or "") for e in st["log"])



