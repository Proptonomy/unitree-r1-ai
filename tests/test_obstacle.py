import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.obstacle import (
    N_BINS,
     MAX_SCAN_M,
    ObstacleScanner,
    OccupancyGrid,
    PolarScan,
    azimuth_centers,
    build_polar_scan,
    inflate_ranges,
    plan_avoidance,
    robust_floor_scale,
)
from r1ai.pilot import decide
from r1ai.recon.geometry import floor_depth, make_pinhole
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
