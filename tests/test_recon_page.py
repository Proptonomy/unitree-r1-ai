import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from r1ai.backends.sim import CAMERA_HEIGHT, CAMERA_PITCH, SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.recon import routes as recon_routes
from r1ai.recon.geometry import (
    CAM_HEIGHT_M, Rectifier, backproject, body_from_camera, camera_to_map, floor_depth, make_pinhole, pack_points,
    r1_fisheye, read_ply, rectify_maps, sim_pinhole, transform, unpack_points, voxel_downsample, write_ply,
)
from r1ai.recon.session import list_sessions, open_session
from r1ai.safety import Limits
from recon_data import make_session


# -- camera models ---------------------------------------------------------------------------------------------------
def test_fisheye_model_constants():
    m = r1_fisheye(1280, 720)
    assert m.f == pytest.approx(640 / math.radians(73))
    # a ray 73 degrees right of the optical axis lands on the right edge, the axis on the centre
    u, v, ok = m.project(np.array([[math.sin(math.radians(73)), 0, math.cos(math.radians(73))], [0, 0, 1.0]]))
    assert u[0] == pytest.approx(1280, abs=1e-6) and u[1] == 640 and v[1] == 360
    assert m.scaled(800, 450).f == pytest.approx(m.f * 800 / 1280)


def test_rectified_view_samples_the_fisheye_where_a_3d_point_lands():
    src = r1_fisheye(800, 450)
    pin = make_pinhole(518, 336, 110, src)
    assert pin.pitch_deg == src.pitch_deg and pin.height_m == src.height_m  # the rectified view keeps the source's pitch
    u, v, ok = rectify_maps(src, pin)
    # same pitch: a point seen by the pinhole at pixel (100, 250) must be at that fisheye pixel too
    d = np.array([(100.5 - pin.cx) / pin.f, (250.5 - pin.cy) / pin.f, 1.0])
    su, sv, sok = src.project(d[None])
    assert ok[250, 100] and u[250, 100] == pytest.approx(su[0]) and v[250, 100] == pytest.approx(sv[0])
    assert u[168, 259] == pytest.approx(400, abs=1) and v[168, 259] == pytest.approx(225, abs=1)


def test_sim_camera_rectifies_into_the_pitched_view():
    """The simulator's level, shifted pinhole and our pitched virtual camera see a floor point at the same place."""
    w, h = 640, 400
    sim = sim_pinhole(w, h)
    pin = make_pinhole(518, 336, 110)
    u, v, ok = rectify_maps(sim, pin)
    # floor point 2 m ahead, 0.5 m left of the camera: the sim renderer's own formula
    f = (w / 2) / math.tan(math.radians(50))
    horizon = h / 2 - f * math.tan(CAMERA_PITCH)
    su, sv = w / 2 - f * 0.5 / 2.0, horizon + f * CAMERA_HEIGHT / 2.0
    # where the pitched virtual camera sees it
    p_body = np.array([2.0, 0.5, -CAMERA_HEIGHT])
    pc = body_from_camera(pin.pitch_deg).T @ p_body
    pu, pv = pin.cx + pin.f * pc[0] / pc[2], pin.cy + pin.f * pc[1] / pc[2]
    iu, iv = int(pu), int(pv)
    assert ok[iv, iu]
    assert u[iv, iu] == pytest.approx(su, abs=2) and v[iv, iu] == pytest.approx(sv, abs=2)


def test_floor_pixels_back_project_onto_the_floor():
    pin = make_pinhole(320, 200, 110)
    fd = floor_depth(pin)
    assert np.isinf(fd[0, 160])  # the top row looks above the horizon at 20 degrees pitch... or far: no floor
    pts = backproject(np.where(np.isfinite(fd), fd, 0), pin)
    T = camera_to_map(1.0, 2.0, 0.7)
    world = transform(T, pts[np.isfinite(fd)])
    assert np.allclose(world[:, 2], 0.0, atol=1e-9)
    assert T[2, 3] == CAM_HEIGHT_M


def test_rectifier_output_and_mask():
    img = np.full((450, 800, 3), 200, np.uint8)
    out, ok = Rectifier(r1_fisheye(800, 450), 518, 336)(img)
    assert out.shape == (336, 518, 3) and ok[168, 259] and out[168, 259].tolist() == [200, 200, 200]
    assert not ok.all()  # the fisheye's 450 px height doesn't cover the pinhole's corners
    assert (out[~ok] == 0).all()


# -- point formats ----------------------------------------------------------------------------------------------------
def test_pack_points_chunks_concatenate_with_alignment():
    a = (np.arange(15, dtype=np.float32).reshape(5, 3), np.arange(15, dtype=np.uint8).reshape(5, 3))
    b = (np.ones((2, 3), np.float32), np.full((2, 3), 7, np.uint8))
    data = pack_points(*a) + pack_points(*b) + pack_points(np.zeros((0, 3)), np.zeros((0, 3)))
    assert len(pack_points(*a)) % 4 == 0
    p, c = unpack_points(data)
    assert p.shape == (7, 3) and np.array_equal(p[:5], a[0]) and np.array_equal(c[5:], b[1])


def test_ply_round_trip_and_voxels(tmp_path):
    pts = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [1.0, 1.0, 1.0], [-0.04, 0.0, 0.0]], np.float32)
    cols = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], np.uint8)
    write_ply(tmp_path / "a.ply", pts, cols)
    p, c = read_ply(tmp_path / "a.ply")
    assert np.array_equal(p, pts) and np.array_equal(c, cols)
    p2, _ = voxel_downsample(pts, cols, 0.05)
    assert len(p2) == 3  # the first two share a 5 cm voxel


def test_session_reading_and_camera_choice(tmp_path):
    s = make_session(tmp_path)
    kfs = s.keyframes()
    assert [k["i"] for k in kfs] == [1, 2, 3, 4] and kfs[1]["x"] == 0.3
    assert s.camera().kind == "equidistant" and s.camera().width == 800
    assert s.landmarks()[0]["label"] == "door"
    sim = make_session(tmp_path, "simrun", n=2, size=(1280, 800), backend=None)
    assert sim.camera().kind == "pinhole" and sim.camera().cy < 400  # 16:10 without session.json: the simulator
    r1air = make_session(tmp_path, "r1airsim", n=2, size=(1280, 720), backend="sim")
    (r1air.path / "session.json").write_text(json.dumps({"backend": "sim", "profile": "r1air"}))
    assert r1air.camera().kind == "equidistant"  # the r1air simulator renders the robot's fisheye
    ideal = make_session(tmp_path, "idealsim", n=2, size=(1280, 800), backend="sim")
    assert ideal.camera().kind == "pinhole"
    names = [x["name"] for x in list_sessions(tmp_path) if x["name"] in ("20261024-120000", "simrun")]
    assert set(names) == {"20261024-120000", "simrun"}
    for bad in ("..", "../x", "a/b", ""):
        with pytest.raises((ValueError, FileNotFoundError)):
            open_session(tmp_path, bad)
    with pytest.raises(ValueError):
        s.frame_path("../poses.jsonl")


# -- endpoints ------------------------------------------------------------------------------------------------------
class FakeMemory:
    def __init__(self, root, session=None, recording=False):
        self.root, self.session, self.recording = root, session, recording

    def snapshot(self, n=10):
        return {"session": str(self.session) if self.session else None, "recording": self.recording}


class FakeProc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = -15


@pytest.fixture
def recon_client(tmp_path):
    s = make_session(tmp_path)
    launched = []

    def launcher(cmd, log):
        launched.append((cmd, log))
        return FakeProc()

    app = FastAPI()
    procs = recon_routes.ReconProcesses(launcher, live_check=lambda: None, run_check=lambda: None)
    recon_routes.mount_recon(app, FakeMemory(tmp_path, s.path, True), lambda: None, procs)
    return TestClient(app), s, launched


def test_session_endpoints(recon_client):
    c, s, _ = recon_client
    r = c.get("/api/recon/sessions").json()
    assert r["current"] == s.name and r["sessions"][0]["frames"] == 4
    info = c.get("/api/recon/session").json()  # no name: the session being recorded
    assert info["name"] == s.name and len(info["keyframes"]) == 4 and info["camera"]["kind"] == "equidistant"
    assert np.allclose(info["keyframes"][1]["c2w"], camera_to_map(0.3, 0, 0), atol=1e-5)
    assert info["recon"] is None and info["live"] is None and info["landmarks"][0]["label"] == "door"
    assert c.get("/api/recon/frame", params={"name": s.name, "file": "frames/000002.jpg"}).content[:2] == b"\xff\xd8"
    assert c.get("/api/recon/frame", params={"name": s.name, "file": "../poses.jsonl"}).status_code == 400
    assert c.get("/api/recon/frame", params={"name": "..", "file": "frames/000001.jpg"}).status_code == 400
    assert c.get("/api/recon/points.ply", params={"name": s.name}).status_code == 404
    assert c.get("/map3d").status_code == 200


def test_live_depth_maps_are_served_per_keyframe(recon_client):
    c, s, _ = recon_client
    assert c.get("/api/recon/live/depth", params={"name": s.name, "i": 2}).status_code == 404
    assert c.get("/api/recon/session").json()["keyframes"][1]["depth"] is False
    (s.path / "live" / "depth").mkdir(parents=True)
    Image.new("RGB", (518, 336)).save(s.path / "live" / "depth" / "000002.png")
    r = c.get("/api/recon/live/depth", params={"name": s.name, "i": 2})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert [k["depth"] for k in c.get("/api/recon/session").json()["keyframes"]] == [False, True, False, False]
    assert c.get("/api/recon/live/depth", params={"name": s.name, "i": "../x"}).status_code == 422


def test_live_fused_map_is_served_once_per_version(recon_client):
    c, s, _ = recon_client
    assert c.get("/api/recon/live/fused", params={"name": s.name}).status_code == 404
    (s.path / "live").mkdir(parents=True, exist_ok=True)
    (s.path / "live" / "fused.bin").write_bytes(pack_points(np.array([[1, 2, 0.5]], np.float32), np.full((1, 3), 9, np.uint8)))
    r = c.get("/api/recon/live/fused", params={"name": s.name})
    v = r.headers["X-Fused-Version"]
    p, col = unpack_points(r.content)
    assert r.status_code == 200 and p.tolist() == [[1.0, 2.0, 0.5]] and col.tolist() == [[9, 9, 9]]
    r = c.get("/api/recon/live/fused", params={"name": s.name, "have": v})
    assert r.status_code == 204 and r.content == b""


def test_live_points_stream_in_order(recon_client):
    c, s, _ = recon_client
    (s.path / "live" / "chunks").mkdir(parents=True)
    for i in (1, 2, 3):
        (s.path / "live" / "chunks" / ("%06d.bin" % i)).write_bytes(pack_points(np.array([[i, 0, 0]], np.float32), np.zeros((1, 3), np.uint8)))
    r = c.get("/api/recon/live/points", params={"name": s.name, "since": 1})
    p, _ = unpack_points(r.content)
    assert r.headers["X-Last-Chunk"] == "3" and p[:, 0].tolist() == [2.0, 3.0]
    r = c.get("/api/recon/live/points", params={"name": s.name, "since": 3})
    assert r.content == b"" and r.headers["X-Last-Chunk"] == "3"


def test_live_worker_and_pod_run_are_separate_processes(recon_client, monkeypatch):
    c, s, launched = recon_client
    r = c.post("/api/recon/live", json={"on": True}).json()
    assert r["started"] and launched[0][0][1:3] == ["-m", "r1ai.recon.live"] and "--follow" in launched[0][0]
    assert c.post("/api/recon/live", json={"on": True}).json()["started"] is False  # one worker per session
    assert c.get("/api/recon/session").json()["live_active"] is True
    assert c.post("/api/recon/live", json={"on": False}).json()["stopped"] is True
    assert c.post("/api/recon/live", json={"on": True, "model": "large"}).status_code == 400
    monkeypatch.setattr(recon_routes, "moge_missing", lambda: recon_routes.MOGE_INSTALL)
    r = c.post("/api/recon/live", json={"on": True, "model": "moge"})
    assert r.status_code == 501 and "uv pip install --no-deps" in r.json()["detail"]

    monkeypatch.delenv("R1AI_ALLOW_RUNPOD", raising=False)
    assert c.post("/api/recon/run", json={"name": s.name}).status_code == 403  # costs money: opt-in only
    assert len(launched) == 1
    monkeypatch.setenv("R1AI_ALLOW_RUNPOD", "1")
    r = c.post("/api/recon/run", json={"name": s.name}).json()
    assert r["started"] and launched[-1][0][1].endswith("scripts/recon_session.py") and launched[-1][0][2] == str(s.path)
    assert c.get("/api/recon/run", params={"name": s.name}).json()["run_active"] is True


def test_live_and_run_refuse_when_not_installed(tmp_path, monkeypatch):
    s = make_session(tmp_path)
    app = FastAPI()
    procs = recon_routes.ReconProcesses(lambda cmd, log: FakeProc(), live_check=lambda: "live 3D needs torch: uv sync --extra depth",
                                        run_check=lambda: "this version has no MapAnything runner")
    recon_routes.mount_recon(app, FakeMemory(tmp_path, s.path, True), lambda: None, procs)
    c = TestClient(app)
    r = c.post("/api/recon/live", json={"on": True})
    assert r.status_code == 501 and "uv sync --extra depth" in r.json()["detail"]
    monkeypatch.setenv("R1AI_ALLOW_RUNPOD", "1")
    assert c.post("/api/recon/run", json={"name": s.name}).status_code == 501
    assert procs.live == {} and procs.runs == {}


def test_bridge_serves_the_3d_page_and_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("R1AI_SESSIONS_DIR", str(tmp_path))
    sim = SimRobot()
    try:
        c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False))
        page = c.get("/map3d")
        assert page.status_code == 200 and "three.module" in page.text and "importmap" in page.text
        rec = c.post("/api/memory/record", json={"on": True}).json()
        info = json.loads((Path(rec["session"]) / "session.json").read_text())
        assert info["backend"] == "sim"
        assert c.get("/api/recon/sessions").json()["current"] == Path(rec["session"]).name
    finally:
        sim.close()


def test_recon_endpoints_need_the_token(tmp_path, monkeypatch):
    monkeypatch.setenv("R1AI_SESSIONS_DIR", str(tmp_path))
    s = make_session(tmp_path)
    sim = SimRobot()
    try:
        c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False, token="sekret"))
        frame = {"name": s.name, "file": "frames/000001.jpg"}
        assert c.get("/api/recon/sessions").status_code == 401
        assert c.get("/api/recon/frame", params=frame).status_code == 401
        assert c.post("/api/recon/live", json={"on": True, "name": s.name}).status_code == 401
        assert c.get("/api/recon/sessions", headers={"X-R1-Token": "sekret"}).status_code == 200
        assert c.get("/api/recon/frame", params=dict(frame, token="sekret")).status_code == 200
        assert c.get("/map3d").status_code == 200  # the page itself is public, like the viewer; its data is not
    finally:
        sim.close()


def test_floor_rings_land_where_the_floor_is_1_and_2_m_ahead():
    from r1ai.recon.geometry import CAM_HEIGHT_M, CAM_PITCH_DEG, floor_ring, r1_fisheye, sim_pinhole
    m = r1_fisheye()
    for r in (1.0, 2.0):
        pts = [p for run in floor_ring(m, r) for p in run]
        ahead = min(pts, key=lambda p: abs(p[0] - 0.5))
        below_axis = math.atan2(m.height_m, r) - math.radians(m.pitch_deg)  # equidistant: r_px = f * angle
        assert ahead[0] == pytest.approx(0.5, abs=0.005)
        assert ahead[1] == pytest.approx(0.5 + m.f * below_axis / m.height, abs=0.002)
        assert all(0 <= u <= 1 and 0 <= v <= 1 for u, v in pts)
    one = [p for run in floor_ring(m, 1.0) for p in run]
    two = [p for run in floor_ring(m, 2.0) for p in run]
    assert min(v for _, v in one) > min(v for _, v in two)  # the nearer ring sits lower in the picture
    assert floor_ring(sim_pinhole(), 2.0)  # the old pinhole simulator gets rings too


def test_floor_rings_endpoint(tmp_path):
    sim = SimRobot()
    c = TestClient(create_app(sim, None, Limits()))
    assert c.get("/api/camera/floor_rings").status_code == 404  # no camera
    from r1ai.camera import SimCamera
    c = TestClient(create_app(sim, SimCamera(sim, 320, 200), Limits()))
    r = c.get("/api/camera/floor_rings", params={"radii": "1,2"}).json()
    assert [x["radius_m"] for x in r["rings"]] == [1.0, 2.0] and all(x["runs"] for x in r["rings"])
    assert c.get("/api/camera/floor_rings", params={"radii": "nan"}).status_code == 400
    assert c.get("/api/camera/floor_rings", params={"radii": "abc"}).status_code == 400


def test_live_auto_model_prefers_yolo_then_moge(recon_client, monkeypatch):
    c, s, launched = recon_client
    model = lambda: launched[-1][0][launched[-1][0].index("--model") + 1]  # noqa: E731
    monkeypatch.setattr(recon_routes, "yolo_missing", lambda: None)
    monkeypatch.setattr(recon_routes, "moge_missing", lambda: None)
    assert c.post("/api/recon/live", json={"on": True}).json()["started"]
    assert model() == "yolo"  # YOLO26n-depth: the fastest, close on obstacle distance
    c.post("/api/recon/live", json={"on": False})
    assert c.post("/api/recon/live", json={"on": True, "model": "hybrid"}).json()["started"]
    assert model() == "hybrid"  # on request: YOLO26n every keyframe, MoGe-2 for the floor plan
    c.post("/api/recon/live", json={"on": False})
    monkeypatch.setattr(recon_routes, "moge_missing", lambda: recon_routes.MOGE_INSTALL)
    r = c.post("/api/recon/live", json={"on": True, "model": "hybrid"})
    assert r.status_code == 501 and "MoGe" in r.json()["detail"]  # the hybrid needs both
    monkeypatch.setattr(recon_routes, "moge_missing", lambda: None)
    monkeypatch.setattr(recon_routes, "yolo_missing", lambda: "no ultralytics")
    assert c.post("/api/recon/live", json={"on": True, "model": "auto"}).json()["started"]
    assert model() == "moge"
    c.post("/api/recon/live", json={"on": False})
    monkeypatch.setattr(recon_routes, "moge_missing", lambda: recon_routes.MOGE_INSTALL)
    assert c.post("/api/recon/live", json={"on": True, "model": "auto"}).json()["started"]
    assert model() == "metric"  # falls back instead of failing
    c.post("/api/recon/live", json={"on": False})
    r = c.post("/api/recon/live", json={"on": True, "model": "yolo"})
    assert r.status_code == 501 and "no ultralytics" in r.json()["detail"]


def test_bridge_builds_3d_by_default_and_after_a_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("R1AI_SESSIONS_DIR", str(tmp_path))
    monkeypatch.setattr(recon_routes, "yolo_missing", lambda: None)
    monkeypatch.setattr(recon_routes, "moge_missing", lambda: None)
    sim = SimRobot()
    launched = []
    try:
        app = create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False, build_3d=True)
        app.state.recon.launch = lambda cmd, log: launched.append(cmd) or FakeProc()
        app.state.recon.live_check = lambda: None
        with TestClient(app) as c:  # the lifespan starts it
            snap = c.get("/api/memory").json()
            assert snap["recording"] and snap["session"]
            assert len(launched) == 1 and launched[0][launched[0].index("--model") + 1] == "yolo"
            assert launched[0][launched[0].index("--idle-exit") + 1] == "0"  # waits out standstills
            assert Path(snap["session"]).name in launched[0][3]
            c.post("/api/memory/reset")
            assert c.get("/api/memory").json()["recording"] and len(launched) == 2
    finally:
        sim.close()


def test_bridge_does_not_build_3d_without_the_depth_extra(tmp_path, monkeypatch):
    monkeypatch.setenv("R1AI_SESSIONS_DIR", str(tmp_path))
    sim = SimRobot()
    try:
        app = create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False, build_3d=True)
        app.state.recon.launch = lambda cmd, log: pytest.fail("no worker without torch")
        app.state.recon.live_check = lambda: "live 3D needs torch: uv sync --extra depth"
        with TestClient(app) as c:
            assert not c.get("/api/memory").json()["recording"]  # no frames nobody turns into 3D
    finally:
        sim.close()


def test_auto_landmarks_take_their_distance_from_the_depth_map(tmp_path, monkeypatch):
    from r1ai.recon.geometry import pack_points

    monkeypatch.setenv("R1AI_SESSIONS_DIR", str(tmp_path))
    sim = SimRobot()
    try:
        app = create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False)
        c = TestClient(app)
        rec = c.post("/api/memory/record", json={"on": True}).json()
        live = Path(rec["session"]) / "live"
        live.mkdir(parents=True, exist_ok=True)
        # a desk 3 m ahead of the robot (at the origin, facing +x), 0.75 m up
        desk = np.array([[3.0, y, 0.75] for y in np.linspace(-0.2, 0.2, 12)], dtype=np.float32)
        (live / "fused.bin").write_bytes(pack_points(desk, np.full((len(desk), 3), 200, np.uint8)))
        lm = c.post("/api/memory/landmark", json={"label": "tv", "bearing_deg": 0, "distance_m": 11.0, "snap": True}).json()
        assert abs(lm["x"] - 3.0) < 0.1
        far = c.post("/api/memory/landmark", json={"label": "chair", "bearing_deg": 90, "distance_m": 2.0, "snap": True}).json()
        assert abs(far["y"] - 2.0) < 0.1  # nothing mapped that way: the viewer's estimate stands
    finally:
        sim.close()


def test_real_camera_calibration_matches_the_wall_measurements():
    """2026-11-03, robot standing, flat wall at tape distances: the floor-wall line's row on the centre column
    (1280 x 720 frames) and the IMU body pitch. The real camera model must put those rows at those distances."""
    from r1ai.recon.geometry import R1_CAM_HEIGHT_M, R1_CAM_PITCH_DEG, r1_fisheye
    m = r1_fisheye(1280, 720)
    assert (m.height_m, m.pitch_deg) == (R1_CAM_HEIGHT_M, R1_CAM_PITCH_DEG)
    for row, dist, body_pitch in ((571, 0.96, 0.137), (532, 1.50, 0.002), (473, 2.00, -0.021)):
        below = math.radians(m.pitch_deg) + body_pitch + (row - m.cy) / m.f
        assert m.height_m / math.tan(below) == pytest.approx(dist, rel=0.02)
    sim = r1_fisheye(1280, 720, sim=True)
    assert (sim.height_m, sim.pitch_deg) == (1.05, 20.0)  # the r1air simulator renders at these (simworld/render.py)
