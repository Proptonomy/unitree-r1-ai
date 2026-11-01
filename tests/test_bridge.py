import math
import time

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits


@pytest.fixture
def sim():
    s = SimRobot()
    yield s
    s.close()


def client(sim, **kw):
    return TestClient(create_app(sim, SimCamera(sim, 320, 200), Limits(), **kw))


def test_state_and_frame(sim):
    c = client(sim)
    s = c.get("/api/state").json()
    assert s["robot"]["backend"] == "sim" and s["robot"]["mode"] == "locomotion"
    assert set(s["keypoints"]) >= {"left_hand", "right_hand", "head"}
    r = c.get("/api/frame.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    assert c.get("/api/state").status_code == 200


def test_walk_is_clamped_and_moves(sim):
    c = client(sim)
    r = c.post("/api/walk", json={"vx": 5, "vy": 0, "wz": 0, "duration": 0.5}).json()
    assert r["vx"] == Limits().max_vx and r["clipped"]
    time.sleep(0.7)
    pose = c.get("/api/state").json()["robot"]["pose"]
    assert pose["x"] == pytest.approx(-2.5 + 0.15, abs=0.04)


def test_move_plans_relative_motion(sim):
    c = client(sim)
    r = c.post("/api/move", json={"turn_deg": 30}).json()
    assert r["planned"]["turn_deg"] == pytest.approx(30, abs=0.5)
    time.sleep(r["duration"] + 0.2)
    assert c.get("/api/state").json()["robot"]["pose"]["heading_deg"] == pytest.approx(30, abs=3)
    r = c.post("/api/move", json={"forward_m": 10}).json()
    assert r["shortened"] and r["duration"] == Limits().max_duration
    c.post("/api/stop")


def test_bump_into_wall(sim):
    sim.x = 3.6
    c = client(sim)
    c.post("/api/walk", json={"vx": 0.3, "duration": 1.0})
    time.sleep(1.1)
    robot = c.get("/api/state").json()["robot"]
    assert robot["bumped"] and robot["pose"]["x"] < 3.76


def test_modes_locked_by_default(sim):
    assert client(sim).post("/api/mode", json={"name": "damp"}).status_code == 403
    c = client(sim, allow_modes=True)
    assert c.post("/api/mode", json={"name": "zero_torque"}).status_code == 400
    assert c.post("/api/mode", json={"name": "damp"}).status_code == 200
    # outside locomotion the walk is refused, like on the robot
    assert c.post("/api/walk", json={"vx": 0.1}).status_code == 409


def test_token(sim):
    c = client(sim, token="s3cret")
    assert c.get("/api/state").status_code == 401
    assert c.get("/api/state", headers={"X-R1-Token": "s3cret"}).status_code == 200
    assert c.get("/api/frame.jpg?token=s3cret").status_code == 200


def test_tipped_robot_refuses_to_walk(sim, monkeypatch):
    orig = sim.state
    monkeypatch.setattr(sim, "state", lambda: dict(orig(), rpy=[1.2, 0.0, 0.0]))
    c = client(sim)
    assert c.post("/api/walk", json={"vx": 0.1}).status_code == 409


def test_arms_stream_then_release(sim):
    c = client(sim)
    r = c.post("/api/arms", json={"targets": {"left_shoulder_roll": 1.4}, "hold_s": 5})
    assert r.status_code == 200
    assert c.post("/api/arms", json={"targets": {"left_knee": 1.0}}).status_code == 400
    time.sleep(1.5)
    q = c.get("/api/state").json()["robot"]["joints"]
    assert q["left_shoulder_roll"] == pytest.approx(1.4, abs=0.1)
    # gestures are blocked while we hold the arms
    assert c.post("/api/gesture", json={"name": "wave"}).status_code == 409
    c.post("/api/arms/release")
    time.sleep(1.3)
    assert not c.get("/api/state").json()["arms"]["active"]


def test_head_turn_changes_view(sim):
    c = client(sim)
    before = c.get("/api/frame.jpg").content
    r = c.post("/api/head", json={"yaw_deg": 40, "pitch_deg": 0, "hold_s": 3}).json()
    assert r["applied"]["head_yaw"] == pytest.approx(40, abs=0.1)
    time.sleep(1.5)
    q = c.get("/api/state").json()["robot"]["joints"]
    assert q["head_yaw"] == pytest.approx(math.radians(40), abs=0.05)
    assert c.get("/api/frame.jpg").content != before


# --- regressions from the independent review -----------------------------------

def test_nan_and_inf_are_rejected(sim):
    c = client(sim)

    def raw(path, body):  # JSON with NaN/Infinity literals, which Python's json (and so the bridge) accepts
        return c.post(path, content=body, headers={"content-type": "application/json"}).status_code

    assert raw("/api/arms", '{"targets": {"left_elbow": NaN}}') == 400
    assert raw("/api/arms", '{"targets": {"left_elbow": 1.0}, "hold_s": NaN}') == 400
    assert raw("/api/head", '{"yaw_deg": NaN}') == 400
    assert raw("/api/walk", '{"vx": Infinity}') == 400
    assert raw("/api/move", '{"forward_m": NaN}') == 400
    assert not c.get("/api/state").json()["arms"]["active"]


def test_stop_wins_over_queued_walks(sim, monkeypatch):
    import threading

    log = []
    real_walk = sim.walk

    def slow_walk(*a):
        time.sleep(0.3)  # a slow robot RPC
        log.append(("walk", time.monotonic()))
        return real_walk(*a)

    real_stop = sim.stop

    def logged_stop():
        log.append(("stop", time.monotonic()))
        return real_stop()

    monkeypatch.setattr(sim, "walk", slow_walk)
    monkeypatch.setattr(sim, "stop", logged_stop)
    c = client(sim)
    threads = [threading.Thread(target=c.post, args=("/api/walk",), kwargs={"json": {"vx": 0.2, "duration": 0.4}}) for _ in range(6)]
    for t in threads:
        t.start()
        time.sleep(0.02)
    time.sleep(0.1)
    assert c.post("/api/stop").status_code == 200
    for t in threads:
        t.join()
    kinds = [k for k, _ in log]
    assert "stop" in kinds
    assert "walk" not in kinds[kinds.index("stop") + 1:], kinds  # nothing walked after the stop
    assert not sim.state()["moving"]


def test_no_fresh_state_no_motion(sim, monkeypatch):
    orig = sim.state
    monkeypatch.setattr(sim, "state", lambda: dict(orig(), connected=False))
    c = client(sim)
    assert c.post("/api/walk", json={"vx": 0.1}).status_code == 409
    assert c.post("/api/gesture", json={"name": "wave"}).status_code == 409


def test_failed_stop_is_an_error(sim, monkeypatch):
    monkeypatch.setattr(sim, "stop", lambda: 3104)
    r = client(sim).post("/api/stop")
    assert r.status_code == 502 and "3104" in r.json()["detail"]


def test_stop_also_drops_a_queued_gesture(sim, monkeypatch):
    import threading

    log = []
    real_walk = sim.walk

    def slow_walk(*a):
        time.sleep(0.3)
        log.append("walk")
        return real_walk(*a)

    monkeypatch.setattr(sim, "walk", slow_walk)
    monkeypatch.setattr(sim, "gesture", lambda name: log.append("gesture") or 0)
    c = client(sim)
    results = {}
    tw = threading.Thread(target=c.post, args=("/api/walk",), kwargs={"json": {"vx": 0.1, "duration": 0.3}})
    tg = threading.Thread(target=lambda: results.update(g=c.post("/api/gesture", json={"name": "wave"}).status_code))
    tw.start()
    time.sleep(0.05)
    tg.start()  # waits behind the slow walk
    time.sleep(0.05)
    c.post("/api/stop")
    tw.join()
    tg.join()
    assert "gesture" not in log and results["g"] == 409


def test_scene_analysis_endpoints(sim):
    class FakeAnalyzer:
        def __init__(self):
            self.modes = []

        def latest(self):
            return {"busy": False, "result": None, "error": None}

        def analyze(self, mode):
            self.modes.append(mode)
            return {"busy": False, "result": {"analysis": {"summary": "ok"}}, "error": None}

    fa = FakeAnalyzer()
    c = TestClient(create_app(sim, SimCamera(sim, 320, 200), Limits(), analyzer=fa))
    assert c.get("/api/analysis").status_code == 200
    assert c.post("/api/analyze").json()["result"]["analysis"]["summary"] == "ok"
    assert c.post("/api/analyze?mode=auto").status_code == 200
    assert c.post("/api/analyze?mode=bogus").status_code == 400
    assert fa.modes == ["manual", "auto"]
    # analysis never moves the robot
    assert not sim.state()["moving"]


def test_slow_gesture_never_delays_a_stop(sim, monkeypatch):
    import threading

    monkeypatch.setattr(sim, "gesture", lambda name: (time.sleep(1.5), 0)[1])
    c = client(sim)
    t = threading.Thread(target=c.post, args=("/api/gesture",), kwargs={"json": {"name": "wave"}})
    t.start()
    time.sleep(0.2)
    t0 = time.time()
    assert c.post("/api/stop").status_code == 200
    assert time.time() - t0 < 0.5
    t.join()


def test_unconfirmed_gesture_is_reported_as_such(sim, monkeypatch):
    monkeypatch.setattr(sim, "gesture", lambda name: -2)
    r = client(sim).post("/api/gesture", json={"name": "wave"})
    assert r.status_code == 200 and r.json()["confirmed"] is False


def test_vendor_serves_cached_files_only(sim, tmp_path):
    (tmp_path / "tasks-vision" / "wasm").mkdir(parents=True)
    (tmp_path / "tasks-vision" / "wasm" / "x.wasm").write_bytes(b"\0asm")
    (tmp_path / "tasks-vision" / "bundle.mjs").write_text("export {};")
    (tmp_path.parent / "secret.txt").write_text("no")
    c = TestClient(create_app(sim, SimCamera(sim, 320, 200), Limits(), token="t", web_cache=tmp_path))
    r = c.get("/vendor/tasks-vision/wasm/x.wasm")  # no token needed: the page can't attach one to wasm loads
    assert r.status_code == 200 and r.headers["content-type"] == "application/wasm" and r.content == b"\0asm"
    assert c.get("/vendor/tasks-vision/bundle.mjs").headers["content-type"].startswith("text/javascript")
    assert c.get("/vendor/tasks-vision/missing.js").status_code == 404
    assert c.head("/vendor/tasks-vision/wasm/x.wasm").status_code == 200 and c.head("/vendor/nope.wasm").status_code == 404
    assert c.get("/vendor/tasks-vision").status_code == 404  # a directory
    assert c.get("/vendor/../secret.txt").status_code == 404
    assert c.get("/vendor/%2e%2e/secret.txt").status_code == 404
    assert c.get("/vendor/tasks-vision/%2e%2e/%2e%2e/secret.txt").status_code == 404


def test_static_serves_viewer_scripts_only(sim):
    c = client(sim)
    r = c.get("/static/vision-overlay.js")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
    assert c.get("/static/vision-overlay.css").headers["content-type"].startswith("text/css")
    assert c.get("/static/index.html").status_code == 404
    assert c.get("/static/%2e%2e%2fapp.py").status_code == 404
    assert c.get("/static/nope.js").status_code == 404


def test_crop_box():
    import numpy as np

    from r1ai.camera import crop_box

    rgb = np.zeros((400, 800, 3), dtype=np.uint8)
    assert crop_box(rgb, 0.25, 0.25, 0.5, 0.5, pad=0).shape == (200, 400, 3)
    assert crop_box(rgb, 0.25, 0.25, 0.5, 0.5, pad=0.1).shape == (240, 480, 3)
    assert crop_box(rgb, 0.75, 0.75, 0.5, 0.5, pad=0).shape[:2] == (100, 200)  # clipped at the edges
    assert all(48 <= n <= 49 for n in crop_box(rgb, 0.5, 0.5, 0.001, 0.001).shape[:2])  # a click-sized box still gives context


def test_describe_crops_the_box(sim):
    class FakeAnalyzer:
        def __init__(self):
            self.calls = []

        def latest(self):
            return {"busy": False, "result": None, "error": None}

        def describe(self, jpeg, label):
            from PIL import Image
            import io

            self.calls.append((Image.open(io.BytesIO(jpeg)).size, label))
            if label == "boom":
                raise RuntimeError("busy: a description is already running")
            return {"description": {"name": "red pillar", "description": "a red pillar"}, "model": "fake"}

    fa = FakeAnalyzer()
    c = TestClient(create_app(sim, SimCamera(sim, 320, 200), Limits(), analyzer=fa))
    r = c.post("/api/describe", json={"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5, "label": " chair "})
    assert r.status_code == 200 and r.json()["description"]["name"] == "red pillar"
    assert fa.calls[-1] == ((208, 130), "chair")  # 160x100 box + 15% padding per side
    assert c.post("/api/describe", json={"x": 0.9, "y": 0.1, "w": 0.2, "h": 0.2}).status_code == 200  # clipped, fine
    for bad in ({"x": -0.1, "y": 0, "w": 0.2, "h": 0.2}, {"x": 0, "y": 0, "w": 0, "h": 0.2}, {"x": 1, "y": 0, "w": 0.1, "h": 0.1}):
        assert c.post("/api/describe", json=bad).status_code == 400
    assert c.post("/api/describe", content='{"x": NaN, "y": 0, "w": 0.1, "h": 0.1}', headers={"Content-Type": "application/json"}).status_code == 400
    assert c.post("/api/describe", json={"x": 0, "y": 0, "w": 0.1, "h": 0.1, "label": "boom"}).status_code == 409
    assert TestClient(create_app(sim, SimCamera(sim, 320, 200), Limits(), analyzer=False)).post(
        "/api/describe", json={"x": 0, "y": 0, "w": 0.1, "h": 0.1}).status_code == 404
    # describing never moves the robot
    assert not sim.state()["moving"]


def test_describe_never_passes_on_a_distance():
    from r1ai.vision import drop_distances

    text = "A man in a grey suit. He is standing approximately 1.5 metres away. He holds a phone."
    assert drop_distances(text) == "A man in a grey suit. He holds a phone."
    assert drop_distances("A chair, about 2-3 m from the robot.") == ""
    assert drop_distances("Around 5 feet away, a bin.") == ""
    assert drop_distances("A poster for Scale 2026 with 3 logos.") == "A poster for Scale 2026 with 3 logos."
    assert drop_distances("The person is a few metres away.") == ""


def test_serves_the_viewer(sim, tmp_path, monkeypatch):
    """/ is the viewer's build (web/dist, from npm run build) when there is one: the page and every file it loads.
    Without a build, / says how to start the Vite viewer."""
    import re
    import subprocess
    from pathlib import Path

    c = client(sim)
    monkeypatch.setenv("R1AI_VIEWER_DIR", str(tmp_path / "none"))
    r = c.get("/")
    assert r.status_code == 404 and "npm run dev" in r.text and "5190" in r.text
    web, dist = Path(__file__).resolve().parents[1] / "web", tmp_path / "dist"
    if not (web / "node_modules").exists():
        pytest.skip("the viewer's build tools aren't installed (npm install in web/)")
    subprocess.run(["npx", "vite", "build", "--outDir", str(dist), "--emptyOutDir"], cwd=web, check=True, capture_output=True)
    monkeypatch.setenv("R1AI_VIEWER_DIR", str(dist))
    r = c.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    refs = re.findall(r'(?:src|href)="(/assets/[^"]+)"', r.text)
    assert any(x.endswith(".js") for x in refs) and any(x.endswith(".css") for x in refs)
    for ref in refs:
        a = c.get(ref)
        assert a.status_code == 200, ref
        assert "immutable" in a.headers["cache-control"]
        if ref.endswith(".css"):  # the fonts the stylesheet points at are bundled too (no internet needed)
            for font in re.findall(r"url\((/assets/[^)]+\.woff2)\)", a.text):
                f = c.get(font)
                assert f.status_code == 200 and f.headers["content-type"] == "font/woff2", font
    # the old plain-HTML viewer and the /next preview path are gone
    assert c.get("/classic").status_code == 404 and c.get("/next").status_code == 404
    # the vision scripts it loads, and nothing outside the bundle
    assert c.get("/static/vision-overlay.js").status_code == 200
    assert c.get("/assets/../index.html").status_code == 404
    assert c.get("/assets/..%2F..%2Fapp.py").status_code == 404


def test_arms_follow_a_webcam_pose_while_walking(sim):
    """The viewer's live arms (POST /api/arms/pose): landmarks in, retargeted arms out, kept through walking and a
    zero walk (sticks centred), handed back by STOP."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from landmarks import human

    c = client(sim)
    lm, vis = human({"left": ((0, 1, 0), (0, 1, 0)), "right": ((0, -1, 0), (0, -1, 0))})  # T-pose
    body = {"world": lm.tolist(), "vis": vis.tolist()}
    for _ in range(8):
        r = c.post("/api/arms/pose", json=body)
        assert r.status_code == 200, r.text
        assert r.json()["applied"]["left_shoulder_roll"] > 1.2
        time.sleep(0.05)
    assert c.post("/api/walk", json={"vx": 0.3, "duration": 0.4}).status_code == 200
    for _ in range(25):  # keep streaming while it walks, as the viewer does
        c.post("/api/arms/pose", json=body)
        time.sleep(0.06)
    assert c.post("/api/walk", json={"vx": 0, "vy": 0, "wz": 0, "duration": 0.2}).status_code == 200  # sticks centred
    st = c.get("/api/state").json()
    assert st["arms"]["active"] and not st["arms"]["releasing"]
    assert st["robot"]["joints"]["left_shoulder_roll"] > 1.2  # held out sideways through the walk
    # bad input
    assert c.post("/api/arms/pose", json={"world": lm.tolist()[:10], "vis": vis.tolist()}).status_code == 400
    bad = lm.tolist()
    bad[11][0] = float("nan")
    assert c.post("/api/arms/pose", content='{"world": %s, "vis": %s}' % (str(bad).replace("nan", "NaN"), vis.tolist()),
                  headers={"Content-Type": "application/json"}).status_code in (400, 422)
    # STOP hands the arms back
    c.post("/api/stop")
    time.sleep(1.3)
    assert not c.get("/api/state").json()["arms"]["active"]
