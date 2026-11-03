from fastapi.testclient import TestClient

from r1ai.backends.sim import make_sim
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.safety import Limits


def test_scene_list_and_switch():
    be = make_sim("r1air", battery_pct=10.0, scene="lobby")
    c = TestClient(create_app(be, SimCamera(be), Limits(), analyzer=False))
    r = c.get("/api/sim/scenes").json()
    names = [s["name"] for s in r["scenes"]]
    assert {"lobby", "plaza", "venue", "framdrift_3etg"} <= set(names) and r["current"] == "lobby" and r["sim"] is True
    c.post("/api/memory/record", json={"on": True})
    r = c.post("/api/sim/scene", json={"name": "framdrift_3etg"}).json()
    assert r["switched"] and r["title"] == "Framdrift 3. etasje"
    assert c.get("/api/sim/scenes").json()["current"] == "framdrift_3etg"
    assert c.app.state.backend is not be and c.app.state.backend.scene.name == "Framdrift 3. etasje"  # a fresh sim
    mem = c.get("/api/memory").json()
    assert mem["recording"] is False and mem["pose"] == {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}  # the old map is gone
    assert c.get("/api/sim/world").status_code == 200
    assert c.post("/api/sim/scene", json={"name": "nowhere"}).status_code == 404
    assert c.post("/api/sim/scene", json={"name": "../scenes/lobby"}).status_code == 404


def test_make_sim_takes_a_loaded_scene():
    """The bridge keeps the loaded Scene and passes it back when it swaps webrtc -> sim (that was a TypeError: a 500)."""
    from r1ai.backends.sim import make_sim
    from r1ai.simworld.scene import load

    sc = load(None)
    be = make_sim("r1air", scene=sc)
    assert be.scene is sc
