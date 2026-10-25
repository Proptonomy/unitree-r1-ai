"""The robot's own routines (dances, kung fu): only from standing still, only with --allow-performances, STOP ends them."""

import pytest
from fastapi.testclient import TestClient

from r1ai.bridge.app import create_app
from r1ai.performances import PERFORMANCES
from r1ai.safety import Limits
from test_sim_r1air import run, sim


def test_ids_match_the_wifi_library():
    consts = pytest.importorskip("unitree_webrtc_connect.constants")
    for name, p in PERFORMANCES.items():
        assert consts.R1_FSM[p.fsm] == p.fsm_id, name


def test_sim_plays_a_routine_from_stance_only_and_ends_standing():
    s, c = sim()
    assert s.perform("dance1") == 1001  # walking, not standing still
    s.set_mode("stance")
    assert s.perform("dance1") == 0
    run(s, c, 1.0)
    st = s.state()
    assert (st["mode"], st["performing"], st["fsm_id"]) == ("performing", "dance1", 601)
    assert s.perform("kungfu") == 1001  # one at a time
    run(s, c, PERFORMANCES["dance1"].sim_s)
    st = s.state()
    assert (st["mode"], st["performing"]) == ("stance", None)
    assert s.perform("kungfu") == 0
    s.stop()
    run(s, c, 1.0)
    assert (s.state()["mode"], s.state()["performing"]) == ("stance", None)


def test_bridge_gates_routines():
    s, c = sim()
    run(s, c, 1.0)
    off = TestClient(create_app(s, None, Limits(), start_threads=False, analyzer=False))
    assert off.get("/api/performances").json()["allowed"] is False
    assert off.post("/api/perform", json={"name": "dance1"}).status_code == 403

    api = TestClient(create_app(s, None, Limits(), start_threads=False, analyzer=False, allow_performances=True))
    listed = api.get("/api/performances").json()
    assert listed["allowed"] and [r["name"] for r in listed["routines"]] == list(PERFORMANCES)
    assert api.post("/api/perform", json={"name": "backflip"}).status_code == 400
    r = api.post("/api/perform", json={"name": "dance1"})
    assert r.status_code == 409 and "stance" in r.json()["detail"]  # still in locomotion

    s.set_mode("stance")
    run(s, c, 1.0)
    s.soc = 20.0
    run(s, c, 1.0)
    r = api.post("/api/perform", json={"name": "dance1"})
    assert r.status_code == 409 and "battery" in r.json()["detail"]
    s.soc = 90.0
    run(s, c, 1.0)
    assert api.post("/api/perform", json={"name": "dance1"}).json()["started"] == "dance1"
    run(s, c, 1.0)
    assert api.get("/api/performances").json()["performing"] == "dance1"
    r = api.post("/api/move", json={"forward_m": 0.3})
    assert r.status_code == 409 and "routine" in r.json()["detail"]  # no walking into a dance
    assert api.post("/api/stop").status_code == 200
    run(s, c, 1.0)
    assert api.get("/api/performances").json()["performing"] is None
