import math
import time

import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.pilot import SCAN_DEG, PilotRunner, decide, decide_find
from r1ai.safety import Limits


def look(action, **kw):
    a = {"action": action, "goal_bearing": "ahead", "goal_distance_m": 3.0, "goal_reached": False,
         "nearest_person_m": None, "path_ahead_clear_m": 3.0, "turn_deg": 0}
    a.update(kw)
    return a


def test_rules():
    # forward: limited by step size, by what's ahead, and by the goal distance
    assert decide(look("forward", path_ahead_clear_m=2.0), 3.0, 1)[0] == {"forward_m": 0.4}
    assert decide(look("forward", goal_distance_m=1.0), 3.0, 1)[0] == {"forward_m": 0.3}
    # the step grows with the open space ahead, unless someone is within 3 m
    assert decide(look("forward"), 3.0, 1)[0] == {"forward_m": 0.8}
    assert decide(look("forward", path_ahead_clear_m=4.5), 3.0, 1)[0] == {"forward_m": 1.5}
    assert decide(look("forward", path_ahead_clear_m=4.5, nearest_person_m=2.5), 3.0, 1)[0] == {"forward_m": 0.4}
    assert decide(look("forward", path_ahead_clear_m=4.5, nearest_person_m=4.0), 3.0, 1)[0] == {"forward_m": 1.5}
    assert decide(look("forward", path_ahead_clear_m=4.5, goal_distance_m=2.0), 3.0, 1)[0] == {"forward_m": 1.3}
    assert decide(look("forward", path_ahead_clear_m=0.8), 3.0, 1)[0] is None  # not enough room
    # a person close: no walking, but turning away is fine
    move, why, _ = decide(look("forward", nearest_person_m=1.0), 3.0, 1)
    assert move is None and "person" in why
    assert decide(look("turn_left", turn_deg=200, nearest_person_m=1.0), 3.0, 1)[0] == {"turn_deg": 60.0}  # clamped
    assert decide(look("turn_right", turn_deg=3), 3.0, 1)[0] == {"turn_deg": -10.0}
    assert decide(look("scan"), 3.0, -1)[0] == {"turn_deg": -SCAN_DEG}
    # endings
    assert decide(look("done"), 3.0, 1)[2] is True
    assert decide(look("forward"), 0.0, 1)[2] is True  # budget used
    assert decide(look("forward", goal_distance_m=0.75), 3.0, 1)[2] is True  # already there


class ScriptedAnalyzer:
    def __init__(self, looks, delay=0.0):
        self.looks, self.delay, self.calls = list(looks), delay, []

    def latest(self):
        return {"busy": False, "result": None, "error": None}

    def analyze(self, mode):
        return self.latest()

    def pilot_step(self, goal, history):
        self.calls.append((goal, list(history)))
        time.sleep(self.delay)
        return {"analysis": self.looks.pop(0) if self.looks else look("wait"), "at": "now", "seconds": 0.0}


@pytest.fixture
def sim():
    s = SimRobot()
    yield s
    s.close()


def wait_done(c, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        st = c.get("/api/pilot").json()
        if not st["running"]:
            return st
        time.sleep(0.2)
    raise AssertionError("pilot did not finish")


def test_pilot_walks_to_goal_in_sim(sim, monkeypatch):
    import r1ai.pilot as p

    monkeypatch.setattr(p, "WAIT_S", 0.1)
    an = ScriptedAnalyzer([look("turn_left", turn_deg=30), look("forward"), look("forward"), look("done", goal_reached=True)])
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    x0 = sim.x
    assert c.post("/api/pilot", json={"goal": "the red pillar"}).status_code == 200
    st = wait_done(c)
    assert st["result"] == "goal reached" and st["step"] == 4
    assert sim.heading == pytest.approx(math.radians(30), abs=math.radians(4))
    assert math.hypot(sim.x - x0, sim.y) == pytest.approx(1.6, abs=0.15)  # two 0.8 m steps: 3 m looked clear
    assert [e["decision"] for e in st["log"]][-1] == "goal reached"
    assert an.calls[0][0] == "the red pillar" and an.calls[-1][1]  # the model sees what it did before


def test_stop_cancels_the_pilot(sim):
    an = ScriptedAnalyzer([look("forward")] * 20, delay=0.3)
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    c.post("/api/pilot", json={"goal": "the door", "max_steps": 20})
    time.sleep(0.8)
    assert c.post("/api/stop").status_code == 200
    st = wait_done(c, timeout=5)
    assert st["result"] == "stopped" and not sim.state()["moving"]


def test_a_far_step_is_sent_in_parts_and_stop_ends_it_between_them(sim):
    moves = []
    runner = PilotRunner(lambda g, h: {"analysis": look("forward", path_ahead_clear_m=5.0)}, lambda m: moves.append(m) or 0.2,
                         lambda: None, lambda: True)
    runner.settle_s = 0.0
    runner.start("the far wall", max_steps=1, max_forward_m=3.0)
    end = time.time() + 5
    while runner.status()["running"] and time.time() < end:
        time.sleep(0.02)
    assert moves == [{"forward_m": 0.5}] * 3
    moves.clear()
    runner = PilotRunner(lambda g, h: {"analysis": look("forward", path_ahead_clear_m=5.0)}, lambda m: moves.append(m) or 0.5,
                         lambda: None, lambda: True)
    runner.start("the far wall", max_steps=1, max_forward_m=3.0)
    time.sleep(0.25)
    runner.cancel()
    end = time.time() + 5
    while runner.status()["running"] and time.time() < end:
        time.sleep(0.02)
    assert runner.status()["result"] == "stopped" and moves == [{"forward_m": 0.5}]


def test_a_real_robot_caps_the_step_and_logs_its_own_readings(sim):
    moves = []
    runner = PilotRunner(lambda g, h: {"analysis": look("forward", path_ahead_clear_m=6.0)}, lambda m: moves.append(m) or 0.0,
                         lambda: None, lambda: True, settle_s=0.0, max_step_m=0.8, sense=lambda: {"range_obstacle": [2.0, 9.0]})
    runner.start("the far wall", max_steps=1, max_forward_m=3.0)
    end = time.time() + 5
    while runner.status()["running"] and time.time() < end:
        time.sleep(0.02)
    assert moves == [{"forward_m": 0.4}] * 2
    assert runner.status()["log"][0]["sensors"] == {"range_obstacle": [2.0, 9.0]}
    assert decide(look("forward", path_ahead_clear_m=6.0, goal_distance_m=None), 3.0, 1.0, max_step=0.8)[0] == {"forward_m": 0.8}
    # the bridge: 1.5 m on the sim, 0.8 m on anything else unless asked for
    assert TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([]))).get("/api/pilot").json()["max_step_m"] == 1.5
    sim.name = "webrtc"
    try:
        assert TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([]))).get("/api/pilot").json()["max_step_m"] == 0.8
        assert TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([]),
                                     pilot_max_step_m=1.2)).get("/api/pilot").json()["max_step_m"] == 1.2
        with pytest.raises(ValueError):
            create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([]), pilot_max_step_m=3.0)
    finally:
        del sim.name


def test_stop_during_a_slow_look_ends_the_run_at_once(sim):
    # a Gemini look takes 4-10 s; STOP must not leave the pilot "running" until it comes back
    an = ScriptedAnalyzer([look("forward")] * 5, delay=5.0)
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    c.post("/api/pilot", json={"goal": "the door", "engine": "gemini"})
    time.sleep(0.3)
    t0 = time.time()
    assert c.post("/api/stop").status_code == 200
    st = wait_done(c, timeout=2)
    assert time.time() - t0 < 1.0 and st["result"] == "stopped" and st["log"] == []
    time.sleep(0.2)
    assert not sim.state()["moving"]


def test_pilot_refuses_bad_requests(sim):
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([])))
    assert c.post("/api/pilot", json={"goal": "  "}).status_code == 400
    assert c.post("/api/pilot", json={"goal": "x", "max_steps": 500}).status_code == 400
    assert c.post("/api/pilot", content='{"goal": "x", "max_forward_m": NaN}', headers={"content-type": "application/json"}).status_code == 400


def test_pilot_look_retries_once_on_a_server_hiccup(monkeypatch):
    from r1ai import vision

    calls = []

    errors = ["ServerError: 504 DEADLINE_EXCEEDED"]

    def fake_generate(self, model, width, prompt, schema, minimal_thinking=False, **kw):
        calls.append(model)
        if len(calls) == 1:
            raise RuntimeError(errors[0])
        return schema(**look("forward", summary="ok", goal_visible=True, people_count=0, reason="r")), {"model": model, "seconds": 1.0}

    monkeypatch.setattr(vision.SceneAnalyzer, "_generate", fake_generate)
    r = vision.SceneAnalyzer(camera=object()).pilot_step("the door", [])
    assert calls == [vision.MODELS["manual"], vision.MODELS["auto"]] and "retried" in r["fallback"]
    # an answer that doesn't parse (a cut-off JSON) is retried the same way
    calls.clear()
    errors[0] = "the model returned no usable answer (finish MAX_TOKENS): '{\"summary\":\"Two men'"
    r = vision.SceneAnalyzer(camera=object()).pilot_step("the door", [])
    assert calls == [vision.MODELS["manual"], vision.MODELS["auto"]] and "retried" in r["fallback"]
    # a non-transient error (bad request) is not retried
    calls.clear()
    monkeypatch.setattr(vision.SceneAnalyzer, "_generate", lambda *a, **k: (_ for _ in ()).throw(ValueError("400 INVALID_ARGUMENT")))
    with pytest.raises(ValueError):
        vision.SceneAnalyzer(camera=object()).pilot_step("the door", [])


def test_scan_follows_where_the_goal_was_last_seen(sim, monkeypatch):
    import r1ai.pilot as p

    monkeypatch.setattr(p, "WAIT_S", 0.05)
    # seen on the right, then lost: the next scan must go right (negative turn)
    an = ScriptedAnalyzer([look("turn_right", turn_deg=20, goal_bearing="right"), look("scan", goal_bearing="not_visible"), look("done", goal_reached=True)])
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    c.post("/api/pilot", json={"goal": "a person", "engine": "gemini"})
    st = wait_done(c)
    moves = [e["move"] for e in st["log"] if e.get("move")]
    assert moves[0]["turn_deg"] < 0 and moves[1]["turn_deg"] < 0


def test_state_reports_ai_calls_in_flight(sim):
    an = ScriptedAnalyzer([look("forward")] * 5, delay=0.8)
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    assert c.get("/api/state").json()["activity"] == []
    c.post("/api/pilot", json={"goal": "the door", "engine": "gemini", "max_steps": 2})
    time.sleep(0.3)
    act = c.get("/api/state").json()["activity"]
    assert act and act[0]["what"] == "AI pilot look" and act[0]["model"] == "gemini"
    c.post("/api/stop")
    wait_done(c, timeout=5)
    assert c.get("/api/state").json()["activity"] == []
    assert c.get("/api/pilot").json()["phase"] == "idle"


def seen(side, deg=None):
    return {"goal_visible": side != "not_visible", "goal_bearing": side, "goal_bearing_deg": deg}


def test_find_rules():
    assert decide_find(seen("not_visible"), 1)[0] == {"turn_deg": 60.0}
    assert decide_find(seen("not_visible"), -1)[0] == {"turn_deg": -60.0}
    assert decide_find(seen("left", 35.0), 1)[0] == {"turn_deg": 35.0}
    assert decide_find(seen("right", -80.0), 1)[0] == {"turn_deg": -60.0}  # clamped
    assert decide_find(seen("slightly_right"), 1)[0] == {"turn_deg": -15.0}  # Gemini: no measured bearing
    move, why, finished = decide_find(seen("ahead", 3.0), 1)
    assert move is None and finished and why.startswith("found")
    # nothing in find mode ever steps forward
    for side in ("not_visible", "left", "slightly_left", "ahead", "slightly_right", "right"):
        m = decide_find(seen(side, 20.0), 1)[0]
        assert m is None or set(m) == {"turn_deg"}


def run_direct(looks, **start):
    """A PilotRunner with instant moves: (status, moves, look kwargs)."""
    moves, kwargs = [], []

    def look(goal, history, **kw):
        kwargs.append(kw)
        return {"analysis": looks.pop(0) if looks else seen("not_visible"), "at": "now", "seconds": 0.0}

    r = PilotRunner(look, lambda m: moves.append(m) or 0.0, lambda: None, lambda: True, settle_s=0.0)
    r.start("a person", **start)
    end = time.time() + 5
    while r.status()["running"] and time.time() < end:
        time.sleep(0.02)
    return r.status(), moves, kwargs


def test_find_gives_up_after_one_full_turn():
    st, moves, _ = run_direct([], mode="find", max_steps=40)
    assert st["result"] == "not found after a full turn"
    assert sum(m["turn_deg"] for m in moves) == pytest.approx(300.0)  # 6 views 60 deg apart cover the circle


def test_find_counts_the_circle_again_after_a_sighting():
    looks = [seen("not_visible")] * 3 + [seen("left", 30.0)] + [seen("not_visible")] * 3 + [seen("ahead", 0.0)]
    st, moves, _ = run_direct(looks, mode="find", max_steps=40)
    assert st["result"] == "found: facing it" and st["mode"] == "find"
    assert [m["turn_deg"] for m in moves] == [60.0, 60.0, 60.0, 30.0, 60.0, 60.0, 60.0]


def test_stop_when_ends_the_run_first():
    def p(stop):
        a = seen("not_visible")
        a["probabilities"] = {"stop_when": stop}
        return a

    st, moves, kwargs = run_direct([p(0.2), p(0.9)], mode="find", stop_when="the person is waving")
    assert st["result"].startswith("stop condition met: the person is waving") and len(moves) == 1
    assert kwargs[0] == {"stop_when": "the person is waving"}
    # no stop question: the look is called exactly as before
    _, _, kwargs = run_direct([seen("ahead")], mode="find")
    assert kwargs == [{}]


def test_find_mode_in_sim_turns_but_never_walks(sim, monkeypatch):
    an = ScriptedAnalyzer([dict(seen("not_visible"), action="scan"), dict(seen("right", -25.0), action="turn_right"),
                           dict(seen("ahead", 2.0), action="forward")])
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    x0, y0 = sim.x, sim.y
    assert c.post("/api/pilot", json={"goal": "the red pillar", "engine": "gemini", "mode": "find"}).status_code == 200
    st = wait_done(c)
    assert st["result"] == "found: facing it"
    assert sim.heading == pytest.approx(math.radians(60 - 25), abs=math.radians(4))
    assert math.hypot(sim.x - x0, sim.y - y0) < 0.05  # turned on the spot


def test_pilot_rejects_bad_mode_and_stop_when_without_jev(sim):
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([])))
    assert c.post("/api/pilot", json={"goal": "x", "engine": "gemini", "mode": "dance"}).status_code == 400
    r = c.post("/api/pilot", json={"goal": "x", "engine": "gemini", "stop_when": "a person waves"})
    assert r.status_code == 400 and "Jev" in r.json()["detail"]


def test_contradicting_sides_damp_the_turns():
    # a model that flips between left and right (Jev boxing a look-alike object) must not swing the robot
    looks = [seen("left", 40.0), seen("right", -40.0), seen("left", 40.0), seen("right", -40.0), seen("ahead", 0.0)]
    st, moves, _ = run_direct(looks, mode="find", max_steps=10)
    assert [m["turn_deg"] for m in moves] == [40.0, -20.0, 10.0, -10.0]
    assert "damped" in st["log"][1]["decision"] and st["result"].startswith("found")


def test_a_scan_then_turning_back_is_not_damped():
    looks = [seen("not_visible"), seen("right", -25.0), seen("ahead", 0.0)]
    st, moves, _ = run_direct(looks, mode="find", max_steps=10)
    assert [m["turn_deg"] for m in moves] == [60.0, -25.0]


def test_a_new_goal_replaces_the_running_run(sim):
    # the chat: a new command while the pilot walks stops that run and starts the new one; without replace it is refused
    an = ScriptedAnalyzer([look("forward")] * 5, delay=5.0)
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    assert c.post("/api/pilot", json={"goal": "the door", "engine": "gemini"}).json()["running"]
    time.sleep(0.3)
    assert c.post("/api/pilot", json={"goal": "the window", "engine": "gemini"}).status_code == 409
    st = c.post("/api/pilot", json={"goal": "the window", "engine": "gemini", "replace": True}).json()
    assert st["running"] and st["goal"] == "the window"
    assert c.post("/api/stop").status_code == 200
    wait_done(c, timeout=2)


def test_chat_tells_questions_from_commands_without_the_model(sim):
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([])))
    q = c.post("/api/chat", json={"text": "how many people have you seen?"}).json()
    assert q["kind"] == "question" and q["answer"]
    assert c.post("/api/chat", json={"text": "find the human"}).json()["kind"] == "command"
    assert c.post("/api/chat", json={"text": "can you go to the kitchen?"}).json()["kind"] == "command"
    assert c.post("/api/chat", json={"text": "  "}).status_code == 400
    assert not sim.state()["moving"]


def test_chat_reads_plain_commands_without_the_model(sim):
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([])))
    say = lambda t: {k: v for k, v in c.post("/api/chat", json={"text": t}).json().items() if k in ("kind", "action", "goal", "until", "gesture")}
    assert say("wave") == {"kind": "command", "action": "gesture", "goal": "", "until": "", "gesture": "wave"}
    assert say("Can you shake hands, please?")["gesture"] == "shake_hand"
    assert say("high five")["action"] == "walk"  # not one of this robot's gestures
    assert say("walk to the glass door") == {"kind": "command", "action": "walk", "goal": "the glass door", "until": "", "gesture": ""}
    assert say("find a person until it waves") == {"kind": "command", "action": "find", "goal": "a person", "until": "it waves", "gesture": ""}
    assert say("Explore until you see a fridge") == {"kind": "command", "action": "explore", "goal": "", "until": "you see a fridge", "gesture": ""}
    assert say("stop")["action"] == "stop"
    assert say("find out how many people you saw")["action"] == "walk"  # not a plain command: the fallback guess
    assert say("the glass door") == {"kind": "command", "action": "walk", "goal": "the glass door", "until": "", "gesture": ""}
    assert not sim.state()["moving"]  # the chat only reads; the viewer does what it says


def test_chat_context_lists_what_the_robot_knows(sim, monkeypatch):
    from r1ai import vision

    seen = {}
    monkeypatch.setattr(vision.SceneAnalyzer, "chat", lambda self, text, ctx, gestures=None: seen.update(ctx=ctx) or {"kind": "question", "answer": "Two."})
    an = vision.SceneAnalyzer(SimCamera(sim, 160, 100))
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=an))
    c.post("/api/memory/landmark", json={"label": "person", "bearing_deg": 0, "distance_m": 2.0, "source": "detector"})
    r = c.post("/api/chat", json={"text": "how many people have you seen?"}).json()
    assert r == {"kind": "question", "answer": "Two."}
    assert "person: seen 1 times" in seen["ctx"] and "Position:" in seen["ctx"]


def test_openrouter_key_comes_from_the_environment_first(monkeypatch):
    from r1ai.jev import openrouter_key
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert openrouter_key() == "sk-test"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert openrouter_key() is None  # conftest: no lookup on this machine during tests


def test_chat_turns_a_press_sentence_into_a_task_and_tasks_run_and_stop(sim):
    import time as _t
    c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=ScriptedAnalyzer([])))
    r = c.post("/api/chat", json={"text": "Find elevator and press the fetch button (light in circle means success)"}).json()
    assert r["action"] == "task" and [s["skill"] for s in r["steps"]] == ["walk_to", "reach", "press", "check"]
    assert "elevator call button" in r["summary"]
    assert c.post("/api/task", json={"steps": [{"skill": "open_door", "target": "x"}]}).status_code == 400
    st = c.post("/api/task", json={"steps": [{"skill": "wait", "seconds": 5}]}).json()
    assert st["running"] and st["plan"] == [{"skill": "wait", "seconds": 5.0}]
    assert c.post("/api/task", json={"steps": [{"skill": "wait", "seconds": 1}]}).status_code == 400  # one at a time
    c.post("/api/stop")
    t0 = _t.time()
    while c.get("/api/task").json()["running"] and _t.time() - t0 < 3:
        _t.sleep(0.02)
    st = c.get("/api/task").json()
    assert not st["running"] and st["result"] == "stopped" and st["ok"] is False
    assert not sim.state()["moving"]


def test_a_goal_on_a_wall_that_blocks_the_way_counts_as_reached():
    from r1ai.obstacle import PolarScan
    az = [float(a) for a in range(-50, 55, 5)]
    wall = PolarScan(az, [0.9] * len(az), [0.5] * len(az), 0.9, 0.9, 0.9)
    look = {"action": "turn_right", "goal_visible": True, "goal_bearing": "right", "goal_bearing_deg": -24.0, "turn_deg": 24.0,
            "path_ahead_clear_m": 0.9, "obstacle_scan": wall}
    move, why, done = decide(dict(look), 3.0, 1.0)
    assert done and move is None and "reached" in why
    far = dict(look, goal_distance_m=3.0)  # a known distance: the usual rules decide, not this one
    assert "reached" not in decide(far, 3.0, 1.0)[1]
    out_of_view = dict(look, goal_visible=False)
    assert not decide(out_of_view, 3.0, 1.0)[2]
