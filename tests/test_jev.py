import pytest
from fastapi.testclient import TestClient

from r1ai import jev
from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.pilot import decide
from r1ai.safety import Limits


def answers(visible=0.9, box=(0.45, 0.55), reached=0.1, close=0.1, clear=0.9):
    return {
        "goal_visible": {"type": "noul", "noul": visible},
        "goal_box": {"type": "box", "box": {"left": box[0], "right": box[1], "top": 0.2, "bottom": 0.8}, "confidence": 0.6},
        "goal_reached": {"type": "noul", "noul": reached},
        "person_close": {"type": "noul", "noul": close},
        "path_clear": {"type": "noul", "noul": clear},
    }


def test_goal_ahead_and_clear_means_forward():
    a = jev.to_goal_step("the door", answers())
    assert a["action"] == "forward" and a["goal_bearing"] == "ahead"
    assert decide(a, 3.0, 1)[0] == {"forward_m": 0.4}


def test_bearing_from_box_turns_the_right_way():
    left = jev.to_goal_step("the door", answers(box=(0.05, 0.25)))  # centre at 0.15 -> left
    assert left["action"] == "turn_left" and left["turn_deg"] == pytest.approx((0.5 - 0.15) * jev.HFOV_DEG, abs=0.2)
    assert decide(left, 3.0, 1)[0] == {"turn_deg": 51.1}
    right = jev.to_goal_step("the door", answers(box=(0.8, 0.9)))
    assert right["action"] == "turn_right" and decide(right, 3.0, 1)[0]["turn_deg"] < 0


def test_safety_answers_feed_the_pilot_rules():
    near = jev.to_goal_step("the door", answers(close=0.8))
    move, why, _ = decide(near, 3.0, 1)
    assert move is None and "person" in why  # a person close: no forward step
    blocked = jev.to_goal_step("the door", answers(clear=0.2))
    assert decide(blocked, 3.0, 1)[0] is None
    assert jev.to_goal_step("the door", answers(visible=0.2))["action"] == "scan"
    assert jev.to_goal_step("the door", answers(reached=0.9))["action"] == "done"
    # "reached" only counts when the goal is actually visible
    assert jev.to_goal_step("the door", answers(visible=0.2, reached=0.9))["action"] == "scan"


def test_bridge_picks_jev_when_available_and_reports_missing_key():
    sim = SimRobot()
    try:
        class FakeJev:
            def available(self):
                return False

        c = TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits(), analyzer=False, jev_looker=FakeJev()))
        assert c.post("/api/pilot", json={"goal": "x", "engine": "jev"}).status_code in (400, 404)
        assert c.post("/api/pilot", json={"goal": "x", "engine": "warp"}).status_code in (400, 404)
    finally:
        sim.close()


def test_stop_when_is_one_more_yes_no_question():
    assert "stop_when" not in jev.questions("a person")
    q = jev.questions("a person", "the person is waving")["stop_when"]
    assert q["type"] == "noul" and "the person is waving" in q["instructions"]
    a = answers()
    a["stop_when"] = {"type": "noul", "noul": 0.83}
    assert jev.to_goal_step("a person", a)["probabilities"]["stop_when"] == pytest.approx(0.83)
    assert "stop_when" not in jev.to_goal_step("a person", answers())["probabilities"]


def test_box_on_the_wrong_side_is_overruled_by_the_side_answer():
    assert jev.questions("the door")["goal_right"]["type"] == "noul"
    a = answers(box=(0.18, 0.30))  # box says left (+38 deg) ...
    a["goal_right"] = {"type": "noul", "noul": 0.99}  # ... but Jev's yes/no says it's in the right half
    step = jev.to_goal_step("the green pillar", a)
    assert step["action"] == "turn_right" and step["turn_deg"] == jev.SIDE_TURN_DEG
    assert step["box"] is None and step["box_rejected"]["left"] == 0.18
    assert "something else" in step["summary"]
    a["goal_right"]["noul"] = 0.02
    assert jev.to_goal_step("the green pillar", a)["action"] == "turn_left"  # agreeing answers keep the box
    a = answers(box=(0.7, 0.8))
    a["goal_right"] = {"type": "noul", "noul": 0.03}
    assert jev.to_goal_step("x", a)["action"] == "turn_left"
    a = answers()  # centred box: the side answer is a coin toss there, so it never overrules
    a["goal_right"] = {"type": "noul", "noul": 0.95}
    assert jev.to_goal_step("x", a)["action"] == "forward"


def test_a_dog_close_blocks_forward_but_not_turning():
    qs = jev.questions("the glass doors")
    assert qs["animal_close"]["type"] == "noul" and qs["low_close"]["type"] == "noul"
    a = answers()
    a["animal_close"] = {"type": "noul", "noul": 0.77}  # the person question ignores dogs (0.04)
    a["low_close"] = {"type": "noul", "noul": 0.2}
    step = jev.to_goal_step("the glass doors", a)
    assert step["low_obstacle"].startswith("an animal") and step["path_ahead_clear_m"] == 0.5
    move, why, done = decide(step, 3.0, 1)
    assert move is None and not done and "animal" in why
    a["goal_box"]["box"].update(left=0.05, right=0.25)  # goal off to the left: turning is still fine
    assert decide(jev.to_goal_step("the glass doors", a), 3.0, 1)[0]["turn_deg"] > 0
    b = answers()
    b["animal_close"] = {"type": "noul", "noul": 0.1}
    b["low_close"] = {"type": "noul", "noul": 0.45}  # a low object or small child in front
    assert decide(jev.to_goal_step("x", b), 3.0, 1)[0] is None
    c = answers()
    c["animal_close"] = {"type": "noul", "noul": 0.35}  # a dog 2 m away
    c["low_close"] = {"type": "noul", "noul": 0.19}
    assert jev.to_goal_step("x", c)["low_obstacle"] is None
    assert decide(jev.to_goal_step("x", c), 3.0, 1)[0] == {"forward_m": 0.4}


def test_long_steps_only_when_nobody_is_within_three_metres():
    a = answers(clear=0.95, close=0.03)
    a.update(person_3m={"type": "noul", "noul": 0.07}, animal_close={"type": "noul", "noul": 0.03}, low_close={"type": "noul", "noul": 0.08})
    step = jev.to_goal_step("the cafe terrace", a)
    assert step["open_ahead"] and decide(step, 3.0, 1)[0] == {"forward_m": 0.8}
    a["person_3m"]["noul"] = 0.3  # someone about 2 m away: back to the normal step
    assert decide(jev.to_goal_step("x", a), 3.0, 1)[0] == {"forward_m": 0.4}
    a["person_3m"]["noul"] = 0.07
    a["low_close"]["noul"] = 0.25
    assert decide(jev.to_goal_step("x", a), 3.0, 1)[0] == {"forward_m": 0.4}
    assert decide(jev.to_goal_step("x", answers(clear=0.95)), 3.0, 1)[0] == {"forward_m": 0.4}  # no 3 m answer: normal step


def test_far_steps_need_the_four_metre_answer_and_an_open_way():
    a = answers(clear=0.95, close=0.03)
    a.update(person_3m={"type": "noul", "noul": 0.07}, animal_close={"type": "noul", "noul": 0.03}, low_close={"type": "noul", "noul": 0.08},
             path_4m={"type": "noul", "noul": 0.93})
    step = jev.to_goal_step("x", a)
    assert step["path_ahead_clear_m"] == 4.0 and decide(step, 3.0, 1)[0] == {"forward_m": 1.5}
    assert decide(step, 1.0, 1)[0] == {"forward_m": 1.0}  # never past the forward budget
    a["path_4m"]["noul"] = 0.7  # read on frames with only 1.2-2.1 m clear: the 0.8 m step at most
    assert decide(jev.to_goal_step("x", a), 3.0, 1)[0] == {"forward_m": 0.8}
    a["path_4m"]["noul"] = 0.93
    a["person_3m"]["noul"] = 0.3  # someone within ~3 m: the normal step, however open the floor looks
    assert decide(jev.to_goal_step("x", a), 3.0, 1)[0] == {"forward_m": 0.4}
    assert "path_4m" in jev.questions("x")
