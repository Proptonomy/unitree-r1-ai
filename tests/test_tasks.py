import threading
import time

import numpy as np
import pytest

from r1ai.tasks import TaskError, TaskRunner, describe, plan_rules, validate

GESTURES = ["wave", "clap", "hug"]


def test_elevator_sentence_becomes_walk_reach_press_check():
    steps = validate(plan_rules("Find elevator and press the fetch button (light in circle means success)", GESTURES), GESTURES)
    assert [s["skill"] for s in steps] == ["walk_to", "reach", "press", "check"]
    assert steps[0]["target"] == "the elevator"
    assert steps[2]["target"] == "the elevator call button"
    assert steps[3]["question"] == "the light ring around the elevator call button is lit"


@pytest.mark.parametrize("text,skills", [
    ("go to the elevator, press the call button, success is the button lights up", ["walk_to", "reach", "press", "check"]),
    ("walk to the red door and then take a photo", ["walk_to", "photo"]),
    ("find the person and wave", ["find", "gesture"]),
    ("press the light switch", ["reach", "press"]),
])
def test_rules_plan_common_chains(text, skills):
    assert [s["skill"] for s in validate(plan_rules(text, GESTURES), GESTURES)] == skills


@pytest.mark.parametrize("text", ["walk to the door", "explore", "walk to the kitchen and make coffee"])
def test_rules_leave_single_commands_and_unknown_clauses_to_others(text):
    assert plan_rules(text, GESTURES) is None


def test_validate_rejects_unknown_skills_bad_waits_and_inserts_reach_before_press():
    with pytest.raises(TaskError):
        validate([{"skill": "open_door", "target": "the door"}])
    with pytest.raises(TaskError):
        validate([{"skill": "wait", "seconds": float("nan")}])
    with pytest.raises(TaskError):
        validate([{"skill": "gesture", "name": "backflip"}], GESTURES)
    assert [s["skill"] for s in validate([{"skill": "press", "target": "the button"}])] == ["reach", "press"]
    assert "press the button" in describe(validate([{"skill": "press", "target": "the button"}]))


def _run(runner, steps, timeout=5.0):
    runner.start(steps)
    t0 = time.time()
    while runner.status()["running"] and time.time() - t0 < timeout:
        time.sleep(0.01)
    return runner.status()


def test_runner_retries_reach_and_press_once_when_the_check_fails_after_a_press():
    calls, checks = [], iter([False, True])
    ok = lambda name: (lambda step, cancel: (calls.append(name), {"ok": True})[1])  # noqa: E731
    skills = {"walk_to": ok("walk_to"), "reach": ok("reach"), "press": ok("press"),
              "check": lambda step, cancel: (calls.append("check"), {"ok": next(checks), "p": 0.9})[1]}
    st = _run(TaskRunner(skills), validate(plan_rules("find the elevator and press the call button (light means success)")))
    assert st["ok"] and calls == ["walk_to", "reach", "press", "check", "reach", "press", "check"]


def test_runner_stops_on_failure_and_on_cancel():
    stopped = []
    skills = {"find": lambda s, c: {"ok": False, "detail": "not found after a full turn"}, "gesture": lambda s, c: {"ok": True}}
    st = _run(TaskRunner(skills, stop=lambda: stopped.append(1)), validate(plan_rules("find the person and wave", GESTURES), GESTURES))
    assert not st["ok"] and "not found" in st["result"] and stopped
    gate = threading.Event()
    slow = {"wait": lambda s, c: (c.wait(5), {"ok": True})[1]}
    r = TaskRunner(slow)
    r.start(validate([{"skill": "wait", "seconds": 5}]))
    time.sleep(0.05)
    r.cancel()
    t0 = time.time()
    while r.status()["running"] and time.time() - t0 < 2:
        time.sleep(0.01)
    assert r.status()["result"] == "stopped" and not gate.is_set()


def test_runner_refuses_skills_this_bridge_lacks():
    with pytest.raises(TaskError):
        TaskRunner({"find": lambda s, c: {"ok": True}}).start(validate([{"skill": "press", "target": "the button"}]))


def _wall_scene(wall_x, wrong_scale=1.0):
    """A camera model and a depth function seeing a flat wall wall_x ahead and the floor before it, off by wrong_scale."""
    from r1ai.recon.geometry import camera_to_map, floor_depth, make_pinhole, r1_fisheye
    from r1ai.recon.live import H, W

    model = r1_fisheye(1280, 720)

    def depth_fn(view):
        pin = make_pinhole(W, H, src=model)
        T = camera_to_map(0.0, 0.0, 0.0, pin.pitch_deg, pin.height_m)
        dir_x = (pin.rays() @ T[:3, :3].T)[..., 0]
        to_wall = np.where(dir_x > 1e-6, (wall_x[0] - T[0, 3]) / np.maximum(dir_x, 1e-6), np.inf)
        fd = floor_depth(pin)
        return (np.minimum(np.where(np.isfinite(fd), fd, np.inf), to_wall) / wrong_scale).astype(np.float32)

    return model, depth_fn


def _box_for(model, target):
    from r1ai.recon.geometry import camera_to_map
    T = camera_to_map(0.0, 0.0, 0.0, model.pitch_deg, model.height_m)
    u, v, ok = model.project((T[:3, :3].T @ (target - T[:3, 3]))[None])
    assert ok[0]
    return {"x": float(u[0]) / 1280 - 0.01, "y": float(v[0]) / 720 - 0.01, "w": 0.02, "h": 0.02}


def test_locator_measures_from_afar_and_keeps_the_scale_up_close():
    from r1ai.locate import Locator

    wall = [2.0]
    model, depth_fn = _wall_scene(wall, wrong_scale=1.7)  # the depth model is off by a factor the floor reveals
    loc = Locator(model, depth_fn, kind="moge")
    frame = np.zeros((720, 1280, 3), np.uint8)
    far = np.array([2.0, 0.10, 1.00])
    p, info = loc.point(frame, _box_for(model, far))
    assert p is not None and info["scale_from"] == "floor" and np.allclose(p, far, atol=0.05), (p, info)
    wall[0] = 0.6  # walked up to it: the wall hides most of the floor now
    near = np.array([0.6, 0.10, 1.00])
    p, info = loc.point(frame, _box_for(model, near))
    assert p is not None and info["scale_from"] == "earlier look" and np.allclose(p, near, atol=0.03), (p, info)


def test_locator_refuses_a_close_look_without_an_earlier_scale():
    from r1ai.locate import Locator

    model, depth_fn = _wall_scene([0.6])
    p, info = Locator(model, depth_fn).point(np.zeros((720, 1280, 3), np.uint8), _box_for(model, np.array([0.6, 0.1, 1.0])))
    assert p is None and "farther" in info["why"]


def test_standoff_faces_the_wall_with_the_button_at_the_arm():
    import math
    from r1ai.locate import standoff
    # a button 1 m ahead and 0.5 m left on a wall facing the robot (normal -x): stand 0.27 m from it, 0.12 m to its left
    x, y, h = standoff(np.array([1.0, 0.5, 1.0]), [-1.0, 0.0], (0.27, -0.12))
    assert (round(x, 3), round(y, 3), round(h, 3)) == (0.73, 0.62, 0.0)
    # the wall seen at an angle: its normal decides the heading, not the direction to the button
    x, y, h = standoff(np.array([1.0, 0.0, 1.0]), [0.0, 1.0], (0.27, -0.12))
    # facing -y the robot's left is +x, so it stands 0.12 m toward +x of the button
    assert math.isclose(h, -math.pi / 2) and math.isclose(x, 1.0 + 0.12, abs_tol=1e-9) and math.isclose(y, 0.27, abs_tol=1e-9)


def test_triangulate_finds_the_point_two_rays_meet():
    from r1ai.locate import triangulate
    target = np.array([1.0, 0.5, 1.0])
    a, b = np.array([0.0, 0.0, 1.05]), np.array([0.6, -0.4, 1.05])
    assert np.allclose(triangulate([(a, target - a), (b, target - b)]), target)
    assert triangulate([(a, target - a), (a + [0.01, 0, 0], target - a)]) is None  # parallel: depth unknown
