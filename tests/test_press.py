"""Pressing a button with the right hand: press.py's motions, the sim's elevator call button, and its light ring.

Geometric checks against the repo's coarse R1 model (kinematics.py), not hardware validation.
"""

import itertools
import math

import numpy as np
import pytest

from r1ai import kinematics, press
from r1ai.backends.sim_r1air import R1AirSim
from r1ai.custom_motions import YAML_JOINTS
from r1ai.joints import SOFT_LIMITS
from r1ai.simworld import render as rd
from r1ai.simworld import scene as sc

BUTTON = "elevator call"


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def check_motion(m):
    """The house invariants of a MotionLoader motion (as test_custom_motions), plus the press geometry."""
    spec = m["spec"]
    ts, qs = np.asarray(spec["time"]), np.asarray(spec["q"])
    assert spec["hold"] is False and ts[0] == 0 and 3.0 <= ts[-1] <= 7.0
    assert qs.shape == (len(ts), 17) and np.isfinite(qs).all()
    assert (np.diff(ts) > 0).all() and np.diff(ts).max() <= 0.010001
    assert (qs[:, [4, 5, 6, 11, 12, 13, 14, 15, 16]] == 0).all()  # no wrist, waist or head on the AIR
    assert np.array_equal(qs[0], qs[-1])  # from rest, back to rest
    speeds = np.diff(qs, axis=0) / np.diff(ts)[:, None]
    assert abs(speeds).max() <= 2.5
    acc = np.diff(speeds, axis=0) / ((np.diff(ts)[1:] + np.diff(ts)[:-1]) / 2)[:, None]
    assert abs(acc).max() <= 10.0
    for idx, joint in YAML_JOINTS.items():
        lo, hi = SOFT_LIMITS[joint]
        assert lo <= qs[:, idx].min() <= qs[:, idx].max() <= hi
    hands = np.array([press.hand_point(press.row_joints(r)) for r in qs])
    for r in qs:
        assert kinematics.clearance(press.row_joints(r))[0] >= press.MIN_CLEARANCE_M
    # the deepest keyframe is the contact point, which agrees with hand_point
    deepest = int(np.argmax(hands[:, 0]))
    assert np.linalg.norm(hands[deepest] - np.asarray(m["contact_body"])) < 0.001
    # the hand only gets past the approach point on the push line itself: straight along +x, at the button's y and z
    ahead = hands[:, 0] > m["approach_body"][0] + press.RAISE_OVERSHOOT_M + 1e-6
    assert ahead.any()
    assert np.abs(hands[ahead, 1] - m["contact_body"][1]).max() < 0.003
    assert np.abs(hands[ahead, 2] - m["contact_body"][2]).max() < 0.003
    # ... and it gets there once: one push, one hold, one retract
    assert np.count_nonzero(np.diff(ahead.astype(int)) == 1) == 1
    return hands


def test_hand_point_is_the_wrist_frame_plus_the_hand_segment():
    q = {"right_shoulder_pitch": -1.2, "right_shoulder_roll": -0.2, "right_shoulder_yaw": 0.3, "right_elbow": 0.8}
    r, p = kinematics.frames(q)["right_wrist_roll"]
    want = p + r @ np.array([0.08, 0.0, 0.0]) + [0.0, 0.0, press.PELVIS_HEIGHT_M]
    assert np.allclose(press.hand_point(q), want)
    assert np.allclose(press.hand_point(q), np.asarray(kinematics.keypoints(q)["right_hand"]) + [0, 0, press.PELVIS_HEIGHT_M])
    assert np.allclose(press._fk([q[n] for n in press.ARM])[0], want)
    assert 0.66 < press.PELVIS_HEIGHT_M < 0.72  # the sim's camera (1.05 m) sits ~0.35 m above the pelvis
    # an arm straight forward reaches ~0.4 m ahead at about shoulder height
    fwd = press.hand_point({"right_shoulder_pitch": -math.pi / 2, "right_elbow": math.pi / 2})
    assert 0.35 < fwd[0] < 0.45 and 0.82 < fwd[2] < 0.95


def test_press_motion_to_contract():
    m = press.press_motion_to((0.283, -0.104, 1.0))
    assert m["name"] == "press_r_x28_y-10_z100"
    assert np.allclose(m["approach_body"], (0.28 - press.APPROACH_GAP_M, -0.10, 1.0), atol=0.002)
    assert np.allclose(m["contact_body"], (0.28 + 0.05, -0.10, 1.0), atol=0.002)
    check_motion(m)
    assert press.press_motion_to((0.28, -0.10, 1.0), push_m=0.03)["name"] == "press_r_x28_y-10_z100_p3"


@pytest.mark.parametrize("height", [0.80, 0.90, 1.00, 1.10, 1.14])
def test_press_motion_heights(height):
    m = press.press_motion(height)
    assert m["name"] == "press_r_%03d" % round(height * 100)
    x, y = press.PRESS_MOTION_XY
    assert np.allclose(m["contact_body"], (x + 0.05, y, height), atol=0.002)
    check_motion(m)


@pytest.mark.parametrize("bad", [0.5, 0.78, 1.2, float("nan")])
def test_press_motion_out_of_range_heights_say_the_range(bad):
    with pytest.raises(ValueError, match="0.80..1.14 m"):
        press.press_motion(bad)


def test_reach_box_corners_and_middle_all_press():
    b = press.reach_box()
    xs, ys, zs = (b["x_min"], b["x_max"]), (b["y_min"], b["y_max"]), (b["z_min"], b["z_max"])
    pts = list(itertools.product(xs, ys, zs)) + [press.reach_centre()]
    for p in pts:
        check_motion(press.press_motion_to(p))


def _beyond_box():
    b = press.reach_box()
    x, y, z = press.reach_centre()
    return (b["x_max"] + 0.06, y, z)  # 6 cm further than the box: beyond the arm with a 5 cm push


@pytest.mark.parametrize("p", [_beyond_box(), (0.42, -0.12, 1.0), (0.28, -0.12, 1.40), (0.28, 0.25, 0.95), (0.05, -0.12, 0.95)])
def test_out_of_reach_raises_with_the_distance(p):
    with pytest.raises(ValueError, match=r"m outside reach_box\(\)") as e:
        press.press_motion_to(p)
    b = press.reach_box()
    assert "x %.2f..%.2f" % (b["x_min"], b["x_max"]) in str(e.value)
    dist = float(str(e.value).split("It is ")[1].split(" m outside")[0])
    assert dist == pytest.approx(press._box_distance(np.round(p, 2)), abs=0.001) and dist > 0
    with pytest.raises(ValueError):
        press.press_motion_to((float("nan"), 0, 1))
    with pytest.raises(ValueError):
        press.press_motion_to((0.28, -0.1, 1.0), push_m=0.5)


# -- the sim ---------------------------------------------------------------------------------
def _facing_button(lateral_body_y: float, face_x: float = 0.28):
    """A sim robot in front of framdrift_3etg's elevator call button: the button at body (face_x, lateral_body_y)."""
    scene = sc.load("framdrift_3etg")
    b = next(b for b in scene.buttons if b.name == BUTTON)
    nx, ny = b.normal
    heading = math.atan2(-ny, -nx)  # facing the wall
    lx, ly = -math.sin(heading), math.cos(heading)  # the robot's left
    x = b.x + nx * face_x - lx * lateral_body_y
    y = b.y + ny * face_x - ly * lateral_body_y
    c = Clock()
    s = R1AirSim(scene=scene, seed=3, clock=c, sleep=c.sleep, start_thread=False, start=(x, y, heading), battery_pct=100.0)
    return s, c, b


def _play(s, c, m, seconds=None):
    s.set_rooted(True)
    s.create_custom_motion(m["name"], m["spec"])
    assert s.play_taught(m["name"]) == 0
    s.started = s._taught[1]  # play_taught waits an ack round trip after starting
    seen = []
    for _ in range(int(round((seconds or m["spec"]["time"][-1] + 0.3) / 0.02))):
        c.t += 0.02
        s.advance(0.02, c.t)
        seen.append(s.buttons_lit()[BUTTON])
    return seen


def test_scene_has_the_elevator_and_its_call_button():
    scene = sc.load("framdrift_3etg")
    (b,) = scene.buttons
    assert b.name == BUTTON and 0.95 <= b.z <= 1.05 and b.radius == pytest.approx(0.025) and b.ring == pytest.approx(0.04)
    assert any(w.mat == "elevator_door" for w in scene.walls)
    assert scene.world()["buttons"][0]["name"] == BUTTON
    # a robot can stand in front of it: free floor 0.3 m out
    nx, ny = b.normal
    assert sc.collides(scene, b.x + 0.3 * nx, b.y + 0.3 * ny, 0.25) is None


def test_press_straight_ahead_lights_the_ring_and_it_goes_out():
    s, c, b = _facing_button(-0.10)
    m = press.press_motion_to((0.28, -0.10, b.z))
    assert s.buttons_lit()[BUTTON] is False
    seen = _play(s, c, m)
    assert not seen[0] and any(seen) and seen[-1]
    # lit only once the hand reached the face (the deepest point comes after the raise and the push)
    hands = [press.hand_point(press.row_joints(r))[0] for r in m["spec"]["q"]]
    face_reached = next(i for i, x in enumerate(hands) if x >= 0.28) / 100.0
    t_lit = c.t - s.started - (len(seen) - 1 - seen.index(True)) * 0.02
    assert abs(t_lit - face_reached) < 0.05
    c.t += b.lit_s + 1.0
    s.advance(0.02, c.t)
    assert s.buttons_lit()[BUTTON] is False


def test_press_motion_to_hits_a_button_10cm_off_the_centre_line():
    s, c, b = _facing_button(-0.10)  # 10 cm to the robot's right
    m = press.press_motion_to((0.28, -0.10, b.z))
    assert any(_play(s, c, m))
    s, c, b = _facing_button(-0.18)  # and further out, still inside reach_box
    assert any(_play(s, c, press.press_motion_to((0.28, -0.18, b.z))))


def test_a_hand_10cm_to_the_side_lights_nothing():
    s, c, b = _facing_button(-0.20)  # the button is 10 cm right of where the motion aims
    seen = _play(s, c, press.press_motion_to((0.28, -0.10, b.z)))
    assert not any(seen)
    s, c, b = _facing_button(-0.10, face_x=0.40)  # too far away: the hand stops 7 cm short
    assert not any(_play(s, c, press.press_motion_to((0.28, -0.10, b.z))))


def test_arm_streaming_presses_too():
    s, c, b = _facing_button(-0.10)
    s.set_rooted(True)
    m = press.press_motion_to((0.28, -0.10, b.z))
    lit = []
    for row in m["spec"]["q"][::2]:  # the same motion, streamed at the sim's 50 Hz
        s.write_arm_cmd(press.row_joints(row), 1.0)
        c.t += 0.02
        s.advance(0.02, c.t)
        lit.append(s.buttons_lit()[BUTTON])
    assert any(lit) and not lit[0]
    # a hand that appears 5 cm deep in one jump (no path through the face) doesn't count
    s, c, b = _facing_button(-0.10)
    s.set_rooted(True)
    q = dict(zip(press.ARM, m["q_contact"]))
    s.write_arm_cmd(q, 1.0)
    c.t += 0.02
    s.advance(0.02, c.t)
    assert not s.buttons_lit()[BUTTON]


def _frame(lit: bool):
    scene = sc.load("framdrift_3etg")
    b = scene.buttons[0]
    r = rd.Renderer(scene)
    sens = rd.Sensor(r, np.random.default_rng(0), noise_sigma=0.0)
    nx, ny = b.normal
    x, y, hd = b.x + 0.5 * nx + 0.1 * ny, b.y + 0.5 * ny - 0.1 * nx, math.atan2(-ny, -nx)
    img = None
    for _ in range(6):  # let the auto exposure settle
        P, _ = r.panorama(x, y, hd, buttons_lit=[lit])
        img = sens.develop(r.to_fisheye(P))
    return img.astype(np.int16)


def test_lit_ring_differs_clearly_in_the_frame():
    off, on = _frame(False), _frame(True)
    diff = np.abs(on - off).max(axis=2)
    changed = diff > 60
    assert 300 < changed.sum() < 40000  # the ring and its halo, not the whole picture
    ys, xs = np.nonzero(changed)
    assert np.ptp(ys) < 200 and np.ptp(xs) < 200  # in one place
    ring_on, ring_off = on[changed], off[changed]
    assert ring_on.mean() > ring_off.mean() + 80
    assert (ring_on[:, 2] > 200).mean() > 0.5  # bright blue-white
