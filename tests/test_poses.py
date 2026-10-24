import math

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.camera import SimCamera
from r1ai.mimic import retarget as rt
from r1ai.mimic.poses import GESTURES, NEUTRAL, GestureSender, GestureTrigger, PoseClassifier, PoseOptions, _reversals
from r1ai.mimic.poses_run import PoseGestures
from r1ai.safety import Limits

from landmarks import human

FPS = 30.0
DOWN = ((0, 0, -1), (0, 0, -1))
UP = ((0, 0, 1), (0, 0, 1))
WIDE_L, WIDE_R = ((0, 1, 0), (0, 1, 0)), ((0, -1, 0), (0, -1, 0))
SHAKE = ((0.5, 0, -0.87), (1, 0, 0))  # upper arm a bit forward, forearm straight out at chest height
BENT_FORWARD = ((0, 0, -1), (1, 0, 0))  # elbow at the side, forearm forward: resting, not a handshake
# hands meeting in front of the chest (wrists ~7 cm apart, ~25 cm in front, ~20 cm below the shoulders)
CLAP_L, CLAP_R = ((0.2, 0, -1), (0.245, -0.18, 0.075)), ((0.2, 0, -1), (0.245, 0.18, 0.075))
CLAP_APART_L, CLAP_APART_R = ((0.2, 0, -1), (0.5, 0.15, 0.3)), ((0.2, 0, -1), (0.5, -0.15, 0.3))


def wave_arm(t, side="right", freq=2.0, swing_deg=35):
    """Upper arm out and up, forearm up and swinging side to side at the elbow."""
    sign = -1 if side == "right" else 1
    a = math.radians(swing_deg) * math.sin(2 * math.pi * freq * t)
    return ((0, sign * 1.0, 0.3), (0, sign * math.sin(a), math.cos(a)))


def run(clf, pose_at, seconds, t0=0.0, noise=0.0, **kw):
    """Feed `seconds` of frames; pose_at(t) -> arms dict. Returns the labels."""
    rng = np.random.default_rng(0)
    labels = []
    for i in range(int(seconds * FPS)):
        t = t0 + i / FPS
        lm, vis = human(pose_at(t), **kw)
        if noise:
            lm = lm + rng.normal(0, noise, lm.shape)
        labels.append(clf.update(lm, vis, t))
    return labels


def settled(labels):
    """The label the classifier settles on (last third of the run, must be unanimous)."""
    tail = labels[-len(labels) // 3:]
    assert len(set(tail)) == 1, tail
    return tail[0]


def still(arms):
    return lambda t: arms


# -- classifier --------------------------------------------------------------------------------------

@pytest.mark.parametrize("hips_visible", [True, False])
@pytest.mark.parametrize(
    "arms, expected",
    [
        ({}, NEUTRAL),
        ({"left": UP, "right": UP}, "hands_up"),
        ({"right": UP}, "right_hand_up"),
        ({"left": UP}, None),  # no left_hand_up gesture: copy mode ignores a raised left hand
        ({"right": SHAKE}, "shake_hand"),
        ({"left": SHAKE}, "shake_hand"),
        ({"left": CLAP_L, "right": CLAP_R}, "clap"),
        ({"left": WIDE_L, "right": WIDE_R}, "hug"),
    ],
)
def test_static_poses(arms, expected, hips_visible):
    assert settled(run(PoseClassifier(), still(arms), 1.5, hips_visible=hips_visible)) == expected


@pytest.mark.parametrize(
    "arms",
    [
        {"right": WIDE_R},  # one arm out sideways
        {"left": WIDE_L, "right": UP},  # one up, one out
        {"right": ((0, -1, 0), (0, 0, 1))},  # hand raised beside the head, elbow bent: wave-ready, held still
        {"right": ((0, -0.7, 0.7), (0, 0.6, 0.2))},  # hand on top of the head
        {"left": ((1, 0, 0), (1, 0, 0)), "right": ((1, 0, 0), (1, 0, 0))},  # both arms straight out forward
        {"left": CLAP_APART_L, "right": CLAP_APART_R},  # hands in front of the chest but apart
        {"left": SHAKE, "right": SHAKE},  # both arms forward
        {"left": ((0, 1, 0.6), (0, 1, 0.6)), "right": ((0, -1, 0.6), (0, -1, 0.6))},  # arms in a high V, below the head
    ],
)
def test_ambiguous_poses_fire_nothing(arms):
    labels = run(PoseClassifier(), still(arms), 1.5)
    assert set(labels) <= {None, NEUTRAL}, set(labels)


@pytest.mark.parametrize("arms", [{"right": BENT_FORWARD}, {"left": BENT_FORWARD, "right": BENT_FORWARD}])
def test_resting_forearms_are_neutral_not_handshake(arms):
    assert settled(run(PoseClassifier(), still(arms), 1.5)) == NEUTRAL


def test_mirror_swaps_right_hand_up():
    assert settled(run(PoseClassifier(PoseOptions(mirror=True)), still({"left": UP}), 1.5)) == "right_hand_up"
    assert settled(run(PoseClassifier(PoseOptions(mirror=True)), still({"right": UP}), 1.5)) is None
    # symmetric poses don't care
    assert settled(run(PoseClassifier(PoseOptions(mirror=True)), still({"left": UP, "right": UP}), 1.5)) == "hands_up"
    assert settled(run(PoseClassifier(PoseOptions(mirror=True)), still({"right": SHAKE}), 1.5)) == "shake_hand"


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("freq", [1.2, 2.0, 3.0])
def test_wave(side, freq):
    labels = run(PoseClassifier(), lambda t: {side: wave_arm(t, side, freq)}, 2.5)
    assert "wave" in labels
    assert set(labels) <= {"wave", None}


# Poses measured on a real webcam (2026-10-24, MediaPipe full model in Edge), in shoulder widths
# converted to metres for a 0.36 m shoulder width.
SW = 0.36


def test_real_low_forward_wave():
    """A wave with the hand in front at shoulder height, elbow below the shoulder, forearm tilted
    forward-up (cosine to vertical 0.5-0.7), swinging ~0.35 shoulder widths."""
    def wave(t):
        a = 0.5 * math.sin(2 * math.pi * 1.5 * t)
        return {"left": ((0.7, 0.3, -0.35), (0.75, math.sin(a), 0.6))}

    labels = run(PoseClassifier(), wave, 2.5)
    assert "wave" in labels and "shake_hand" not in labels


def test_raising_both_arms_is_not_a_wave():
    def sweep(t):
        a = min(t / 0.8, 1.0) * math.pi  # down -> straight up through the sides in 0.8 s
        return {s: ((0, k * math.sin(a), -math.cos(a)),) * 2 for s, k in (("left", 1), ("right", -1))}

    assert "wave" not in run(PoseClassifier(), sweep, 1.5)


def test_real_palms_together_is_clap():
    """Palms touching in front of the chest: the wrists stay ~0.5 shoulder widths apart."""
    wrists = {"left": (0.86 * SW, 0.2 * SW, -0.5 * SW), "right": (0.93 * SW, -0.31 * SW, -0.57 * SW)}
    labels = run(PoseClassifier(), lambda t: {}, 1.5, wrists=wrists)
    assert settled(labels) == "clap"


def test_real_crossed_arms_are_not_clap():
    """Crossed arms as MediaPipe sees them: both wrists stacked in the middle, in front of the chest."""
    wrists = {"left": (0.77 * SW, -0.07 * SW, -0.26 * SW), "right": (0.72 * SW, -0.05 * SW, -0.42 * SW)}
    labels = run(PoseClassifier(), lambda t: {}, 1.5, wrists=wrists)
    assert "clap" not in labels


def test_real_right_hand_up_diagonal():
    """Straight arm raised ~40 degrees above horizontal, out to the side and a bit forward:
    the wrist only ~0.45 shoulder widths above the nose."""
    assert settled(run(PoseClassifier(), still({"right": ((0.45, -0.62, 0.64),) * 2}), 1.5)) == "right_hand_up"


def test_real_hand_on_head_is_not_raised():
    """Hand resting on top of the head: as high as a diagonal raised arm, but the elbow is bent."""
    wrists = {"right": (0.48 * SW, -0.54 * SW, 0.88 * SW)}
    labels = run(PoseClassifier(), lambda t: {"right": ((0.3, -0.9, 0.4), (0, 1, 0))}, 1.5, wrists=wrists)
    assert set(labels) <= {None, NEUTRAL}


def test_raising_a_hand_then_waving_is_a_wave_not_right_hand_up():
    """Hand goes up (still for 0.4 s), then waves: must never look like a still right_hand_up for long."""
    clf, trig = PoseClassifier(), GestureTrigger()
    fired = []

    def pose(t):
        if t < 0.4:
            return {"right": ((0, -1, 0.3), (0, 0, 1))}
        return {"right": wave_arm(t - 0.4)}

    for i, label in enumerate(run(clf, pose, 3.0)):
        g = trig.update(label, i / FPS)
        if g:
            fired.append(g)
    assert fired == ["wave"]


def test_small_jitter_is_not_a_wave():
    labels = run(PoseClassifier(), still({"right": UP}), 2.0, noise=0.015)
    assert "wave" not in labels
    assert labels.count("right_hand_up") > 0.6 * len(labels)


@pytest.mark.parametrize(
    "arms, expected",
    [
        ({}, []),
        ({"left": UP, "right": UP}, ["hands_up"]),
        ({"right": UP}, ["right_hand_up"]),
        ({"left": UP}, []),
        ({"right": SHAKE}, ["shake_hand"]),
        ({"left": CLAP_L, "right": CLAP_R}, ["clap"]),
        ({"left": WIDE_L, "right": WIDE_R}, ["hug"]),
        ({"right": ((0, -1, 0), (0, 0, 1))}, []),
        ({"left": CLAP_APART_L, "right": CLAP_APART_R}, []),
    ],
)
def test_noisy_poses_fire_once_through_the_trigger(arms, expected):
    """1 cm of per-landmark noise for 6 s: the right gesture fires exactly once, nothing else ever."""
    clf, trig = PoseClassifier(), GestureTrigger()
    labels = run(clf, still(arms), 6.0, noise=0.01)
    fired = [g for i, label in enumerate(labels) for g in [trig.update(label, i / FPS)] if g]
    assert fired == expected


def test_raising_arm_is_not_still_yet():
    """While the arm sweeps up, right_hand_up must not be reported (it isn't held)."""
    def sweep(t):
        a = min(t / 1.0, 1.0) * math.pi  # down -> straight up through the side in 1 s
        d = (0, -math.sin(a), -math.cos(a))
        return {"right": (d, d)}

    labels = run(PoseClassifier(), sweep, 1.0)
    assert "right_hand_up" not in labels


@pytest.mark.parametrize("scale", [0.6, 1.0, 1.4])
def test_body_size_does_not_matter(scale):
    clf = PoseClassifier()
    labels = []
    for i in range(45):
        lm, vis = human({"right": SHAKE})
        labels.append(clf.update(lm * scale, vis, i / FPS))
    assert settled(labels) == "shake_hand"


def test_turned_body_still_classifies():
    assert settled(run(PoseClassifier(), still({"left": UP, "right": UP}), 1.5, torso_yaw=0.5)) == "hands_up"
    assert settled(run(PoseClassifier(), still({"right": SHAKE}), 1.5, torso_yaw=0.4)) == "shake_hand"


def test_no_shoulders_no_label_and_history_cleared():
    clf = PoseClassifier()
    run(clf, still({"right": UP}), 1.0)
    lm, vis = human({"right": UP})
    vis[rt.R_SHOULDER] = 0.1
    assert clf.update(lm, vis, 1.0) is None
    vis[rt.R_SHOULDER] = 0.99
    assert clf.update(lm, vis, 1.03) is None  # needs to be still again before it counts


def test_hand_raised_out_of_frame_is_not_down():
    """Both hands up but the left wrist out of view: must not become right_hand_up."""
    clf = PoseClassifier()
    labels = []
    for i in range(45):
        lm, vis = human({"left": UP, "right": UP})
        vis[[rt.L_WRIST, rt.L_ELBOW]] = 0.1
        labels.append(clf.update(lm, vis, i / FPS))
    assert "right_hand_up" not in labels


def test_hands_below_the_frame_are_neutral():
    clf = PoseClassifier()
    lm, vis = human({})
    vis[[rt.L_WRIST, rt.R_WRIST, rt.L_ELBOW, rt.R_ELBOW]] = 0.1
    assert clf.update(lm, vis, 0.0) == NEUTRAL


def test_reversal_counter():
    assert _reversals([0, 0.1, 0.0, 0.1, 0.0], 0.25) == 0
    assert _reversals([0, 0.3, 0.0, 0.3], 0.25) == 2
    assert _reversals([0, 0.5, 0.2, 0.6], 0.25) == 2
    assert _reversals([], 0.25) == 0


# -- trigger ------------------------------------------------------------------------------------------

def feed(trig, label, t0, t1, dt=1 / FPS):
    fired = []
    t = t0
    while t < t1 - 1e-9:
        g = trig.update(label, t)
        if g:
            fired.append((round(t, 2), g))
        t += dt
    return fired


def test_trigger_holds_before_firing():
    trig = GestureTrigger(hold_s=0.8)
    fired = feed(trig, "hands_up", 0.0, 2.0)
    assert len(fired) == 1 and fired[0][1] == "hands_up" and 0.79 <= fired[0][0] <= 0.85


def test_trigger_short_dropout_is_forgiven_long_one_resets():
    trig = GestureTrigger(hold_s=0.8, grace_s=0.25)
    assert feed(trig, "clap", 0.0, 0.5) == []
    assert feed(trig, None, 0.5, 0.6) == []  # 0.1 s of nothing
    assert [g for _, g in feed(trig, "clap", 0.6, 1.0)] == ["clap"]  # fires at ~0.8 s from the start
    trig = GestureTrigger(hold_s=0.8, grace_s=0.25)
    feed(trig, "clap", 0.0, 0.5)
    feed(trig, None, 0.5, 1.0)  # 0.5 s gap: start over
    fired = feed(trig, "clap", 1.0, 2.5)
    assert fired and fired[0][0] >= 1.79


def test_trigger_switching_pose_restarts_the_hold():
    trig = GestureTrigger(hold_s=0.8)
    feed(trig, "hands_up", 0.0, 0.6)
    fired = feed(trig, "clap", 0.6, 2.0)
    assert fired[0][1] == "clap" and fired[0][0] >= 1.39


def test_trigger_cooldown_and_neutral_rearm():
    trig = GestureTrigger(hold_s=0.8, cooldown_s=8.0, neutral_s=0.3)
    assert [g for _, g in feed(trig, "hands_up", 0.0, 20.0)] == ["hands_up"]  # held for 20 s: fires once
    assert trig.status(20.0).blocked
    # another gesture after the cooldown fires (its hold counted after the cooldown ends)
    trig = GestureTrigger(hold_s=0.8, cooldown_s=8.0)
    feed(trig, "hands_up", 0.0, 1.0)
    fired = feed(trig, "clap", 1.0, 12.0)
    assert len(fired) == 1 and fired[0][1] == "clap" and fired[0][0] >= 0.8 + 8.0 + 0.8 - 0.05
    # the same gesture again: neutral, then hold, but not before the cooldown ends
    trig = GestureTrigger(hold_s=0.8, cooldown_s=8.0, neutral_s=0.3)
    feed(trig, "wave", 0.0, 1.0)
    assert feed(trig, NEUTRAL, 1.0, 1.5) == []
    fired = feed(trig, "wave", 1.5, 12.0)
    assert len(fired) == 1 and fired[0][0] >= 8.4 + 0.4 - 0.05
    # too short a neutral does not re-arm
    trig = GestureTrigger(hold_s=0.8, cooldown_s=1.0, neutral_s=0.3)
    feed(trig, "clap", 0.0, 1.0)
    feed(trig, NEUTRAL, 1.0, 1.1)
    assert feed(trig, "clap", 1.1, 5.0) == []


def test_trigger_wave_has_a_shorter_hold():
    trig = GestureTrigger(hold_s=0.8, wave_hold_s=0.4)
    fired = feed(trig, "wave", 0.0, 1.0)
    assert fired[0][0] <= 0.45


def test_trigger_only_fires_allowed_gestures():
    trig = GestureTrigger(allowed={"wave", "shake_hand"})
    assert feed(trig, "clap", 0.0, 3.0) == []
    st = trig.status(3.0)
    assert st.candidate == "clap" and not st.allowed
    assert [g for _, g in feed(trig, "shake_hand", 3.0, 5.0)] == ["shake_hand"]
    assert feed(GestureTrigger(allowed=()), "hands_up", 0.0, 3.0) == []


def test_trigger_progress_and_cooldown_status():
    trig = GestureTrigger(hold_s=1.0, cooldown_s=8.0)
    feed(trig, "hug", 0.0, 0.5)
    assert trig.status(0.5 - 1 / FPS).progress == pytest.approx(0.47, abs=0.05)
    feed(trig, "hug", 0.5, 1.1)
    assert trig.status(1.1).cooldown_left == pytest.approx(8.0 - 0.1, abs=0.05)


# -- sender -------------------------------------------------------------------------------------------

def mock_bridge(gestures, answer=None):
    log = []

    def handler(request):
        log.append((request.method, request.url.path, request.content))
        if request.url.path == "/api/state":
            return httpx.Response(200, json={"gestures": gestures})
        if request.url.path == "/api/gesture":
            return answer(request) if answer else httpx.Response(200, json={"code": 0, "confirmed": True})
        return httpx.Response(404, json={"detail": "nope"})

    client = httpx.Client(base_url="http://bridge", transport=httpx.MockTransport(handler))
    return client, log


def test_sender_posts_only_allowed_gestures_to_api_gesture():
    client, log = mock_bridge(["wave", "shake_hand", "clap"])
    s = GestureSender("http://bridge", None, client=client)
    assert not s.send("wave")  # nothing allowed until the bridge has told us
    assert s.fetch_allowed() == ["wave", "shake_hand", "clap"]
    assert s.send("wave")
    s.join(2)
    assert s.result == ("sent", "wave")
    for name in ("hands_up", "walk", "../arms", "wave_and_turn"):
        assert not s.send(name)
    assert s.send("clap")
    s.join(2)
    s.close()
    posts = [(p, c) for m, p, c in log if m == "POST"]
    assert posts == [("/api/gesture", b'{"name":"wave"}'), ("/api/gesture", b'{"name":"clap"}')]
    assert {(m, p) for m, p, _ in log} == {("GET", "/api/state"), ("POST", "/api/gesture")}


def test_sender_reports_unconfirmed_refused_and_errors():
    answers = iter(
        [
            httpx.Response(200, json={"code": -2, "confirmed": False}),
            httpx.Response(409, json={"detail": "robot state is stale"}),
        ]
    )
    client, _ = mock_bridge(["wave"], answer=lambda r: next(answers))
    s = GestureSender("http://bridge", None, client=client)
    s.fetch_allowed()
    s.send("wave")
    s.join(2)
    assert s.result[0] == "unconfirmed"
    s.send("wave")
    s.join(2)
    assert s.result == ("refused", "wave: robot state is stale")

    def boom(request):
        raise httpx.ConnectError("connection refused")

    client, _ = mock_bridge(["wave"], answer=boom)
    s = GestureSender("http://bridge", None, client=client)
    s.fetch_allowed()
    s.send("wave")
    s.join(2)
    assert s.result[0] == "error" and "refused" in s.result[1]


def test_sender_drops_while_one_is_in_flight():
    import threading

    release = threading.Event()

    def slow(request):
        release.wait(2)
        return httpx.Response(200, json={"code": 0, "confirmed": True})

    client, log = mock_bridge(["wave", "clap"], answer=slow)
    s = GestureSender("http://bridge", None, client=client)
    s.fetch_allowed()
    assert s.send("wave")
    assert not s.send("clap")
    release.set()
    s.join(2)
    assert [p for m, p, _ in log if m == "POST"] == ["/api/gesture"]


def test_no_gesture_fires_while_the_last_one_is_unanswered():
    import threading

    release = threading.Event()

    def slow(request):
        release.wait(5)
        return httpx.Response(200, json={"code": -2, "confirmed": False})

    client, log = mock_bridge(["wave", "shake_hand"], answer=slow)
    app = PoseGestures(GestureSender("http://bridge", None, client=client), live=True)
    app.sender.fetch_allowed()
    app.refresh(0.0)
    app.trigger.cooldown_s = 1.0
    fired = []
    for i in range(int(4 * FPS)):  # wave, then shake_hand while the wave request is still in flight
        t = i / FPS
        lm, vis = human({"right": wave_arm(t)} if t < 2.0 else {"right": SHAKE})
        g = app.step((None, lm, vis), t)
        if g:
            fired.append(g)
    assert fired == ["wave"]
    assert app.trigger.status(4.0).cooldown_left > 0
    release.set()
    app.sender.join(2)
    assert app.sender.result[0] == "unconfirmed"
    assert [p for m, p, _ in log if m == "POST"] == ["/api/gesture"]


def test_gesture_list_is_fetched_off_the_frame_loop():
    import threading

    answered = threading.Event()

    def handler(request):
        answered.wait(2)
        return httpx.Response(200, json={"gestures": ["wave"]})

    client = httpx.Client(base_url="http://bridge", transport=httpx.MockTransport(handler))
    app = PoseGestures(GestureSender("http://bridge", None, client=client), live=True)
    app.refresh(0.0)  # returns at once although the bridge hasn't answered
    assert app.sender.allowed is None and app.trigger.allowed == set()
    answered.set()
    app._fetch.join(2)
    app.refresh(0.1)
    assert app.trigger.allowed == {"wave"}


def test_dry_run_never_posts():
    client, log = mock_bridge(["wave"])
    s = GestureSender("http://bridge", None, dry_run=True, client=client)
    s.fetch_allowed()
    assert s.send("wave")
    assert s.result == ("dry-run", "would send wave")
    assert [m for m, _, _ in log] == ["GET"]


# -- the whole loop against the simulator bridge (in process) ------------------------------------------

class Recorder:
    """Wraps the TestClient and logs every request the pose tool makes."""

    def __init__(self, client):
        self.client, self.log = client, []

    def get(self, path, **kw):
        kw.pop("timeout", None)  # TestClient warns about per-request timeouts
        self.log.append(("GET", path, kw.get("json")))
        return self.client.get(path, **kw)

    def post(self, path, **kw):
        self.log.append(("POST", path, kw.get("json")))
        return self.client.post(path, **kw)

    def close(self):
        pass


def play(app, pose_at, t0, seconds):
    fired = []
    for i in range(int(seconds * FPS)):
        t = t0 + i / FPS
        lm, vis = human(pose_at(t))
        g = app.step((None, lm, vis), t)
        if g:
            fired.append(g)
            app.sender.join(5)
    return fired


@pytest.fixture
def sim():
    s = SimRobot()
    yield s
    s.close()


def test_loop_against_sim_bridge(sim):
    rec = Recorder(TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits())))
    sender = GestureSender("unused", None, client=rec)
    app = PoseGestures(sender, live=False)
    app.sender.fetch_allowed()
    app.refresh(0.0)
    assert sender.allowed == ["wave", "wave_and_turn", "shake_hand"]

    # paused: recognised, but nothing posted
    assert play(app, lambda t: {"right": wave_arm(t)}, 0.0, 2.5) == ["wave"]
    assert sender.result[0] == "paused"
    assert [r for r in rec.log if r[0] == "POST"] == []

    app.live = True
    play(app, still({}), 2.5, 9.0)  # neutral through the cooldown
    assert play(app, lambda t: {"right": wave_arm(t)}, 11.5, 2.5) == ["wave"]
    assert sender.result == ("sent", "wave")
    assert sim._gesture == "wave"

    # clap and hands_up are recognised but the simulator doesn't have them: never posted
    play(app, still({"left": CLAP_L, "right": CLAP_R}), 14.0, 10.0)
    assert app.label == "clap" and not app.trigger.status(24.0).allowed
    play(app, still({"left": UP, "right": UP}), 24.0, 3.0)
    assert app.label == "hands_up"
    assert play(app, still({"right": SHAKE}), 27.0, 2.0) == ["shake_hand"]

    posts = [r for r in rec.log if r[0] == "POST"]
    assert posts == [("POST", "/api/gesture", {"name": "wave"}), ("POST", "/api/gesture", {"name": "shake_hand"})]
    assert {r[1] for r in rec.log} == {"/api/state", "/api/gesture"}
    assert any("bridge: sent shake_hand" in text for text, _ in app.overlay(29.0, 30.0))


def test_loop_reports_a_refusal(sim, monkeypatch):
    monkeypatch.setattr(sim, "gesture", lambda name: 3203)  # the robot says no
    rec = Recorder(TestClient(create_app(sim, SimCamera(sim, 160, 100), Limits())))
    app = PoseGestures(GestureSender("unused", None, client=rec), live=True)
    app.sender.fetch_allowed()
    app.refresh(0.0)
    assert play(app, still({"right": SHAKE}), 0.0, 2.0) == ["shake_hand"]
    assert app.sender.result[0] == "refused"
    assert any(text.startswith("bridge: refused shake_hand") for text, _ in app.overlay(2.0, 30.0))


def test_every_detectable_gesture_is_a_robot_gesture():
    from r1ai.backends.webrtc import GESTURE_ACTIONS

    assert set(GESTURES) <= set(GESTURE_ACTIONS)
