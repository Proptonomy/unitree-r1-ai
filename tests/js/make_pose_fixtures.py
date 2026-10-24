"""Landmark sequences and the Python pose classifier's answers, for the JS port's tests (vision-poses.test.js).

    PYTHONPATH=src:tests python tests/js/make_pose_fixtures.py   # rewrites tests/js/pose-fixtures.json

tests/test_viewer_js.py checks the committed file still matches what poses.py says, so a threshold change in
Python fails until the fixtures (and the JS port) follow.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # tests/, for landmarks.py and test_poses.py
from r1ai.mimic.poses import GestureTrigger, PoseClassifier, PoseOptions  # noqa: E402
from test_poses import (BENT_FORWARD, CLAP_APART_L, CLAP_APART_R, CLAP_L, CLAP_R, DOWN, SHAKE, SW, UP, WIDE_L,  # noqa: E402
                        WIDE_R, human, wave_arm)

FPS = 30.0
USED = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]  # the landmarks the classifier reads


def frames(pose_at, seconds, noise=0.0, **kw):
    rng = np.random.default_rng(0)
    out = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        lm, vis = human(pose_at(t), **kw)
        if noise:
            lm = lm + rng.normal(0, noise, lm.shape)
        out.append((round(t, 4), np.round(lm, 4), np.round(vis, 2)))
    return out


def scenario(name, pose_at, seconds, mirror=False, **kw):
    clf, trig = PoseClassifier(PoseOptions(mirror=mirror)), GestureTrigger()
    rows = []
    for t, lm, vis in frames(pose_at, seconds, **kw):
        label = clf.update(lm, vis, t)
        # [t, x y z of each USED landmark, visibility of each, label, gesture fired]
        rows.append([t, [float(v) for i in USED for v in lm[i]], [float(vis[i]) for i in USED], label, trig.update(label, t)])
    return {"name": name, "mirror": mirror, "frames": rows}


def still(arms):
    return lambda t: arms


def low_forward_wave(t):
    a = 0.5 * math.sin(2 * math.pi * 1.5 * t)
    return {"left": ((0.7, 0.3, -0.35), (0.75, math.sin(a), 0.6))}


def sweep(t):
    a = min(t / 0.8, 1.0) * math.pi
    return {s: ((0, k * math.sin(a), -math.cos(a)),) * 2 for s, k in (("left", 1), ("right", -1))}


def raise_then_wave(t):
    return {"right": ((0, -1, 0.3), (0, 0, 1))} if t < 0.4 else {"right": wave_arm(t - 0.4)}


def build():
    s = [
        scenario("neutral", still({}), 1.5),
        scenario("hands_up", still({"left": UP, "right": UP}), 1.5),
        scenario("hands_up_no_hips", still({"left": UP, "right": UP}), 1.5, hips_visible=False),
        scenario("right_hand_up", still({"right": UP}), 1.5),
        scenario("left_hand_up_copy", still({"left": UP}), 1.5),
        scenario("left_hand_up_mirror", still({"left": UP}), 1.5, mirror=True),
        scenario("shake_right", still({"right": SHAKE}), 1.5),
        scenario("shake_left", still({"left": SHAKE}), 1.5),
        scenario("clap", still({"left": CLAP_L, "right": CLAP_R}), 1.5),
        scenario("hug", still({"left": WIDE_L, "right": WIDE_R}), 1.5),
        scenario("one_arm_out", still({"right": WIDE_R}), 1.5),
        scenario("hand_on_head", still({"right": ((0, -0.7, 0.7), (0, 0.6, 0.2))}), 1.5),
        scenario("clap_apart", still({"left": CLAP_APART_L, "right": CLAP_APART_R}), 1.5),
        scenario("resting_forearms", still({"left": BENT_FORWARD, "right": BENT_FORWARD}), 1.5),
        scenario("wave_right_2hz", lambda t: {"right": wave_arm(t, "right", 2.0)}, 2.5),
        scenario("wave_left_3hz", lambda t: {"left": wave_arm(t, "left", 3.0)}, 2.5),
        scenario("wave_low_forward", low_forward_wave, 2.5),
        scenario("raising_both_arms", sweep, 1.5),
        scenario("raise_then_wave", raise_then_wave, 3.0),
        scenario("jitter_right_up", still({"right": UP}), 2.0, noise=0.015),
        scenario("palms_together", still({}), 1.5,
                 wrists={"left": (0.86 * SW, 0.2 * SW, -0.5 * SW), "right": (0.93 * SW, -0.31 * SW, -0.57 * SW)}),
        scenario("crossed_arms", still({}), 1.5,
                 wrists={"left": (0.77 * SW, -0.07 * SW, -0.26 * SW), "right": (0.72 * SW, -0.05 * SW, -0.42 * SW)}),
        scenario("down_then_hands_up_twice", lambda t: {} if (t % 4.0) < 1.0 else {"left": UP, "right": UP}, 12.0),
    ]
    return {"fps": FPS, "landmarks": USED, "scenarios": s}


if __name__ == "__main__":
    out = Path(__file__).with_name("pose-fixtures.json")
    out.write_text(json.dumps(build(), separators=(",", ":")))
    print("wrote", out, out.stat().st_size // 1024, "KB")
