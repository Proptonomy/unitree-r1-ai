"""avp/mac/r1_teleop.py: what it sends to the bridge, and when it refuses. No robot, no bridge process."""

import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avp/mac"))
import r1_teleop as T  # noqa: E402
import retarget as RT  # noqa: E402
import wire  # noqa: E402

J = wire.J
HEAD = np.array([0, 1.55, 0, 0, 0, 0, 1], float)   # standing at the origin, looking along -z (ARKit forward)


def client(backend):
    return httpx.Client(base_url="http://bridge", transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json={"robot": {"backend": backend}})))


def test_refuses_a_bridge_that_is_not_the_simulator():
    with pytest.raises(SystemExit, match="not the simulator"):
        T.check_target(client("webrtc"), allow_robot=False)
    with pytest.raises(SystemExit, match="not the simulator"):
        T.check_target(client(None), allow_robot=False)
    assert T.check_target(client("sim"), allow_robot=False) == "sim"
    assert T.check_target(client("webrtc"), allow_robot=True) == "webrtc"


def test_no_bridge_is_a_clear_refusal():
    def down(req):
        raise httpx.ConnectError("refused")
    with pytest.raises(SystemExit, match="No bridge"):
        T.check_target(httpx.Client(base_url="http://bridge", transport=httpx.MockTransport(down)), allow_robot=False)


def arm(side, wrist_r, elbow_r):
    """27 joints in ARKit's frame, from a wrist and elbow given in the person's body frame (forward, left, up) about the shoulders."""
    m = RT.Mapper()
    center, _ = m.shoulder_center(HEAD)
    wrist = center + np.array(wrist_r)
    fore = RT.unit(np.array(elbow_r) - np.array(wrist_r))
    joints = np.zeros((27, 7))
    joints[:, 6] = 1
    joints[:, :3] = RT.AR2R.T @ wrist
    joints[J["forearmArm"], :3] = RT.AR2R.T @ (wrist + 0.09 * fore)
    return joints


def test_directions_of_a_forward_reach_and_left_is_left():
    # Left upper arm hanging straight down from the left shoulder, forearm straight forward
    s = T.HALF_SHOULDER_M
    elbow, wrist = np.array([0, s, -0.305]), np.array([0.265, s, -0.305])
    f = T.Follower()
    f.mapper.yaw = 0.0
    upper, fore = T.arm_dirs("left", HEAD, arm("left", wrist, elbow), f.mapper)
    assert np.allclose(fore, [1, 0, 0], atol=1e-6)
    assert np.allclose(upper, [0, 0, -1], atol=1e-6)
    # the right arm's joints stay out of it: a right hand gives right joints
    tgt = f.targets(HEAD, {"left": (arm("left", wrist, elbow), True), "right": (None, False)}, 0.066)
    assert tgt and all(k.startswith("left_") for k in tgt)


def test_lost_hand_or_no_forearm_sends_nothing():
    f = T.Follower()
    assert f.targets(HEAD, {"left": (None, False), "right": (None, False)}, 0.066) == {}
    no_forearm = np.zeros((27, 7))
    no_forearm[:, 6] = 1
    no_forearm[:, :3] = [0, 1.0, -0.3]
    assert f.targets(HEAD, {"left": (no_forearm, True), "right": (None, False)}, 0.066) == {}


def test_targets_stay_finite_and_in_the_arm_limits():
    from r1ai.joints import SOFT_LIMITS
    s = T.HALF_SHOULDER_M
    f = T.Follower()
    rng = np.random.default_rng(0)
    for _ in range(50):
        e = np.array([0, s, 0]) + RT.unit(rng.normal(size=3)) * 0.305
        w = e + RT.unit(rng.normal(size=3)) * 0.265
        for k, v in f.targets(HEAD, {"left": (arm("left", w, e), True)}, 0.066).items():
            assert np.isfinite(v)
            lo, hi = SOFT_LIMITS[k]
            assert lo - 1e-6 <= v <= hi + 1e-6, (k, v)
