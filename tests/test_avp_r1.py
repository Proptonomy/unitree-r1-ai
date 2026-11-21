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


def test_stop_tracker_fires_on_increment_and_resets_per_peer():
    st = T.StopTracker()
    assert st.check(("10.0.0.5", 5444), 0) is False
    assert st.check(("10.0.0.5", 5444), 0) is False
    assert st.check(("10.0.0.5", 5444), 1) is True
    assert st.check(("10.0.0.5", 5444), 1) is False             # repeated UDP status does not spam /api/stop
    assert st.check(("10.0.0.5", 5444), 2) is True
    assert st.check(("10.0.0.9", 5444), 2) is False             # new peer establishes its own baseline


def test_headset_walker_pad_and_step_follow_safety():
    w = T.HeadsetWalker()
    assert w.step(False, "pad", (0.3, 0.0, 0.0), HEAD, 0.066) is None
    assert w.step(True, "pad", (float("nan"), 0.0, 0.0), HEAD, 0.066) is None
    cmd = w.step(True, "pad", (9.0, -9.0, 9.0), HEAD, 0.066)
    assert cmd == (T.VX_MAX, -T.VY_MAX, T.WZ_MAX)

    # Step-follow: standing still emits nothing; crouching > 12 cm emits nothing; stepping 0.30 m forward (-z ARKit) walks forward
    assert w.step(True, "steps", (0.0, 0.0, 0.0), HEAD, 0.066) is None
    assert w.step(True, "steps", (0.0, 0.0, 0.0), HEAD, 0.066) is None
    crouched = np.array([0.0, 1.35, -0.35, 0, 0, 0, 1], float)  # 20 cm below 1.55 m standing height
    assert w.step(True, "steps", (0.0, 0.0, 0.0), crouched, 0.066) is None
    stepped = np.array([0.0, 1.55, -0.32, 0, 0, 0, 1], float)   # 32 cm forward in ARKit (-z)
    sc = w.step(True, "steps", (0.0, 0.0, 0.0), stepped, 0.066)
    assert sc is not None and sc[0] > 0.15 and abs(sc[1]) < 1e-6

    # ARKit relocalisation jump (> 0.8 m in one tick) shifts origin instead of commanding a walk
    jumped = np.array([0.0, 1.55, -1.80, 0, 0, 0, 1], float)
    assert w.step(True, "steps", (0.0, 0.0, 0.0), jumped, 0.066) is None


def test_walk_arm_arbiter_pauses_arms_on_real_r1_air_and_keeps_both_in_sim():
    sim_arb = T.WalkArmArbiter("auto", backend="sim")
    tgt, rel = sim_arb.decide(10.0, (0.25, 0.0, 0.0), {"left_elbow": 0.5})
    assert tgt == {"left_elbow": 0.5} and rel is False

    air_arb = T.WalkArmArbiter("auto", backend="webrtc", settle_s=0.3)
    tgt, rel = air_arb.decide(10.0, (0.25, 0.0, 0.0), {"left_elbow": 0.5})
    assert tgt == {} and rel is True                            # releases arms once so FSM 830 can walk
    tgt2, rel2 = air_arb.decide(10.2, None, {"left_elbow": 0.5})
    assert tgt2 == {} and rel2 is False                         # still settling
    tgt3, rel3 = air_arb.decide(11.0, None, {"left_elbow": 0.5})
    assert tgt3 == {"left_elbow": 0.5} and rel3 is False        # resumes arm tracking after walk settles


def test_fpv_relay_serves_headset_and_forbids_unauthorised_peers():
    import asyncio

    async def go():
        relay = T.FpvRelay("http://127.0.0.1:1", backend="sim", port=0, allowed_ip_fn=lambda: "10.0.0.77")
        await relay.start()
        relay.jpeg = b"\xff\xd8\xff\xd9"
        relay.telemetry = {"backend": "sim", "mode": "walking", "battery": 91, "tilt_deg": 1.4}
        try:
            # Loopback is allowed for local inspection
            async with httpx.AsyncClient(trust_env=False) as hc:
                r = await hc.get(f"http://127.0.0.1:{relay.port}/frame.jpg")
                assert r.status_code == 200 and r.content == b"\xff\xd8\xff\xd9"
                assert r.headers["X-Robot-Mode"] == "walking" and r.headers["X-Robot-Battery"] == "91"
                rj = await hc.get(f"http://127.0.0.1:{relay.port}/telemetry.json")
                assert rj.status_code == 200 and rj.json()["battery"] == 91
            # Non-loopback IP Check
            assert relay._ip_allowed("10.0.0.77") is True
            assert relay._ip_allowed("10.0.0.88") is False
        finally:
            await relay.close()

    asyncio.run(go())
