"""The retargeter against known answers, no headset. Run with the simulator's Python:

    sim/household/.venv/bin/python avp/tests/test_roundtrip.py

Pose the G1's arm, build the person who would have made that pose (the inverse of Mapper's scaling, in ARKit's frame with
joints where ARKit puts them), run Mapper and the IK, and compare. Passing means the frames, signs and scaling are
consistent with each other and with ARKit's joint layout. It cannot show how real tracking noise behaves: that needs a
headset take.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from g1arms import G1Arms  # noqa: E402

import retarget as RT  # noqa: E402
import wire  # noqa: E402

J = wire.J


def person_from_robot(wrist_pos, wrist_R, elbow_pos, g: RT.Geometry, side: str, head_ar: np.ndarray) -> np.ndarray:
    """The 27 joints in ARKit's frame of the person whose scaled wrist is at the G1 pose (heading 0)."""
    m = RT.Mapper(g)
    center, _ = m.shoulder_center(head_ar)
    robot_c = np.array([g.robot_shoulder_x, 0, g.robot_shoulder_z])
    wrist_r = center + (wrist_pos - robot_c) / g.scale
    x, y, z = wrist_R[:, 0], wrist_R[:, 1], wrist_R[:, 2]    # along the hand, -, thumb side
    fore = RT.unit(wrist_pos - elbow_pos)
    joints_r = np.tile(wrist_r, (27, 1))
    for f, (name, across) in enumerate([("index", 0.025), ("middle", 0.0), ("ring", -0.02), ("little", -0.04)]):
        for k, dist in zip(("FingerMetacarpal", "FingerKnuckle", "FingerIntermediateBase", "FingerIntermediateTip", "FingerTip"),
                           (0.04, 0.09, 0.125, 0.15, 0.17)):
            joints_r[J[name + k]] = wrist_r + dist * x + across * z
    for k, dist, up in zip(("thumbKnuckle", "thumbIntermediateBase", "thumbIntermediateTip", "thumbTip"),
                           (0.03, 0.05, 0.08, 0.10), (0.03, 0.05, 0.07, 0.08)):
        joints_r[J[k]] = wrist_r + dist * x + up * z
    joints_r[J["forearmArm"]] = wrist_r - 0.09 * fore
    out = np.zeros((27, 7))
    out[:, 6] = 1.0
    out[:, :3] = joints_r @ RT.AR2R          # robot axes back to ARKit axes (AR2R is a rotation: its transpose inverts)
    return out


def check_pose(q_left, q_right, head_quat=(0, 0, 0, 1)):
    ik = G1Arms()
    d = ik.d
    d.qpos[ik.qa["left"]] = q_left
    d.qpos[ik.qa["right"]] = q_right
    mujoco.mj_kinematics(ik.m, d)
    truth = {s: (d.xpos[ik.wrist[s]].copy(), d.xmat[ik.wrist[s]].reshape(3, 3).copy(), d.xpos[ik.elbow[s]].copy()) for s in RT.SIDES}
    g = RT.Geometry()
    head = np.array([0.1, 1.55, -0.2, *head_quat], float)
    hands = {s: (person_from_robot(*truth[s], g, s, head), True) for s in RT.SIDES}
    tg = RT.Mapper(g).update(head, hands)
    # the mapper must return the same wrist target it was built from
    pelvis = np.array([0, 0, 0.793])
    d.qpos[ik.qa["left"]] = 0
    d.qpos[ik.qa["right"]] = 0
    out = {}
    for s in RT.SIDES:
        map_err = np.linalg.norm(tg.wrist[s] - truth[s][0])
        rot_err = np.degrees(np.arccos(np.clip((np.trace(tg.wrist_R[s].T @ truth[s][1]) - 1) / 2, -1, 1)))
        out[s] = {"map_mm": map_err * 1000, "rot_deg": rot_err}
    wrists = {s: tg.wrist_pose(s) for s in RT.SIDES}
    # warm start like a stream would: many small solves toward the pose
    ik.solve(pelvis, 0.0, wrists, tg.elbow, iters=80)
    for s in RT.SIDES:
        out[s]["ik_mm"] = np.linalg.norm(d.xpos[ik.wrist[s]] - truth[s][0]) * 1000
        out[s]["elbow_mm"] = np.linalg.norm(d.xpos[ik.elbow[s]] - truth[s][2]) * 1000
    return out


POSES = {
    # shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw
    "zero": ([0] * 7, [0] * 7),
    "reach_forward": ([-0.8, 0.2, 0, 0.3, 0, 0, 0], [-0.8, -0.2, 0, 0.3, 0, 0, 0]),
    "reach_down_at_bed": ([-0.3, 0.25, 0.1, 0.4, 0.3, -0.3, 0], [-0.3, -0.25, -0.1, 0.4, -0.3, -0.3, 0]),
    "asymmetric": ([-1.2, 0.6, 0.4, 0.8, 0.5, 0.2, 0.2], [0.1, -0.2, -0.3, 0.9, -0.4, -0.2, -0.1]),
    "hands_inward": ([-0.5, 0.1, 0.6, 1.0, 0, 0, 0], [-0.5, -0.1, -0.6, 1.0, 0, 0, 0]),
}


def test_roundtrip():
    worst = {"map_mm": 0.0, "rot_deg": 0.0, "ik_mm": 0.0, "elbow_mm": 0.0}
    for name, (ql, qr) in POSES.items():
        r = check_pose(ql, qr)
        for s, v in r.items():
            print(f"{name:20s} {s:5s} " + " ".join(f"{k}={x:7.2f}" for k, x in v.items()))
            for k in worst:
                worst[k] = max(worst[k], v[k])
    print("worst", {k: round(v, 2) for k, v in worst.items()})
    assert worst["map_mm"] < 1, "the mapper does not invert the person we built"
    assert worst["rot_deg"] < 1, "hand orientation is off"
    assert worst["ik_mm"] < 25, "the IK misses reachable wrists"
    assert worst["elbow_mm"] < 90, "the elbow is on the wrong side"


def test_mapper_is_left_right_correct():
    """A person's left hand, to their left in ARKit's frame (-x is left there: x right), lands on the robot's +y."""
    g = RT.Geometry()
    head = np.array([0, 1.6, 0, 0, 0, 0, 1], float)
    def hand(x, y, z):
        j = np.zeros((27, 7))
        j[:, :3] = [x, y, z]
        j[:, 6] = 1
        j[J["middleFingerKnuckle"], :3] = [x, y, z - 0.09]
        j[J["indexFingerKnuckle"], :3] = [x, y + 0.03, z - 0.09]
        j[J["littleFingerKnuckle"], :3] = [x, y - 0.04, z - 0.08]
        j[J["forearmArm"], :3] = [x, y, z + 0.09]
        return j
    hands = {"left": (hand(-0.25, 1.1, -0.35), True), "right": (hand(0.25, 1.1, -0.35), True)}
    tg = RT.Mapper(g).update(head, hands)
    assert tg.wrist["left"][1] > 0.1, tg.wrist["left"]
    assert tg.wrist["right"][1] < -0.1, tg.wrist["right"]
    assert tg.wrist["left"][0] > 0.05, "forward (-z in ARKit) must be +x on the robot"
    assert np.allclose(tg.wrist_R["left"][:, 0], [1, 0, 0], atol=0.2), tg.wrist_R["left"]
    assert np.allclose(tg.wrist_R["left"][:, 2], [0, 0, 1], atol=0.3), "thumb up: z up"


def test_hidden_hand_holds_its_last_target():
    g = RT.Geometry()
    head = np.array([0, 1.6, 0, 0, 0, 0, 1], float)
    m = RT.Mapper(g)
    j = np.zeros((27, 7))
    j[:, :3] = [-0.25, 1.1, -0.35]
    j[:, 6] = 1
    j[J["middleFingerKnuckle"], :3] = [-0.25, 1.1, -0.44]
    a = m.update(head, {"left": (j, True), "right": (None, False)})
    b = m.update(head, {"left": (j * 5, False), "right": (None, False)})
    assert np.allclose(a.wrist["left"], b.wrist["left"])
    assert b.tracked["left"] is False


def test_in_bag_corner_pull_bridging_and_causal_observation():
    """When one hand loses ARKit tracking inside a pillowcase (including ARKit's trailing tracked=False loss packet) while
    the other hand holds the case corner from outside, export_lerobot keeps observation.state strictly causal (seen=0, no
    future coordinates) while bridging the supervised action target smoothly with closed grip."""
    import export_lerobot as EX
    import g1_live as L
    import linen
    import mujoco

    assert linen.FOAM_LONG.case_size == (0.60, 0.40) and linen.FOAM.case_size == (0.40, 0.60)
    tr = wire.Tracks(source="arkit")
    ts_h = np.linspace(0.0, 2.0, 61)
    head = np.tile([0.0, 1.55, 0.0, 0.0, 0.0, 0.0, 1.0], (len(ts_h), 1))
    tr.t["head"], tr.pose["head"], tr.tracked["head"] = ts_h, head, np.ones(len(ts_h), bool)

    def open_or_pinch(pos_xyz, closed=False):
        p = np.zeros((27, 7))
        p[:, :3] = pos_xyz
        p[:, 6] = 1.0
        p[J["middleFingerKnuckle"], :3] = np.array(pos_xyz) + [0.0, 0.0, -0.09]
        p[J["indexFingerKnuckle"], :3] = np.array(pos_xyz) + [-0.03, 0.02, -0.08]
        p[J["littleFingerKnuckle"], :3] = np.array(pos_xyz) + [0.03, -0.02, -0.08]
        p[J["thumbTip"], :3] = np.array(pos_xyz) + [0.0, 0.01, -0.09]
        p[J["indexFingerTip"], :3] = np.array(pos_xyz) + [0.0, (0.015 if closed else 0.095), -0.09]
        p[J["middleFingerTip"], :3] = np.array(pos_xyz) + [0.0, 0.0, (-0.06 if closed else -0.15)]
        p[J["forearmArm"], :3] = np.array(pos_xyz) + [0.0, -0.05, 0.18]
        return p

    # Left outer hand clamps case corner closed throughout [0, 2.0s]
    tr.t["left"] = ts_h.copy()
    tr.pose["left"] = np.array([open_or_pinch([-0.22, 1.10, -0.42], closed=True) for _ in ts_h])
    tr.tracked["left"] = np.ones(len(ts_h), bool)
    tr.mask["left"] = np.full(len(ts_h), (1 << 27) - 1, np.uint32)

    # Right inner hand enters at t=0.5s (followed by ARKit's tracked=False loss packet at 0.52s), pulls 0.35m down to corner at t=1.5s
    r_t, r_p, r_tr = [], [], []
    for t in np.linspace(0.0, 0.5, 16):
        r_t.append(t); r_p.append(open_or_pinch([0.20, 1.25, -0.35], closed=False)); r_tr.append(True)
    r_t.append(0.52); r_p.append(np.zeros((27, 7))); r_tr.append(False)  # ARKit loss packet before silence
    for t in np.linspace(1.5, 2.0, 16):
        r_t.append(t); r_p.append(open_or_pinch([0.20, 0.90, -0.52], closed=True)); r_tr.append(True)
    tr.t["right"] = np.array(r_t)
    tr.pose["right"] = np.array(r_p)
    tr.tracked["right"] = np.array(r_tr, bool)
    tr.mask["right"] = np.full(len(r_t), (1 << 27) - 1, np.uint32)

    pulls = L.detect_in_bag_pulls(tr)
    assert len(pulls["right"]) == 1 and pulls["right"][0]["disp_m"] > 0.30

    m = L.build_scene()
    ik = L.ArmIK(m)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    robot = L.G1M.G1(m)
    robot.place(d, 0.0, 0.0, 0.0)
    d.qpos[robot.root_q + 2] = 0.793
    d.qpos[robot.qadr[:15]] = 0.0
    standing = d.qpos.copy()

    rows = EX.take_rows(tr, ik, standing, RT.Geometry.human_arm_m, bridge_in_bag=True)
    mid_idx = 30  # t = 1.0s (mid-occlusion)
    r_seen_col = EX.state_names().index("right.seen")
    assert rows["observation.state"][mid_idx, r_seen_col] == 0.0, "observation.state must remain seen=0 during occlusion"
    assert rows["action"][mid_idx, -2] >= 0.85, "bridged right grip action must stay closed during corner pull"

    # Causality check: changing the future exit pose (t >= 1.5s) MUST NOT change observation.state at t = 1.0s
    tr2 = wire.Tracks(source="arkit", t={k: v.copy() for k, v in tr.t.items()},
                      pose={k: v.copy() for k, v in tr.pose.items()},
                      tracked={k: v.copy() for k, v in tr.tracked.items()},
                      mask={k: v.copy() for k, v in tr.mask.items()})
    tr2.pose["right"][-16:, :, :3] += 0.25
    rows2 = EX.take_rows(tr2, ik, standing, RT.Geometry.human_arm_m, bridge_in_bag=True)
    assert np.allclose(rows["observation.state"][:40], rows2["observation.state"][:40]), "future exit leaked into causal observation!"


def test_bulky_hand_clearance_grip_slew_and_async_arm_fit():
    g = RT.Geometry.for_bulky_robot(human_arm_m=0.58)
    m = RT.Mapper(g)
    head = np.array([0.0, 1.60, 0.0, 0.0, 0.0, 0.0, 1.0], float)

    def hand_at(x, y, z, closed=False):
        p = np.zeros((27, 7))
        p[:, :3] = [x, y, z]
        p[:, 6] = 1.0
        p[J["middleFingerKnuckle"], :3] = [x, y, z - 0.09]
        p[J["indexFingerKnuckle"], :3] = [x - 0.02, y + 0.02, z - 0.08]
        p[J["littleFingerKnuckle"], :3] = [x + 0.02, y - 0.02, z - 0.08]
        p[J["thumbTip"], :3] = [x, y + 0.01, z - 0.09]
        p[J["indexFingerTip"], :3] = [x, y + (0.015 if closed else 0.095), z - 0.09]
        p[J["middleFingerTip"], :3] = [x, y, z - (0.06 if closed else -0.15)]
        p[J["forearmArm"], :3] = [x, y - 0.04, z + 0.18]
        return p

    # Two bare human hands 3 cm apart (-0.015 vs +0.015 in ARKit x): bulky robot palms must separate to >= 12.5 cm
    tg0 = m.update(head, {"left": (hand_at(-0.015, 1.15, -0.40, False), True),
                          "right": (hand_at(0.015, 1.15, -0.40, False), True)}, dt=0.033)
    pl = tg0.wrist["left"] + tg0.wrist_R["left"][:, 0] * g.palm_forward_m
    pr = tg0.wrist["right"] + tg0.wrist_R["right"][:, 0] * g.palm_forward_m
    assert np.linalg.norm(pl - pr) >= g.min_palm_sep_m - 1e-6
    assert np.linalg.norm(tg0.wrist["left"] - tg0.wrist["right"]) >= g.min_wrist_sep_m - 1e-6

    # Instantaneous human pinch on next 33 ms tick is slew-limited by grip_rate_s (2.2 * 0.033 = 0.0726, not jumping straight to 1.0)
    tg1 = m.update(head, {"left": (hand_at(-0.20, 1.15, -0.40, True), True),
                          "right": (hand_at(0.20, 1.15, -0.40, False), True)}, dt=0.033)
    assert 0.05 < (tg1.closed["left"] - tg0.closed["left"]) <= g.grip_rate_s * 0.033 + 1e-6
    assert tg1.closed["left"] < 0.25

    # Asynchronous 120 Hz hands vs 80 Hz head while walking: fit_arm_length_tracks stays accurate (~0.58 m, not 0.80 m)
    tr = wire.Tracks(source="arkit")
    th = np.linspace(0.0, 4.0, 321)   # 80 Hz
    tl = np.linspace(0.0, 4.0, 481)   # 120 Hz
    tr.t["head"] = th
    tr.pose["head"] = np.array([[0.3 * t, 1.60, -0.2 * t, 0, 0, 0, 1] for t in th])
    tr.tracked["head"] = np.ones(len(th), bool)
    for side, sx in (("left", -0.19), ("right", 0.19)):
        tr.t[side] = tl
        tr.pose[side] = np.array([hand_at(0.3 * t + sx, 1.35, -0.2 * t - 0.36) for t in tl])
        tr.tracked[side] = np.ones(len(tl), bool)
    fitted = RT.fit_arm_length_tracks(tr)
    assert 0.52 <= fitted <= 0.60, fitted


if __name__ == "__main__":
    test_mapper_is_left_right_correct()
    test_hidden_hand_holds_its_last_target()
    test_in_bag_corner_pull_bridging_and_causal_observation()
    test_bulky_hand_clearance_grip_slew_and_async_arm_fit()
    test_roundtrip()
    print("OK")
