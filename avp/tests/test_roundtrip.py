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


if __name__ == "__main__":
    test_mapper_is_left_right_correct()
    test_hidden_hand_holds_its_last_target()
    test_roundtrip()
    print("OK")
