"""A person's head and hands, made up: what a headset would send, for a scripted player. It goes through the real Mapper, Walker and IK (G1Mirror.step). Simulation only.

The inverse of retarget.Mapper at one-to-one scale: where the player wants the robot's wrist, in Mapper's frame, to ARKit joints that Mapper turns back into just that.
Hands are a relaxed hand's 25 joints turned to the wanted orientation, no forearm (as WebXR, and as ARKit when it isn't tracking it), a pinch the thumb and index tips meeting.
"""

from __future__ import annotations

import numpy as np

import retarget as RT
import wire

J = wire.J
AR2R = RT.AR2R
# avp/tests/test_xr_server.py's hand: a left hand, relaxed, ARKit axes (x right, y up, z back), relative to the wrist
LEFT_HAND = np.array([
    (0, 0, 0), (0.038, -0.001, -0.03), (0.065, -0.002, -0.049), (0.092, 0.001, -0.068), (0.111, 0.002, -0.084),
    (0.029, 0.007, -0.03), (0.049, 0.037, -0.078), (0.065, 0.053, -0.108), (0.075, 0.058, -0.13), (0.083, 0.062, -0.15),
    (0.013, 0.01, -0.031), (0.028, 0.044, -0.08), (0.035, 0.066, -0.117), (0.039, 0.072, -0.143), (0.042, 0.078, -0.167),
    (-0.005, 0.014, -0.035), (0.008, 0.04, -0.081), (0.009, 0.062, -0.113), (0.011, 0.071, -0.138), (0.015, 0.078, -0.161),
    (-0.013, 0.012, -0.038), (-0.012, 0.031, -0.08), (-0.017, 0.048, -0.105), (-0.02, 0.053, -0.125), (-0.02, 0.059, -0.145),
])


def _rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _roty(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _local_hand(side: str) -> np.ndarray:
    """(25, 3) in the hand's own frame (RT.hand_frame): x along it, z to the thumb side."""
    p = LEFT_HAND * (1 if side == "left" else [-1, 1, 1])
    p = np.array([AR2R @ a for a in p])
    full = np.zeros((27, 3))
    full[:25] = p
    R = RT.hand_frame(full)
    return np.array([R.T @ a for a in p])


LOCAL = {s: _local_hand(s) for s in ("left", "right")}
PALM_DOWN = {"left": _rotx(np.pi / 2), "right": _rotx(-np.pi / 2)}       # thumb to the middle of the body, fingers ahead
PINCH_OPEN, PINCH_SHUT = 0.09, 0.02


def tilt_down(R: np.ndarray, angle: float) -> np.ndarray:
    """The same hand with its fingers pitched down."""
    return _roty(angle) @ R


class FakePerson:
    """Stands in the room. Neck position in the room's axes (robot axes at the start: x forward, y left, z up), heading, how far down."""

    def __init__(self, mirror, eye_z: float = 1.5):
        self.mirror = mirror
        self.mapper = mirror.map
        self.neck = np.array([0.0, 0.0, eye_z - 0.08])
        self.heading = 0.0
        self.stand_z = float(self.neck[2])

    def head(self) -> np.ndarray:
        """ARKit: position + quaternion xyzw."""
        q = np.array([0, np.sin(self.heading / 2), 0, np.cos(self.heading / 2)])
        R = RT.quat_xyzw_to_mat(q)
        g = self.mapper.g
        eye_ar = AR2R.T @ self.neck - R @ np.array([0, -g.neck_down_m, g.neck_back_m])
        return np.concatenate([eye_ar, q])

    def body_frame(self, head: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What Mapper will use for this head on this tick: shoulder centre, and the heading it's slowly following."""
        center, yaw = self.mapper.shoulder_center(head)
        if self.mapper.yaw is None:
            slow = yaw
        else:
            d = (yaw - self.mapper.yaw + np.pi) % (2 * np.pi) - np.pi
            slow = self.mapper.yaw + d * min(1.0, 0.02 / self.mapper.yaw_tau)
        return center, RT.rotz(slow)

    def hand(self, side: str, wrist_robot: np.ndarray, R_robot: np.ndarray, closed: float, center: np.ndarray, Rbody: np.ndarray, elbow_robot: np.ndarray | None = None) -> np.ndarray:
        """(27, 7) ARKit joints whose Mapper reading is this wrist target, orientation, grip and, given a forearm (as ARKit tracks most of the time), elbow."""
        g = self.mapper.g
        robot_c = np.array([g.robot_shoulder_x, 0.0, g.robot_shoulder_z])
        wrist_body = (np.asarray(wrist_robot) - robot_c) / g.scale
        local = LOCAL[side].copy()
        # the pinch: thumb tip and index tip towards each other, until the gap is what RT.pinch_closed reads as this much closed
        th, ix = J["thumbTip"], J["indexFingerTip"]
        gap_v = local[ix] - local[th]
        gap = float(np.linalg.norm(gap_v))
        want = PINCH_OPEN - float(np.clip(closed, 0, 1)) * (PINCH_OPEN - PINCH_SHUT)
        if want < gap:
            mid = (local[th] + local[ix]) / 2
            local[th], local[ix] = mid - gap_v / gap * want / 2, mid + gap_v / gap * want / 2
        body = np.asarray(wrist_body) + local @ np.asarray(R_robot).T
        out = np.zeros((27, 7))
        out[:, 6] = 1.0
        to_ar = lambda p: AR2R.T @ (Rbody @ p + center)  # noqa: E731
        out[:25, :3] = np.array([to_ar(b) for b in body])
        out[25:, :3] = out[0, :3]       # no forearm
        if elbow_robot is not None:
            out[J["forearmWrist"], :3] = to_ar(wrist_body)
            direction = (np.asarray(elbow_robot) - np.asarray(wrist_robot)) / max(float(np.linalg.norm(np.asarray(elbow_robot) - np.asarray(wrist_robot))), 1e-6)
            out[J["forearmArm"], :3] = to_ar(wrist_body + direction * 0.26)
        return out
