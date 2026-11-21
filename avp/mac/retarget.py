"""A person's head and hands (ARKit frame) to G1 wrist, elbow and grip targets (robot frame).

Uses joint positions only (wrist, knuckles, forearm), never ARKit's joint axes, which differ between the hands, so a
wrong axis assumption cannot flip a hand.

Frames: ARKit world is y up, -z forward at the point where tracking started. Robot is x forward, y left, z up.
The person's shoulders come from the head: the neck is behind and below the eyes, the shoulders below the neck.

Two anchors:
- "head" (default): targets relative to the live shoulders and a slowly following heading. A person's wrist is never
  further from their shoulder than their arm is long, so scaled by the arm lengths it is always reachable. The arms
  keep their shape when the person walks, turns or bends; `crouch` carries the bend over to the robot.
- "start": relative to where the shoulders were at the start of the take. Keeps the hands' path in the room, but a
  person bending to a bed moves their wrist out of a shorter robot's reach. Tested and rejected for replay: the arms ran
  to their limits (wrist error 0.5 m).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import wire

J = wire.J
SIDES = ("left", "right")
# ARKit (x right, y up, z back) to robot (x forward, y left, z up)
AR2R = np.array([[0, 0, -1.0], [-1.0, 0, 0], [0, 1.0, 0]])


def quat_xyzw_to_mat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """MuJoCo's order (w x y z)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (R[k, j] - R[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (R[j, i] + R[i, j]) / s
        q[k + 1] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def unit(v: np.ndarray, fallback=None) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.array(fallback if fallback is not None else [1.0, 0, 0])
    return v / n


def rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def hand_frame(p: np.ndarray) -> np.ndarray:
    """The G1 wrist frame from a hand's joints in robot axes: x along the hand, z toward the thumb side, y = z x x. With
    all G1 arm joints at zero the hand points forward with the thumb up and this frame is the identity."""
    x = unit(p[J["middleFingerKnuckle"]] - p[J["wrist"]])
    across = p[J["indexFingerKnuckle"]] - p[J["littleFingerKnuckle"]]    # toward the thumb side, on either hand
    z = unit(across - across.dot(x) * x, [0, 0, 1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def pinch_closed(p: np.ndarray, open_m: float = 0.09, closed_m: float = 0.02) -> float:
    """0 open, 1 closed: the gap between thumb and index tips, or the fingers curled to the palm, whichever is more closed."""
    gap = np.linalg.norm(p[J["thumbTip"]] - p[J["indexFingerTip"]])
    pinch = (open_m - gap) / (open_m - closed_m)
    curl = (0.13 - np.linalg.norm(p[J["middleFingerTip"]] - p[J["wrist"]])) / (0.13 - 0.07)
    return float(np.clip(max(pinch, curl), 0.0, 1.0))


FINGERS = {"thumb": ("thumbKnuckle", "thumbIntermediateBase", "thumbIntermediateTip", "thumbTip"),
           "index": ("indexFingerKnuckle", "indexFingerIntermediateBase", "indexFingerIntermediateTip", "indexFingerTip"),
           "middle": ("middleFingerKnuckle", "middleFingerIntermediateBase", "middleFingerIntermediateTip", "middleFingerTip"),
           "ring": ("ringFingerKnuckle", "ringFingerIntermediateBase", "ringFingerIntermediateTip", "ringFingerTip"),
           "little": ("littleFingerKnuckle", "littleFingerIntermediateBase", "littleFingerIntermediateTip", "littleFingerTip")}
STRAIGHT, CURLED = 0.97, 0.55       # knuckle to tip over the finger's own length: straight, and fully curled


def finger_curls(p: np.ndarray) -> dict:
    """0 straight, 1 curled, for each finger: how far its tip has come towards its knuckle, whatever the size of the hand."""
    out = {}
    for finger, names in FINGERS.items():
        pts = p[[J[n] for n in names]]
        length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        out[finger] = float(np.clip((STRAIGHT - np.linalg.norm(pts[-1] - pts[0]) / max(length, 1e-6)) / (STRAIGHT - CURLED), 0.0, 1.0))
    return out


@dataclass
class Geometry:
    """The robot's side of the mapping (G1 measured from the model, sim/teleop/g1arms.py) and the person's."""
    robot_shoulder_z: float = 1.085     # with the pelvis at its standing height in the model
    robot_shoulder_x: float = 0.0
    human_arm_m: float = 0.57           # shoulder to wrist, EgoDex's body model: 0.305 + 0.265. Measure or fit it (fit_arm_length)
    robot_arm_m: float = 0.39           # G1: 0.19 upper arm + 0.20 forearm to the wrist_yaw_link
    robot_forearm_m: float = 0.184
    neck_back_m: float = 0.09           # in the head's frame, from the point between the eyes
    neck_down_m: float = 0.08
    shoulder_down_m: float = 0.12       # neck to the line between the shoulders
    # The head leans ahead of the shoulders when looking at the hands. Measured against EgoDex's body estimate on three
    # seated cloth-folding episodes: 0.09-0.11 m forward of them without this. In the heading's frame, not the head's.
    shoulder_back_m: float = 0.10
    # Bulky robot hand envelope & actuator slew limits (enabled via Geometry.for_bulky_robot() / --robot-pace):
    # Dex5 / Dex3 / Revo 2 palms sit ~8.5 cm ahead of wrist_yaw_link and are ~9-10 cm wide x 4.5 cm thick.
    palm_forward_m: float = 0.085
    min_palm_sep_m: float = 0.0         # > 0 pushes left/right wrists apart when robot palms come closer than this (e.g. 0.125 m)
    min_wrist_sep_m: float = 0.0        # > 0 enforces minimum wrist-to-wrist housing clearance (e.g. 0.11 m)
    grip_rate_s: float = 0.0            # > 0 slew-limits gripper close/open rate in 1/s (e.g. 2.2 => ~0.45 s full travel)

    @classmethod
    def for_bulky_robot(cls, human_arm_m: float = 0.57) -> "Geometry":
        return cls(human_arm_m=human_arm_m, min_palm_sep_m=0.125, min_wrist_sep_m=0.110, grip_rate_s=2.2)

    @property
    def scale(self) -> float:
        return self.robot_arm_m / self.human_arm_m


@dataclass
class Targets:
    wrist: dict       # side -> position in robot frame
    wrist_R: dict     # side -> 3x3 rotation
    elbow: dict       # side -> position, or None when the forearm wasn't seen
    closed: dict      # side -> 0..1
    tracked: dict     # side -> this frame's hand was seen (when False the last good target is held)
    body_yaw: float = 0.0
    crouch: float = 0.0     # robot metres below standing (>= 0), from how far the person's shoulders have dropped
    curls: dict = field(default_factory=dict)     # side -> finger -> 0 straight .. 1 curled

    def wrist_pose(self, side) -> tuple[np.ndarray, np.ndarray]:
        return self.wrist[side], mat_to_quat_wxyz(self.wrist_R[side])


class Mapper:
    def __init__(self, geometry: Geometry | None = None, anchor: str = "head", yaw_tau_s: float = 1.5):
        if anchor not in ("start", "head"):
            raise ValueError(f"anchor: start or head, not {anchor!r}")
        self.g = geometry or Geometry()
        self.anchor = anchor
        self.yaw_tau = yaw_tau_s
        self.yaw: float | None = None
        self.center0: np.ndarray | None = None
        self.yaw0: float | None = None
        self.last: dict = {}
        self.top_z: float | None = None       # the highest the shoulders have been: the person standing
        self.curls: dict = {}
        self.closed_state: dict[str, float] = {}

    def forget_person(self):
        """Someone else has the headset: their height and heading are their own."""
        self.yaw = self.center0 = self.yaw0 = self.top_z = None
        self.last = {}
        self.curls = {}
        self.closed_state = {}

    def neck(self, head: np.ndarray) -> np.ndarray:
        """The point the head turns about (robot axes, not anchored): it stays put when the person looks around, and the eyes don't."""
        return AR2R @ head[:3] + AR2R @ (quat_xyzw_to_mat(head[3:7]) @ np.array([0, -self.g.neck_down_m, self.g.neck_back_m]))

    def shoulder_center(self, head: np.ndarray) -> tuple[np.ndarray, float]:
        """The person's shoulder centre (robot axes, not anchored) and heading from the head pose."""
        R = quat_xyzw_to_mat(head[3:7])
        neck = self.neck(head)
        # looking straight down the forward axis has no heading left; the head's up axis has tipped forward then
        fwd, up = AR2R @ (R @ np.array([0, 0, -1.0])), AR2R @ (R @ np.array([0, 1.0, 0]))
        v = fwd[:2] + up[:2]
        yaw = float(np.arctan2(v[1], v[0])) if np.linalg.norm(v) > 1e-6 else (self.yaw or 0.0)
        center = neck - np.array([0, 0, self.g.shoulder_down_m]) - rotz(yaw) @ np.array([self.g.shoulder_back_m, 0, 0])
        return center, yaw

    def update(self, head: np.ndarray, hands: dict, dt: float = 0.02) -> Targets:
        """head: 7 (position + quaternion xyzw) in ARKit frame. hands: side -> (27x7 joints, tracked)."""
        center, yaw = self.shoulder_center(head)
        if self.yaw is None:
            self.yaw = yaw
        # the heading follows slowly: a glance is not a turn of the body
        d = (yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi
        self.yaw += d * min(1.0, dt / self.yaw_tau)
        if self.center0 is None:
            self.center0, self.yaw0 = center.copy(), self.yaw
        ref_c, ref_yaw = (self.center0, self.yaw0) if self.anchor == "start" else (center, self.yaw)
        Rb = rotz(-ref_yaw)     # robot axes to the person's body axes
        s = self.g.scale
        robot_c = np.array([self.g.robot_shoulder_x, 0.0, self.g.robot_shoulder_z])
        self.top_z = center[2] if self.top_z is None else max(self.top_z, center[2])
        out = Targets({}, {}, {}, {}, {}, float(self.yaw), crouch=float(s * (self.top_z - center[2])))
        for side in SIDES:
            joints, tracked = hands.get(side, (None, False))
            ok = joints is not None and tracked
            if ok:
                p = np.array([Rb @ (AR2R @ joints[i, :3] - ref_c) for i in range(27)])
                wrist = robot_c + s * p[J["wrist"]]
                fore = p[J["forearmWrist"]] - p[J["forearmArm"]]
                elbow = None
                if np.linalg.norm(fore) > 0.01:
                    elbow = wrist - unit(fore) * self.g.robot_forearm_m
                self.last[side] = (wrist, hand_frame(p), elbow, pinch_closed(p))
                self.curls[side] = finger_curls(p)
            held = self.last.get(side)
            if held is None:     # never seen yet: hands at rest in front of the robot
                sign = 1.0 if side == "left" else -1.0
                held = (robot_c + np.array([0.2, sign * 0.15, -0.2]), np.eye(3), None, 0.0)
            w_pos, w_R, elb, want_closed = held
            if self.g.grip_rate_s > 0.0 and dt > 0.0:
                prev_c = self.closed_state.get(side, float(want_closed))
                max_dc = self.g.grip_rate_s * dt
                want_closed = float(prev_c + np.clip(want_closed - prev_c, -max_dc, max_dc))
                self.closed_state[side] = want_closed
            out.wrist[side], out.wrist_R[side], out.elbow[side], out.closed[side] = w_pos.copy(), w_R, elb, want_closed
            out.tracked[side] = bool(ok)
            out.curls[side] = self.curls.get(side, {})
        if self.g.min_palm_sep_m > 0.0 or self.g.min_wrist_sep_m > 0.0:
            enforce_bulky_hand_clearance(out, self.g)
        return out


def enforce_bulky_hand_clearance(out: Targets, g: Geometry) -> None:
    """Keep bulky robot palms and wrist housings from colliding when scaled human hands come within a few centimetres."""
    wl, wr = out.wrist["left"], out.wrist["right"]
    pl = wl + out.wrist_R["left"][:, 0] * g.palm_forward_m
    pr = wr + out.wrist_R["right"][:, 0] * g.palm_forward_m

    for a, b, min_sep in ((pl, pr, g.min_palm_sep_m), (out.wrist["left"], out.wrist["right"], g.min_wrist_sep_m)):
        if min_sep <= 0.0:
            continue
        diff = a - b
        dist = float(np.linalg.norm(diff))
        if dist < min_sep:
            axis = diff / dist if dist > 1e-4 else np.array([0.0, 1.0, 0.0])  # +y is left, -y is right
            push = 0.5 * (min_sep - dist) * axis
            out.wrist["left"] = out.wrist["left"] + push
            out.wrist["right"] = out.wrist["right"] - push
            if out.elbow["left"] is not None:
                out.elbow["left"] = out.elbow["left"] + 0.35 * push
            if out.elbow["right"] is not None:
                out.elbow["right"] = out.elbow["right"] - 0.35 * push
            pl = out.wrist["left"] + out.wrist_R["left"][:, 0] * g.palm_forward_m
            pr = out.wrist["right"] + out.wrist_R["right"][:, 0] * g.palm_forward_m


def fit_arm_length(left: np.ndarray, right: np.ndarray, head: np.ndarray, g: Geometry | None = None) -> float:
    """The person's arm length from a take: the 99th percentile of the shoulder to wrist distance (people straighten
    their arms now and then). Arrays are aligned samples: (N, 27, 7), (N, 27, 7), (N, 7)."""
    m = Mapper(g or Geometry())
    half = 0.19             # half the shoulder width, a person's
    dists = []
    for i in range(len(head)):
        c, yaw = m.shoulder_center(head[i])
        lat = rotz(yaw) @ np.array([0, 1.0, 0])
        dists.append(np.linalg.norm(AR2R @ left[i, 0, :3] - (c + half * lat)))
        dists.append(np.linalg.norm(AR2R @ right[i, 0, :3] - (c - half * lat)))
    return float(np.clip(np.percentile(dists, 99), 0.48, 0.66))


def fit_arm_length_tracks(tr: wire.Tracks, g: Geometry | None = None) -> float:
    """Time-aligned arm-length estimate from asynchronous ARKit streams (120 Hz hands vs ~81 Hz head)."""
    th = tr.t.get("head")
    if th is None or len(th) < 10:
        return (g or Geometry()).human_arm_m
    m = Mapper(g or Geometry())
    half = 0.19
    dists = []
    step = max(1, len(th) // 500)
    for ih in range(0, len(th), step):
        if not tr.tracked["head"][ih]:
            continue
        t_now = float(th[ih])
        c, yaw = m.shoulder_center(tr.pose["head"][ih])
        lat = rotz(yaw) @ np.array([0, 1.0, 0])
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ts = tr.t.get(side)
            if ts is None or not len(ts):
                continue
            j = int(np.searchsorted(ts, t_now, side="right")) - 1
            if j >= 0 and abs(t_now - float(ts[j])) < 0.04 and tr.tracked[side][j]:
                dists.append(float(np.linalg.norm(AR2R @ tr.pose[side][j, 0, :3] - (c + sign * half * lat))))
    if len(dists) < 10:
        return (g or Geometry()).human_arm_m
    return float(np.clip(np.percentile(dists, 95), 0.50, 0.66))
