"""Pressing a button with the R1 AIR's right hand: arm motions for MotionLoader, and the frames they use.

The AIR has four motors per arm (shoulder pitch, roll, yaw and elbow) and no wrist, waist or head motors,
and over Wi-Fi it can't stream arm angles. A press is therefore a whole custom motion, computed here and
installed with ``backend.create_custom_motion(name, spec)`` (Rooted mode), then played with
``backend.play_taught(name)``. This module never talks to the robot.

Body frame (every point here): x forward, y left, z up, in metres. The origin is on the floor straight below
the pelvis while the robot stands in its normal crouch, so z is the height above the floor. The simulator's
robot pose (x, y, heading) is that same point on its floor map.

The hand point is the right hand's contact point: the URDF ``right_wrist_roll`` frame plus the 8 cm hand
segment along the forearm that ``kinematics.keypoints`` also uses (``right_hand``). The AIR has no hand
motors, so this is the front of the fist / the knuckles, at the end of the forearm.

A press: from rest the right arm rises to ``approach_body`` (APPROACH_GAP_M short of the button face), pushes
straight along +x to ``contact_body`` (``push_m`` past the face), holds HOLD_S, comes straight back to the
approach point and returns to rest; 4.5-6 s in all (each phase as quick as MAX_SPEED/MAX_ACCEL allow). The
left arm stays at rest throughout.

Where it reaches: the arm is short (shoulder ~0.89 m above the floor, hand ~0.35 m from it) and ``contact_body``
spends push_m of that, so reach_box() is small: button faces 0.24-0.30 m ahead, 0.06-0.18 m right of the
centre line, 0.82-1.02 m high. The simulator keeps the robot's centre 0.25 m from walls, so there a face must be
at x >= ~0.26 m: aim the walk at reach_centre() (0.27, -0.12, 0.92).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import kinematics
from .custom_motions import REST, _ease, _pose
from .joints import SOFT_LIMITS

# -- frames ---------------------------------------------------------------------------
# The sim's standing crouch (sim_r1air._joints): hip pitch, knee, ankle pitch.
_STAND_LEGS = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363}


def _pelvis_height() -> float:
    q: Dict[str, float] = {}
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        q.update({side + "_" + k: v for k, v in _STAND_LEGS.items()})
        q[side + "_hip_roll"], q[side + "_ankle_roll"] = 0.03 * sgn, -0.03 * sgn
    kp = kinematics.keypoints(q)
    return -float(kp["left_foot"][2])  # the sole (the foot keypoint is at sole height)


PELVIS_HEIGHT_M = _pelvis_height()  # ~0.69 m: pelvis above the floor while standing
HAND_LINK = "right_wrist_roll"

ARM = ("right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow")
# The soft limits, narrowed to a pressing arm's sane range: no overhead or behind-the-back branches, no yaw end stops.
_LO = np.maximum([SOFT_LIMITS[n][0] for n in ARM], [-2.4, -1.0, -1.0, -0.9])
_HI = np.minimum([SOFT_LIMITS[n][1] for n in ARM], [0.4, 0.2, 1.0, 1.5])
# REST in custom_motions is (pitch, outward roll, yaw, elbow); the right arm's roll and yaw are mirrored.
REST_RIGHT = np.array([REST[0], -REST[1], -REST[2], REST[3]])

APPROACH_GAP_M = 0.04  # the hand stops this far in front of the button face before it pushes
MAX_PUSH_M = 0.10
HOLD_S = 0.4
MIN_CLEARANCE_M = 0.02  # on top of kinematics.clearance's capsule radii, as the show motions use
_IK_TOL = 0.002  # m


def _q_full(q4: Sequence[float]) -> Dict[str, float]:
    """The joint dict of a press pose: right arm q4 (URDF signs), left arm at REST."""
    q = {"left_shoulder_pitch": REST[0], "left_shoulder_roll": REST[1], "left_shoulder_yaw": REST[2], "left_elbow": REST[3]}
    q.update({n: float(v) for n, v in zip(ARM, q4)})
    return q


def hand_point(q: Dict[str, float]) -> np.ndarray:
    """The right hand's contact point (x forward, y left, z up above the floor) in the body frame, metres.

    ``q`` holds joint angles by URDF name (missing ones are 0). The point is the ``right_wrist_roll`` frame
    of ``kinematics.frames`` plus the 8 cm hand segment along the forearm (kinematics._HAND_OFFSET): the end
    of the forearm/hand link, where the knuckles touch the button.
    """
    r, p = kinematics.frames(q)[HAND_LINK]
    out = p + r @ kinematics._HAND_OFFSET
    out[2] += PELVIS_HEIGHT_M
    return out


_CHAIN = kinematics._ARM_CHAINS["right"]
_UP = np.array([0.0, 0.0, PELVIS_HEIGHT_M])


def _rot(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


_AXES = [int(np.argmax(np.abs(ax))) for _, _, ax in _CHAIN[:4]]
assert all(float(_CHAIN[i][2][_AXES[i]]) == 1.0 for i in range(4))  # unit +x/+y/+z axes, as in the URDF


def _fk(q4: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Fast hand point and forearm direction for the right arm (same result as hand_point)."""
    r, p = np.eye(3), np.zeros(3)
    for i, (r_fix, p_fix, _) in enumerate(_CHAIN):
        p = p + r @ p_fix
        r = r @ r_fix
        if i < 4:
            r = r @ _rot(_AXES[i], float(q4[i]))
    return p + r @ kinematics._HAND_OFFSET + _UP, r[:, 0]


# -- IK ---------------------------------------------------------------------------------
# One redundant DOF: lean toward a natural "fist forward" arm, forearm pointing along the push.
# Elbow a little out, upper arm not twisted: one consistent family of arm shapes across the reach box.
_PREF = np.array([-1.2, -0.3, 0.0, 0.5])
_W_POSTURE = np.array([0.003, 0.02, 0.03, 0.002])
_W_FOREARM = 0.02
_SEEDS = ([-1.2, -0.3, 0.0, 0.5], [-0.7, -0.3, 0.0, 0.2], [-1.8, -0.3, 0.0, 0.9], [-1.2, 0.1, -0.4, 0.6], [-1.2, -0.7, 0.5, 0.4])


def _residual(q: np.ndarray, target: np.ndarray, q_ref: Optional[np.ndarray], reg: float = 1.0) -> np.ndarray:
    hand, fore = _fk(q)
    parts = [hand - target, reg * _W_FOREARM * (fore - np.array([1.0, 0.0, 0.0])), reg * _W_POSTURE * (q - _PREF)]
    if q_ref is not None:
        parts.append(reg * 0.02 * (q - q_ref))
    return np.concatenate(parts)


def _solve(target: np.ndarray, seed: Sequence[float], q_ref: Optional[np.ndarray] = None, iters: int = 60) -> Tuple[np.ndarray, float]:
    """Damped least squares within the soft joint limits. Returns q4 and the hand's distance to the target.

    Two passes: the posture preferences pick the arm's shape, then a pass with them 100x weaker puts the
    hand exactly on the target (they would otherwise pull it a few mm off at the edge of the workspace).
    """
    q = np.clip(np.asarray(seed, dtype=float), _LO, _HI)
    q = _dls(q, target, q_ref, 1.0, iters)
    q = _dls(q, target, q_ref, 0.01, iters)
    return q, float(np.linalg.norm(_fk(q)[0] - target))


def _dls(q: np.ndarray, target: np.ndarray, q_ref: Optional[np.ndarray], reg: float, iters: int) -> np.ndarray:
    lam = 1e-3
    r = _residual(q, target, q_ref, reg)
    cost = float(r @ r)
    for _ in range(iters):
        jac = np.empty((r.size, 4))
        for k in range(4):
            dq = q.copy()
            dq[k] += 1e-6
            jac[:, k] = (_residual(dq, target, q_ref, reg) - r) / 1e-6
        step = np.linalg.solve(jac.T @ jac + lam * np.eye(4), -jac.T @ r)
        q_new = np.clip(q + step, _LO, _HI)
        r_new = _residual(q_new, target, q_ref, reg)
        c_new = float(r_new @ r_new)
        if c_new < cost:
            done = cost - c_new < 1e-12
            q, r, cost, lam = q_new, r_new, c_new, max(lam * 0.3, 1e-7)
            if done:
                break
        else:
            lam *= 5.0
            if lam > 1e3:
                break
    return q


def _solve_best(target: np.ndarray) -> Tuple[np.ndarray, float]:
    best: Tuple[Optional[np.ndarray], float, float] = (None, np.inf, -np.inf)
    for s in _SEEDS:
        q, err = _solve(target, s)
        clr = kinematics.clearance(_q_full(q))[0]
        key_ok = err < _IK_TOL and clr >= MIN_CLEARANCE_M
        best_ok = best[1] < _IK_TOL and best[2] >= MIN_CLEARANCE_M
        if best[0] is None or (key_ok and not best_ok) or (key_ok == best_ok and err + 0.01 * np.sum((q - _PREF) ** 2) <
                                                             best[1] + 0.01 * np.sum((best[0] - _PREF) ** 2)):
            best = (q, err, clr)
    return best[0], best[1]  # type: ignore[return-value]


# -- the reachable box ------------------------------------------------------------------
# Button-face centres (body frame) where press_motion_to(point) with the default push succeeds within all the
# motion checks. From a 2 cm (x) x 4 cm (y) x 4 cm (z) grid over x 0.20-0.34, y -0.22..-0.02, z 0.78-1.14 where
# every node in this box passed; tests/test_press.py presses its corners and middle. Higher buttons work closer
# in (x <= 0.28 m up to 1.06 m, x <= 0.26 m up to 1.10 m, x <= 0.24 m up to 1.14 m), which a box can't say.
_REACH_BOX = {"x_min": 0.24, "x_max": 0.30, "y_min": -0.18, "y_max": -0.06, "z_min": 0.82, "z_max": 1.02}
# press_motion(height): a button straight ahead at this (x, y), which presses from 0.80 to 1.14 m high
PRESS_MOTION_XY = (0.24, -0.12)
PRESS_MOTION_Z = (0.80, 1.14)


def reach_box() -> Dict[str, float]:
    """A conservative box of button-face centres (body frame, metres) that press_motion_to always presses.

    Walk until the button is inside it (aim for the middle, ``reach_centre()``), then let the arm do the
    last centimetres. y is negative: the right hand reaches best a little right of the centre line.
    """
    return dict(_REACH_BOX)


def reach_centre() -> Tuple[float, float, float]:
    b = _REACH_BOX
    return ((b["x_min"] + b["x_max"]) / 2, (b["y_min"] + b["y_max"]) / 2, (b["z_min"] + b["z_max"]) / 2)


def _box_distance(p: np.ndarray) -> float:
    b = _REACH_BOX
    lo = np.array([b["x_min"], b["y_min"], b["z_min"]])
    hi = np.array([b["x_max"], b["y_max"], b["z_max"]])
    return float(np.linalg.norm(np.maximum(lo - p, 0) + np.maximum(p - hi, 0)))


# -- motions ----------------------------------------------------------------------------
# Timeline (s): raise from rest to the approach pose (joint space), push along +x to the contact point (a
# straight line, IK every centimetre), hold, the same line back, lower to rest (the raise reversed).
# The raise is the quickest of several joint-space shapes (the elbow folded extra on the way, the shoulder pitch
# starting later; for high buttons also a Cartesian path: up in front of the chest, then forward) whose hand
# never gets more than RAISE_OVERSHOOT_M past the approach point in x and keeps MIN_CLEARANCE_M: a plain
# straight-to-pose raise arcs the hand several cm forward first, into the wall the button is on.
T_RAISE, T_PUSH, T_RETRACT = 1.0, 0.6, 0.5  # minimum durations; slower when the joints would move too far
MAX_SPEED = 2.3  # rad/s per joint (test_custom_motions allows 2.5)
MAX_ACCEL = 8.5  # rad/s^2 (allowed: 10)
RAISE_OVERSHOOT_M = 0.015
TUCK_BACK_M = 0.12  # staged raise: how far behind the approach point the hand comes up
TUCK_MIN_X = 0.12
STAGE_LOW_Z = 0.80
_LINE_STEP_M = 0.01
_MAX_STEP_RAD = 0.12  # a bigger joint change between two 1 cm waypoints is the IK switching branches: refused
_YAML_ARMS = ((0, "left_shoulder_pitch"), (1, "left_shoulder_roll"), (2, "left_shoulder_yaw"), (3, "left_elbow"),
              (7, "right_shoulder_pitch"), (8, "right_shoulder_roll"), (9, "right_shoulder_yaw"), (10, "right_elbow"))


def _row(q4: Sequence[float]) -> List[float]:
    right_out = (float(q4[0]), -float(q4[1]), -float(q4[2]), float(q4[3]))  # custom_motions' outward signs
    return [round(v, 6) for v in _pose(REST, right_out)]


def row_joints(row: Sequence[float]) -> Dict[str, float]:
    """The arm joints (URDF names and signs) of one 17-slot motion row."""
    return {name: float(row[idx]) for idx, name in _YAML_ARMS}


def _fail(point: np.ndarray, what: str, short_m: float = float("nan")) -> ValueError:
    b = _REACH_BOX
    short = ("; the deepest hand point is %.3f m outside the arm's workspace" % short_m) if math.isfinite(short_m) else ""
    return ValueError(
        "button face at (%.2f, %.2f, %.2f) m (body frame: x forward, y left, z up) can't be pressed: %s%s. "
        "It is %.3f m outside reach_box() (x %.2f..%.2f, y %.2f..%.2f, z %.2f..%.2f); walk or turn so it is inside"
        % (point[0], point[1], point[2], what, short, _box_distance(point), b["x_min"], b["x_max"], b["y_min"],
           b["y_max"], b["z_min"], b["z_max"]))


def _spline(w: np.ndarray):
    """A Catmull-Rom curve through waypoints w (n+1 rows): f(g) for g in 0..n passes through w[i] at g = i, with
    continuous velocity (a polyline would have a velocity jump, an acceleration spike, at every waypoint)."""
    n = len(w) - 1

    def f(g: float) -> np.ndarray:
        g = min(max(g, 0.0), float(n))
        i = min(int(g), n - 1)
        t = g - i
        p0, p1, p2, p3 = w[max(i - 1, 0)], w[i], w[i + 1], w[min(i + 2, n)]
        return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)

    return f


def _timed(fn, t_min: float) -> List[np.ndarray]:
    """Path fn(u), u 0..1, as 100 Hz joint poses (both ends included), in the shortest whole number of 10 ms steps
    (at least t_min) that keeps every joint within MAX_SPEED and MAX_ACCEL."""
    us = np.linspace(0.0, 1.0, 401)
    qs = np.array([fn(u) for u in us])
    du = us[1] - us[0]
    v = np.abs(np.diff(qs, axis=0)).max() / du
    a = np.abs(np.diff(qs, 2, axis=0)).max() / du ** 2
    n = int(math.ceil(max(t_min, v / MAX_SPEED, math.sqrt(a / MAX_ACCEL)) * 100 - 1e-6))
    return [np.asarray(fn(i / n), dtype=float) for i in range(n + 1)]


def _smooth(rows: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    """A light Gaussian low-pass over time (10 ms rows): rounds the corners where piecewise-linear waypoints meet,
    which would otherwise be acceleration spikes. Ends are padded with themselves, so rest stays rest."""
    k = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    g = np.exp(-0.5 * (k / sigma) ** 2)
    g /= g.sum()
    pad = len(k) // 2
    x = np.pad(rows, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(x[:, j], g, mode="valid") for j in range(rows.shape[1])], axis=1)


def _suffix(push_m: float) -> str:
    return "" if abs(push_m - 0.05) < 1e-9 else "_p%d" % round(push_m * 100)


def _raises(q_a: np.ndarray) -> List:
    """Joint-space raises from rest to q_a: all joints eased together, with the elbow folded a little extra on
    the way (by `fold` rad at mid-raise) and the shoulder pitch starting `lag` later, so the hand comes up close
    to the body instead of arcing forward into the wall."""
    rest = REST_RIGHT

    def make(fold: float, lag: float):
        def f(u: float) -> np.ndarray:
            pit = _ease((u - lag) / (1.0 - lag)) if lag > 0 else _ease(u)
            e = _ease(u)
            q = rest + (q_a - rest) * np.array([pit, e, e, e])
            q[3] -= fold * math.sin(math.pi * u) ** 2
            return np.clip(q, _LO, _HI)
        return f

    return [make(fold, lag) for fold in (0.0, 0.3, 0.6, 0.9, 1.2) for lag in (0.0, 0.15, 0.3)]


def _staged(q_a: np.ndarray, a: np.ndarray, approach_x: float) -> List:
    """Raises for high buttons, where every joint-space raise swings the hand forward into the wall: back along -x
    from the approach point, down to STAGE_LOW_Z close in front of the chest, and from rest to there in joint
    space. The Cartesian part is IK every centimetre, warm-started from the approach pose (one configuration)."""
    pts = []
    x_t = max(TUCK_MIN_X, approach_x - TUCK_BACK_M)
    n = max(1, int(math.ceil((approach_x - x_t) / _LINE_STEP_M)))
    pts += [np.array([x, a[1], a[2]]) for x in np.linspace(approach_x, x_t, n + 1)[1:]]
    z_low = min(a[2], STAGE_LOW_Z)
    m = int(math.ceil((a[2] - z_low) / _LINE_STEP_M))
    pts += [np.array([x_t, a[1], z]) for z in np.linspace(a[2], z_low, m + 1)[1:]] if m > 0 else []
    path = [q_a]
    for tgt in pts:
        q, e = _solve(tgt, path[-1], q_ref=path[-1], iters=30)
        if e > _IK_TOL or np.abs(q - path[-1]).max() > _MAX_STEP_RAD or kinematics.clearance(_q_full(q))[0] < MIN_CLEARANCE_M + 0.005:
            break
        path.append(q)
    if len(path) < 3:
        return []
    path_q = np.array(path[::-1])  # low point -> approach
    if len(path_q) > 6:  # round the corner where the vertical part meets the horizontal one
        inner = _smooth(path_q, 1.5)
        path_q = np.concatenate([path_q[:1], inner[1:-1], path_q[-1:]])
    k = len(path_q) - 1
    path_f = _spline(path_q)
    rest = REST_RIGHT

    def make(lag: float):
        def f(u: float) -> np.ndarray:
            if u < 0.5:
                w = u / 0.5
                lead = _ease(w / (1.0 - lag)) if lag > 0 else _ease(w)
                pit = _ease((w - lag) / (1.0 - lag)) if lag > 0 else _ease(w)
                return rest + (path_q[0] - rest) * np.array([pit, lead, lead, lead])
            return path_f(_ease((u - 0.5) / 0.5) * k)
        return f

    return [make(0.3), make(0.5), make(0.0)]


def _check_rows(rows: List[List[float]], face: np.ndarray, approach_x: float) -> str:
    """What is wrong with a finished motion ("" if nothing): self-collision, or the hand ahead of the approach
    point anywhere but on the push line."""
    for row in rows:
        q = row_joints(row)
        margin, pair = kinematics.clearance(q)
        if margin < MIN_CLEARANCE_M:
            return "the arm would come within %.3f m of the body (%s)" % (margin + 0.0, pair)
        h = _fk([q[n] for n in ARM])[0]
        if h[0] > approach_x + RAISE_OVERSHOOT_M and max(abs(h[1] - face[1]), abs(h[2] - face[2])) > 0.003:
            return "the hand would swing into the wall at (%.2f, %.2f, %.2f) on the way" % tuple(h)
    return ""


def press_motion_to(point_body: Sequence[float], push_m: float = 0.05) -> Dict:
    """A custom right-arm motion that presses a button whose face centre is at ``point_body`` (x, y, z).

    Body frame, metres: x forward, y left, z up above the floor (see the module docstring). The hand rises
    from rest to ``approach_body`` = face - (APPROACH_GAP_M, 0, 0), pushes straight along +x to
    ``contact_body`` = face + (push_m, 0, 0), holds HOLD_S, comes back along the same line and returns to rest,
    4.5-6 s in all. The point is rounded to the centimetre first, so ``name`` (``press_r_x28_y-10_z100``;
    ``_p8`` appended for a non-default push) always stands for the same motion.

    Returns {"name", "spec": {"hold", "time", "q"} ready for create_custom_motion, "approach_body",
    "contact_body" (3-tuples, the hand point there), "q_contact" (right pitch, roll, yaw, elbow at full push)}.
    Raises ValueError when the arm can't do it, saying how far out of reach it is.
    """
    try:
        p = np.asarray([float(v) for v in point_body], dtype=float)
    except (TypeError, ValueError):
        raise ValueError("point_body must be three numbers (x forward, y left, z up), got %r" % (point_body,))
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("point_body must be three finite numbers (x forward, y left, z up), got %r" % (point_body,))
    push_m = float(push_m)
    if not math.isfinite(push_m) or not 0.0 <= push_m <= MAX_PUSH_M:
        raise ValueError("push_m must be between 0 and %.2f m, got %r" % (MAX_PUSH_M, push_m))
    p = np.round(p, 2)
    contact = p + np.array([push_m, 0.0, 0.0])
    approach_x = float(p[0] - APPROACH_GAP_M)

    # the deepest point first: it is what usually fails, and its error says how far out of reach we are
    q_c, err = _solve_best(contact)
    if err > _IK_TOL:
        raise _fail(p, "the arm can't reach full push at (%.2f, %.2f, %.2f)" % tuple(contact), err)
    # then straight back along -x to the approach point, warm-started: one continuous arm configuration
    n = max(2, int(math.ceil((contact[0] - approach_x) / _LINE_STEP_M)))
    xs = np.linspace(contact[0], approach_x, n + 1)
    line = [q_c]
    for x in xs[1:]:
        q, e = _solve(np.array([x, p[1], p[2]]), line[-1], q_ref=line[-1], iters=30)
        if e > _IK_TOL or np.abs(q - line[-1]).max() > _MAX_STEP_RAD:
            raise _fail(p, "the straight push line leaves the arm's workspace at x = %.2f m" % x, e)
        line.append(q)
    xs, q_line = xs[::-1], np.array(line[::-1])  # approach -> contact, increasing x

    line_f = _spline(q_line)

    def on_line(x: float) -> np.ndarray:  # the xs are evenly spaced
        return line_f((x - xs[0]) / (xs[-1] - xs[0]) * (len(xs) - 1))

    q_a = q_line[0]
    ups = []
    for cand in _raises(q_a) + _staged(q_a, np.array([approach_x, p[1], p[2]]), approach_x):
        us = np.linspace(0.0, 1.0, 57)
        if all(_fk(cand(u))[0][0] <= approach_x + RAISE_OVERSHOOT_M - 0.002 and
               kinematics.clearance(_q_full(cand(u)))[0] >= MIN_CLEARANCE_M for u in us):
            ups.append(_timed(cand, T_RAISE))
    if not ups:
        raise _fail(p, "no way up to the approach point keeps the hand off the wall and the arm off the body")

    push = _timed(lambda u: on_line(approach_x + (contact[0] - approach_x) * _ease(u)), T_PUSH)
    back = _timed(lambda u: on_line(contact[0] + (approach_x - contact[0]) * _ease(u)), T_RETRACT)
    hold = [q_line[-1]] * int(round(HOLD_S * 100))
    problem = ""
    for up in sorted(ups, key=len):  # the quickest raise whose final, smoothed trajectory passes every check
        poses = up + push[1:] + hold + back[1:] + up[::-1][1:]
        q4 = np.clip(_smooth(np.array(poses), 3.0), _LO + 1e-4, _HI - 1e-4)  # the spline may poke a hair past a limit
        rows = [_row(q) for q in q4]
        problem = _check_rows(rows, p, approach_x)
        if not problem:
            break
    else:
        raise _fail(p, problem)
    times = [i / 100.0 for i in range(len(rows))]
    q_deep = q4[int(np.argmax([_fk(q)[0][0] for q in q4]))]
    return {
        "name": "press_r_x%d_y%d_z%d" % tuple(int(round(v * 100)) for v in p) + _suffix(push_m),
        "spec": {"hold": False, "time": times, "q": rows},
        "approach_body": tuple(round(float(v), 4) for v in _fk(q_a)[0]),
        "contact_body": tuple(round(float(v), 4) for v in _fk(q_deep)[0]),
        "q_contact": tuple(round(float(v), 4) for v in q_deep),
    }


def press_motion(height_m: float, push_m: float = 0.05) -> Dict:
    """press_motion_to for a button face at PRESS_MOTION_XY (0.24 m ahead, 0.12 m right) and ``height_m`` high.

    Named ``press_r_100`` for 1.00 m. Heights outside PRESS_MOTION_Z (0.80-1.14 m) raise ValueError. In the
    simulator a face can't be that close (the robot keeps 0.25 m from walls): use press_motion_to there.
    """
    h = float(height_m)
    lo, hi = PRESS_MOTION_Z
    if not math.isfinite(h) or not lo - 1e-9 <= round(h, 2) <= hi + 1e-9:
        raise ValueError("button height %r m is outside what the AIR's right arm presses: %.2f..%.2f m above the floor"
                         % (height_m, lo, hi))
    out = press_motion_to((PRESS_MOTION_XY[0], PRESS_MOTION_XY[1], h), push_m)
    out["name"] = "press_r_%03d" % round(round(h, 2) * 100) + _suffix(float(push_m))
    return out
