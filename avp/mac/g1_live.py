"""The dynamic G1 in MuJoCo copying a person's arms, from a recorded take or live from the headset. Simulation only:
nothing here talks to a robot.

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/mac/g1_live.py --tracks <take>/avp.tracks.avp --out g1.mp4
    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/mac/g1_live.py --live --seconds 60 --out g1.mp4

GR00T's lower-body policy balances and owns the waist; the arms get joint targets from IK on the robot's actual pose
(base and waist as they are right now: it bends the waist up to 0.5 rad, which an IK with an upright torso misses by
30-50 cm) with a joint speed limit, through the arm-override motors with Unitree's effort limits. Prints how well it
followed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import dex5  # noqa: E402
import g1 as G1M  # noqa: E402
from g1arms import ARM  # noqa: E402

import retarget as RT  # noqa: E402
import walk as W  # noqa: E402
import wire  # noqa: E402

ELBOW_OUT = 0.35        # how far out a relaxed elbow hangs, per unit down
MAX_JOINT_SPEED = 3.0   # rad/s on arm targets: a person can outrun the arm, the robot should lag and not jerk
STAND_HEIGHT = 0.74     # GR00T's base height command when standing
YIELD_FROM_DEG, YIELD_SPAN_DEG = 18.0, 4.0     # a hand pressing on a counter reaches 15, walking about 11
YIELD_MAX_RAD, YIELD_MIN_RAD = 0.3, 0.05         # rad from where a joint is to its target, tilting from there to span further
TIPPED_DEG, TIPPED_S = 45.0, 1.0        # walking: leaning this far for this long is a fall, even if furniture holds its pelvis up
MAX_CROUCH = 0.16       # m. Lower tipped the robot with arms out in the pillow runs (docs/g1-whole-body-control.md)
CROUCH_RATE = 0.15      # m/s on the height command
SIDES = ("left", "right")


def g1_with_hands(five: bool) -> mujoco.MjSpec:
    spec = G1M.g1_spec()
    if five:
        dex5.graft(spec, "g1")
    return spec


def five_finger_pose(side: str, closed: float, curls: dict) -> np.ndarray:
    """Dex5's 20 joints, each finger as curled as the person's own. A pinch closes thumb, index and middle on each other, as a grip does."""
    grip = dex5.hand_pose(side, 1.0)
    amount = np.zeros(20)
    for i, finger in enumerate(dex5.FINGERS):
        curl = curls.get(finger, closed)
        amount[4 * i:4 * i + 4] = max(curl, closed) if finger in ("thumb", "index", "middle") else curl
    return grip * amount


def build_house(five: bool = False) -> mujoco.MjModel:
    import house
    return house.build_spec(g1_with_hands(five)).compile()


def build_scene(five: bool = False) -> mujoco.MjModel:
    spec = g1_with_hands(five)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1440
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1],
                            rgba=[0.32, 0.34, 0.36, 1], condim=3, friction=[1.0, 0.005, 0.0001])
    spec.worldbody.add_light(pos=[1, -1, 3], dir=[-0.3, 0.3, -1], diffuse=[0.9, 0.9, 0.9])
    spec.worldbody.add_light(pos=[-1, 1, 3], dir=[0.3, -0.3, -1], diffuse=[0.4, 0.4, 0.4])
    return spec.compile()


def detect_in_bag_pulls(tr: wire.Tracks, min_gap_s: float = 0.20, max_gap_s: float = 8.0, min_disp_m: float = 0.12) -> dict[str, list[dict]]:
    """Detect bimanual in-bag occlusion intervals (e.g. inner hand reaching inside a pillowcase to grip the pillow and pull
    it into a corner while the outer anchor hand stays visible and gripping >= 0.45). Offline analysis / action bridging only."""
    out: dict[str, list[dict]] = {s: [] for s in SIDES}
    for side in SIDES:
        ts = tr.t.get(side)
        poses = tr.pose.get(side)
        masks = tr.mask.get(side)
        tracked = tr.tracked.get(side)
        if ts is None or poses is None or len(ts) < 2:
            continue
        other = "left" if side == "right" else "right"
        ots = tr.t.get(other)
        oposes = tr.pose.get(other)
        otracked = tr.tracked.get(other)
        good = np.flatnonzero(tracked)
        if len(good) < 2:
            continue
        for gi in np.where(np.diff(ts[good]) >= min_gap_s)[0]:
            i0, i1 = int(good[gi]), int(good[gi + 1])
            t_in, t_out = float(ts[i0]), float(ts[i1])
            gap_s = t_out - t_in
            if gap_s > max_gap_s:
                continue
            p_in = wire.without_guessed_forearm(poses[i0], masks[i0])
            p_out = wire.without_guessed_forearm(poses[i1], masks[i1])
            disp = float(np.linalg.norm(p_out[0, :3] - p_in[0, :3]))
            if disp < min_disp_m:
                continue
            other_holding = False
            if ots is not None and oposes is not None and len(ots):
                span = (ots >= t_in) & (ots <= t_out) & otracked
                if np.sum(span) >= 3:
                    ogrips = [RT.pinch_closed(op[:, :3] @ RT.AR2R.T) for op in oposes[span]]
                    other_holding = float(np.mean(ogrips)) >= 0.45
            g_in = RT.pinch_closed(p_in[:, :3] @ RT.AR2R.T)
            g_out = RT.pinch_closed(p_out[:, :3] @ RT.AR2R.T)
            if other_holding or g_out >= 0.55:
                out[side].append({
                    "i": i0,
                    "t_in": t_in,
                    "t_out": t_out,
                    "duration_s": round(gap_s, 3),
                    "disp_m": round(disp, 3),
                    "pose_in": p_in,
                    "pose_out": p_out,
                    "grip": float(max(g_in, g_out, 0.85)),
                })
    return out


class Replay:
    """A take as a function of time: nearest earlier sample of each stream (`at`, strictly causal), plus optional offline
    minimum-jerk bridging across detected in-bag corner pulls (`at_bridged`, for action supervision and simulation replay)."""

    def __init__(self, tracks: wire.Tracks, bridge_in_bag: bool = False):
        self.tr = tracks
        self.t0 = min(v[0] for v in tracks.t.values() if len(v))
        self.duration = tracks.duration()
        self.bridge_in_bag = bridge_in_bag
        self.in_bag = detect_in_bag_pulls(tracks) if bridge_in_bag else {s: [] for s in SIDES}

    def at(self, t: float):
        hands = {}
        now = self.t0 + t
        for side in SIDES:
            ts = self.tr.t[side]
            i = int(np.searchsorted(ts, now, side="right")) - 1
            # a hand older than 0.2 s is not seen now, even if its last packet said tracked
            if i >= 0 and now - ts[i] < 0.2:
                hands[side] = (wire.without_guessed_forearm(self.tr.pose[side][i], self.tr.mask[side][i]), bool(self.tr.tracked[side][i]))
            else:
                hands[side] = (None, False)
        ts = self.tr.t["head"]
        i = max(0, int(np.searchsorted(ts, now, side="right")) - 1)
        return self.tr.pose["head"][i], hands

    def at_bridged(self, t: float) -> tuple[np.ndarray, dict, dict[str, float | None]]:
        """Offline action-target sample: interpolates detected in-bag corner pulls along minimum-jerk (`3u^2 - 2u^3`) with closed grip."""
        head, hands = self.at(t)
        grip_override: dict[str, float | None] = {s: None for s in SIDES}
        if not self.bridge_in_bag:
            return head, hands, grip_override
        now = self.t0 + t
        for side in SIDES:
            if hands[side][1]:
                continue
            for seg in self.in_bag[side]:
                if seg["t_in"] <= now <= seg["t_out"]:
                    u = (now - seg["t_in"]) / max(1e-6, seg["t_out"] - seg["t_in"])
                    s = u * u * (3.0 - 2.0 * u)   # minimum-jerk profile: zero velocity at entry and exit
                    interp = seg["pose_in"].copy()
                    interp[:, :3] = (1.0 - s) * seg["pose_in"][:, :3] + s * seg["pose_out"][:, :3]
                    hands[side] = (interp, True)
                    grip_override[side] = seg["grip"]
                    break
        return head, hands, grip_override


def natural_elbow(shoulder: np.ndarray, wrist: np.ndarray, outward: np.ndarray, upper: float, fore: float) -> np.ndarray:
    """Where a relaxed person's elbow would be: on the circle the arm's two lengths allow, hanging down and a little out."""
    to_wrist = wrist - shoulder
    dist = float(np.linalg.norm(to_wrist))
    if dist < 1e-6:
        return shoulder + np.array([0.0, 0.0, -upper])
    axis = to_wrist / dist
    along = float(np.clip((upper ** 2 - fore ** 2 + dist ** 2) / (2 * dist), -upper, upper))
    hang = np.array([0.0, 0.0, -1.0]) + ELBOW_OUT * outward
    away = hang - (hang @ axis) * axis
    if np.linalg.norm(away) < 1e-3:     # the wrist straight along that line: any side will do, outward is the natural one
        away = outward - (outward @ axis) * axis
    return shoulder + along * axis + np.sqrt(upper ** 2 - along ** 2) * away / np.linalg.norm(away)


class ArmIK:
    """Damped least squares on each arm's 7 joints, in the dynamic model, from the robot's current base and waist.
    With no forearm to go by (WebXR has none, ARKit loses it) the arm has a free turn about the shoulder-wrist line, and left free it
    wanders into a folded arm at the joint limit while the hand hardly moves: a relaxed elbow takes its place."""
    ROT_W, ELBOW_W, LAM = 0.3, 0.4, 0.05
    HINT_W = 0.1
    POSTURE_W = 0.03    # with no forearm, a weak pull towards a natural arm: at a wrist limit the shoulder otherwise spins round into the torso and stays
    # shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw, for the left arm; the right mirrors roll and both yaws
    REST = np.array([-0.4, 0.25, 0.0, 0.3, 0.0, 0.0, 0.0])
    MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])

    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.kin = mujoco.MjData(m)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        self.qa = {s: np.array([m.jnt_qposadr[jid(f"{s}_{j}_joint")] for j in ARM]) for s in SIDES}
        self.va = {s: np.array([m.jnt_dofadr[jid(f"{s}_{j}_joint")] for j in ARM]) for s in SIDES}
        self.lo = {s: m.jnt_range[[jid(f"{s}_{j}_joint") for j in ARM], 0].copy() for s in SIDES}
        self.hi = {s: m.jnt_range[[jid(f"{s}_{j}_joint") for j in ARM], 1].copy() for s in SIDES}
        self.wrist = {s: m.body(f"{s}_wrist_yaw_link").id for s in SIDES}
        self.elbow = {s: m.body(f"{s}_elbow_link").id for s in SIDES}
        self.shoulder = {s: m.body(f"{s}_shoulder_pitch_link").id for s in SIDES}
        mujoco.mj_kinematics(m, self.kin)
        self.upper = float(np.linalg.norm(self.kin.xpos[self.elbow["left"]] - self.kin.xpos[self.shoulder["left"]]))
        self.fore = float(np.linalg.norm(self.kin.xpos[self.wrist["left"]] - self.kin.xpos[self.elbow["left"]]))
        self.err = {s: 0.0 for s in SIDES}

    def rest(self, side: str) -> np.ndarray:
        return self.REST if side == "left" else self.REST * self.MIRROR

    def solve(self, qpos: np.ndarray, start: dict, wrists: dict, elbows: dict, iters: int = 8) -> dict:
        m, d = self.m, self.kin
        d.qpos[:] = qpos
        for s in SIDES:
            d.qpos[self.qa[s]] = start[s]
        jp, jr, je = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            for s in SIDES:
                p, q = wrists[s]
                b = self.wrist[s]
                e_pos = p - d.xpos[b]
                qc, qe, e_rot = np.zeros(4), np.zeros(4), np.zeros(3)
                mujoco.mju_negQuat(qc, d.xquat[b])
                mujoco.mju_mulQuat(qe, q, qc)
                mujoco.mju_quat2Vel(e_rot, qe, 1.0)
                mujoco.mj_jacBody(m, d, jp, jr, b)
                va = self.va[s]
                J, e = np.vstack([jp[:, va], self.ROT_W * jr[:, va]]), np.concatenate([e_pos, self.ROT_W * e_rot])
                elbow, weight = elbows.get(s), self.ELBOW_W
                if elbow is None and self.HINT_W > 0:
                    other = self.shoulder["right" if s == "left" else "left"]
                    outward = d.xpos[self.shoulder[s]] - d.xpos[other]
                    elbow, weight = natural_elbow(d.xpos[self.shoulder[s]], p, outward / np.linalg.norm(outward), self.upper, self.fore), self.HINT_W
                if elbow is not None:
                    mujoco.mj_jacBody(m, d, je, None, self.elbow[s])
                    J = np.vstack([J, weight * je[:, va]])
                    e = np.concatenate([e, weight * (elbow - d.xpos[self.elbow[s]])])
                if elbows.get(s) is None and self.POSTURE_W > 0:
                    J = np.vstack([J, self.POSTURE_W * np.eye(len(va))])
                    e = np.concatenate([e, self.POSTURE_W * (self.rest(s) - d.qpos[self.qa[s]])])
                dq = J.T @ np.linalg.solve(J @ J.T + self.LAM ** 2 * np.eye(len(e)), e)
                d.qpos[self.qa[s]] = np.clip(d.qpos[self.qa[s]] + dq, self.lo[s], self.hi[s])
                self.err[s] = float(np.linalg.norm(e_pos))
        return {s: d.qpos[self.qa[s]].copy() for s in SIDES}


class G1Mirror:
    def __init__(self, geometry: RT.Geometry | None = None, anchor: str = "head", crouch: bool = True, size=(960, 720), video: str | None = None,
                 fps: int = 30, in_house: bool = False, five_fingers: bool = False, walk: bool = False,
                 max_joint_speed: float = MAX_JOINT_SPEED):
        self.five = five_fingers
        self.max_joint_speed = max_joint_speed
        self.m = build_house(five_fingers) if in_house else build_scene(five_fingers)
        self.home = (0.0, 0.0, 0.0)
        self.hands = self.settled = None
        if in_house:
            import house
            self.hands = house.Hands(self.m)
            s = house.STATIONS[house.FIRST]
            self.home = (s.x, s.y, s.yaw)
        self.d = mujoco.MjData(self.m)
        self.r = G1M.G1(self.m, hand_joints=dex5.JOINTS) if five_fingers else G1M.G1(self.m)
        self.ik = ArmIK(self.m)
        self.map = RT.Mapper(geometry, anchor=anchor)
        self.r.place(self.d, *self.home)
        self.d.qpos[self.r.qadr] = self.r.default
        mujoco.mj_forward(self.m, self.d)
        self.walker = W.Walker(W.Clearance(self.m, self.d)) if walk else None     # the person's walk, in the robot's legs
        self.arms_yield = False     # off: as everything measured here so far. xr_server turns it on
        self.dec = int(round(self.r.step_dt / self.m.opt.timestep))
        self.arm_q = {s: np.array(self.d.qpos[self.r.qadr[self.r.arms[s]]]) for s in SIDES}
        self.t = 0.0
        self.crouch = crouch
        self.height = STAND_HEIGHT
        self.err: list = []
        self.max_tilt = 0.0
        self.tipped = 0.0
        self.base0 = None
        self.renderer = mujoco.Renderer(self.m, size[1], size[0]) if video else None
        self.writer = None
        self.fps = fps
        self.next_frame = 0.0
        if video:
            import imageio.v2 as imageio
            self.writer = imageio.get_writer(video, fps=fps, codec="libx264", quality=7, macro_block_size=8)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 2.3, -14, 145
        self.cam.lookat[:] = (0.1, 0, 0.95)

    def settle(self, seconds: float = 1.0):
        for _ in range(int(seconds / self.r.step_dt)):
            self.r.policy_step(self.d)
            for _ in range(self.dec):
                self.r.apply_pd(self.d)
                mujoco.mj_step(self.m, self.d)
        if self.hands is not None and self.settled is None:     # the house as it lies, cloth draped: every start begins from here
            self.settled = self.d.qpos.copy()
        self.base0 = self.d.qpos[self.r.root_q:self.r.root_q + 3].copy()

    def idle_step(self):
        """Stand, nobody driving."""
        self.r.policy_step(self.d)
        for _ in range(self.dec):
            self.r.apply_pd(self.d)
            mujoco.mj_step(self.m, self.d)
        self.t += self.r.step_dt

    def reset(self):
        """Up again after a fall. The arm targets go with it."""
        mujoco.mj_resetData(self.m, self.d)
        self.r.arm_override.clear()
        if self.hands is not None:
            self.hands.forget()
            self.d.qpos[:] = self.settled
        self.r.cmd[:] = 0
        self.tipped = 0.0
        self.r.place(self.d, *(self.walker.stood_up(self.home, self.t) if self.walker else self.home))
        self.d.qpos[self.r.qadr] = self.r.default
        mujoco.mj_forward(self.m, self.d)
        self.arm_q = {s: np.array(self.d.qpos[self.r.qadr[self.r.arms[s]]]) for s in SIDES}
        self.height = STAND_HEIGHT
        self.r.g_height = STAND_HEIGHT
        self.map.top_z = None
        self.settle()

    def go_to(self, home: tuple):
        """Another place in the house, and the house as it was."""
        self.home = home
        self.new_person()

    def new_person(self):
        """Back where it started, standing straight, with nothing kept from whoever had the headset before."""
        if self.walker:
            self.walker.forget()
        self.reset()
        self.map.forget_person()
        self.err.clear()
        self.max_tilt = 0.0

    def step(self, head: np.ndarray, hands: dict):
        """One 20 ms policy tick with the person's latest pose."""
        tg = self.map.update(head, hands, self.r.step_dt)
        if self.crouch and hasattr(self.r, "g_height"):
            want = STAND_HEIGHT - min(MAX_CROUCH, tg.crouch)
            self.height += float(np.clip(want - self.height, -CROUCH_RATE * self.r.step_dt, CROUCH_RATE * self.r.step_dt))
            self.r.g_height = self.height
        base = self.d.qpos[self.r.root_q:self.r.root_q + 3].copy()
        if self.walker:
            shoulders, heading = self.map.shoulder_center(head)
            self.r.cmd[:] = self.walker.update(self.map.neck(head), self.map.top_z - shoulders[2] > W.LOW_M, W.wrap(self.map.yaw - self.map.yaw0),
                                               W.wrap(heading - self.map.yaw0), self.home, base, self.d.qvel[self.r.root_v:self.r.root_v + 2], self.r.yaw(self.d),
                                               self.r.step_dt)
        # Mapper's frame is the robot's feet at the origin, pelvis at the model's 0.793, facing +x. Carry it to where the
        # robot's base stands and faces now; the arms ride on the pelvis as it crouches or drifts.
        Rz = RT.rotz(self.r.yaw(self.d))
        def place(p):
            return base + Rz @ (p - np.array([0, 0, 0.793]))
        qz = RT.mat_to_quat_wxyz(Rz)
        wrists, elbows = {}, {}
        for s in SIDES:
            p, q = tg.wrist_pose(s)
            qw = np.zeros(4)
            mujoco.mju_mulQuat(qw, qz, q)
            wrists[s] = (place(p), qw)
            elbows[s] = place(tg.elbow[s]) if tg.elbow[s] is not None else None
        want = self.ik.solve(self.d.qpos, self.arm_q, wrists, elbows)
        lim = self.max_joint_speed * self.r.step_dt
        for s in SIDES:
            self.arm_q[s] = self.arm_q[s] + np.clip(want[s] - self.arm_q[s], -lim, lim)
            if self.arms_yield:
                # Tipping, with its arms against something: they stop pushing, rather than lever the whole robot over the furniture. Only then: a hand needs its strength to slide past
                # what it's against, and a constant limit left it stuck on the edge of a bed (48 cm short of the pillow, against 8).
                tilt = float(np.degrees(np.arccos(np.clip(self.d.xmat[self.r.pelvis].reshape(3, 3)[2, 2], -1, 1))))
                if tilt > YIELD_FROM_DEG:
                    give = max(YIELD_MIN_RAD, YIELD_MAX_RAD * (1 - (tilt - YIELD_FROM_DEG) / YIELD_SPAN_DEG))
                    now = self.d.qpos[self.r.qadr[self.r.arms[s]]]
                    self.arm_q[s] = np.clip(self.arm_q[s], now - give, now + give)
            for i, q in zip(self.r.arms[s], self.arm_q[s]):
                self.r.arm_override[i] = float(q)
            self.r.hand_target[s] = five_finger_pose(s, tg.closed[s], tg.curls[s]) if self.five else G1M.hand_pose(s, tg.closed[s])
        if self.hands is not None:
            import house
            self.hands.update(self.d, tg.closed)
            if self.walker and self.walker.walking:     # a spring tugging at a robot in mid-step: its own feet do this now
                self.d.xfrc_applied[self.r.pelvis] = 0
            else:
                house.hold_at(self.d, self.r.pelvis, base, self.r.yaw(self.d), self.walker.anchor if self.walker else self.home)
        self.r.policy_step(self.d)
        for _ in range(self.dec):
            self.r.apply_pd(self.d)
            mujoco.mj_step(self.m, self.d)
        self.t += self.r.step_dt
        # how well the real (dynamic) wrist follows the target; the base moved with the shift above
        row = {"t": round(self.t, 3)}
        for s in SIDES:
            actual = self.d.xpos[self.m.body(f"{s}_wrist_yaw_link").id]
            row[s] = float(np.linalg.norm(actual - wrists[s][0]))
            row[f"{s}_seen"] = tg.tracked[s]
        self.err.append(row)
        R = self.d.xmat[self.r.pelvis].reshape(3, 3)
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        self.max_tilt = max(self.max_tilt, tilt)
        self.tipped = self.tipped + self.r.step_dt if tilt > TIPPED_DEG else 0.0
        if self.writer and self.t >= self.next_frame:
            self.next_frame += 1.0 / self.fps
            self.renderer.update_scene(self.d, self.cam)
            self.writer.append_data(self.renderer.render())

    def fell(self) -> bool:
        return self.d.qpos[self.r.root_q + 2] < 0.45 or (self.walker is not None and self.tipped > TIPPED_S)

    def report(self) -> dict:
        e = {s: np.array([r[s] for r in self.err if r[f"{s}_seen"]]) for s in SIDES}
        drift = None
        if self.base0 is not None:
            drift = float(np.linalg.norm(self.d.qpos[self.r.root_q:self.r.root_q + 2] - self.base0[:2]))
        return {"seconds": round(self.t, 2), "fell": bool(self.fell()), "max_tilt_deg": round(self.max_tilt, 1),
                "base_drift_m": None if drift is None else round(drift, 3),
                "wrist_error_m": {s: {"median": round(float(np.median(v)), 3), "p95": round(float(np.percentile(v, 95)), 3),
                                      "seen_fraction": round(len(v) / max(1, len(self.err)), 3)} if len(v) else None
                                  for s, v in e.items()},
                "scale": round(self.map.g.scale, 3)}

    def close(self):
        if self.writer:
            self.writer.close()


class RobotPicture:
    """The G1 as sticks for AVPCapture's capture space: a picture of the simulator in the person's room, where WebXR can't show one.
    Its feet stand `ahead` metres in front of where the person was at the start, facing the way they faced, so its left is their left."""

    def __init__(self, mirror: G1Mirror, ahead: float = 1.1):
        self.mirror, self.ahead = mirror, ahead
        m = mirror.m
        names = [m.body(i).name for i in range(m.nbody)]
        keep = [i for i in range(1, m.nbody) if len(names) <= wire.MAX_ROBOT_POINTS + 1 or "hand" not in names[i] or names[i].endswith("palm_link")]
        if len(keep) > wire.MAX_ROBOT_POINTS:
            raise ValueError(f"{len(keep)} bodies: a robot packet holds {wire.MAX_ROBOT_POINTS}")
        index = {b: i for i, b in enumerate(keep)}
        self.bodies = np.array(keep)
        self.parents = [index.get(int(m.body_parentid[b]), -1) for b in keep]
        self.origin = None

    def place(self, head: np.ndarray):
        _, yaw = self.mirror.map.shoulder_center(head)
        self.R = RT.rotz(yaw)
        feet = RT.AR2R @ head[:3] + self.R @ np.array([self.ahead, 0, 0])
        feet[2] = 0.0                                  # ARKit's and the model's floor are both 0
        base = self.mirror.base0 if self.mirror.base0 is not None else self.mirror.d.qpos[self.mirror.r.root_q:self.mirror.r.root_q + 3]
        self.origin = feet - self.R @ np.array([base[0], base[1], 0.0])

    def points(self) -> np.ndarray:
        """(N, 3) in ARKit's frame."""
        return (RT.AR2R.T @ (self.origin + (self.R @ self.mirror.d.xpos[self.bodies].T).T).T).T


def run_replay(args):
    tr = wire.load(Path(args.tracks))
    rp = Replay(tr, bridge_in_bag=getattr(args, "bridge_in_bag", False))
    robot_pace = bool(getattr(args, "robot_pace", False))
    slowdown = max(0.25, float(getattr(args, "slowdown", 0.0) or (2.2 if robot_pace else 1.0)))
    max_js = float(getattr(args, "max_joint_speed", 0.0) or (1.6 if robot_pace else MAX_JOINT_SPEED))
    arm_m = args.arm if args.arm else RT.fit_arm_length_tracks(tr)
    g = RT.Geometry.for_bulky_robot(human_arm_m=arm_m) if robot_pace else RT.Geometry(human_arm_m=arm_m)
    mirror = G1Mirror(g, anchor=args.anchor, crouch=not args.no_crouch, video=args.out, max_joint_speed=max_js)
    mirror.settle()
    human_dur = min(rp.duration, args.seconds or rp.duration)
    robot_dur = human_dur * slowdown
    t0 = time.perf_counter()
    while mirror.t < robot_dur and not mirror.fell():
        t_human = mirror.t / slowdown
        if rp.bridge_in_bag:
            head, hands, grip_override = rp.at_bridged(t_human)
            if any(v is not None for v in grip_override.values()):
                for s in SIDES:
                    if grip_override[s] is not None:
                        mirror.map.closed_state[s] = float(grip_override[s])
        else:
            head, hands = rp.at(t_human)
        mirror.step(head, hands)
    wall = time.perf_counter() - t0
    mirror.close()
    out = {"source": tr.source, **mirror.report(), "slowdown": round(slowdown, 2),
           "max_joint_speed_rad_s": round(max_js, 2), "bulky_hands": robot_pace,
           "realtime_factor": round(mirror.t / wall, 2), "human_arm_m": round(g.human_arm_m, 3)}
    print(json.dumps(out, indent=1))
    return out


async def run_live(args):
    from receiver import AvpReceiver
    rx = await AvpReceiver(args.port).start()
    print(f"Waiting for the headset on UDP {rx.port} …")
    while "head" not in rx.latest:
        await asyncio.sleep(0.1)
    print(f"Connected, source={rx.source}")
    g = RT.Geometry()
    if args.arm:
        g.human_arm_m = args.arm
    mirror = G1Mirror(g, anchor=args.anchor, crouch=not args.no_crouch, video=args.out)
    mirror.settle()
    picture = RobotPicture(mirror)
    picture.place(rx.latest["head"][1])
    start = time.perf_counter()
    next_picture = 0.0
    try:
        while (not args.seconds or mirror.t < args.seconds) and not mirror.fell():
            head = rx.head_now()
            # a stream that stopped is a hand not seen: Mapper holds the last target, and the report doesn't count it
            hands = rx.hands_now()
            mirror.step(head if head is not None else rx.latest["head"][1], hands)
            if mirror.t >= next_picture:
                next_picture = mirror.t + 1.0 / 30
                rx.send_robot(picture.parents, picture.points(), active=any(h[1] for h in hands.values()))
            # real time: the physics may be faster than the person
            await asyncio.sleep(max(0.0, mirror.t - (time.perf_counter() - start)))
    finally:
        mirror.close()
        rx.close()
    print(json.dumps({"source": rx.source, **mirror.report()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", help="a tracks.avp file")
    ap.add_argument("--live", action="store_true", help="from the headset")
    ap.add_argument("--out", help="write an mp4")
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--anchor", choices=["start", "head"], default="head")
    ap.add_argument("--no-crouch", action="store_true", help="don't carry the person's bend over to the robot")
    ap.add_argument("--arm", type=float, help="the person's shoulder to wrist length in m (default: fitted from the take)")
    ap.add_argument("--bridge-in-bag", action="store_true", help="smoothly bridge bimanual occluded in-pillowcase corner pulls")
    ap.add_argument("--robot-pace", action="store_true", help="slow human trajectories 2.2x, cap joint speed at 1.6 rad/s, and enforce bulky robot hand clearance & grip slew")
    ap.add_argument("--slowdown", type=float, default=0.0, help="time-dilation factor from human seconds to robot seconds (e.g. 2.2)")
    ap.add_argument("--max-joint-speed", type=float, default=0.0, help="arm joint speed limit in rad/s (default 3.0, --robot-pace 1.6)")
    ap.add_argument("--port", type=int, default=5444)
    args = ap.parse_args()
    if args.live:
        asyncio.run(run_live(args))
    elif args.tracks:
        run_replay(args)
    else:
        ap.error("--tracks or --live")


if __name__ == "__main__":
    main()
