"""Arm reaching (inverse kinematics) and the simplified cloth pinch for the household simulation.

IK: damped least squares on one arm's 7 joints (and optionally the waist), moving the hand's grasp point to a target
in the world, with a soft wish for the palm to face down. It runs on a scratch copy of the state, so the robot's
real joints only move through the motors (the policy keeps balancing; the arm targets go over it, the way Unitree's
arm SDK blends arm commands over the walking policy).

Pinch: a closed hand within PINCH_R of cloth attaches the nearest cloth vertices to the hand with MuJoCo `connect`
constraints, anchored where they are (no jump). Opening the hand releases them. Real fingers pinching cloth are not
stable in any real-time simulator; everything else (cloth weight, drag, the pull on the robot) stays physical.
"""

from __future__ import annotations

import mujoco
import numpy as np

from g1 import MOTORS

GRASP_OFFSET = [0.15, 0.0, 0.0]   # in the wrist_yaw_link frame: between the thumb and the two fingers
PINCH_R = 0.10      # about half the cloth grid spacing (apartment.Layout.sheet_count)
PINCH_MAX = 3
SLIP_N = 20.0     # N per pinched point before the cloth slides in the fingers (cloth pulls need under 12 N: bench)
FIST_N = 40.0     # N for a whole fistful before it slides in the hand


def add_grasp_sites(spec: mujoco.MjSpec, prefix: str = ""):
    for side in ("left", "right"):
        spec.body(prefix + f"{side}_wrist_yaw_link").add_site(name=prefix + f"{side}_grasp", pos=GRASP_OFFSET,
                                                               size=[0.012, 0, 0], rgba=[1, 0.2, 0.2, 0.0])


def add_pinch_constraints(spec: mujoco.MjSpec, cloth: str, nvert: int, prefix: str = ""):
    """One inactive `connect` per (hand, cloth vertex); Pinch turns the nearest ones on."""
    for side in ("left", "right"):
        for k in range(nvert):
            spec.add_equality(name=f"pinch_{side}_{cloth}_{k}", type=mujoco.mjtEq.mjEQ_CONNECT,
                              name1=prefix + f"{side}_wrist_yaw_link", name2=f"{cloth}_{k}",
                              objtype=mujoco.mjtObj.mjOBJ_BODY, active=False,
                              solref=[0.01, 1.0], data=np.zeros(12))


class Pinch:
    def __init__(self, m: mujoco.MjModel, cloths: list[str], prefix: str = ""):
        self.m = m
        self.prefix = prefix
        self.cloths = cloths
        self.held: dict[str, list[int]] = {"left": [], "right": []}
        self.hand_limit: dict[str, float | None] = {"left": None, "right": None}   # set for fist grips (close)
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + f"{s}_grasp") for s in self.held}
        self.wrist = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + f"{s}_wrist_yaw_link")
                      for s in self.held}
        # contact_r (m): when set, a grip takes only cloth points this close to the grasp point, i.e. what the fingers
        # touch. The default (None) keeps the old reach-radius grip, which tied points up to `radius` away (0.26 m in
        # the pillow scenes) to the hand at their current offset: an invisible stick, the hand lifting the case 20 cm
        # above it (seen in the dynamic-G1 video, 2026-11-06)
        self.contact_r: float | None = None
        self.last_gap = None      # (nearest candidate, farthest attached) distance of the last close, m
        self.verts = {}   # cloth -> (vertex body ids, equality ids per side)
        for c in cloths:
            f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, c)
            n = m.flex_vertnum[f]
            bodies = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{c}_{k}") for k in range(n)])
            eqs = {s: np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"pinch_{s}_{c}_{k}")
                                for k in range(n)]) for s in self.held}
            self.verts[c] = (bodies, eqs)

    def nearest(self, d, side: str, cloths=None, verts: dict | None = None, n: int = PINCH_MAX):
        """(distance, cloth, vertex) nearest the hand, closest first; optionally only some cloths, and for a cloth
        only some of its vertices (verts: cloth -> indices, e.g. a bag's opening)."""
        p = d.site_xpos[self.site[side]]
        best = []
        for c, (bodies, eqs) in self.verts.items():
            if cloths is not None and c not in cloths:
                continue
            ks = np.asarray(verts[c]) if verts and c in verts else np.arange(len(bodies))
            dist = np.linalg.norm(d.xpos[bodies[ks]] - p, axis=1)
            for i in np.argsort(dist)[:n]:
                best.append((float(dist[i]), c, int(ks[i])))
        best.sort()
        return best

    def close(self, d, side: str, cloths=None, verts: dict | None = None, radius: float = PINCH_R,
              max_pts: int = PINCH_MAX, groups: list | None = None, box=None) -> int:
        """Attach up to max_pts cloth vertices within `radius` of the grasp point. Returns how many.

        A pinch takes the nearest few points (PINCH_R, about half the cloth grid). A grip on a bag's opening takes
        both layers over a hand's width (radius 0.25 on the duvet cover's 22 cm grid: 2-3 points per layer), which
        is what moved the cover in the measured tests; a narrower grip only stretched a patch of it.

        box (hx, hy, hz): instead of the nearest points within `radius`, every candidate vertex within this box around
        the grasp point (half sizes along the world axes), nearest first, up to max_pts; with groups an even share
        from each. The nearest few points of a 10 cm grid switch to the next column when the cloth has drifted 3 cm,
        and on the pillow bench that alone decided whether the case came off (gpu_cloth/README.md); a box as wide as
        2-3 columns takes the same patch either way. A box grip is a fist (FIST_N for the hand)."""
        self.open(d, side)
        got = []
        cand = self.nearest(d, side, cloths, verts, 10 ** 6 if (groups or box is not None) else max_pts)
        near0 = cand[0][0] if cand else None
        if box is not None:
            p = d.site_xpos[self.site[side]]
            hb = np.asarray(box, dtype=float)
            cand = [x for x in cand if np.all(np.abs(d.xpos[self.verts[x[1]][0][x[2]]] - p) <= hb)]
            radius = np.inf       # the box replaces the radius
        if groups:
            # an even share from each group (a bag's two layers): from above the cover the nearest points were all
            # top-layer ones, and pulling one layer sheared it against the other, which sprang back on release
            per = -(-max_pts // len(groups))
            pick = []
            for g in groups:
                gs = set(g)
                pick += [x for x in cand if x[2] in gs and x[0] <= radius][:per]
            cand = sorted(pick)
        if self.contact_r is not None and box is None:     # a box grip is its own footprint (the hand's size)
            radius = min(radius, self.contact_r)
            cand = [x for x in cand if x[0] <= self.contact_r]
        far = 0.0
        for dist, c, k in cand:
            if dist > radius or len(got) >= max_pts:
                continue
            far = max(far, dist)
            self.last_dist = dist
            bodies, eqs = self.verts[c]
            e = eqs[side][k]
            w = self.wrist[side]
            # the hand's grasp point (in the wrist frame) is tied to the vertex plus a fixed world offset (vertex
            # bodies do not rotate), so the fistful moves with the hand without jumping and is not swung round by the
            # wrist: anchored in the wrist frame, points 0.2-0.4 m from the wrist swept on a lever arm whenever the
            # wrist turned during a stroke, and the cover sprang back on release (bodiless bench: no springback)
            R = d.xmat[w].reshape(3, 3)
            gp = d.site_xpos[self.site[side]]
            self.m.eq_data[e, 0:3] = R.T @ (gp - d.xpos[w])
            self.m.eq_data[e, 3:6] = gp - d.xpos[bodies[k]]
            d.eq_active[e] = 1
            got.append(e)
        self.held[side] = got
        self.last_gap = (None if near0 is None else round(near0, 3), round(far, 3) if got else None)
        # a fist gathering a hand's width of hem holds the load as one: limit the hand's total, not each point
        self.hand_limit[side] = FIST_N if radius > PINCH_R or box is not None else None
        return len(got)

    def slip(self, d, limit: float = SLIP_N) -> list[tuple[str, float]]:
        """Cloth pulled harder than the grip holds slides through the fingers: an overloaded point is re-anchored
        where it now is relative to the hand (tension drops to what the grip holds, the grip stays), and is let go
        only once it has slid more than 0.5 m from the hand. Letting go at once on overload dropped the tension the
        robot was leaning into and both robots fell right after (measured: G1 at 60 N, R1 strip_bed at 16 N)."""
        out = []
        for side, held in self.held.items():
            if not held:
                continue
            forces = {}
            for e in held:
                rows = np.nonzero((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == e))[0]
                forces[e] = d.efc_force[rows] if len(rows) == 3 else np.zeros(3)
            if self.hand_limit.get(side):
                f = float(np.linalg.norm(sum(forces.values())))
                over = list(held) if f > self.hand_limit[side] else []
            else:
                over = [e for e in held if float(np.linalg.norm(forces[e])) > limit]
                f = max((float(np.linalg.norm(forces[e])) for e in over), default=0.0)
            if not over:
                continue
            gp = d.site_xpos[self.site[side]]
            keep = []
            for e in held:
                if e in over:
                    b = int(self.m.eq_obj2id[e])
                    off = gp - d.xpos[b]
                    if np.linalg.norm(off) > 0.5:
                        d.eq_active[e] = 0
                        continue
                    self.m.eq_data[e, 3:6] = off
                keep.append(e)
            self.held[side] = keep
            out.append((side, f))
        return out

    def open(self, d, side: str):
        for e in self.held[side]:
            d.eq_active[e] = 0
        self.held[side] = []


class ArmIK:
    """Damped least squares for one or both arms on a scratch MjData.

    The robot object says which motors are its arms and waist (`arms`, `waist`, `waist_lo`, `waist_hi`), so the
    same solver serves the G1 (7-joint arms, 3-joint waist) and the R1 EDU (5-joint arms, 2-joint waist)."""

    def __init__(self, m: mujoco.MjModel, robot, prefix: str = ""):
        self.m = m
        self.r = robot
        self.scratch = mujoco.MjData(m)
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, prefix + f"{s}_grasp") for s in ("left", "right")}
        self.idx = robot.arms
        n = len(robot.qadr)
        self.lo = np.array([m.jnt_range[m.dof_jntid[robot.vadr[i]]][0] for i in range(n)])
        self.hi = np.array([m.jnt_range[m.dof_jntid[robot.vadr[i]]][1] for i in range(n)])
        # the waist bends only as far as the walking policy keeps its balance (robot.waist_lo / waist_hi)
        self.lo[robot.waist] = robot.waist_lo
        self.hi[robot.waist] = robot.waist_hi

    def solve(self, d, goals: dict, q_arm: dict | None = None, iters: int = 40, orient: dict | None = None,
              w_rot: float = 0.3, waist: bool = False, keep_above: float | None = None) -> dict[int, float]:
        """goals: side -> world point; orient: side -> (axis in the grasp frame, world direction), e.g. the held
        sponge's up axis -> world up, so it stays flat. keep_above: a height the elbow and the forearm's start stay
        over (a counter's edge: below it the elbow catches on the counter and the hand never gets there).
        Returns motor index -> joint target."""
        s = self.scratch
        s.qpos[:] = d.qpos
        r = self.r
        if q_arm:
            for i, v in q_arm.items():
                s.qpos[r.qadr[i]] = v
        idx = sorted(i for side in goals for i in self.idx[side]) + (list(r.waist) if waist else [])
        cols = r.vadr[idx]
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        orient = orient or {}
        above = []   # (body id, min z): keep the elbow and forearm over a counter edge (keep_above)
        if keep_above is not None:
            for side in goals:
                for link in ("elbow_link", "wrist_roll_link"):
                    b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{link}")
                    if b >= 0:
                        above.append((b, keep_above))
        jacb = np.zeros((3, self.m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, s)
            mujoco.mj_comPos(self.m, s)
            rows, errs = [], []
            for side, goal in goals.items():
                sid = self.site[side]
                mujoco.mj_jacSite(self.m, s, jacp, jacr, sid)
                rows.append(jacp[:, cols].copy())
                errs.append(np.asarray(goal) - s.site_xpos[sid])
                if side in orient:
                    # orient[side] = (axis in the grasp frame, world direction it should point): two angles held,
                    # the third left free (a sponge only has to stay face down)
                    axis, want = orient[side]
                    R = s.site_xmat[sid].reshape(3, 3)
                    rows.append(w_rot * jacr[:, cols].copy())
                    errs.append(w_rot * np.cross(R @ axis, want))
            for b, zmin in above:
                if s.xpos[b][2] < zmin:
                    mujoco.mj_jacBody(self.m, s, jacb, None, b)
                    rows.append(jacb[2:3, cols].copy())
                    errs.append(np.array([zmin - s.xpos[b][2]]))
            J = np.vstack(rows)
            e = np.concatenate(errs)
            if np.linalg.norm(e) < 1e-3:
                break
            lam = 0.05
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), e)
            dq = np.clip(dq, -0.2, 0.2)
            for j, i in enumerate(idx):
                a = r.qadr[i]
                s.qpos[a] = np.clip(s.qpos[a] + dq[j], self.lo[i] + 0.02, self.hi[i] - 0.02)
        mujoco.mj_kinematics(self.m, s)
        self.err = {side: float(np.linalg.norm(np.asarray(g) - s.site_xpos[self.site[side]])) for side, g in goals.items()}
        return {i: float(s.qpos[r.qadr[i]]) for i in idx}


__all__ = ["add_grasp_sites", "add_pinch_constraints", "Pinch", "ArmIK", "MOTORS"]


# How each tool is held. "weld": rigid in the hand. "ball": held at one point and free to swivel, like a sponge in a
# loose grip: the surface it is pressed on lays it flat (a rigid face-down hold needs wrist angles the G1 does not
# have: the reach missed by up to 0.5 m, measured in wipe_counter).
TOOL_HOLD = {"sponge": ("ball", [0.0, 0.0, 0.02])}   # tool -> (kind, hold point in the tool's frame)


def add_tool_weld(spec: mujoco.MjSpec, tool: str, side: str, prefix: str = ""):
    """An inactive hold between a hand and a tool (TOOL_HOLD); grip_tool turns it on where the tool is."""
    kind = TOOL_HOLD.get(tool, ("weld", None))[0]
    spec.add_equality(name=f"grip_{side}_{tool}", type=mujoco.mjtEq.mjEQ_WELD if kind == "weld" else mujoco.mjtEq.mjEQ_CONNECT,
                      name1=prefix + f"{side}_wrist_yaw_link", name2=tool, objtype=mujoco.mjtObj.mjOBJ_BODY,
                      active=False, solref=[0.02, 1.0], data=np.zeros(12))


def grip_tool(m: mujoco.MjModel, d: mujoco.MjData, tool: str, side: str, prefix: str = "", on: bool = True,
              at=None, torque_scale: float = 1.0, soft: float = 0.0):
    """Hold (or let go of) a tool at the hand and tool's current relative pose: no jump. A weld by default locks the
    tool's centre rigidly to the wrist. `at` (world point) anchors it where the hand touches instead, and a small
    torque_scale lets the tool turn in the hand as it would in a palm on something soft: the rigid lock copied every
    swing of the forearm onto a pillow lying on the bed (position-only IK: 33 -> 74 deg, batch 99)."""
    e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"grip_{side}_{tool}")
    if not on:
        d.eq_active[e] = 0
        return
    w = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prefix + f"{side}_wrist_yaw_link")
    t = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, tool)
    Rw = d.xmat[w].reshape(3, 3)
    kind, point = TOOL_HOLD.get(tool, ("weld", None))
    hold = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{tool}_hold")
    if hold >= 0:      # the model marks where the tool is held (apartment.py: sponge_hold, on top of the sponge)
        point = m.site_pos[hold].copy()
    if kind == "ball":
        # connect: anchor in the hand's frame (data 0:3) = the hold point where it is now; the same point in the
        # tool's frame (data 3:6)
        p = d.xpos[t] + d.xmat[t].reshape(3, 3) @ np.asarray(point)
        m.eq_data[e, 0:3] = Rw.T @ (p - d.xpos[w])
        m.eq_data[e, 3:6] = point
        d.eq_active[e] = 1
        return
    # weld data: anchor (in body2), relpose = body2's pose in body1's frame (pos, quat), torquescale
    rel_pos = Rw.T @ (d.xpos[t] - d.xpos[w])
    qw_inv = np.zeros(4)
    mujoco.mju_negQuat(qw_inv, d.xquat[w])
    rel_q = np.zeros(4)
    mujoco.mju_mulQuat(rel_q, qw_inv, d.xquat[t])
    m.eq_data[e, 0:3] = 0.0
    m.eq_data[e, 3:6] = rel_pos
    if at is not None:
        at = np.asarray(at, dtype=float)
        m.eq_data[e, 0:3] = d.xmat[t].reshape(3, 3).T @ (at - d.xpos[t])
        m.eq_data[e, 3:6] = Rw.T @ (at - d.xpos[w])
    m.eq_data[e, 6:10] = rel_q
    m.eq_data[e, 10] = float(torque_scale)
    # soft > 0: the constraint's time constant (s; the default 0.02 is stiff). Two position-controlled hands on one rigid
    # body with a stiff weld are a closed loop with no give: tracking errors became 34-80 N and 10-17 N m (batch 128).
    # Fingers on a soft pillow do give.
    m.eq_solref[e, 0] = float(soft) if soft > 0 else 0.02
    d.eq_active[e] = 1
