"""What a policy sees and what it commands: state and action vectors, from a live simulation or from a recording, the same function for both. Simulation only.

State (observation.state): every spatial vector in the robot's current yaw frame (x ahead, y left, origin under the base, z up from the floor).
In addition to robot proprioception and task object poses, Observer computes:
  - rotated & clamped region half-extents (so room compass orientation and counter length never send activations out-of-distribution),
  - `work_goal` (the reachable manipulation / release / clear-edge point in the robot's yaw frame),
  - `hand_err` per hand (3D vector from grasp site to the active pickup object when empty, or to `work_goal` when holding),
  - `nav` (unobstructed 0.5 m floor waypoint, path distance, and arrival facing yaw from a 2D static-collider occupancy field,
    matching what a robot's 2D LiDAR / room-scan map provides, with zero reliance on scripted `walk_to` waypoints).

Action (action), at 10 Hz, what enters G1Mirror.step through PolicyInput. Per hand (left, right): wrist target position in Mapper's frame (3), first two columns of its rotation (6), closed 0..1 (1).
Then crouch (1) and base velocity command vx, vy, wz (3). 24 numbers.
"""

from __future__ import annotations

from collections import deque
import math
import numpy as np

SIDES = ("left", "right")
ACTION_DIM = 24
CLOSED_DIMS = (9, 19)       # in the action: 0 or 1, what a pinch is
FPS = 10
EVERY = 5       # ticks of 50 Hz per row
SIXD = ("r00", "r10", "r20", "r01", "r11", "r21")
NAV_CELL = 0.04


CRUMBS = ("crumb", "tcrumb")


def is_crumb(name: str) -> bool:
    return name.rstrip("0123456789") in CRUMBS


def things_of(task: dict) -> list[str]:
    return [p["name"] for p in task["props"] if not p["fixed"] and not is_crumb(p["name"])]


def crumbs_of(task: dict) -> list[str]:
    return [p["name"] for p in task["props"] if not p["fixed"] and is_crumb(p["name"])]


def has_sheet(task: dict) -> bool:
    return "sheet" in task.get("cloth", ())


def first_region(task: dict) -> dict:
    s = task["success"]
    return s["of"][0]["region"] if s["type"] == "all" else s["region"]


def state_names(task: dict) -> list[str]:
    names = ["base.z", "gravity.x", "gravity.y", "gravity.z", "vel.x", "vel.y", "vel.wz", "stand.x", "stand.y", "stand.syaw", "stand.cyaw"]
    from g1arms import ARM
    names += [f"{s}_{j}" for s in SIDES for j in ARM] + ["waist_yaw", "waist_roll", "waist_pitch"]
    names += [f"grasp.{s}.{a}" for s in SIDES for a in "xyz"] + [f"holding.{s}" for s in SIDES] + [f"closed.{s}" for s in SIDES]
    for t in things_of(task):
        names += [f"{t}.{a}" for a in "xyz"] + [f"{t}.held"]
    if crumbs_of(task):
        names += ["crumbs.left"] + [f"crumbs.mean.{a}" for a in "xyz"] + ["crumbs.min.x", "crumbs.min.y", "crumbs.max.x", "crumbs.max.y"]
    if has_sheet(task):
        names += [f"sheet.mean.{a}" for a in "xyz"] + [f"sheet.near.{a}" for a in "xyz"] + ["sheet.off"]
    names += [f"region.c{a}" for a in "xyz"] + [f"region.h{a}" for a in "xyz"]
    names += [f"goal.{a}" for a in "xyz"]
    names += [f"hand_err.{s}.{a}" for s in SIDES for a in "xyz"]
    names += ["nav.x", "nav.y", "nav.dist", "nav.syaw", "nav.cyaw"]
    names += ["t_frac"]
    return names


def action_names() -> list[str]:
    out = []
    for s in SIDES:
        out += [f"{s}.wrist.{a}" for a in "xyz"] + [f"{s}.wrist.{a}" for a in SIXD] + [f"{s}.closed"]
    return out + ["crouch", "cmd.vx", "cmd.vy", "cmd.wz"]


def _build_nav_field(m, task: dict, region_c: np.ndarray, region_h: np.ndarray):
    """Static 2D floor distance field (4 cm cells) to reachable standing spots around `region`."""
    import mujoco
    from scipy.ndimage import distance_transform_edt

    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)
    moved_names = set((task.get("moved") or {}).get("bodies", ()))
    moved_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in moved_names}
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    boxes = []
    for g in range(m.ngeom):
        bid = int(m.geom_bodyid[g])
        if m.body_weldid[bid] != 0 or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or bid in moved_ids:
            continue
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        world = d0.geom_xpos[g] + (corners * h + c) @ d0.geom_xmat[g].reshape(3, 3).T
        lo, hi = world.min(axis=0), world.max(axis=0)
        if hi[2] > 0.03 and lo[2] < 1.45:
            boxes.append((lo[:2], hi[:2]))
    # Include the target region's floor footprint if it rests near the floor (bin, basket, low bed)
    if region_c[2] - region_h[2] < 0.78:
        boxes.append((region_c[:2] - region_h[:2], region_c[:2] + region_h[:2]))
    pts = [region_c[:2] - region_h[:2] - 1.5, region_c[:2] + region_h[:2] + 1.5]
    if task.get("stand"):
        st = np.array([task["stand"]["x"], task["stand"]["y"]], float)
        pts += [st - 2.0, st + 2.0]
    for lo2, hi2 in boxes:
        pts += [lo2 - 0.8, hi2 + 0.8]
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    shape = np.maximum(np.ceil((hi - lo) / NAV_CELL).astype(int), 8)
    free = np.ones(shape, bool)
    for b_lo, b_hi in boxes:
        i0, j0 = np.clip(((b_lo - lo) / NAV_CELL).astype(int), 0, shape - 1)
        i1, j1 = np.clip(np.ceil((b_hi - lo) / NAV_CELL).astype(int), 0, shape)
        free[i0:i1, j0:j1] = False
    clear = distance_transform_edt(free) * NAV_CELL

    # Goal ring: walkable floor cells (`clear >= 0.19 m`) squarely facing a flat edge (inset from sharp corners, as chores.py does)
    # within arm reach (`0.18..0.36 m`) of `region`'s XY rectangle.
    xs = lo[0] + (np.arange(shape[0]) + 0.5) * NAV_CELL
    ys = lo[1] + (np.arange(shape[1]) + 0.5) * NAV_CELL
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    dx_r = np.maximum(np.abs(X - region_c[0]) - region_h[0], 0.0)
    dy_r = np.maximum(np.abs(Y - region_c[1]) - region_h[1], 0.0)
    dist_reg = np.hypot(dx_r, dy_r)
    walkable = clear >= 0.16
    goals = (clear >= 0.19) & (dist_reg >= 0.16) & (dist_reg <= 0.38)
    if not goals.any():
        goals = walkable & (dist_reg <= 0.48)
    dist = np.full(shape, np.inf, np.float32)
    near_goal_ij = np.zeros((*shape, 2), np.int32)
    q = deque()
    for gi, gj in np.argwhere(goals):
        dist[gi, gj] = 0.0
        near_goal_ij[gi, gj] = (gi, gj)
        q.append((int(gi), int(gj)))
    nbrs = ((-1, 0, NAV_CELL), (1, 0, NAV_CELL), (0, -1, NAV_CELL), (0, 1, NAV_CELL),
            (-1, -1, 1.4142 * NAV_CELL), (-1, 1, 1.4142 * NAV_CELL), (1, -1, 1.4142 * NAV_CELL), (1, 1, 1.4142 * NAV_CELL))
    while q:
        i, j = q.popleft()
        d_here = float(dist[i, j])
        gij = near_goal_ij[i, j]
        for di, dj, step in nbrs:
            ni, nj = i + di, j + dj
            if 0 <= ni < shape[0] and 0 <= nj < shape[1] and walkable[ni, nj]:
                nd = d_here + step
                if nd < dist[ni, nj] - 1e-4:
                    dist[ni, nj] = nd
                    near_goal_ij[ni, nj] = gij
                    q.append((ni, nj))
    return lo, shape, dist, near_goal_ij


class Observer:
    """Fixed indices for one model and task, then state(d, holding, t) as fast as it can be."""

    def __init__(self, m, task: dict, home):
        import mujoco
        import tasks as T
        self.m, self.task = m, task
        self.home = np.asarray(home, float)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)  # noqa: E731
        root = jid("floating_base_joint")
        self.root_q, self.root_v = m.jnt_qposadr[root], m.jnt_dofadr[root]
        from g1 import MOTORS
        self.arm_q = np.array([m.jnt_qposadr[jid(n + "_joint")] for n in MOTORS[15:]])
        self.waist_q = np.array([m.jnt_qposadr[jid(n + "_joint")] for n in MOTORS[12:15]])
        self.site = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{s}_grasp") for s in SIDES}
        self.things = [(t, m.body(t).id) for t in things_of(task)]
        self.tool_things = [(t, m.body(t).id) for t in things_of(task) if t not in ("sponge", "brush")]
        self.crumbs = np.array([m.body(t).id for t in crumbs_of(task)], int)
        self.sheet = None
        if has_sheet(task):
            f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "sheet")
            n = m.flex_vertnum[f]
            self.sheet = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"sheet_{k}") for k in range(n)])
        r = first_region(task)
        self.region_c, self.region_h = np.array(r["center"], float), np.array(r["half"], float)
        self.seconds = float(task["seconds"])
        self.plan = task.get("plan") or {}
        self.frame = T.Frame.from_dict(self.plan.get("frame"))
        self.kind = self.plan.get("kind", "")
        self.nav_lo, self.nav_shape, self.nav_dist, self.nav_goal_ij = _build_nav_field(m, task, self.region_c, self.region_h)
        self.dim = len(state_names(task))

    def _w(self, x: float, y: float, z: float) -> np.ndarray:
        if self.frame:
            x, y = self.frame.xy(x, y)
        return np.array([x, y, z], float)

    def _query_nav(self, base_xy: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """(wp_xy ~0.52 m along obstacle-free floor path, path_dist_m, stand_goal_xy)."""
        ij = np.clip(((base_xy - self.nav_lo) / NAV_CELL).astype(int), 0, self.nav_shape - 1)
        ci, cj = int(ij[0]), int(ij[1])
        d0 = float(self.nav_dist[ci, cj])
        if not math.isfinite(d0):
            # Snap to nearest finite cell if standing slightly inside a margin
            finite = np.argwhere(np.isfinite(self.nav_dist))
            if not len(finite):
                return base_xy.copy(), 0.0, base_xy.copy()
            near = finite[int(np.argmin(np.sum((finite - ij) ** 2, axis=1)))]
            ci, cj = int(near[0]), int(near[1])
            d0 = float(self.nav_dist[ci, cj])
        gi, gj = self.nav_goal_ij[ci, cj]
        stand_xy = self.nav_lo + (np.array([gi, gj], float) + 0.5) * NAV_CELL
        wi, wj = ci, cj
        for _ in range(13):
            if self.nav_dist[wi, wj] <= 0.02:
                break
            best_d, bi, bj = float(self.nav_dist[wi, wj]), wi, wj
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni, nj = wi + di, wj + dj
                    if 0 <= ni < self.nav_shape[0] and 0 <= nj < self.nav_shape[1] and self.nav_dist[ni, nj] < best_d:
                        best_d, bi, bj = float(self.nav_dist[ni, nj]), ni, nj
            if (bi, bj) == (wi, wj):
                break
            wi, wj = bi, bj
        wp_xy = self.nav_lo + (np.array([wi, wj], float) + 0.5) * NAV_CELL
        return wp_xy, d0, stand_xy

    def _work_goal_and_nav(self, d, base: np.ndarray, yaw: float, held: set) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Compute world-frame work_goal (3,) and navigation signals (wp_xy, dist_m, goal_yaw) from geometry & static colliders."""
        pl = self.plan
        if self.kind == "wipe" and "edge_x" in pl and "crumb_center" in pl:
            goal = self._w(float(pl["edge_x"]), float(pl["crumb_center"][1]), float(pl["top"]) + 0.02)
            # If shoved back > 0.30 m from crumb patch, step back in toward 0.20 m off edge
            patch = self._w(float(pl["crumb_center"][0]), float(pl["crumb_center"][1]), float(pl["top"]))
            ahead = np.array([math.cos(yaw), math.sin(yaw)])
            gap = float((patch[:2] - base[:2]) @ ahead)
            if gap > 0.36:
                return goal, base[:2] + ahead * (gap - 0.24), gap - 0.24, yaw
            return goal, base[:2], 0.0, yaw
        if self.kind == "sweep" and "edge_y" in pl and "crumb_center" in pl:
            goal = self._w(float(pl["crumb_center"][0]), float(pl["edge_y"]), float(pl["top"]) + 0.02)
            patch = self._w(float(pl["crumb_center"][0]), float(pl["crumb_center"][1]), float(pl["top"]))
            ahead = np.array([math.cos(yaw), math.sin(yaw)])
            gap = float((patch[:2] - base[:2]) @ ahead)
            if gap > 0.36:
                return goal, base[:2] + ahead * (gap - 0.24), gap - 0.24, yaw
            return goal, base[:2], 0.0, yaw
        if self.sheet is not None and "back_to_y" in pl:
            goal = self._w(float(pl["center_x"]), float(pl["back_to_y"]), base[2])
            if "sheet" in held:
                dist = float(np.linalg.norm(goal[:2] - base[:2]))
                return goal, goal[:2], dist, yaw
            foot = self._w(float(pl["center_x"]), float(pl["foot_y"]) + 0.04, float(pl["top"]) + 0.04)
            return foot, base[:2], 0.0, yaw

        # Object-placement tasks (pillow, laundry, rubbish, tidy): clamp to nearest reachable point inside `region`.
        wp_xy, nav_d, stand_xy = self._query_nav(base[:2])
        ref_xy = stand_xy if len(held) else base[:2]
        margin = np.minimum(self.region_h[:2] * 0.55, 0.16)
        drop_xy = np.clip(ref_xy, self.region_c[:2] - np.maximum(self.region_h[:2] - margin, 0.02),
                          self.region_c[:2] + np.maximum(self.region_h[:2] - margin, 0.02))
        # On multi-item placement (`tidy_to_shelf`), offset away from any item already resting inside `region`.
        if len(self.tool_things) > 1:
            for nm, bid in self.tool_things:
                if nm not in held and (np.abs(d.xpos[bid] - self.region_c) <= self.region_h).all():
                    off = np.array([0.07 if d.xpos[bid, 0] <= self.region_c[0] else -0.07, 0.0])
                    drop_xy = np.clip(self.region_c[:2] + off, self.region_c[:2] - self.region_h[:2] + 0.04,
                                      self.region_c[:2] + self.region_h[:2] - 0.04)
        drop_z = float(pl.get("drop_z", self.region_c[2] + self.region_h[2] * 0.5))
        goal = np.array([drop_xy[0], drop_xy[1], drop_z], float)
        carrying = any(nm in held for nm, _ in self.tool_things)
        if carrying and self.plan.get("walk_to"):
            to_drop = drop_xy - stand_xy
            goal_yaw = float(math.atan2(to_drop[1], to_drop[0])) if np.linalg.norm(to_drop) > 0.03 else yaw
            if nav_d < 0.09:
                return goal, base[:2], 0.0, goal_yaw
            return goal, wp_xy, nav_d, goal_yaw
        return goal, base[:2], 0.0, yaw

    def state(self, d, holding: dict, t: float, closed: dict) -> np.ndarray:
        q, v = self.root_q, self.root_v
        base = d.qpos[q:q + 3]
        w, x, y, z = d.qpos[q + 3:q + 7]
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        c, s = np.cos(yaw), np.sin(yaw)
        Rt = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        grav = np.array([2 * (x * z - w * y) * -1, 2 * (y * z + w * x) * -1, -(1 - 2 * (x * x + y * y))])
        vw = d.qvel[v:v + 2]
        vb = np.array([c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]])
        h = self.home
        ch, sh = np.cos(h[2]), np.sin(h[2])
        dx, dy = base[0] - h[0], base[1] - h[1]
        dyaw = yaw - h[2]
        row = [[base[2]], grav, vb, [d.qvel[v + 5]], [ch * dx + sh * dy, -sh * dx + ch * dy, np.sin(dyaw), np.cos(dyaw)], d.qpos[self.arm_q], d.qpos[self.waist_q]]
        rel = lambda p: Rt @ (p - [base[0], base[1], 0.0])  # noqa: E731
        grasp_world = {side: d.site_xpos[self.site[side]] for side in SIDES}
        for side in SIDES:
            row.append(rel(grasp_world[side]))
        row.append([float(holding.get(side) not in (None, "nothing")) for side in SIDES])
        row.append([float(closed.get(side, 0.0)) for side in SIDES])
        held = {val for val in holding.values() if val not in (None, "nothing")}
        unheld_pts = []
        for name, b in self.things:
            pos_b = d.xpos[b]
            row.append(rel(pos_b))
            row.append([float(name in held)])
            if name not in held and not (len(self.tool_things) > 1 and (np.abs(pos_b - self.region_c) <= self.region_h).all()):
                unheld_pts.append(pos_b)
        if len(self.crumbs):
            p = d.xpos[self.crumbs]
            on = p[(np.abs(p - self.region_c) <= self.region_h).all(axis=1)]
            local = (Rt @ (on - [base[0], base[1], 0.0]).T).T if len(on) else np.zeros((1, 3))
            row += [[len(on) / len(p)], local.mean(0), local[:, :2].min(0), local[:, :2].max(0)]
        if self.sheet is not None:
            p = d.xpos[self.sheet]
            mean = p.mean(0)
            near = p[np.argsort(np.linalg.norm(p[:, :2] - base[:2], axis=1))[:12]].mean(0)
            off = float((np.abs(p - self.region_c) > self.region_h).any(axis=1).mean())
            row += [rel(mean), rel(near), [off]]
        reg_h_local = np.array([
            min(0.95, abs(c) * self.region_h[0] + abs(s) * self.region_h[1]),
            min(0.95, abs(s) * self.region_h[0] + abs(c) * self.region_h[1]),
            self.region_h[2],
        ])
        work_goal, wp_xy, nav_d, goal_yaw = self._work_goal_and_nav(d, base, yaw, held)
        carrying = any(nm in held for nm, _ in self.tool_things)
        if self.tool_things and self.plan.get("walk_to") and not carrying and unheld_pts:
            # Causal phase decoupling: before grasping the object, distant room layout (where the bed/basket sits across
            # the apartment) cannot affect the tabletop reach-and-grasp, preventing unseen room layouts from shifting pickup IK.
            target_focus = unheld_pts[0]
            reg_vec = np.clip(rel(target_focus), -1.5, 1.5)
            reg_h_vec = np.array([0.20, 0.20, 0.10])
            goal_vec = reg_vec
        elif self.tool_things and self.plan.get("walk_to"):
            # Once carrying, focus on the reachable drop point on the target region's edge (never the unreachable center of a 2 m bed).
            reg_vec = np.clip(rel(work_goal), -1.5, 1.5)
            reg_h_vec = reg_h_local
            goal_vec = reg_vec
        else:
            reg_vec = np.clip(rel(self.region_c), -1.5, 1.5)
            reg_h_vec = reg_h_local
            goal_vec = np.clip(rel(work_goal), -1.5, 1.5)
        row += [reg_vec, reg_h_vec, goal_vec]
        active_target = unheld_pts[0] if (not held and unheld_pts) else work_goal
        for side in SIDES:
            row.append(Rt @ (active_target - grasp_world[side]))
        nav_local = np.clip(Rt[:2, :2] @ (wp_xy - base[:2]), -1.2, 1.2)
        dyaw_g = goal_yaw - yaw
        row += [nav_local, [min(3.0, nav_d), np.sin(dyaw_g), np.cos(dyaw_g)], [min(1.0, t / self.seconds)]]
        return np.concatenate(row).astype(np.float32)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def sixd_to_mat(a: np.ndarray) -> np.ndarray:
    """Gram-Schmidt on two columns."""
    x = a[:3] / max(float(np.linalg.norm(a[:3])), 1e-6)
    y = a[3:6] - x * float(x @ a[3:6])
    y = y / max(float(np.linalg.norm(y)), 1e-6)
    return np.column_stack([x, y, np.cross(x, y)])


def action_from_targets(wrists, closed, crouch, cmd) -> np.ndarray:
    """wrists: side -> (pos, 3x3)."""
    out = []
    for s in SIDES:
        p, R = wrists[s]
        out += [*p, *R[:, 0], *R[:, 1], closed[s]]
    return np.array([*out, crouch, *cmd], np.float32)


def targets_from_action(a: np.ndarray):
    wrists, closed = {}, {}
    for i, s in enumerate(SIDES):
        k = 10 * i
        wrists[s] = (a[k:k + 3].astype(np.float64), sixd_to_mat(a[k + 3:k + 9].astype(np.float64)))
        closed[s] = float(np.clip(a[k + 9], 0, 1))
    return wrists, closed, max(0.0, float(a[20])), a[21:24].astype(np.float64)


def from_recording(rec) -> tuple[np.ndarray, np.ndarray]:
    """(state, action) at 10 Hz from a recording alone: its qpos, qvel and the columns, the model only for kinematics."""
    import mujoco
    import recording as R
    task = rec.meta["task_spec"]
    m = R.model_of(rec.meta)
    d = mujoco.MjData(m)
    obs = Observer(m, task, rec.meta["home"])
    # after a takeover only what the player did is a demonstration: until then a policy had the robot
    first = int(float(rec.meta["result"].get("takeover_s", 0.0)) / 0.02)
    first += (-first) % EVERY
    rows = range(first, len(rec.frames), EVERY)
    if not len(rows):       # the policy passed before anyone took over: no demonstration in it
        return np.zeros((0, obs.dim), np.float32), np.zeros((0, ACTION_DIM), np.float32)
    t = rec.col("t")
    closed = {s: rec.col(f"closed.{s}") for s in SIDES}
    cr = rec.col("crouch")
    cmd = rec.block("base_cmd")
    wt = {s: rec.block(f"wrist_target.{s}.") for s in SIDES}
    S, A = [], []
    for i in rows:
        d.qpos[:], d.qvel[:] = rec.qpos(i), rec.qvel(i)
        mujoco.mj_kinematics(m, d)
        S.append(obs.state(d, rec.holding(i), float(t[i]), {s: float(closed[s][i]) for s in SIDES}))
        wrists = {s: (wt[s][i, :3], quat_to_mat(wt[s][i, 3:7])) for s in SIDES}
        A.append(action_from_targets(wrists, {s: closed[s][i] for s in SIDES}, cr[i], cmd[i]))
    return np.stack(S), np.stack(A)
