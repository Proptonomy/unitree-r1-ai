"""Task: walk through the whole apartment on the robot's own sensors. The robot starts in the hall, visits every room
(bedroom, bathroom, kitchen + dining, living room) and comes back to where it started.

What it may use: the head lidar and the head camera's depth (sensors.py) and its own odometry (the base pose; the
sim's odometry is exact, the real robot would need lidar odometry such as FAST-LIO on the MID-360). Each room is
given as one goal point in world coordinates, like a person saying "go to the bedroom"; walls, doors and furniture
are not given: the path comes from an occupancy grid the robot builds from its scans while it walks.

  map     5 cm log-odds grid in the odometry frame. A lidar or depth return between 8 cm and 1.9 m above the floor
          marks its cell occupied; the stretch of each ray that runs below 0.3 m (where any obstacle the robot
          could hit would have stopped the ray) marks its cells free; the cells the robot has stood on are free
  plan    A* on that grid, 8-connected: obstacles grown by the robot's radius (inflate), a cost that rises closer
          than safe_r to anything (paths keep to the middle of a doorway), unknown cells allowed at a higher cost
          (the goal rooms are not seen yet); planned again every replan_s and whenever the way ahead is blocked
  drive   velocity commands to Unitree's walking policy, like sim.walk_to but along the path: aim at a point
          lookahead metres along it, turn on the spot when it is more than turn_in_place off the heading; a scan
          that shows something in front stops forward walking and replans; no progress for stuck_s backs off
  measure (ground truth, not used to drive) rooms reached, time, contacts between the robot and anything but the
          floor (episodes), the smallest horizontal distance from the pelvis to any obstacle, falls, and how much of
          the apartment's floor the map has seen

    .venv/bin/python autonav.py [--robot r1] [--video out/autonav.mp4]
"""

from __future__ import annotations

import heapq
import json
import math

import mujoco
import numpy as np
from scipy import ndimage

import apartment as A
import sensors as SN
from sim import TURN_CREEP, Fell, Sim, _turn_cmd, _wrap, cli

PARAMS = {
    "vmax": (0.5, (0.25, 0.8)),            # m/s forward command on open stretches
    "inflate": (0.3, (0.22, 0.4)),         # m: obstacles grown by this (the robot's radius from the pelvis)
    "safe_r": (0.6, (0.4, 0.9)),           # m: closer than this to an obstacle costs extra
    "clear_w": (3.0, (0.0, 8.0)),          # weight of that cost
    "unknown_cost": (1.5, (1.0, 4.0)),     # cost of an unknown cell relative to a free one
    "lookahead": (0.45, (0.3, 0.8)),       # m along the path the robot steers at
    "turn_in_place": (0.6, (0.35, 1.0)),   # rad heading error above which it turns on the spot
    "replan_s": (0.5, (0.2, 1.5)),         # s between plans
    "lidar_hz": (10.0, (5.0, 20.0)),
    "cam_hz": (2.0, (0.5, 4.0)),
    "fuse_depth": ("on", ["on", "off"]),   # the head camera's depth into the map
    "reach_tol": (0.35, (0.2, 0.5)),       # m from a room goal that counts as there
    "stop_dist": (0.3, (0.15, 0.5)),       # m: a lidar return closer than this in front of the body stops forward walking
    "stuck_s": (8.0, (4.0, 15.0)),
    "reverse_above": (2.3, (1.6, 3.2)),    # rad: a path behind the robot this far, in a tight spot, is walked backwards
    "reverse_max": (1.2, (0.3, 2.0)),      # m walked backwards at most before turning
    "order": ("bedroom,bathroom,kitchen,living", ["bedroom,bathroom,kitchen,living", "bathroom,bedroom,kitchen,living",
                                                  "bedroom,bathroom,living,kitchen"]),
}

# the goals the robot is given (world x, y): a free spot in each room, like a person naming it
GOALS = {"bedroom": (2.0, 3.8), "bathroom": (1.5, 1.2), "kitchen": (5.2, 5.6), "living": (8.4, 2.0)}
# for measuring only (the robot never reads these): each room's floor as rectangles (x0, y0, x1, y1)
ROOMS = {"bedroom": [(0.0, 2.2, 4.0, 7.0)], "bathroom": [(0.0, 0.0, 2.6, 2.2)], "kitchen": [(4.0, 3.6, 9.6, 7.0)],
         "living": [(4.0, 0.0, 9.6, 3.6)], "hall": [(2.6, 0.0, 4.0, 2.2)]}

RES = 0.05
EXTENT = 16.0               # m: the grid around the start (the robot does not know the apartment's size)
Z_OBST = (0.08, 1.9)        # m above the floor: a return in this band is an obstacle the robot could hit
Z_FREE = 0.3                # m: ray stretches below this height clear the cells under them
FREE_MAX = 6.0              # m: free space is only taken from the near part of a ray
L_OCC, L_FREE, L_MAX = 1.2, -0.35, 4.0
OCC_T, FREE_T = 0.6, -0.5
REV = 0.35                  # m/s backwards command: the R1's 816 net hardly moves at 0.25 (0.03 m in 2 s; 0.19 m/s at 0.35)


def P(sim: Sim, name: str):
    return sim.params.get(name, PARAMS[name][0])


class Grid:
    """Log-odds occupancy in the odometry frame (here: the world frame, because the odometry is exact)."""

    def __init__(self, centre):
        self.n = int(EXTENT / RES)
        self.x0, self.y0 = centre[0] - EXTENT / 2, centre[1] - EXTENT / 2
        self.lo = np.zeros((self.n, self.n), np.float32)        # [ix, iy]
        self.seen = np.zeros((self.n, self.n), bool)
        self._t = np.linspace(0.0, 1.0, 120)

    def cell(self, xy):
        xy = np.asarray(xy, float)
        i = np.floor((xy[..., 0] - self.x0) / RES).astype(np.int64)
        j = np.floor((xy[..., 1] - self.y0) / RES).astype(np.int64)
        return np.clip(i, 0, self.n - 1), np.clip(j, 0, self.n - 1)

    def centre(self, i, j):
        return np.stack([self.x0 + (np.asarray(i) + 0.5) * RES, self.y0 + (np.asarray(j) + 0.5) * RES], -1)

    def _add(self, xy, value):
        if len(xy) == 0:
            return
        i, j = self.cell(xy)
        k = np.unique(i * self.n + j)
        i, j = k // self.n, k % self.n
        self.lo[i, j] = np.clip(self.lo[i, j] + value, -L_MAX, L_MAX)
        self.seen[i, j] = True

    def rays(self, origin, dirs, rng, weight: float = 1.0):
        """Free space along rays (where they run below Z_FREE), occupied cells at returns in the obstacle band."""
        origin = np.asarray(origin, float)
        fin = np.isfinite(rng)
        end = origin + dirs * np.where(fin, rng, 0.0)[:, None]
        obst = fin & (end[:, 2] > Z_OBST[0]) & (end[:, 2] < Z_OBST[1])
        dz = dirs[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s0 = np.where(dz < -1e-6, (origin[2] - Z_FREE) / -dz, np.where(origin[2] < Z_FREE, 0.0, np.inf))
        s0 = np.maximum(s0, 0.0)
        s1 = np.minimum(np.where(fin, rng - np.where(obst, 0.1, 0.0), FREE_MAX), FREE_MAX)
        ok = s1 > s0
        if ok.any():
            s = s0[ok, None] + self._t[None, :] * (s1[ok] - s0[ok])[:, None]
            pts = origin[None, None, :2] + dirs[ok, None, :2] * s[..., None]
            self._add(pts.reshape(-1, 2), L_FREE * weight)
        self._add(end[obst, :2], L_OCC * weight)

    def points(self, pts, weight: float = 1.0):
        """Returns without their rays (camera depth): floor points free, points in the band occupied."""
        z = pts[:, 2]
        self._add(pts[z < 0.04, :2], L_FREE * weight)
        self._add(pts[(z > Z_OBST[0]) & (z < Z_OBST[1]), :2], L_OCC * weight)

    def stood(self, xy, r: float = 0.2):
        i, j = self.cell(xy)
        k = int(math.ceil(r / RES))
        ii, jj = np.mgrid[i - k:i + k + 1, j - k:j + k + 1]
        m = (ii - i) ** 2 + (jj - j) ** 2 <= k * k
        ii, jj = np.clip(ii[m], 0, self.n - 1), np.clip(jj[m], 0, self.n - 1)
        self.lo[ii, jj] = np.minimum(self.lo[ii, jj], -1.0)
        self.seen[ii, jj] = True

    def occupied(self):
        return self.lo > OCC_T

    def free(self):
        return self.lo < FREE_T

    def image(self, path=None, robot=None):
        """The map as an RGB image cropped to what has been seen, north up: unknown grey, free white, occupied
        dark, the path blue, the robot red. Returns (rgb, x0, y0) with x0, y0 the crop's south-west corner."""
        ii, jj = np.nonzero(self.seen)
        if len(ii) == 0:
            return None
        a, b, c, d = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
        lo = self.lo[a:b, c:d]
        img = np.full(lo.shape + (3,), 150, np.uint8)
        img[lo < FREE_T] = 245
        img[lo > OCC_T] = 40
        for pts, col, r in ((path, (40, 110, 230), 0), (None if robot is None else [robot], (230, 40, 40), 2)):
            if pts is None or len(pts) == 0:
                continue
            i, j = self.cell(np.asarray(pts))
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    ok = (i + di >= a) & (i + di < b) & (j + dj >= c) & (j + dj < d)
                    img[i[ok] + di - a, j[ok] + dj - c] = col
        return np.ascontiguousarray(np.flipud(img.transpose(1, 0, 2))), self.x0 + a * RES, self.y0 + c * RES


def astar(cost: np.ndarray, start: tuple, goal: tuple):
    """8-connected A* on a cost grid (inf = blocked); octile heuristic. Returns a list of cells or None."""
    W, H = cost.shape
    flat = cost.ravel().tolist()
    sx, sy = start
    gx, gy = goal
    s, g = sx * H + sy, gx * H + gy
    D2 = math.sqrt(2)
    nbr = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, D2), (1, -1, D2), (-1, 1, D2), (-1, -1, D2))
    best = {s: 0.0}
    came = {}
    openq = [(0.0, 0.0, s)]
    closed = set()
    while openq:
        _, gc, u = heapq.heappop(openq)
        if u == g:
            path = [u]
            while u in came:
                u = came[u]
                path.append(u)
            return [(k // H, k % H) for k in reversed(path)]
        if u in closed:
            continue
        closed.add(u)
        ux, uy = divmod(u, H)
        for dx, dy, step in nbr:
            vx, vy = ux + dx, uy + dy
            if vx < 0 or vy < 0 or vx >= W or vy >= H:
                continue
            v = vx * H + vy
            c = flat[v]
            if c == math.inf or v in closed:
                continue
            ng = gc + step * 0.5 * (c + flat[u])
            if ng < best.get(v, math.inf):
                best[v] = ng
                came[v] = u
                ax, ay = abs(vx - gx), abs(vy - gy)
                h = (ax + ay) + (D2 - 2) * min(ax, ay)
                heapq.heappush(openq, (ng + h, ng, v))
    return None


class Navigator:
    def __init__(self, sim: Sim):
        self.sim = sim
        self.sens = SN.Sensors(sim)
        p = sim.r.base_pos(sim.d)
        self.grid = Grid(p[:2])
        self.path: list | None = None          # world points
        self.goal_xy = None
        self.last_scan = None
        self.lidar_every = max(1, int(round(1.0 / (P(sim, "lidar_hz") * sim.r.step_dt))))
        self.cam_every = max(1, int(round(1.0 / (P(sim, "cam_hz") * sim.r.step_dt))))
        self.replan_every = max(1, int(round(P(sim, "replan_s") / sim.r.step_dt)))
        self.k = 0
        self.last_jpg = None
        self.plans = 0
        self.plan_ms = 0.0
        self.blocked = False
        self.last_plan = -10**9

    # ---- sensing ----------------------------------------------------------------------------------------------
    def sense(self, force: bool = False):
        sim = self.sim
        self.grid.stood(sim.r.base_pos(sim.d)[:2])
        if force or self.k % self.lidar_every == 0:
            sc = self.sens.lidar()
            self.grid.rays(sc["origin"], sc["dirs"], sc["range"])
            self.last_scan = sc
        if force or self.k % self.cam_every == 0:
            c = self.sens.camera(depth=P(sim, "fuse_depth") == "on")
            if "points" in c:
                self.grid.points(c["points"], 0.7)
            self.last_cam = c

    def emit_sensor(self, with_map: bool):
        sim = self.sim
        if not sim.emit or self.last_scan is None:
            return
        sc = self.last_scan
        pts = sc["points"][sc["hit"]]
        if len(pts) > 360:
            pts = pts[np.linspace(0, len(pts) - 1, 360).astype(int)]
        p = sim.r.base_pos(sim.d)
        msg = {"type": "sensor", "t": round(sim.t, 3), "pose": [round(float(p[0]), 3), round(float(p[1]), 3),
                                                                 round(sim.r.yaw(sim.d), 3)],
               "lidar": np.round(pts, 2).ravel().tolist(),
               "lidar_origin": np.round(sc["origin"], 3).tolist()}
        c = getattr(self, "last_cam", None)
        if c is not None:
            msg["jpg"] = SN.jpeg_b64(c["rgb"], 60)
        if self.path:
            msg["path"] = np.round(np.asarray(self.path[::4] + [self.path[-1]]), 2).ravel().tolist()
        if with_map:
            im = self.grid.image(self.path, p[:2])
            if im is not None:
                img, x0, y0 = im
                msg["map"] = {"png": SN.png_b64(img), "x0": round(x0, 3), "y0": round(y0, 3), "res": RES,
                              "w": int(img.shape[1]), "h": int(img.shape[0])}
        sim.emit(msg)

    # ---- planning ---------------------------------------------------------------------------------------------
    def plan(self, goal_xy) -> bool:
        import time
        t0 = time.time()
        sim, g = self.sim, self.grid
        here = sim.r.base_pos(sim.d)[:2]
        si, sj = g.cell(here)
        gi, gj = g.cell(goal_xy)
        ii, jj = np.nonzero(g.seen)
        m = int(1.0 / RES)
        a = max(0, min(ii.min(), si, gi) - m)
        b = min(g.n, max(ii.max(), si, gi) + m + 1)
        c = max(0, min(jj.min(), sj, gj) - m)
        d = min(g.n, max(jj.max(), sj, gj) + m + 1)
        lo = g.lo[a:b, c:d]
        occ = lo > OCC_T
        dist = ndimage.distance_transform_edt(~occ) * RES
        infl, safe = P(sim, "inflate"), P(sim, "safe_r")
        cost = 1.0 + P(sim, "clear_w") * np.clip((safe - dist) / max(1e-3, safe - infl), 0, 1)
        cost = np.where(lo < FREE_T, cost, cost * P(sim, "unknown_cost"))
        blocked = dist < infl
        # the robot may already stand inside the grown obstacles (it turned close to a wall): let it walk out
        yy, xx = np.mgrid[a:b, c:d]
        near = ((yy - si) ** 2 + (xx - sj) ** 2) * RES * RES < 0.4 ** 2
        cost = np.where(blocked & ~(near & (dist > 0.12)), np.inf, np.where(blocked, cost + 20.0, cost))
        s, gl = (si - a, sj - c), (gi - a, gj - c)
        if not np.isfinite(cost[gl]):      # the goal point is inside something: the nearest open cell within 1 m
            fi, fj = np.nonzero(np.isfinite(cost))
            dd = (fi - gl[0]) ** 2 + (fj - gl[1]) ** 2
            if len(dd) == 0 or dd.min() * RES * RES > 1.0:
                self.path = None
                return False
            k = int(np.argmin(dd))
            gl = (int(fi[k]), int(fj[k]))
        cells = astar(cost, (int(s[0]), int(s[1])), (int(gl[0]), int(gl[1])))
        self.plans += 1
        self.plan_ms += (time.time() - t0) * 1000
        if cells is None:
            self.path = None
            return False
        ci = np.array(cells)
        self.path = [tuple(p) for p in g.centre(ci[:, 0] + a, ci[:, 1] + c)]
        return True

    def path_blocked(self) -> bool:
        """Does the current path run through cells now known to be occupied (grown by most of the radius)?"""
        if not self.path:
            return True
        i, j = self.grid.cell(np.asarray(self.path[:40]))
        occ = self.grid.occupied()
        k = max(1, int(P(self.sim, "inflate") * 0.6 / RES))
        for di in (-k, 0, k):
            for dj in (-k, 0, k):
                if occ[np.clip(i + di, 0, self.grid.n - 1), np.clip(j + dj, 0, self.grid.n - 1)].any():
                    return True
        return False

    # ---- driving ----------------------------------------------------------------------------------------------
    def carrot(self, here):
        pts = np.asarray(self.path)
        k = int(np.argmin(np.linalg.norm(pts - here, axis=1)))
        la = P(self.sim, "lookahead")
        acc = 0.0
        for q in range(k, len(pts) - 1):
            acc += float(np.linalg.norm(pts[q + 1] - pts[q]))
            if acc >= la:
                return pts[q + 1], k
        return pts[-1], k

    def clearance(self, here) -> float:
        """Distance from here to the nearest occupied cell of the map (m, up to 1 m)."""
        g = self.grid
        i, j = g.cell(here)
        k = int(1.0 / RES)
        occ = g.occupied()[max(0, i - k):i + k + 1, max(0, j - k):j + k + 1]
        oi, oj = np.nonzero(occ)
        if len(oi) == 0:
            return 1.0
        return float(min(1.0, np.sqrt(((oi + max(0, i - k) - i) ** 2 + (oj + max(0, j - k) - j) ** 2).min()) * RES))

    def front_clear(self, vx: float) -> bool:
        """No lidar return in the obstacle band in a box in front of the body (the body's width, stop_dist plus a
        little per m/s); vx < 0: the same behind it."""
        sc = self.last_scan
        if sc is None:
            return True
        pts = sc["points"][sc["hit"]]
        pts = pts[(pts[:, 2] > Z_OBST[0]) & (pts[:, 2] < Z_OBST[1])]
        sim = self.sim
        p = sim.r.base_pos(sim.d)
        yaw = sim.r.yaw(sim.d)
        rel = pts[:, :2] - p[:2]
        bx = rel[:, 0] * math.cos(yaw) + rel[:, 1] * math.sin(yaw)
        by = -rel[:, 0] * math.sin(yaw) + rel[:, 1] * math.cos(yaw)
        reach = 0.12 + P(sim, "stop_dist") + 0.4 * abs(vx)
        if vx < 0:                       # backing out is slow and short: only what is right behind
            bx, reach = -bx, 0.3
        return not np.any((bx > 0.05) & (bx < reach) & (np.abs(by) < 0.24))

    def go(self, goal_xy, name: str, timeout: float = 150.0) -> bool:
        sim = self.sim
        r, d = sim.r, sim.d
        tol = P(sim, "reach_tol")
        self.goal_xy = np.asarray(goal_xy, float)
        t0 = sim.t
        best, best_t, stucks = math.inf, sim.t, 0
        rev_from = None
        sim.release_waist()
        self.sense(force=True)
        self.plan(goal_xy)
        while sim.t - t0 < timeout:
            here = r.base_pos(d)[:2]
            dist = float(np.linalg.norm(self.goal_xy - here))
            if dist < tol:
                r.cmd = np.zeros(3)
                return True
            if dist < best - 0.15:
                best, best_t = dist, sim.t
            if sim.t - best_t > P(sim, "stuck_s"):
                stucks += 1
                sim.event("stuck", goal=name, at=[round(float(here[0]), 2), round(float(here[1]), 2)], n=stucks)
                if stucks >= 3:
                    return False
                # back off a step if nothing is behind, then plan again
                r.cmd = np.array([-REV, 0.0, 0.0]) if self.front_clear(-REV) else np.zeros(3)
                for _ in range(int(1.2 / r.step_dt)):
                    self.step()
                best, best_t = math.inf, sim.t
                self.plan(goal_xy)
                continue
            if self.k - self.last_plan >= self.replan_every or self.path is None or \
                    (self.blocked and self.k - self.last_plan >= 5):
                self.last_plan = self.k
                ok = self.plan(goal_xy)
                self.blocked = False
                if not ok:
                    r.cmd = np.array([0.0, 0.0, 0.0])
                    self.step()
                    continue
            target, _ = self.carrot(here)
            yaw = r.yaw(d)
            dx, dy = target[0] - here[0], target[1] - here[1]
            err = _wrap(math.atan2(dy, dx) - yaw)
            bx = math.cos(yaw) * dx + math.sin(yaw) * dy
            by = -math.sin(yaw) * dx + math.cos(yaw) * dy
            vmax = P(sim, "vmax") * float(np.clip(dist / 0.8, 0.4, 1.0))
            backing = rev_from is not None and abs(err) > math.pi / 2 and \
                float(np.linalg.norm(here - rev_from)) < P(sim, "reverse_max")
            if not backing and abs(err) > P(sim, "reverse_above") and self.clearance(here) < P(sim, "safe_r"):
                rev_from, backing = here.copy(), True
            if backing and self.front_clear(-REV):
                # the way on is behind and it is tight here (turning would swing the body into something): back out,
                # up to reverse_max, as long as the way is behind
                err = _wrap(err - math.pi)
                r.cmd = np.array([-REV, 0.0, _turn_cmd(err) if abs(err) > 0.3 else 0.0])
                self.step()
                continue
            rev_from = None
            if abs(err) > P(sim, "turn_in_place"):
                # turning on the spot: the G1 drifts least with a slow forward creep (0.08 m in 3 s, 0.28 without),
                # the R1 without (0.10 m, 0.25 with): measured
                vx, vy = (TURN_CREEP if sim.robot == "g1" else 0.0), 0.0
            else:
                vx = vmax * max(0.0, 1.0 - abs(err) / max(P(sim, "turn_in_place"), 1e-3)) ** 0.5
                vx = max(vx, 0.15)
                vy = float(np.clip(1.2 * by, -0.2, 0.2)) if sim.robot == "g1" else 0.0
            if vx > 0 and not self.front_clear(vx):
                vx = 0.0
                self.blocked = True
            r.cmd = np.array([vx, vy, _turn_cmd(err)])
            self.step()
        r.cmd = np.zeros(3)
        return False

    def step(self):
        self.sim.tick()
        self.k += 1
        self.sense()


class Monitor:
    """Ground truth while the robot walks (measurement only): contacts between the robot and anything but the floor,
    the smallest horizontal distance from the pelvis to an obstacle, distance walked."""

    def __init__(self, sim: Sim, sens: SN.Sensors):
        m = sim.m
        self.sens = sens
        self.robot = sens.robot_geom
        self.floor = np.zeros(m.ngeom, bool)
        for g in sens.floor:
            self.floor[g] = True
        self.episodes: list[dict] = []
        self.touch_ticks = 0
        self._touching: dict = {}
        self.min_clear = math.inf
        self.clear_where = None
        self.k = 0
        self.walked = 0.0
        self._last = sim.r.base_pos(sim.d)[:2].copy()
        az = np.radians(np.arange(0, 360, 10.0))
        self._dirs = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], -1)
        self._gid = np.zeros(len(az), np.int32)
        self._dist = np.zeros(len(az))

    def __call__(self, sim: Sim):
        d = sim.d
        self.k += 1
        p = sim.r.base_pos(d)
        self.walked += float(np.linalg.norm(p[:2] - self._last))
        self._last = p[:2].copy()
        n = d.ncon
        now = set()
        if n:
            g = d.contact.geom[:n]
            r1, r2 = self.robot[g[:, 0]], self.robot[g[:, 1]]
            x = (r1 != r2) & ~self.floor[g[:, 0]] & ~self.floor[g[:, 1]]
            for a, b in g[x]:
                w = int(b if self.robot[a] else a)
                # one object = its name before the "/" of its hull parts (SimReady), else the geom's body
                name = (mujoco.mj_id2name(sim.m, mujoco.mjtObj.mjOBJ_GEOM, w) or "").split("/")[0] or \
                    mujoco.mj_id2name(sim.m, mujoco.mjtObj.mjOBJ_BODY, int(sim.m.geom_bodyid[w])) or str(w)
                now.add(name)
        if now:
            self.touch_ticks += 1
        for name in now:
            # an episode: touching an object not touched in the last 0.5 s
            if sim.t - self._touching.get(name, -9.0) > 0.5:
                self.episodes.append({"t": round(sim.t, 2), "with": name,
                                      "at": [round(float(p[0]), 2), round(float(p[1]), 2)]})
                sim.event("collision", object=name)
            self._touching[name] = sim.t
        if self.k % 5 == 0:
            self.sens._hide_robot()
            try:
                for h in (0.12, 0.35, 0.65, 1.0):
                    o = np.array([p[0], p[1], h])
                    mujoco.mj_multiRay(sim.m, d, o, self._dirs.ravel(), self.sens.lidar_mask, 1, -1, self._gid,
                                       self._dist, None, len(self._dirs), 5.0)
                    ok = self._gid >= 0
                    if ok.any():
                        v = float(self._dist[ok].min())
                        if v < self.min_clear:
                            self.min_clear = v
                            self.clear_where = [round(float(p[0]), 2), round(float(p[1]), 2), h]
            finally:
                self.sens._show_robot()


def in_room(name, xy) -> bool:
    return any(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1 for x0, y0, x1, y1 in ROOMS[name])


def floor_truth(sim: Sim, sens: SN.Sensors, lay: A.Layout, step: float = 0.1):
    """Ground truth: the apartment's open floor on a 10 cm grid (a ray down from 2.3 m meets the floor)."""
    xs = np.arange(step / 2, lay.room[0], step)
    ys = np.arange(step / 2, lay.room[1], step)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    out = np.zeros(X.shape, bool)
    gid = np.zeros(1, np.int32)
    down = np.array([0.0, 0.0, -1.0])
    sens._hide_robot()
    try:
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                mujoco.mj_ray(sim.m, sim.d, np.array([X[i, j], Y[i, j], 2.3]), down, sens.lidar_mask, 1, -1, gid)
                out[i, j] = gid[0] in sens.floor
    finally:
        sens._show_robot()
    return X, Y, out


def run(opts: dict, summary: str | None) -> dict:
    lay = opts.get("layout", A.L)
    # no still frames of the bed at the end (judge.py has no vision check for this task)
    sim = Sim(**{"start": lay.start, **opts, "final_prefix": None}, cloths=(), tools=())
    result = {"task": "autonav", "robot": sim.robot, "params": {k: P(sim, k) for k in PARAMS}}
    nav = Navigator(sim)
    mon = Monitor(sim, nav.sens)
    sim.on_tick.append(mon)
    start = sim.r.base_pos(sim.d)[:2].copy()
    order = [s.strip() for s in str(P(sim, "order")).split(",") if s.strip() in GOALS]
    reached, arrive, entered = {}, {}, set()
    nxt = {"sensor": 0.0, "map": 0.0}

    def watch(s):
        here = s.r.base_pos(s.d)[:2]
        for nm in ROOMS:
            if in_room(nm, here):
                entered.add(nm)
        if s.t >= nxt["sensor"]:          # to the browser: once a second, the map every 5 s
            nxt["sensor"] = s.t + 1.0
            with_map = s.t >= nxt["map"]
            if with_map:
                nxt["map"] = s.t + 5.0
            nav.emit_sensor(with_map)

    sim.on_tick.append(watch)
    try:
        sim.caption = "look around: lidar + camera"
        sim.hold(1.0)
        nav.sense(force=True)
        nav.emit_sensor(with_map=True)
        for name in order + ["start"]:
            goal = GOALS.get(name, tuple(start))
            sim.caption = f"to the {name}" if name != "start" else "back to the start"
            sim.event("goal", room=name, xy=[round(goal[0], 2), round(goal[1], 2)])
            t0 = sim.t
            ok = nav.go(goal, name)
            here = sim.r.base_pos(sim.d)[:2]
            reached[name] = ok
            arrive[name] = round(sim.t - t0, 1)
            sim.event("reached" if ok else "gave up", room=name, at=[round(float(here[0]), 2), round(float(here[1]), 2)],
                      seconds=arrive[name])
        sim.r.cmd = np.zeros(3)
        sim.hold(0.6)
        result["fell"] = False
    except Fell as e:
        result["fell"] = True
        result["error"] = str(e)
    here = sim.r.base_pos(sim.d)[:2]
    rooms = [n for n in order]
    result["rooms_reached"] = [n for n in rooms if reached.get(n)]
    result["rooms_reached_share"] = round(sum(bool(reached.get(n)) for n in GOALS) / len(GOALS), 3)
    result["rooms_entered"] = sorted(entered)
    result["returned"] = bool(reached.get("start")) and float(np.linalg.norm(here - start)) < 0.5
    result["seconds_per_goal"] = arrive
    result["nav_seconds"] = round(sim.t, 1)
    result["walked_m"] = round(mon.walked, 1)
    result["collisions"] = len(mon.episodes)
    result["collision_ticks"] = mon.touch_ticks
    result["collision_list"] = mon.episodes[:20]
    result["min_clearance_m"] = round(mon.min_clear, 3) if math.isfinite(mon.min_clear) else None
    result["min_clearance_at"] = mon.clear_where
    result["lidar_scans"] = nav.sens.scans
    result["camera_frames"] = nav.sens.frames
    result["plans"] = nav.plans
    result["plan_ms_mean"] = round(nav.plan_ms / max(1, nav.plans), 1)
    # how much of the apartment's floor the map knows as free, and how much of what it calls free is not
    X, Y, truth = floor_truth(sim, nav.sens, lay)
    i, j = nav.grid.cell(np.stack([X, Y], -1))
    free, occ = nav.grid.free()[i, j], nav.grid.occupied()[i, j]
    result["map_coverage"] = round(float((free & truth).sum() / max(1, truth.sum())), 3)
    result["map_free_wrong"] = round(float((free & ~truth).sum() / max(1, free.sum())), 3)
    result["map_occupied_cells"] = int(nav.grid.occupied().sum())
    nav.emit_sensor(with_map=True)
    nav.sens.close()
    out = sim.close(summary, **result)
    if not opts.get("emit"):
        print(json.dumps({k: v for k, v in out.items() if k != "events"}, indent=1))
    return out


if __name__ == "__main__":
    cli(run, __doc__, "autonav")
