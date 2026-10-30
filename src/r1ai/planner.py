"""Fast depth-reactive 2D costmap, A* path planner, string-pulling, and 5-10s lookahead 'Walk around' planner.

Recalculates in <5 ms on every incoming depth scan:
1. Builds a 10 cm 2D costmap combining known map geometry (if any), accumulated 2D depth occupancy cells, and the
   latest camera PolarScan (carving free rays and marking obstacle hits in front of the robot).
2. Inflates obstacles by the robot's 0.25 m radius (lethal within 0.26 m) plus a soft clearance halo (0.26..0.65 m)
   so paths stay centred in corridors and doorways.
3. If the target is an obstacle box/pillar (e.g. 'obstacle 121'), resolves the nearest free standoff point (~0.55 m
   outside its footprint) so A* plans right up to the object's approachable side.
4. Runs 8-connected clearance-weighted A* and line-of-sight string-pulling to produce a smooth 5-10 second lookahead
   trajectory (`planned_path`) and the next Pure-Pursuit carrot waypoint.
5. In 'Walk around' (autonomous roam) mode, continuously plans 5-10 seconds (3.0-5.0 m) ahead into open, unvisited
   corridors using incoming depth maps without crashing into objects.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .obstacle import MAX_SCAN_M, PolarScan

CELL_M = 0.10
ROBOT_R_M = 0.31  # lethal inflation radius (0.25 m robot radius + half-cell discretization margin)
HALO_R_M = 0.65   # soft clearance halo radius
CARROT_M = 0.85   # Pure-Pursuit lookahead distance along the string-pulled path
HORIZON_M = 4.5   # 5-10 second lookahead horizon at ~0.45 m/s
STOP_SHORT_M_OFFSET = 0.62  # cm.lethal is already inflated by ROBOT_R_M=0.31; decide() subtracts STOP_SHORT_M=0.70


def _wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


class Costmap2D:
    """10 cm 2D grid with lethal obstacle mask and soft clearance cost."""

    def __init__(self, x0: float, x1: float, y0: float, y1: float, cell_m: float = CELL_M) -> None:
        self.cell_m = cell_m
        self.x0 = float(x0) - 1.0
        self.y0 = float(y0) - 1.0
        self.nx = max(20, int(math.ceil((float(x1) - float(x0) + 2.0) / cell_m)))
        self.ny = max(20, int(math.ceil((float(y1) - float(y0) + 2.0) / cell_m)))
        self.occ = np.zeros((self.nx, self.ny), dtype=bool)
        self.lethal = np.zeros((self.nx, self.ny), dtype=bool)
        self.cost = np.ones((self.nx, self.ny), dtype=np.float32)

    def to_ij(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(np.clip(math.floor((x - self.x0) / self.cell_m), 0, self.nx - 1))
        iy = int(np.clip(math.floor((y - self.y0) / self.cell_m), 0, self.ny - 1))
        return ix, iy

    def to_xy(self, ix: int, iy: int) -> Tuple[float, float]:
        return round(self.x0 + (ix + 0.5) * self.cell_m, 3), round(self.y0 + (iy + 0.5) * self.cell_m, 3)

    def mark_point(self, x: float, y: float, r: float = 0.0) -> None:
        ix, iy = self.to_ij(x, y)
        rad = max(0, int(math.ceil(r / self.cell_m)))
        if rad == 0:
            self.occ[ix, iy] = True
            return
        x_lo, x_hi = max(0, ix - rad), min(self.nx, ix + rad + 1)
        y_lo, y_hi = max(0, iy - rad), min(self.ny, iy + rad + 1)
        xx, yy = np.ogrid[x_lo - ix: x_hi - ix, y_lo - iy: y_hi - iy]
        self.occ[x_lo:x_hi, y_lo:y_hi] |= (xx * xx + yy * yy) <= (r / self.cell_m + 0.3) ** 2

    def mark_segment(self, ax: float, ay: float, bx: float, by: float, thickness: float = 0.06) -> None:
        length = math.hypot(bx - ax, by - ay)
        steps = max(2, int(math.ceil(length / (self.cell_m * 0.5))))
        for t in np.linspace(0.0, 1.0, steps):
            self.mark_point(ax + t * (bx - ax), ay + t * (by - ay), r=thickness * 0.5)

    def mark_box(self, cx: float, cy: float, w: float, d: float, yaw_deg: float = 0.0) -> None:
        hw, hd = max(w * 0.5, self.cell_m * 0.55), max(d * 0.5, self.cell_m * 0.55)
        rad = int(math.ceil(math.hypot(hw, hd) / self.cell_m)) + 1
        ix, iy = self.to_ij(cx, cy)
        x_lo, x_hi = max(0, ix - rad), min(self.nx, ix + rad + 1)
        y_lo, y_hi = max(0, iy - rad), min(self.ny, iy + rad + 1)
        xs = self.x0 + (np.arange(x_lo, x_hi)[:, None] + 0.5) * self.cell_m - cx
        ys = self.y0 + (np.arange(y_lo, y_hi)[None, :] + 0.5) * self.cell_m - cy
        a = math.radians(yaw_deg)
        ca, sa = math.cos(a), math.sin(a)
        lx = ca * xs + sa * ys
        ly = -sa * xs + ca * ys
        self.occ[x_lo:x_hi, y_lo:y_hi] |= (np.abs(lx) <= hw) & (np.abs(ly) <= hd)

    def carve_scan(self, rx: float, ry: float, yaw_rad: float, scan: Optional[PolarScan]) -> None:
        """Update the map with the latest incoming depth PolarScan: clear free rays and mark obstacle hits."""
        if scan is None:
            return
        for az_deg, rng in zip(scan.azimuths_deg, scan.ranges_m):
            r = float(rng)
            ang = yaw_rad + math.radians(float(az_deg))
            ca, sa = math.cos(ang), math.sin(ang)
            # Clear free space along ray up to r - 0.18 m
            steps = int(max(0.0, min(r - 0.18, MAX_SCAN_M - 0.2)) / (self.cell_m * 0.8))
            for s in range(1, steps):
                d = s * self.cell_m * 0.8
                ix, iy = self.to_ij(rx + d * ca, ry + d * sa)
                self.occ[ix, iy] = False
            if r < MAX_SCAN_M - 0.15:
                self.mark_point(rx + r * ca, ry + r * sa, r=0.05)

    def finalize(self, rx: float, ry: float, robot_r: float = ROBOT_R_M, halo_r: float = HALO_R_M) -> None:
        """Compute lethal mask (inflated by robot_r) and soft clearance cost (inflated by halo_r)."""
        occ_idx = np.argwhere(self.occ)
        self.lethal[:] = False
        self.cost[:] = 1.0
        if len(occ_idx) == 0:
            return

        r_leth = int(math.ceil(robot_r / self.cell_m))
        r_halo = int(math.ceil(halo_r / self.cell_m))

        # Fast disk stamping via offset shifts
        for dx in range(-r_halo, r_halo + 1):
            for dy in range(-r_halo, r_halo + 1):
                dist = math.hypot(dx, dy) * self.cell_m
                if dist > halo_r:
                    continue
                x_src = slice(max(0, -dx), self.nx - max(0, dx))
                y_src = slice(max(0, -dy), self.ny - max(0, dy))
                x_dst = slice(max(0, dx), self.nx + min(0, dx))
                y_dst = slice(max(0, dy), self.ny + min(0, dy))
                m = self.occ[x_src, y_src]
                if dist <= robot_r:
                    self.lethal[x_dst, y_dst] |= m
                else:
                    penalty = 1.0 + 3.2 * ((halo_r - dist) / max(halo_r - robot_r, 1e-3)) ** 2
                    self.cost[x_dst, y_dst] = np.where(m, np.maximum(self.cost[x_dst, y_dst], penalty), self.cost[x_dst, y_dst])

        # Ensure the robot's current cell is unlocked if it started slightly inside an inflation margin
        rix, riy = self.to_ij(rx, ry)
        if self.lethal[rix, riy]:
            self.lethal[max(0, rix - 1): min(self.nx, rix + 2), max(0, riy - 1): min(self.ny, riy + 2)] = False

    def line_free(self, x1: float, y1: float, x2: float, y2: float, max_cost: float = 2.8) -> bool:
        """True if the straight segment (x1,y1)->(x2,y2) is free of lethal obstacles and heavy halo grazing."""
        dist = math.hypot(x2 - x1, y2 - y1)
        steps = max(2, int(math.ceil(dist / (self.cell_m * 0.6))))
        for t in np.linspace(0.0, 1.0, steps):
            ix, iy = self.to_ij(x1 + t * (x2 - x1), y1 + t * (y2 - y1))
            if self.lethal[ix, iy] or self.cost[ix, iy] > max_cost:
                return False
        return True


def build_costmap(
    rx: float,
    ry: float,
    yaw_rad: float,
    world: Optional[Dict[str, Any]] = None,
    occ_cells: Optional[List[Dict[str, float]]] = None,
    scan: Optional[PolarScan] = None,
    goal_xy: Optional[Tuple[float, float]] = None,
    ignore_box_at: Optional[Tuple[float, float]] = None,
) -> Costmap2D:
    """Construct a 2D costmap from simulator/LiDAR world geometry (if present), memory occupancy, and live depth scan."""
    if world and "room" in world:
        x0, x1, y0, y1 = [float(v) for v in world["room"]]
    else:
        pts_x = [rx, rx + 5.0, rx - 5.0] + ([goal_xy[0]] if goal_xy else []) + [c["x"] for c in (occ_cells or [])]
        pts_y = [ry, ry + 5.0, ry - 5.0] + ([goal_xy[1]] if goal_xy else []) + [c["y"] for c in (occ_cells or [])]
        x0, x1, y0, y1 = min(pts_x) - 2.0, max(pts_x) + 2.0, min(pts_y) - 2.0, max(pts_y) + 2.0

    cm = Costmap2D(x0, x1, y0, y1)

    if world:
        for w in world.get("walls") or []:
            z = w.get("z") or [0.0, 3.0]
            if z[0] >= 1.5 or w.get("mat") == "door_frame":
                continue
            a, b = w["a"], w["b"]
            cm.mark_segment(float(a[0]), float(a[1]), float(b[0]), float(b[1]), thickness=0.08)
        for b in world.get("boxes") or []:
            bx, by = float(b["pos"][0]), float(b["pos"][1])
            if ignore_box_at and math.hypot(bx - ignore_box_at[0], by - ignore_box_at[1]) < 0.08:
                continue
            cm.mark_box(bx, by, float(b["size"][0]), float(b["size"][1]), float(b.get("yaw_deg", 0.0)))
        for p in world.get("pillars") or []:
            px, py = float(p["pos"][0]), float(p["pos"][1])
            if ignore_box_at and math.hypot(px - ignore_box_at[0], py - ignore_box_at[1]) < 0.08:
                continue
            cm.mark_point(px, py, r=float(p.get("r", 0.25)))
        for per in world.get("people") or []:
            px, py = float(per["pos"][0]), float(per["pos"][1])
            if ignore_box_at and math.hypot(px - ignore_box_at[0], py - ignore_box_at[1]) < 0.15:
                continue
            cm.mark_point(px, py, r=0.45)

    for c in occ_cells or []:
        if float(c.get("p", 1.0)) >= 0.75:
            cm.mark_point(float(c["x"]), float(c["y"]), r=0.05)

    # When no static world map is loaded, carve free space and mark hits directly from the live depth scan
    if not world:
        cm.carve_scan(rx, ry, yaw_rad, scan)
    cm.finalize(rx, ry)
    return cm


def resolve_standoff_goal(cm: Costmap2D, rx: float, ry: float, gx: float, gy: float) -> Tuple[int, int]:
    """If (gx, gy) lies inside an obstacle footprint (e.g. 'obstacle 121'), pick the nearest free standoff cell."""
    gix, giy = cm.to_ij(gx, gy)
    if not cm.lethal[gix, giy]:
        return gix, giy
    best = (gix, giy)
    best_score = 1e9
    for rad_cells in range(2, 14):
        found_ring = False
        for dx in range(-rad_cells, rad_cells + 1):
            for dy in range(-rad_cells, rad_cells + 1):
                if abs(dx) != rad_cells and abs(dy) != rad_cells:
                    continue
                ix, iy = gix + dx, giy + dy
                if 0 <= ix < cm.nx and 0 <= iy < cm.ny and not cm.lethal[ix, iy]:
                    wx, wy = cm.to_xy(ix, iy)
                    score = math.hypot(wx - gx, wy - gy) * 3.0 + math.hypot(wx - rx, wy - ry) * 0.2 + float(cm.cost[ix, iy])
                    if score < best_score:
                        best_score = score
                        best = (ix, iy)
                        found_ring = True
        if found_ring:
            break
    return best


def astar_plan(cm: Costmap2D, rx: float, ry: float, gx: float, gy: float) -> List[Tuple[float, float]]:
    """8-connected clearance-weighted A* search + line-of-sight string-pulling."""
    s_ij = cm.to_ij(rx, ry)
    g_ij = resolve_standoff_goal(cm, rx, ry, gx, gy)
    if s_ij == g_ij:
        return [(round(rx, 3), round(ry, 3)), cm.to_xy(*g_ij)]

    nx, ny = cm.nx, cm.ny
    lethal = cm.lethal
    cost_grid = cm.cost

    g_score = np.full((nx, ny), np.inf, dtype=np.float32)
    g_score[s_ij] = 0.0
    visited = np.zeros((nx, ny), dtype=bool)
    parent_x = np.full((nx, ny), -1, dtype=np.int16)
    parent_y = np.full((nx, ny), -1, dtype=np.int16)

    gx_i, gy_i = g_ij
    pq: List[Tuple[float, int, int]] = [(math.hypot(gx_i - s_ij[0], gy_i - s_ij[1]), s_ij[0], s_ij[1])]
    neighbors = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))

    reached_ij = None
    closest_ij = s_ij
    closest_h = math.hypot(gx_i - s_ij[0], gy_i - s_ij[1])

    while pq:
        _, cx, cy = heapq.heappop(pq)
        if visited[cx, cy]:
            continue
        visited[cx, cy] = True
        if (cx, cy) == g_ij:
            reached_ij = g_ij
            break
        cur_g = float(g_score[cx, cy])
        for dx, dy, step_len in neighbors:
            nx_i, ny_i = cx + dx, dy + cy
            if not (0 <= nx_i < nx and 0 <= ny_i < ny) or visited[nx_i, ny_i] or lethal[nx_i, ny_i]:
                continue
            ng = cur_g + step_len * float(cost_grid[nx_i, ny_i])
            if ng < float(g_score[nx_i, ny_i]):
                g_score[nx_i, ny_i] = ng
                parent_x[nx_i, ny_i] = cx
                parent_y[nx_i, ny_i] = cy
                h = math.hypot(gx_i - nx_i, gy_i - ny_i)
                if h < closest_h:
                    closest_h = h
                    closest_ij = (nx_i, ny_i)
                heapq.heappush(pq, (ng + h, nx_i, ny_i))

    end_ij = reached_ij or closest_ij
    raw_cells: List[Tuple[int, int]] = []
    cur = end_ij
    while cur != (-1, -1) and len(raw_cells) < nx * ny:
        raw_cells.append(cur)
        if cur == s_ij:
            break
        px, py = int(parent_x[cur]), int(parent_y[cur])
        cur = (px, py)
    raw_cells.reverse()

    pts = [(round(rx, 3), round(ry, 3))] + [cm.to_xy(ix, iy) for ix, iy in raw_cells[1:]]
    if len(pts) <= 2:
        return pts

    # String-pulling (greedy line-of-sight shortcutting on the clearance costmap)
    pulled: List[Tuple[float, float]] = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        furthest = i + 1
        for j in range(len(pts) - 1, i + 1, -1):
            if cm.line_free(pts[i][0], pts[i][1], pts[j][0], pts[j][1]):
                furthest = j
                break
        pulled.append(pts[furthest])
        i = furthest
    return pulled


def carrot_on_path(path: List[Tuple[float, float]], rx: float, ry: float, lookahead_m: float = CARROT_M) -> Tuple[float, float]:
    """Point along the polyline `lookahead_m` ahead of (rx, ry)."""
    if not path:
        return rx, ry
    if len(path) == 1:
        return path[0]
    acc = 0.0
    px, py = rx, ry
    for wx, wy in path[1:]:
        seg = math.hypot(wx - px, wy - py)
        if acc + seg >= lookahead_m and seg > 1e-6:
            t = (lookahead_m - acc) / seg
            return round(px + t * (wx - px), 3), round(py + t * (wy - py), 3)
        acc += seg
        px, py = wx, wy
    return path[-1]


def plan_to_target(
    rx: float,
    ry: float,
    yaw_deg: float,
    gx: float,
    gy: float,
    label: str = "target",
    world: Optional[Dict[str, Any]] = None,
    occ_cells: Optional[List[Dict[str, float]]] = None,
    scan: Optional[PolarScan] = None,
) -> Dict[str, Any]:
    """Recalculate global + 5-10s local path to (gx, gy) and return a pilot look dict + planned_path."""
    yaw_rad = math.radians(yaw_deg)
    cm = build_costmap(rx, ry, yaw_rad, world=world, occ_cells=occ_cells, scan=scan, goal_xy=(gx, gy))
    path = astar_plan(cm, rx, ry, gx, gy)
    end_x, end_y = path[-1]
    true_dist = math.hypot(gx - rx, gy - ry)
    standoff_dist = math.hypot(end_x - rx, end_y - ry)

    # Check if we have arrived at the standoff point or within 0.85 m of the object centre
    if standoff_dist <= 0.38 or true_dist <= 0.85:
        g_bear = _wrap_deg(math.degrees(math.atan2(gy - ry, gx - rx)) - yaw_deg)
        if abs(g_bear) > 18.0:
            act = "turn_left" if g_bear > 0 else "turn_right"
            return {
                "summary": f"at {label} ({true_dist:.2f} m); turning {g_bear:+.0f}° to face it",
                "action": act,
                "goal_visible": True,
                "goal_bearing": "left" if g_bear > 0 else "right",
                "goal_bearing_deg": round(g_bear, 1),
                "goal_distance_m": round(true_dist, 2),
                "goal_reached": False,
                "turn_deg": round(abs(g_bear), 1),
                "path_ahead_clear_m": 2.0,
                "planned_path": [[round(x, 2), round(y, 2)] for x, y in path],
            }
        return {
            "summary": f"reached {label} ({true_dist:.2f} m)",
            "action": "done",
            "goal_visible": True,
            "goal_bearing": "ahead",
            "goal_bearing_deg": round(g_bear, 1),
            "goal_distance_m": round(true_dist, 2),
            "goal_reached": True,
            "turn_deg": 0.0,
            "path_ahead_clear_m": 2.0,
            "planned_path": [[round(x, 2), round(y, 2)] for x, y in path],
        }

    # Since `path` is string-pulled from (rx, ry), `path[1]` is the furthest point on the path with a clear straight
    # line of sight from (rx, ry); aiming past `path[1]` would cut the corner through the obstacle at `path[1]`.
    cx, cy = path[1] if len(path) >= 2 else path[-1]
    seg1_len = math.hypot(cx - rx, cy - ry)
    if seg1_len < 0.25 and len(path) >= 3:
        # path[1] is the corner the robot is already standing on (within a cell and a half): aiming at it only
        # dithers the heading by +-10 deg forever without a step; aim at the next one
        cx, cy = path[2]
        seg1_len = math.hypot(cx - rx, cy - ry)
    c_bear = _wrap_deg(math.degrees(math.atan2(cy - ry, cx - rx)) - yaw_deg)
    # Path distance remaining along the polyline
    path_len = sum(math.hypot(path[k + 1][0] - path[k][0], path[k + 1][1] - path[k][1]) for k in range(len(path) - 1))

    # Measure free clearance straight ahead on the costmap (up to 4.5 m)
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
    map_clear_m = 4.5
    for d in np.linspace(0.15, 4.5, 45):
        ix, iy = cm.to_ij(rx + d * ca, ry + d * sa)
        if cm.lethal[ix, iy]:
            map_clear_m = float(d) + STOP_SHORT_M_OFFSET
            break

    # Turn toward path[1] if it is off-axis (>12 deg), OR if straight ahead is blocked before reaching path[1]
    need_turn = abs(c_bear) > 12.0 or (map_clear_m < 1.15 and abs(c_bear) >= 3.0)
    if need_turn:
        act = "turn_left" if c_bear > 0 else "turn_right"
        side = "left" if c_bear > 0 else "right"
    else:
        act = "forward"
        side = "ahead"

    # Check for any person within the forward hemisphere (+-55 deg)
    nearest_person_m: Optional[float] = None
    if world:
        for per in world.get("people") or []:
            px, py = float(per["pos"][0]), float(per["pos"][1])
            p_dist = math.hypot(px - rx, py - ry)
            p_bear = _wrap_deg(math.degrees(math.atan2(py - ry, px - rx)) - yaw_deg)
            if abs(p_bear) <= 55.0 and (nearest_person_m is None or p_dist < nearest_person_m):
                nearest_person_m = round(p_dist, 2)

    # Step up to seg1_len along the collision-free segment to path[1]
    seg_clear_m = min(4.2, max(1.12, min(seg1_len + 0.72, map_clear_m)))
    return {
        "summary": f"path to {label}: {path_len:.1f} m ({len(path) - 1} segments), next waypoint {c_bear:+.0f}° ({seg1_len:.1f} m)",
        "action": act,
        "goal_visible": True,
        "goal_bearing": side,
        "goal_bearing_deg": round(c_bear, 1),
        "goal_distance_m": round(max(seg1_len + 0.72, 0.85), 2),
        "goal_reached": False,
        "nearest_person_m": nearest_person_m,
        "turn_deg": round(max(abs(c_bear), 10.0) if need_turn else abs(c_bear), 1),
        "path_ahead_clear_m": round(seg_clear_m, 2),
        "open_ahead": seg_clear_m >= 2.0 and abs(c_bear) <= 10.0,
        "planned_path": [[round(x, 2), round(y, 2)] for x, y in path],
    }


def plan_walk_around(
    rx: float,
    ry: float,
    yaw_deg: float,
    visited_path: List[List[float]],
    current_frontier: Optional[Tuple[float, float]] = None,
    world: Optional[Dict[str, Any]] = None,
    occ_cells: Optional[List[Dict[str, float]]] = None,
    scan: Optional[PolarScan] = None,
) -> Tuple[Dict[str, Any], Tuple[float, float]]:
    """5-10 second lookahead autonomous exploration ('Walk around'): picks an open frontier 3.0-4.8 m ahead and plans A* to it."""
    yaw_rad = math.radians(yaw_deg)
    cm = build_costmap(rx, ry, yaw_rad, world=world, occ_cells=occ_cells, scan=scan)

    # Keep the current frontier if it is still 1.0..5.5 m away, free of obstacles, and reachable
    if current_frontier is not None:
        fx, fy = current_frontier
        f_dist = math.hypot(fx - rx, fy - ry)
        fix, fiy = cm.to_ij(fx, fy)
        if 1.0 <= f_dist <= 5.5 and not cm.lethal[fix, fiy] and cm.cost[fix, fiy] < 2.2:
            path = astar_plan(cm, rx, ry, fx, fy)
            end_err = math.hypot(path[-1][0] - fx, path[-1][1] - fy)
            if len(path) >= 2 and end_err < 0.45:
                look = plan_to_target(rx, ry, yaw_deg, fx, fy, label="5-10s roam frontier", world=world, occ_cells=occ_cells, scan=scan)
                look["goal_reached"] = False
                if look["action"] == "done":
                    look["action"] = "forward"
                return look, (fx, fy)

    # Sample candidate 5-10s lookahead frontiers (distances 2.5..4.5 m across angles -150..+150 deg)
    recent = [(p[0], p[1]) for p in (visited_path or [])[-45:]]
    best_pt = (rx + 2.5 * math.cos(yaw_rad), ry + 2.5 * math.sin(yaw_rad))
    best_score = -1e9

    for ang_off in (0, 20, -20, 40, -40, 65, -65, 95, -95, 130, -130, 165):
        ang = yaw_rad + math.radians(ang_off)
        ca, sa = math.cos(ang), math.sin(ang)
        for dist in (4.2, 3.2, 2.2):
            cx, cy = rx + dist * ca, ry + dist * sa
            ix, iy = cm.to_ij(cx, cy)
            if cm.lethal[ix, iy] or cm.cost[ix, iy] > 1.8:
                continue
            path = astar_plan(cm, rx, ry, cx, cy)
            if len(path) < 2 or math.hypot(path[-1][0] - cx, path[-1][1] - cy) > 0.35:
                continue
            # Prefer forward continuity, open clearance, longer 5-10s horizon, and unvisited areas
            novelty = min((math.hypot(cx - vx, cy - vy) for vx, vy in recent), default=4.0)
            heading_bonus = 1.8 * math.cos(math.radians(ang_off))
            score = dist * 1.2 + heading_bonus + min(novelty, 3.5) * 1.1 - float(cm.cost[ix, iy]) * 1.5
            if score > best_score:
                best_score = score
                best_pt = (round(cx, 2), round(cy, 2))

    look = plan_to_target(rx, ry, yaw_deg, best_pt[0], best_pt[1], label="5-10s roam frontier", world=world, occ_cells=occ_cells, scan=scan)
    look["goal_reached"] = False
    if look["action"] == "done":
        look["action"] = "forward"
    return look, best_pt


def fused_obstacles_from_session(session_dir: Any, z_band: Tuple[float, float] = (0.15, 1.50), cell_m: float = 0.12) -> List[Dict[str, float]]:
    """Read occupied 3D voxels from `live/fused.bin` (written by FusedMap in recon/live.py) and project body-height voxels to 2D obstacle cells."""
    from pathlib import Path
    from .recon.geometry import unpack_points

    if not session_dir:
        return []
    fused_path = Path(session_dir) / "live" / "fused.bin"
    if not fused_path.is_file():
        return []
    try:
        pts, _ = unpack_points(fused_path.read_bytes())
    except Exception:
        return []
    if len(pts) == 0:
        return []
    in_band = (pts[:, 2] >= z_band[0]) & (pts[:, 2] <= z_band[1])
    xy = pts[in_band, :2]
    if len(xy) == 0:
        return []
    q = np.floor(xy / cell_m).astype(np.int64)
    uniq, counts = np.unique(q, axis=0, return_counts=True)
    # Require >= 2 vertical voxels in a 12 cm column so isolated noise points don't block corridors
    keep = uniq[counts >= 2][:1200]
    return [{"x": round((int(ix) + 0.5) * cell_m, 2), "y": round((int(iy) + 0.5) * cell_m, 2), "p": 0.90} for ix, iy in keep]


def check_unexpected_obstacle(
    rx: float,
    ry: float,
    yaw_deg: float,
    world: Optional[Dict[str, Any]] = None,
    occ_cells: Optional[List[Dict[str, float]]] = None,
    scan: Optional[PolarScan] = None,
    goal_xy: Optional[Tuple[float, float]] = None,
) -> Optional[str]:
    """10 Hz mid-step reflex check: returns an emergency stop reason if a person (<1.5 m), animal (<1.3 m), or
    unexpected depth-mapped obstacle (<0.78 m in the forward corridor) appears in front of the robot while walking."""
    yaw_rad = math.radians(yaw_deg)
    ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)

    if world:
        for per in world.get("people") or []:
            px, py = float(per["pos"][0]), float(per["pos"][1])
            d = math.hypot(px - rx, py - ry)
            bear = _wrap_deg(math.degrees(math.atan2(py - ry, px - rx)) - yaw_deg)
            if d < 1.50 and abs(bear) <= 50.0:
                return f"person stepped in front at {d:.2f} m ({bear:+.0f}°): emergency stop"
        for ani in world.get("animals") or []:
            ax, ay = float(ani["pos"][0]), float(ani["pos"][1])
            d = math.hypot(ax - rx, ay - ry)
            bear = _wrap_deg(math.degrees(math.atan2(ay - ry, ax - rx)) - yaw_deg)
            if d < 1.30 and abs(bear) <= 50.0:
                return f"animal in front at {d:.2f} m ({bear:+.0f}°): emergency stop"

    goal_dist = math.hypot(goal_xy[0] - rx, goal_xy[1] - ry) if goal_xy else 99.0

    # Check depth-fused 2D obstacle cells in the robot's immediate forward corridor (0.20..0.78 m ahead, +-0.32 m wide)
    for c in occ_cells or []:
        if float(c.get("p", 1.0)) < 0.75:
            continue
        dx, dy = float(c["x"]) - rx, float(c["y"]) - ry
        x_body = ca * dx + sa * dy
        y_body = -sa * dx + ca * dy
        if 0.20 <= x_body <= 0.78 and abs(y_body) <= 0.32:
            if goal_xy and math.hypot(float(c["x"]) - goal_xy[0], float(c["y"]) - goal_xy[1]) < 0.45:
                continue
            return f"unexpected depth obstacle at {math.hypot(dx, dy):.2f} m ahead: stopping to replan"

    # Check live camera depth/stixel polar scan if provided
    if scan is not None and scan.forward_clear_m < 0.78 and goal_dist > 0.95:
        return f"depth scan obstacle at {scan.forward_clear_m:.2f} m ahead: stopping to replan"

    return None

