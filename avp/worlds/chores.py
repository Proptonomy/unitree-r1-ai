"""The chores of a world: avp/training/tasks.py's, which the scripted player has shown can be done, moved to where they fit in this building. The training side owns what they mean; this file finds them room.

Every chore has what it needs within a standing G1's reach: 0.4 m ahead of its base, at 0.75 to 1.05 m, as avp/training/README.md measured it. So nothing starts on the floor or at the head of a bed.
Where a chore needs a surface the plan doesn't have, a small side table is added and the notes say so. A chore that fits nowhere isn't there, and the notes say that too.
"""

from __future__ import annotations

import math
import sys

import deps

deps.ready()

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

import furnish as F  # noqa: E402
import mesh as M  # noqa: E402
import physics as Y  # noqa: E402
import pieces as P  # noqa: E402
import shell as S  # noqa: E402

STAND_GAP = 0.18        # m from a working edge: what the library's reach was measured at
STAND_CLEAR = 0.1       # m of floor round a chore's stand, as avp/training/world_eval.py asks
WALK_CLEAR = 0.2        # m round where it walks with its arms in
ON_FLOOR_MARGIN = 0.03  # m round something the chore stands on the floor
DOORWAY_KEEP = 0.55     # m round a door
MAY_COST = 0.97         # a floor plan's chores: their table or basket leaves at least this much of the robot's walkable floor
MAY_KEEP = 0.8          # a scan's or a splat's one room: a chore's furniture leaves at least this much
MAY_TAKE_M2 = 1.6       # and takes no more than this: a small room can't give 3 %, a table's clearance alone is more
TARGET_REACH = 0.38     # m from a bin's or basket's centre to where the robot stands to drop in it
PILLOW_FROM_BED = 0.26  # m from the mattress's edge to the robot's base when it lets go: as the library's synthetic bed
UP = math.pi / 2


def library():
    root = str(deps.ROOT / "avp/training")
    if root not in sys.path:
        sys.path.insert(0, root)
    import tasks as Library
    return Library


class Floor:
    """What's free, with the chores' own furniture added as it's placed."""

    def __init__(self, grid, spawns: list[dict] | None = None, one_room: bool = False):
        self.grid = grid
        # A floor plan keeps MAY_COST: under MAY_KEEP/MAY_TAKE_M2 (0fce134, for splat rooms that got no chores) the library's rigid laundry layout
        # fitted where it hadn't, moved every floor plan's laundry and gave b11_101 one, and the scripted G1 and R1 then dropped the laundry in b11_201.
        self.one_room = one_room
        self.blocked = grid.blocked.copy()
        self._update()
        self.places = [(s["x"], s["y"]) for s in spawns or []]
        self.no_furniture = np.zeros(grid.shape, bool)

    def _update(self):
        self.clear = ndimage.distance_transform_edt(~self.blocked) * self.grid.clear_cell

    def at(self, x: float, y: float) -> float:
        g = self.grid
        i, j = int((x - g.lo[0]) / g.clear_cell), int((y - g.lo[1]) / g.clear_cell)
        if 0 <= i < g.shape[0] and 0 <= j < g.shape[1]:
            return float(self.clear[i, j])
        return 0.0

    def line_clear(self, a, b, need: float) -> bool:
        n = max(int(math.dist(a, b) / 0.06), 1)
        return all(self.at(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) >= need for k in range(n + 1))

    def _mask(self, x, y, hx, hy, yaw, margin=0.0) -> np.ndarray:
        g = self.grid
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = g.X - x, g.Y - y
        return (np.abs(c * dx + s * dy) <= hx + margin) & (np.abs(-s * dx + c * dy) <= hy + margin)

    def keep_doors_open(self, openings: list):
        """A chore's furniture stays out of the way of every door."""
        for o in openings:
            if o.kind != "window":
                self.no_furniture |= np.hypot(self.grid.X - o.centre[0], self.grid.Y - o.centre[1]) < o.width / 2 + DOORWAY_KEEP

    def free_rect(self, x, y, hx, hy, yaw) -> bool:
        return not (self._mask(x, y, hx, hy, yaw, ON_FLOOR_MARGIN) & (self.blocked | self.no_furniture)).any()

    def walkable(self, blocked=None) -> int:
        free = ndimage.distance_transform_edt(~(self.blocked if blocked is None else blocked)) * self.grid.clear_cell > 0.27
        labels, n = ndimage.label(free)
        return int(np.bincount(labels.ravel())[1:].max()) if n else 0

    def route(self, a, b, extra: np.ndarray) -> list[np.ndarray] | None:
        """A way on foot from a to b, staying WALK_CLEAR from everything and from `extra`: straight if it can be, otherwise through the floor's cells, cut down to a few legs."""
        g = self.grid
        blocked = self.blocked | extra
        clear = ndimage.distance_transform_edt(~blocked) * g.clear_cell
        free = clear >= WALK_CLEAR

        def cell(p):
            return int((p[0] - g.lo[0]) / g.clear_cell), int((p[1] - g.lo[1]) / g.clear_cell)

        def in_sight(p, q) -> bool:
            n = max(int(math.dist(p, q) / 0.06), 1)
            for k in range(n + 1):
                i, j = cell((p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n))
                if not (0 <= i < free.shape[0] and 0 <= j < free.shape[1]) or not free[i, j]:
                    return False
            return True

        if in_sight(a, b):
            return [np.array(a, float), np.array(b, float)]
        start, end = cell(a), cell(b)
        if not free[start] or not free[end]:
            return None
        came = {start: None}
        frontier = [start]
        while frontier and end not in came:
            following = []
            for i, j in frontier:
                for q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= q[0] < free.shape[0] and 0 <= q[1] < free.shape[1] and free[q] and q not in came:
                        came[q] = (i, j)
                        following.append(q)
            frontier = following
        if end not in came:
            return None
        cells = []
        c = end
        while c is not None:
            cells.append(c)
            c = came[c]
        points = [np.array([g.X[c], g.Y[c]], float) for c in cells[::-1]]
        points[0], points[-1] = np.array(a, float), np.array(b, float)
        legs = [points[0]]
        i = 0
        while i < len(points) - 1:
            k = len(points) - 1
            while k > i + 1 and not in_sight(points[i], points[k]):
                k -= 1
            legs.append(points[k])
            i = k
        return legs if len(legs) <= 5 else None

    def _cut_off(self, blocked: np.ndarray) -> int:
        """How many of the world's rooms aren't on the largest floor: a chore's table doesn't get to add one."""
        g = self.grid
        labels, n = ndimage.label(ndimage.distance_transform_edt(~blocked) * g.clear_cell > 0.27)
        if not n:
            return len(self.places)
        main = int(np.argmax(np.bincount(labels.ravel())[1:])) + 1
        return sum(labels[int((x - g.lo[0]) / g.clear_cell), int((y - g.lo[1]) / g.clear_cell)] != main for x, y in self.places)

    def add_rect_if_cheap(self, rects: list[tuple]) -> bool:
        """Takes them if the robot keeps its floor."""
        trial = self.blocked.copy()
        for r in rects:
            trial |= self._mask(*r)
        before, after = self.walkable(), self.walkable(trial)
        costly = (after < MAY_KEEP * before or (before - after) * self.grid.clear_cell ** 2 > MAY_TAKE_M2) if self.one_room else after < MAY_COST * before
        if costly or self._cut_off(trial) > self._cut_off(self.blocked):
            return False
        self.blocked = trial
        self._update()
        return True


def _face(a: float) -> float:
    """A surface's outward direction as the direction the robot faces when it stands there."""
    return math.atan2(math.sin(a + math.pi), math.cos(a + math.pi))


def _in_room_order(shell: S.Shell, kinds: tuple) -> list[S.Room]:
    rooms = [r for r in shell.rooms if r.label and r.interior.area > 1.0]
    return sorted(rooms, key=lambda r: (kinds.index(r.kind) if r.kind in kinds else len(kinds), -r.interior.area))


def _rooms_cells(grid, room: S.Room) -> np.ndarray:
    import shapely
    return shapely.contains_xy(room.interior, grid.X.ravel(), grid.Y.ravel()).reshape(grid.shape)


def place_laundry(floor: Floor, shell: S.Shell, spawns: list[dict], lib) -> dict | None:
    """The library's laundry chore as it is, table, basket and all, on a patch of floor in the room that suits it best. Its own coordinates: stand (2.95, 3.63), table (2.95, 4.02), basket (2.4, 4.45)."""
    base = lib.synthetic_by_id()["laundry_to_basket"]
    basket = lib.open_box("basket", (2.4, 4.45), (0.25, 0.18), 0.34)      # the library's own name for it: it moves the target between attempts
    task = {**base, "props": base["props"] + [basket]}
    grid = floor.grid
    sx, sy = base["stand"]["x"], base["stand"]["y"]
    for room in _in_room_order(shell, ("laundry", "bathroom", "bedroom", "other", "living", "hall")):
        cells = np.argwhere(_rooms_cells(grid, room) & (floor.clear > WALK_CLEAR))
        if not len(cells):
            continue
        rng = np.random.default_rng(5)
        order = rng.permutation(len(cells))[:220]
        best, score = None, -1.0
        for k in order:
            x, y = float(grid.X[tuple(cells[k])]), float(grid.Y[tuple(cells[k])])
            for yaw in (0.0, UP, math.pi, -UP):
                f = lib.Frame(sx, sy, x, y, yaw)
                legs = [f.xy(w["x"], w["y"]) for w in base["plan"]["walk_to"]]
                table, bx = f.xy(2.95, 4.02), f.xy(2.4, 4.45)
                theta = f.theta
                if not (floor.free_rect(*table, 0.2, 0.2, theta) and floor.free_rect(*bx, 0.25, 0.18, theta)):
                    continue
                if not (floor.at(*legs[0]) >= WALK_CLEAR and floor.at(*legs[1]) >= WALK_CLEAR and floor.line_clear((x, y), legs[0], WALK_CLEAR) and floor.line_clear(legs[0], legs[1], WALK_CLEAR)):
                    continue
                if not room.interior.contains(_point(*table)) or not room.interior.contains(_point(*bx)):
                    continue
                # against a wall if it can be: out of the way, as a basket would be
                s = -(floor.at(*table) + floor.at(*bx))
                if best is None or s > score:
                    best, score = (f, table, bx, theta, room), s
        if best is None:
            continue
        f, table, bx, theta, room = best
        if not floor.add_rect_if_cheap([(*table, 0.2, 0.2, theta), (*bx, 0.25, 0.18, theta)]):
            continue
        t = lib.place_task(task, f)
        t["room"] = room.id
        return t
    return _free_laundry(floor, shell, lib)


def _to_legs(path: list, final_yaw: float) -> list[dict]:
    legs = []
    for i, q in enumerate(path[1:]):
        before = path[i]
        yaw = final_yaw if i == len(path) - 2 else math.atan2(q[1] - before[1], q[0] - before[0])
        legs.append({"x": round(float(q[0]), 3), "y": round(float(q[1]), 3), "yaw": round(float(yaw), 3)})
    return legs


def _target_spots(floor: Floor, room: S.Room, hx: float, hy: float, rng) -> list[tuple]:
    """Places for something on the floor (a bin, a basket) with somewhere for the robot to stand at it: (centre, where the robot stands, the yaw it faces), against a wall first."""
    grid = floor.grid
    cells = np.argwhere(_rooms_cells(grid, room) & (floor.clear >= max(hx, hy)))
    out = []
    for k in rng.permutation(len(cells))[:90]:
        c = np.array([grid.X[tuple(cells[k])], grid.Y[tuple(cells[k])]], float)
        if not floor.free_rect(*c, hx, hy, 0.0):
            continue
        for face in (0.0, UP, math.pi, -UP):
            ahead = np.array([math.cos(face), math.sin(face)])
            w = c - ahead * min((hy if abs(math.sin(face)) > 0.5 else hx) + 0.22, TARGET_REACH)      # the arm reaches 0.40 m: stand within that of the opening's middle
            if floor.at(*w) >= WALK_CLEAR:
                out.append((floor.at(*c), c, w, face))
    out.sort(key=lambda q: q[0])
    return out


def _table_spots(floor: Floor, room: S.Room, hx: float, hy: float, gap: float, rng) -> list[tuple]:
    """Places for a side table with room to stand at it: (the stand, the yaw it faces, the table's centre, rotation of the table)."""
    grid = floor.grid
    cells = np.argwhere(_rooms_cells(grid, room) & (floor.clear >= WALK_CLEAR))
    out = []
    for k in rng.permutation(len(cells))[:140]:
        st = np.array([grid.X[tuple(cells[k])], grid.Y[tuple(cells[k])]], float)
        for face in (0.0, UP, math.pi, -UP):
            ahead = np.array([math.cos(face), math.sin(face)])
            T = st + ahead * gap
            if floor.free_rect(*T, hx, hy, face - UP) and room.interior.contains(_point(*T)):
                out.append((st, face, T, face - UP))
    return out


def _free_laundry(floor: Floor, shell: S.Shell, lib) -> dict | None:
    """When the rigid shape doesn't fit: the table and the basket each where they can go, in one room, with a way between."""
    rng = np.random.default_rng(11)
    for room in _in_room_order(shell, ("laundry", "bathroom", "bedroom", "other", "living", "hall", "kitchen", "dining")):
        tables = _table_spots(floor, room, 0.2, 0.2, 0.39, rng)
        for _, bc, w, at_bk in _target_spots(floor, room, 0.25, 0.18, rng)[:25]:
            for st, face, T, theta in tables[:40]:
                if (np.abs(T - bc) < np.array([0.5, 0.45])).all():
                    continue
                d = _mask_of(floor, (*bc, 0.25, 0.18, 0.0)) | _mask_of(floor, (*T, 0.2, 0.2, theta))
                path = floor.route(st, w, d)
                if not path or not floor.add_rect_if_cheap([(*bc, 0.25, 0.18, 0.0), (*T, 0.2, 0.2, theta)]):
                    continue
                table = lib.Surface((float(T[0]), float(T[1]), 0.74), (0.2, 0.2))
                basket = lib.open_box("basket", (float(bc[0]), float(bc[1])), (0.25, 0.18), 0.34)
                fixed = lib.prop("laundry_table", "box", (0.2, 0.2, 0.37), (float(T[0]), float(T[1]), 0.37), fixed=True, rgba=(0.55, 0.38, 0.24, 1))
                t = lib.laundry_to_basket(table, tuple(bc.tolist()), (0.25, 0.18), 0.34, lib.stand(float(st[0]), float(st[1]), face), _to_legs(path, at_bk), hand="right", extra_props=[basket, fixed])
                t["room"] = room.id
                return t
    return None


def _mask_of(floor: Floor, rect: tuple) -> np.ndarray:
    return floor._mask(*rect)


def _point(x, y):
    from shapely.geometry import Point
    return Point(x, y)


def place_pillow(floor: Floor, furn: F.Furnisher, lib) -> dict | None:
    """Pick the pillow off a table, carry it to an edge of a bed the robot can stand at, drop it on. Any edge, and the table anywhere in the room with a way to the bed. The goal is the whole mattress: what's asked is that it lands on the bed, not at its head."""
    grid = floor.grid
    edges = []
    for s in sorted(furn.surfaces_of("bed"), key=lambda q: -q.width * q.depth):
        u, n = s.frame.R[:2, 0], s.frame.R[:2, 1]
        for out, half_edge, half_away in ((n, s.width / 2, s.depth / 2), (u, s.depth / 2, s.width / 2), (-u, s.depth / 2, s.width / 2)):
            for slide in (0.0, -0.3, 0.3, -0.55, 0.55):
                if abs(slide) > half_edge - 0.25:
                    continue
                along = np.array([out[1], -out[0]])
                m = s.frame.t[:2] + out * half_away + along * slide
                w = m + out * PILLOW_FROM_BED
                if floor.at(*w) >= WALK_CLEAR:
                    edges.append((floor.at(*w), s, out, m, half_edge, half_away, slide, w))
    edges.sort(key=lambda q: -q[0])
    rng = np.random.default_rng(7)
    for _, s, out, m, half_edge, half_away, slide, w in edges:
        cells = np.argwhere(_rooms_cells(grid, s.room) & (floor.clear >= WALK_CLEAR))
        if not len(cells):
            continue
        best, shortest = None, 1e9
        for k in rng.permutation(len(cells))[:160]:
            st = np.array([grid.X[tuple(cells[k])], grid.Y[tuple(cells[k])]], float)
            for face in (0.0, UP, math.pi, -UP):
                ahead = np.array([math.cos(face), math.sin(face)])
                T = st + ahead * 0.44
                theta = face - UP
                if not floor.free_rect(*T, 0.38, 0.26, theta) or not s.room.interior.contains(_point(*T)):
                    continue
                d = float(np.linalg.norm(st - w))
                if d < shortest and d > 0.3:
                    path = floor.route(st, w, _walled(floor, T, theta))
                    if path:
                        best, shortest = (st, face, T, theta, path), d
        if best is None:
            continue
        st, face, T, theta, path = best
        if not floor.add_rect_if_cheap([(*T, 0.38, 0.26, theta)]):
            continue
        # In the world's own coordinates: this chore isn't one rigid shape, so nothing's turned, and the mattress is an axis-aligned box
        table = lib.Surface((float(T[0]), float(T[1]), 0.72), _half_at(face, 0.38, 0.26))
        c, h = s.frame.t[:2], np.abs(s.frame.R[:2, 0]) * s.width / 2 + np.abs(s.frame.R[:2, 1]) * s.depth / 2
        bed = lib.Surface((float(c[0]), float(c[1]), s.z), (float(h[0]), float(h[1])))
        ha, hb = _half_at(face, 0.38, 0.26)
        fixed = lib.prop("pillow_table", "box", (ha, hb, 0.36), (float(T[0]), float(T[1]), 0.36), fixed=True, rgba=(0.55, 0.38, 0.24, 1))
        at_bed = math.atan2(-out[1], -out[0])
        legs = _to_legs(path, at_bed)
        release = m - out * 0.14
        t = lib.pillow_on_bed(table, bed, lib.stand(float(st[0]), float(st[1]), face), legs, (float(release[0]), float(release[1])), hand="right", extra_props=[fixed])
        # the pillow's turned to lie square on its table
        for p in t["props"]:
            if p["name"] == "pillow":
                p["half"] = list(p["half"])
                p["yaw"] = face - UP
        t["room"] = s.room.id
        return t
    return None


def _half_at(face: float, across: float, ahead: float) -> tuple[float, float]:
    """A rectangle's half sizes along the world's axes, when its `ahead` side runs along direction `face`."""
    return (ahead, across) if abs(math.cos(face)) > 0.5 else (across, ahead)


def _walled(floor: Floor, T, theta) -> np.ndarray:
    return floor._mask(*T, 0.38, 0.26, theta)


def place_rubbish(floor: Floor, counters: list[F.Surface], lib) -> dict | None:
    """The library's rubbish chore as it is: off a counter, turn round, into a bin behind. Its counter's edge is at (5.1, 6.4) in its own coordinates."""
    base = lib.synthetic_by_id()["rubbish_to_bin"]
    for c in counters:
        n = c.frame.R[:2, 1]
        u = c.frame.R[:2, 0]
        face = math.atan2(-n[1], -n[0])
        for along in sorted(np.arange(-c.width / 2 + 0.2, c.width / 2 - 0.15, 0.1), key=abs):
            edge = c.frame.t[:2] + u * along + n * (c.depth / 2)
            f = lib.Frame(5.1, 6.4, float(edge[0]), float(edge[1]), face, c.z - 0.9)
            st = f.xy(5.1, 6.27)
            w = f.xy(5.1, 5.72)
            bx = f.xy(4.7, 5.85)
            item = f.xy(4.96, 6.52)
            # the rubbish's own spot, in the counter's terms: not on the sink or a hob
            at = float((np.array(item) - c.frame.t[:2]) @ u)
            if any(a - 0.06 < at < b + 0.06 for a, b in c.busy) or abs(at) > c.width / 2 - 0.06:
                continue
            if floor.at(*st) < STAND_CLEAR or floor.at(*w) < WALK_CLEAR or not floor.free_rect(*bx, 0.16, 0.16, f.theta) or not floor.line_clear(st, w, 0.1):
                continue
            if not floor.add_rect_if_cheap([(*bx, 0.16, 0.16, f.theta)]):
                continue
            t = lib.place_task(base, f, None, {"rubbish0": c.z - 0.9})
            t["room"] = c.room.id
            return t
    return _free_rubbish(floor, counters, lib)


def _free_rubbish(floor: Floor, counters: list[F.Surface], lib) -> dict | None:
    """When the rigid shape doesn't fit: the bin wherever it can go in the room, with a way there from the counter."""
    rng = np.random.default_rng(13)
    for c in counters:
        n, u = c.frame.R[:2, 1], c.frame.R[:2, 0]
        face = math.atan2(-n[1], -n[0])
        spots = _target_spots(floor, c.room, 0.16, 0.16, rng)[:30]
        for along in sorted(np.arange(-c.width / 2 + 0.25, c.width / 2 - 0.2, 0.1), key=abs):
            if any(a - 0.2 < along < b + 0.2 for a, b in c.busy):
                continue
            st = c.frame.t[:2] + u * along + n * (c.depth / 2 + 0.13)
            if floor.at(*st) < STAND_CLEAR:
                continue
            for _, bc, w, at_bin in spots:
                path = floor.route(st + n * 0.1, w, _mask_of(floor, (*bc, 0.16, 0.16, 0.0)))
                if not path or not floor.add_rect_if_cheap([(*bc, 0.16, 0.16, 0.0)]):
                    continue
                item = c.frame.point((along + 0.14, c.depth / 2 - 0.12, c.z + 0.031))
                surface = lib.Surface((float(c.frame.t[0]), float(c.frame.t[1]), c.z), tuple(float(v) for v in (np.abs(u) * c.width / 2 + np.abs(n) * c.depth / 2)))
                t = lib.rubbish_to_bin(surface, (float(item[0]), float(item[1])), tuple(bc.tolist()), (0.16, 0.16), 0.5, lib.stand(float(st[0]), float(st[1]), face), _to_legs(path, at_bin), release_xy=tuple(bc.tolist()))
                t["room"] = c.room.id
                return t
    return None


def anchors(shell: S.Shell, furn: F.Furnisher, floor: Floor) -> dict:
    """Per room, for_room's vocabulary, for what stands on a counter or a table: `stand` and `facing_yaw`, then every `half` is (along the edge, away from it). The chores that bring their own furniture are placed above instead."""
    def stand_at(s: F.Surface, along: float = 0.0) -> dict:
        n, u = s.frame.R[:2, 1], s.frame.R[:2, 0]
        p = s.frame.t[:2] + u * along + n * (s.depth / 2 + STAND_GAP)
        return {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "yaw": round(float(math.atan2(-n[1], -n[0])), 3)}

    def best_side(s: F.Surface) -> dict | None:
        best, clear = None, STAND_CLEAR
        u, n = s.frame.R[:2, 0], s.frame.R[:2, 1]
        for out, half, along in ((n, s.depth / 2, u), (-n, s.depth / 2, u), (u, s.width / 2, n), (-u, s.width / 2, n)):
            for slide in (0.0, -0.25, 0.25):
                p = s.frame.t[:2] + out * (half + STAND_GAP) + along * slide
                c = floor.at(float(p[0]), float(p[1]))
                if c > clear:
                    clear = c
                    best = {"x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "yaw": round(float(math.atan2(-out[1], -out[0])), 3)}
        return best

    def top(s: F.Surface, facing: float) -> dict:
        ahead = np.array([math.cos(facing), math.sin(facing)])
        side = np.array([ahead[1], -ahead[0]])
        half = [abs(s.frame.R[:2, 0] @ d) * s.width / 2 + abs(s.frame.R[:2, 1] @ d) * s.depth / 2 for d in (side, ahead)]
        return {"center": [round(float(s.frame.t[0]), 3), round(float(s.frame.t[1]), 3), round(float(s.z), 3)], "half": [round(float(v), 3) for v in half]}

    out: dict[str, dict] = {}
    for r in shell.rooms:
        if not r.label:
            continue
        here = [s for s in furn.surfaces if s.room is r]
        counters = sorted([s for s in here if s.kind == "counter" and s.width >= 0.7], key=lambda s: -s.width)
        tables = sorted([s for s in here if s.kind == "table" and s.z > 0.65 and not s.round], key=lambda s: -s.width * s.depth)     # a round table's edge isn't where a square task thinks it is
        a: dict = {"kind": r.kind}
        c = next((q for q in counters if q.busy and q.width / 2 - q.busy[0][1] >= 0.45 and floor.at(*(q.frame.t[:2] + q.frame.R[:2, 0] * (q.busy[0][1] + 0.29) + q.frame.R[:2, 1] * (q.depth / 2 + STAND_GAP))) > STAND_CLEAR), None)
        if c is not None:
            # the crumbs go over the sink's edge, with the worktop on the robot's left of it: towards +x of the edge in the counter's frame
            edge = c.busy[0][1]
            a["sink_xy"] = [round(float(v), 3) for v in c.frame.point((edge, 0, 0))[:2]]
            a["stand"] = stand_at(c, edge + 0.29)
            a["surface"] = top(c, a["stand"]["yaw"])
        elif tables:
            st = best_side(tables[0])
            if st:
                a["stand"] = st
                a["surface"] = top(tables[0], st["yaw"])
                if len(tables) > 1:
                    a["shelf"] = top(tables[1], st["yaw"])
        if a.get("stand"):
            a["facing_yaw"] = a["stand"]["yaw"]
        out[r.id] = a
    return out


def plan_tasks(shell: S.Shell, furn: F.Furnisher, grid, spawns: list[dict], vis: M.Visual, one_room: bool = False) -> tuple[list[Y.Movable], list[dict], list[str], dict]:
    """one_room: a scan's or a splat's single room, whose chores' furniture may take MAY_TAKE_M2 of its floor; a floor plan's keeps MAY_COST."""
    lib = library()
    floor = Floor(grid, spawns, one_room)
    floor.keep_doors_open(shell.openings)
    notes: list[str] = []
    tasks: list[dict] = []
    room_anchors = anchors(shell, furn, floor)
    for room, a in room_anchors.items():
        if not a.get("stand"):
            continue
        kind = a["kind"]
        made, _ = lib.for_room("kitchen" if a.get("sink_xy") else ("dining" if kind not in ("kitchen", "dining", "living") else kind), {k: v for k, v in a.items() if k != "kind"})
        for t in made:
            if not any(q["id"] == t["id"] for q in tasks):
                t["room"] = room
                tasks.append(t)
    counters = sorted([s for s in furn.surfaces if s.kind == "counter" and s.width >= 0.7], key=lambda s: -s.width)
    for name, made in (("rubbish_to_bin", place_rubbish(floor, counters, lib) if counters else None), ("pillow_on_bed", place_pillow(floor, furn, lib)), ("laundry_to_basket", place_laundry(floor, shell, spawns, lib))):
        if made:
            tasks.append(made)
        else:
            why = {"rubbish_to_bin": "no counter with room behind it for a bin and the robot", "pillow_on_bed": "no bed with an edge the robot can stand at and room for a table beside it", "laundry_to_basket": "no patch of floor with room for its table and basket"}[name]
            notes.append(f"no {name} here: {why}")
    # what the chores stand on the floor is real furniture now; what they bring is built into the world
    movables: list[Y.Movable] = []
    seen: set[str] = set()
    added = []
    for t in tasks:
        for p in t["props"]:
            if p["name"] in seen:
                continue
            seen.add(p["name"])
            if p["fixed"]:
                _fixed_prop(vis, furn, p)
                added.append(p["name"])
                continue
            size = tuple(p["half"]) if p["kind"] == "box" else (p["half"][0], p["half"][1])
            movables.append(Y.Movable(p["name"], p["kind"], size, tuple(p["pos"]), p["mass"], tuple(p["rgba"]), tuple(p["friction"]), hold=p["name"] in ("sponge", "brush"), tool=bool(p.get("tool")), yaw=float(p.get("yaw", 0.0))))
    for t in tasks:
        t.setdefault("spawn", t["id"])
        t["spawn"] = t["id"]
        spawns.append({"id": t["id"], "label": t["title"], "x": round(t["stand"]["x"], 3), "y": round(t["stand"]["y"], 3), "yaw": round(t["stand"]["yaw"], 3), "chore": True})
    invented = sorted(n.replace("_", " ") for n in added)
    if invented:
        notes.append("invented for the chores, not in the plan: " + ", ".join(invented))
    return movables, tasks, notes, room_anchors


def _fixed_prop(vis: M.Visual, furn: F.Furnisher, p: dict):
    x, y = p["pos"][:2]
    yaw = float(p.get("yaw", 0.0))
    f = P.Frame(x, y, yaw)
    if p["kind"] == "open_box":
        look = P.mat(vis, "basket" if "laundry" in p["name"] else "steel")
        for part, c, h in p["parts"]:
            look.add(f.m(M.box(h, c)))
            furn.boxes.append(P.Box(f"{p['name']}_{part}", tuple(f.point(c)), tuple(h), yaw, "basket"))
        return
    hx, hy, hz = p["half"]
    top = 2 * hz
    furn.boxes.append(P.Box(p["name"], (x, y, hz), (hx, hy, hz), yaw, "side_table"))     # solid, as the library has it: hands don't go under
    wood = "oak" if furn.seed % 2 else "walnut"
    P.table(vis, f, 2 * hx, 2 * hy, top, wood)


def draw_props(vis: M.Visual, movables: list[Y.Movable]):
    """Movables at their start, kind "prop": a viewer with no simulation shows them there, and the live app draws them from the simulation by name."""
    for m in movables:
        group = "crumbs" if m.name.startswith(("crumb", "tcrumb")) else m.name
        b = vis.material(group, "prop", list(m.rgba), 0.8)
        R = M.rz(m.yaw)
        if m.shape == "cylinder":
            b.add(M.moved(M.cylinder(m.size[0], -m.size[1], m.size[1], 10), R, m.pos))
        elif m.name == "pillow":
            b.add(M.moved(M.pillow((m.size[0], m.size[1], m.size[2] + 0.02), 30, 16), R, m.pos))
        else:
            b.add(M.moved(M.box(m.size), R, m.pos))
