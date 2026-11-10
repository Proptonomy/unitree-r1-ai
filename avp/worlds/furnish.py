"""What stands in the rooms. Every piece the plan shows goes where the plan shows it, at its footprint; what it is comes from plan_dxf's type, its room and its neighbours.

Invented, and noted in world.json: heights (the plan has none), kitchens' wall cabinets, and the dressing that makes a room read as lived in (rugs, curtains, pictures, plants).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import deps

deps.ready()

import numpy as np  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import mesh as M  # noqa: E402
import pieces as P  # noqa: E402
import plan_dxf  # noqa: E402
import shell as S  # noqa: E402

COUNTER_TOP = 0.9
SINK_W = 0.5            # m
KITCHEN_REACH = 0.35        # m: storage this close to an appliance is part of its kitchen run
LABELS = {"Kitchen": "kitchen", "Dining Room": "dining", "Living Room": "living", "Bathroom": "bathroom", "Laundry": "laundry", "Bedroom": "bedroom"}


@dataclass
class Placed:
    type: str
    frame: P.Frame
    width: float
    depth: float
    room: S.Room
    src: dict


@dataclass
class Surface:
    kind: str               # counter, table, bed, sideboard
    frame: P.Frame
    width: float
    depth: float
    z: float
    room: S.Room
    busy: list = field(default_factory=list)       # (x0, x1) along the width that's taken: a sink, a hob, a kettle
    round: bool = False

    def free_span(self, margin: float = 0.04) -> tuple[float, float]:
        """The longest stretch of the width with nothing on it."""
        edges = sorted(self.busy)
        best, at = (0.0, 0.0), -self.width / 2 + margin
        for a, b in edges + [(self.width / 2 - margin, self.width)]:
            if a - at > best[1] - best[0]:
                best = (at, a)
            at = max(at, b)
        return best


STRUCTURE = re.compile(r"(wall\d|wall_roof|lintel|sill|window|closed_door)")


def structural(b: P.Box) -> bool:
    """A collider that's the building's rather than something standing in it."""
    return bool(STRUCTURE.match(b.name))


def overlap_room(shell: S.Shell, o: dict) -> S.Room | None:
    p = plan_dxf.rect_polygon(o["rect"])
    best, area = None, 0.0
    for r in shell.rooms:
        a = r.poly.intersection(p).area
        if a > area:
            best, area = r, a
    return best or shell.room_at(*o["rect"]["c"])


def classify_rooms(shell: S.Shell):
    """A room's kind is what's in it; Polycam's own name only decides when the contents don't, and it stays the label."""
    for o in shell.plan["objects"]:
        r = overlap_room(shell, o)
        o["_room"] = r
        if r:
            r.objects.append(o)
    named: dict[str, int] = {}
    for r in shell.rooms:
        types = {o["type"] for o in r.objects}
        base = (r.label or "").rstrip(" 0123456789")
        area = r.interior.area
        door_count = sum(1 for o in shell.openings if o.kind != "window" and r.poly.buffer(0.15).contains(Point(*o.centre)))
        if types & {"toilet", "bathtub", "shower"}:
            r.kind = "bathroom"
        elif "bed" in types:
            r.kind = "bedroom"
        elif "stove" in types or base == "Kitchen":
            r.kind = "kitchen"
        elif "sofa" in types or "tv" in types and area > 8:
            r.kind = "living"
        elif "washer" in types or base == "Laundry":
            r.kind = "laundry"
        elif "stairs" in types:
            r.kind = "stairs"
        elif "table" in types and "chair" in types:
            r.kind = "dining"
        elif base in LABELS:
            r.kind = LABELS[base]
        elif area < 7.5 and door_count >= 2 or area < 3:
            r.kind = "hall"
        else:
            r.kind = "other"
        r.tiled = r.kind in ("bathroom", "laundry")
        stem = (r.label or f"nook {r.index}").lower().replace(" ", "_")
        named[stem] = named.get(stem, 0) + 1
        r.id = stem if named[stem] == 1 else f"{stem}_{named[stem]}"


def orient(shell: S.Shell, o: dict, prefer: str = "long") -> tuple[float, float, float]:
    """(frame yaw, width, depth) with local +y at its front: the icon's facing if it has one, otherwise its back to the nearest wall."""
    rect = o["rect"]
    u = np.array([math.cos(rect["yaw"]), math.sin(rect["yaw"])])
    v = np.array([-u[1], u[0]])
    c = np.array(rect["c"])
    front = o.get("front")
    if front is None:
        best = None
        walls = shell.solid
        # distance from each side's midpoint to a wall; back = closest. A long side wins ties: a cabinet's back is its long side, a toilet's its short one
        for vec, half, kind in ((v, rect["d"] / 2, "long"), (-v, rect["d"] / 2, "long"), (u, rect["w"] / 2, "short"), (-u, rect["w"] / 2, "short")):
            p = c + vec * half
            dist = walls.distance(Point(*p)) + (0.0 if kind == prefer else 0.08)
            if best is None or dist < best[0]:
                best = (dist, -vec)
        front = best[1]
    front = np.asarray(front, float)
    along_long = abs(front @ u) > 0.7
    width, depth = (rect["d"], rect["w"]) if along_long else (rect["w"], rect["d"])
    return math.atan2(front[1], front[0]) - math.pi / 2, width, depth


def frame_of(o: dict, yaw: float) -> P.Frame:
    return P.Frame(o["rect"]["c"][0], o["rect"]["c"][1], yaw)


TV_ON_WALL = 0.18        # m
CHAIR_PULL = 0.22       # m a chair can be pushed in towards its table, when that's all that stops the robot reaching a room


class Furnisher:
    def __init__(self, shell: S.Shell, vis: M.Visual, seed: int, pull_chairs: bool = False):
        self.shell, self.vis, self.seed = shell, vis, seed
        self.pull_chairs = pull_chairs
        self.boxes: list[P.Box] = []
        self.surfaces: list[Surface] = []
        self.beds: list[Placed] = []
        self.placed: list[Placed] = []
        self.notes: list[str] = []
        self.objects = shell.plan["objects"]
        self.fridge_done = False
        self.stove_done = False

    def surfaces_of(self, kind: str) -> list[Surface]:
        return [s for s in self.surfaces if s.kind == kind]

    def _push_in_chairs(self):
        """A scan catches chairs wherever they stood. Pushed in, as they'd be between meals."""
        tables = [o for o in self.objects if o["type"] == "table"]
        moved = 0
        for c in self.objects:
            if c["type"] != "chair" or not tables:
                continue
            p = plan_dxf.rect_polygon(c["rect"])
            t = min(tables, key=lambda q: plan_dxf.rect_polygon(q["rect"]).distance(p))
            if plan_dxf.rect_polygon(t["rect"]).distance(p) > 0.25:
                continue
            d = np.array(t["rect"]["c"]) - np.array(c["rect"]["c"])
            n = np.linalg.norm(d)
            if n > 0.2:
                c["rect"]["c"] = (np.array(c["rect"]["c"]) + d / n * min(CHAIR_PULL, n - 0.2)).tolist()
                moved += 1
        if moved:
            self.notes.append(f"{moved} chairs pushed in up to {CHAIR_PULL} m towards their tables from where the scan had them: as scanned, they left the robot no way through")

    def run(self):
        if self.pull_chairs:
            self._push_in_chairs()
        self._drop_contained()
        runs = self._kitchen_runs()
        in_kitchen = {id(o) for run in runs for o in run}
        for run in runs:
            self._kitchen(run)
        for o in self.objects:
            if id(o) in in_kitchen or o.get("_skip"):
                continue
            self._piece(o)
        self._fix_tvs()
        self._dress()

    def _drop_contained(self):
        """A sink drawn inside a storage outline is one vanity; a storage's handles are already in its front."""
        sinks = [o for o in self.objects if o["type"] == "sink"]
        for s in sinks:
            sp = plan_dxf.rect_polygon(s["rect"])
            for o in self.objects:
                if o["type"] == "storage" and plan_dxf.rect_polygon(o["rect"]).buffer(0.03).intersection(sp).area > 0.6 * sp.area:
                    s["_host"] = o
                    o["_sink"] = s

    def _kitchen_runs(self) -> list[list[dict]]:
        """Storage chained to a stove or a kitchen appliance. A kitchen room's own storage counts too, unless it's a wardrobe's depth and height of thing across the room."""
        seeds = [o for o in self.objects if o["type"] in ("stove", "fridge", "appliance")]
        pool = [o for o in self.objects if o["type"] == "storage" or o["type"] == "sink"]
        chains: list[list[dict]] = []
        taken: set[int] = set()
        for seed in seeds:
            if id(seed) in taken:
                continue
            chain, frontier = [seed], [seed]
            taken.add(id(seed))
            while frontier:
                a = frontier.pop()
                ap = plan_dxf.rect_polygon(a["rect"])
                for b in pool + seeds:
                    if id(b) in taken or b["_room"] is not a["_room"]:
                        continue
                    if ap.distance(plan_dxf.rect_polygon(b["rect"])) < KITCHEN_REACH and (b["type"] != "storage" or b["rect"]["d"] >= 0.3):
                        taken.add(id(b))
                        chain.append(b)
                        frontier.append(b)
            chains.append(chain)
        # a kitchen room with storage and no appliance detected: still a kitchen run
        for r in self.shell.rooms:
            if r.kind == "kitchen":
                loose = [o for o in r.objects if o["type"] in ("storage", "sink") and id(o) not in taken and o["rect"]["d"] >= 0.3]
                if loose:
                    for o in loose:
                        taken.add(id(o))
                    chains.append(loose)
        return chains

    def _kitchen(self, chain: list[dict]):
        """A run: tall things stay as themselves, the rest is base cabinets under one worktop height, clipped where they overlap an appliance so nothing is drawn inside anything else."""
        vis = self.vis
        room = chain[0]["_room"]
        appliances = [o for o in chain if o["type"] in ("stove", "fridge", "appliance")]
        sinks = [o for o in chain if o["type"] == "sink"]
        stores = sorted([o for o in chain if o["type"] == "storage"], key=lambda o: -o["rect"]["w"])
        tall = []
        # a fridge: one the plan names, else a free-standing outline at the end of a run
        fridge = next((o for o in appliances if o["type"] == "fridge"), None)
        if fridge is None:
            ends = [o for o in stores + appliances if 0.5 <= o["rect"]["w"] <= 0.95 and o["rect"]["d"] >= 0.5 and o["type"] != "stove"]
            if ends:
                others = [q for q in chain if q["type"] != "sink"]
                centre = np.mean([q["rect"]["c"] for q in others], axis=0)
                fridge = max(ends, key=lambda o: np.linalg.norm(np.array(o["rect"]["c"]) - centre))
                self.notes.append(f"kitchen in {room.label}: the fridge's place is a guess, from an outline of {fridge['rect']['w']:.2f} x {fridge['rect']['d']:.2f} m at the end of the run")
        if fridge is not None:
            fridge["type_as"] = "fridge"
            tall.append(fridge)
            yaw, w, d = orient(self.shell, fridge)
            self.boxes += P.fridge(vis, frame_of(fridge, yaw), w, d)
        blocks: list[Polygon] = [plan_dxf.rect_polygon(o["rect"]) for o in tall]
        stoves = [o for o in appliances if o["type"] == "stove"]
        hobs: list[dict] = []
        for o in appliances:
            if o is fridge:
                continue
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            if o["type"] == "stove" and not self.stove_done:
                self.stove_done = True
                self.boxes += P.stove(vis, f, w, d)
                if self.shell.ceiling_at(*f.t[:2]) > 2.1:
                    P.hood(vis, f, min(w, 0.7), 1.62, d)
                blocks.append(plan_dxf.rect_polygon(o["rect"]))
            elif o["type"] == "stove":
                hobs.append(o)
                self.notes.append(f"kitchen in {room.label}: a second stove outline in the plan, drawn as a hob in the worktop: RoomPlan may have seen one thing twice")
            else:
                self.boxes += P.dishwasher(vis, f, w, d, COUNTER_TOP)
                blocks.append(plan_dxf.rect_polygon(o["rect"]))
        placed_sink = False
        longest = None
        for o in stores:
            if o is fridge:
                continue
            rect = o["rect"]
            yaw, w, d = orient(self.shell, o)
            u = np.array([math.cos(yaw), math.sin(yaw)])       # the frame's x, along the run
            c = np.array(rect["c"])
            # what's left of this outline along the run, after what's already there
            spans = [(-w / 2, w / 2)]
            footprint = plan_dxf.rect_polygon(rect)
            for b in blocks:
                hit = footprint.intersection(b)
                if hit.area < 0.01:
                    continue
                coords = np.array(hit.exterior.coords) - c
                t = coords @ u
                a, z = t.min() - 0.002, t.max() + 0.002
                next_spans = []
                for s0, s1 in spans:
                    if z <= s0 or a >= s1:
                        next_spans.append((s0, s1))
                        continue
                    if a > s0 + 0.08:
                        next_spans.append((s0, a))
                    if z < s1 - 0.08:
                        next_spans.append((z, s1))
                spans = next_spans
            blocks.append(footprint)
            for s0, s1 in spans:
                sw = s1 - s0
                if sw < 0.1:
                    continue
                mid = c + u * ((s0 + s1) / 2)
                f = P.Frame(mid[0], mid[1], yaw)
                sink_here = not placed_sink and sw >= 0.8 and (sinks or appliances or room.kind == "kitchen")
                if sink_here:
                    placed_sink = True
                    at = 0.0
                    if sinks:
                        t = (np.array(sinks[0]["rect"]["c"]) - mid) @ u
                        at = float(np.clip(t, -sw / 2 + 0.36, sw / 2 - 0.36))
                    else:
                        at = -sw / 2 + min(0.42, sw * 0.3) if sw > 1.2 else 0.0     # towards one end, with the long worktop on the side wiped from
                        self.notes.append(f"kitchen in {room.label}: the plan shows no sink; one is drawn in the longest worktop")
                    self._sink_counter(f, sw, d, at)
                else:
                    self.boxes += P.counter(vis, f, sw, d)
                if d > 0.3 and sw > 0.3:
                    back = -d / 2 + 0.003
                    if P.style("splashback", "tile") == "tile":
                        P.mat(vis, "tile_wall").add(f.m(M.z_box(sw / 2, 0.003, COUNTER_TOP, 1.42, 0, back)))
                    if room.height > 2.3:
                        self._upper(f, sw, d)
                surface = Surface("counter", f, sw, d, COUNTER_TOP, room)
                if sink_here:
                    surface.busy.append((at - SINK_W / 2, at + SINK_W / 2))
                for o in stoves:
                    t = (np.array(o["rect"]["c"]) - mid) @ u
                    if abs(t) < sw / 2 + 0.3:
                        surface.busy.append((t - o["rect"]["w"] / 2 - 0.03, t + o["rect"]["w"] / 2 + 0.03))
                self.surfaces.append(surface)
                if longest is None or sw > longest.width:
                    longest = surface
        for o in hobs:
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            P.hob(vis, f, min(w, 0.66), min(d, 0.56), COUNTER_TOP)
        for o in sinks:
            o["_skip"] = True
        if longest:
            self._on_counter(longest)

    def _sink_counter(self, f: P.Frame, w: float, d: float, at: float):
        """A worktop with a real hole in it, and a steel basin below: the reason it isn't three boxes is that you look into it."""
        vis = self.vis
        bw, bd, depth = SINK_W, min(d - 0.2, 0.38), 0.17
        body = COUNTER_TOP - 0.035
        top = M.extrude(Polygon([(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2 + 0.02), (-w / 2, d / 2 + 0.02)],
                                [[(at - bw / 2, -bd / 2), (at + bw / 2, -bd / 2), (at + bw / 2, bd / 2), (at - bw / 2, bd / 2)]]), body, COUNTER_TOP, top=True)
        P.mat(vis, "worktop").add(f.m(top))
        steel = P.mat(vis, "sink")
        low = COUNTER_TOP - depth
        steel.add(f.m(M.z_box(bw / 2 + 0.01, bd / 2 + 0.01, low - 0.006, low, at, 0)))
        for sx in (-1, 1):
            steel.add(f.m(M.z_box(0.006, bd / 2, low, COUNTER_TOP - 0.002, at + sx * (bw / 2 + 0.006), 0)))
        for sy in (-1, 1):
            steel.add(f.m(M.z_box(bw / 2 + 0.012, 0.006, low, COUNTER_TOP - 0.002, at, sy * (bd / 2 + 0.006))))
        # the carcass, with its top below the basin; doors and plinth as any other base unit
        P.mat(vis, "kitchen_carcass").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.05, 0.1, low - 0.01, 0, -0.02)))
        for sx in (-1, 1):
            side = (w / 2 - abs(at) - bw / 2) if sx * at <= 0 else (w / 2 - abs(at) - bw / 2)
            x0 = at + sx * bw / 2
            x1 = sx * w / 2
            if abs(x1 - x0) > 0.01:
                P.mat(vis, "seam").add(f.m(M.z_box(abs(x1 - x0) / 2, d / 2 - 0.05, low - 0.01, body, (x0 + x1) / 2, -0.02)))
        P.mat(vis, "seam").add(f.m(M.z_box(bw / 2 + 0.02, 0.02, low - 0.01, body, at, d / 2 - 0.06)))
        P.mat(vis, "seam").add(f.m(M.z_box(bw / 2 + 0.02, 0.02, low - 0.01, body, at, -d / 2 + 0.03)))
        P.mat(vis, "black").add(f.m(M.z_box(w / 2 - 0.003, d / 2 - 0.09, 0, 0.1, 0, -0.04)))
        P._doors(vis, f, w, d / 2 - 0.03, 0.105, body - 0.004, 0.6, handle="handle", body="kitchen_front", vertical_handle=False, leather=P.style("handle") == "leather")
        P.faucet(vis, P.Frame(*f.point((at, -bd / 2 - 0.045, 0))[:2], f.yaw), COUNTER_TOP)
        # the collider has the basin in it too: what's wiped over the edge falls in
        for x0, x1, y0, y1, z0, z1 in ((-w / 2, at - bw / 2, -d / 2, d / 2, 0, COUNTER_TOP), (at + bw / 2, w / 2, -d / 2, d / 2, 0, COUNTER_TOP), (at - bw / 2, at + bw / 2, bd / 2, d / 2, 0, COUNTER_TOP),
                                       (at - bw / 2, at + bw / 2, -d / 2, -bd / 2, 0, COUNTER_TOP), (at - bw / 2, at + bw / 2, -bd / 2, bd / 2, 0, low)):
            if x1 - x0 > 0.005 and y1 - y0 > 0.005:
                self.boxes.append(P.Box("counter", tuple(f.point(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))), ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2), f.yaw, "counter"))

    def _upper(self, f: P.Frame, w: float, d: float):
        if w < 0.35:
            return
        ud = 0.33
        at = P.Frame(*f.point((0, -d / 2 + ud / 2, 0))[:2], f.yaw)
        over = min(self.shell.ceiling_at(*f.point((x, -d / 2 + ud * k, 0))[:2]) for x in (-w / 2, w / 2) for k in (0, 1))
        if over < 1.75:         # under a slope there's no room for them
            return
        top = min(over - 0.08, 2.2)
        self.boxes += P.wall_cabinet(self.vis, at, w, ud, 1.45, top)
        if not any("wall cabinets" in n for n in self.notes):
            self.notes.append("kitchens' wall cabinets are invented: the plan doesn't see above the worktop")

    def _on_counter(self, s: Surface):
        """A kettle and a toaster at one end, clear of the sink and the wiped part: the plan doesn't have them."""
        a, b = s.free_span()
        if b - a < 1.0:
            return
        P.kettle(self.vis, P.Frame(*s.frame.point((b - 0.14, -s.depth / 2 + 0.16, 0))[:2], s.frame.yaw + 0.5), s.z)
        P.toaster(self.vis, P.Frame(*s.frame.point((b - 0.44, -s.depth / 2 + 0.14, 0))[:2], s.frame.yaw), s.z)
        s.busy.append((b - 0.68, b))

    # ---- single pieces
    def _piece(self, o: dict):
        t = o["type"]
        vis, room = self.vis, o["_room"]
        if room is None:
            return
        rect = o["rect"]
        if t == "bed":
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            self.boxes += P.bed(vis, f, w, d, self.seed + len(self.beds))
            self.beds.append(Placed("bed", f, w, d, room, o))
            self.surfaces.append(Surface("bed", f, w, d, 0.52, room))
        elif t == "sofa":
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            self.boxes += P.sofa(vis, f, w, d)
            for i, s in enumerate((-1, 1)):
                P.cushion(vis, f, (s * (w / 2 - 0.32), -d / 2 + 0.34, 0.6), 0.19, "cushion_rust" if i else "cushion_teal", 0.45)
            self.placed.append(Placed(t, f, w, d, room, o))
        elif t == "chair":
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            if P.style("chair") == "cantilever":
                self.boxes += P.cantilever_chair(vis, f, w, d)
            elif P.style("chair") == "shell":
                self.boxes += P.shell_chair(vis, f, w, d)
            else:
                self.boxes += P.dining_chair(vis, f, w, d, "oak" if self.seed % 2 else "walnut", "throw" if self.seed % 3 == 0 else "")
        elif t == "armchair":
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            self._armchair(f, w, d)
        elif t == "table":
            self._table(o)
        elif t == "toilet":
            yaw, w, d = orient(self.shell, o, prefer="short")
            f = frame_of(o, yaw)
            self.boxes += P.toilet(vis, f, w, d)
        elif t == "sink":
            if o.get("_host"):      # the storage it's drawn inside is the wash-stand
                return
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            self._vanity(f, w, d)
        elif t == "storage":
            self._storage(o)
        elif t == "washer":
            yaw, w, d = orient(self.shell, o)
            f = frame_of(o, yaw)
            self.boxes += P.washer(vis, f, w, d)
        elif t == "shower":
            yaw, w, d = orient(self.shell, o)
            self.boxes += P.shower(vis, frame_of(o, yaw), w, d)
        elif t == "bathtub":
            yaw, w, d = orient(self.shell, o)
            self.boxes += P.bathtub(vis, frame_of(o, yaw), w, d)
        elif t == "stairs":
            self._stairs(o)
        elif t == "tv":
            o["_tv"] = True
        elif t == "fridge":
            yaw, w, d = orient(self.shell, o)
            self.boxes += P.fridge(vis, frame_of(o, yaw), w, d)

    def _armchair(self, f: P.Frame, w: float, d: float):
        vis = self.vis
        w, d = max(w, 0.6), max(d, 0.6)
        body = P.mat(vis, "throw")
        body.add(f.m(M.rounded_box((w / 2 - 0.09, d / 2 - 0.06, 0.1), 0.05, 2, (0, 0.03, 0.34))))
        body.add(f.m(M.rounded_box((w / 2 - 0.02, 0.07, 0.3), 0.05, 2, (0, -d / 2 + 0.07, 0.5))))
        for s in (-1, 1):
            body.add(f.m(M.rounded_box((0.055, d / 2 - 0.05, 0.16), 0.045, 2, (s * (w / 2 - 0.055), 0.0, 0.34))))
        wood = P.mat(vis, "oak")
        for sx in (-1, 1):
            for sy in (-1, 1):
                wood.add(f.m(M.moved(M.cylinder(0.014, 0, 0.2, 8, 0.022), t=(sx * (w / 2 - 0.08), sy * (d / 2 - 0.08), 0))))
        self.boxes.append(P.Box("armchair", tuple(f.point((0, 0, 0.22))), (w / 2, d / 2, 0.22), f.yaw))
        self.boxes.append(P.Box("armchair_back", tuple(f.point((0, -d / 2 + 0.07, 0.55))), (w / 2, 0.07, 0.3), f.yaw))

    def _vanity(self, f: P.Frame, w: float, d: float):
        vis = self.vis
        self.boxes += P.vanity(vis, f, max(w, 0.45), max(d, 0.22))      # a wall-hung basin is shallow, and it may be beside a door
        # a mirror over it, on the wall behind
        m = P.Frame(*f.point((0, -d / 2 + 0.012, 0))[:2], f.yaw)
        if P.style("mirror") == "round":        # a round mirror in a thin black rim
            r = min(w, 0.8) * 0.42
            up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
            P.mat(vis, "mirror").add(m.m(M.moved(M.cylinder(r + 0.012, 0, 0.012, 48), up, (0, 0.006, 1.5))))
            P.mat(vis, "mirror_glass").add(m.m(M.moved(M.cylinder(r, 0, 0.016, 48), up, (0, 0.012, 1.5))))
        else:
            P.mat(vis, "chrome").add(m.m(M.box((min(w, 0.8) / 2, 0.008, 0.36), (0, 0, 1.45))))

    def _table(self, o: dict):
        rect, room, vis = o["rect"], o["_room"], self.vis
        round_ = bool(o.get("round"))
        area = rect["w"] * rect["d"] * (0.785 if round_ else 1)
        has_chairs = any(q["type"] == "chair" and plan_dxf.rect_polygon(q["rect"]).distance(plan_dxf.rect_polygon(rect)) < 0.15 for q in self.objects)
        if round_:
            xs = [rect["c"][0] - rect["w"] / 2, rect["c"][0] + rect["w"] / 2]
            f = P.Frame(rect["c"][0], rect["c"][1], rect["yaw"])
            w, d = rect["w"], rect["d"]
        else:
            f = P.Frame(rect["c"][0], rect["c"][1], rect["yaw"])
            w, d = rect["w"], rect["d"]
        if o.get("height"):         # a traced plan can say
            height, wood, kind = float(o["height"]), "walnut", "coffee" if o["height"] < 0.6 else "dining"
        elif has_chairs or area >= 0.7:
            height, wood, kind = 0.75, "oak", "dining"
        elif any(q["type"] == "sofa" and plan_dxf.rect_polygon(q["rect"]).distance(plan_dxf.rect_polygon(rect)) < 0.9 for q in self.objects):
            height, wood, kind = 0.42, "walnut", "coffee"
        else:
            height, wood, kind = 0.55, "walnut", "side"
        if kind == "dining" and P.style("dining_table"):     # what the photos show: round on a wooden drum, or round black on crossed legs
            look = P.style("dining_table")
            wood, base = ("dining_top", "pedestal") if look == "pedestal" else ("dining_top", "cross")
            if look in ("pedestal", "round_black") and not round_ and abs(w - d) < 0.35:
                round_ = True
            self.boxes += P.table(vis, f, w, d, height, wood, round_, base)
        elif kind == "coffee" and P.style("coffee_table"):
            self.boxes += P.table(vis, f, w, d, height, "coffee_top", True, "pedestal" if P.style("coffee_table") == "pedestal" else "cross")
            round_ = True
        else:
            self.boxes += P.table(vis, f, w, d, height, wood, round_)
        self.surfaces.append(Surface("table", f, w, d, height, room, round=round_))
        self.placed.append(Placed("table_" + kind, f, w, d, room, o))
        if kind == "coffee":
            P.books(vis, P.Frame(*f.point((w * 0.15, 0, 0))[:2], f.yaw + 0.3), height, 3, self.seed)

    def _storage(self, o: dict):
        rect, room, vis = o["rect"], o["_room"], self.vis
        yaw, w, d = orient(self.shell, o)
        f = frame_of(o, yaw)
        if o.get("_sink"):
            o["_sink"]["_skip"] = True
            self._vanity(f, w, d)
            return
        wet = room.kind in ("bathroom", "laundry")
        over = min(self.shell.ceiling_at(*f.point((x, y, 0))[:2]) for x in (-w / 2, w / 2) for y in (-d / 2, d / 2))
        if d >= 0.5 and w >= 0.7 and not wet and over > 1.5 or d >= 0.45 and w >= 1.2 and room.kind in ("bedroom", "hall", "other") and over > 1.5:
            self.boxes += P.wardrobe(vis, f, w, d, min(2.1, over - 0.06))
            self.placed.append(Placed("wardrobe", f, w, d, room, o))
        elif wet:
            self.boxes += P.counter(vis, f, w, d, 0.85, doors=True, top="white_gloss", overhang=0.01)
        elif w < 0.65:
            self.boxes += P.sideboard(vis, f, w, d, 0.56, "oak", 0.5)
            P.side_lamp(vis, f, 0.56)
            self.surfaces.append(Surface("sideboard", f, w, d, 0.56, room))
        else:
            self.boxes += P.sideboard(vis, f, w, d, 0.78, "oak" if self.seed % 2 else "walnut")
            self.surfaces.append(Surface("sideboard", f, w, d, 0.78, room))
            self.placed.append(Placed("sideboard", f, w, d, room, o))

    def _stairs(self, o: dict):
        """The flight rises from its free end to the end nearest a wall. The plan doesn't say which way it goes: noted."""
        rect, room, vis = o["rect"], o["_room"], self.vis
        u = np.array([math.cos(rect["yaw"]), math.sin(rect["yaw"])])
        c = np.array(rect["c"])
        ends = [c + s * u * rect["w"] / 2 for s in (1, -1)]
        solid = self.shell.solid
        d0, d1 = solid.distance(Point(*ends[0])), solid.distance(Point(*ends[1]))
        direction = u if d0 < d1 else -u
        yaw = math.atan2(direction[1], direction[0]) - math.pi / 2
        f = P.Frame(c[0], c[1], yaw)
        self.boxes += P.stairs(vis, f, rect["d"], rect["w"])
        self.placed.append(Placed("stairs", f, rect["d"], rect["w"], room, o))
        self.notes.append(f"stairs in {room.label}: the plan shows {rect['w']:.2f} m of the flight, not which way it rises or where it goes. Drawn rising to the nearest wall, ending there")

    def _fix_tvs(self):
        """A TV on the plan is a thin slab: on what's under it if anything is, otherwise on the wall."""
        for o in self.objects:
            if not o.get("_tv"):
                continue
            rect = o["rect"]
            yaw, w, d = orient(self.shell, o)
            base = None
            for s in self.surfaces:
                if s.kind == "sideboard" and Point(*s.frame.t[:2]).distance(Point(*rect["c"])) < s.width / 2 + 0.3:
                    base = s
            f = frame_of(o, yaw)
            from_wall = self.shell.solid.distance(Point(*rect["c"]))
            if base is None and from_wall > TV_ON_WALL:      # not on anything and not on a wall: it stood on something the scan didn't call furniture
                self.boxes += P.sideboard(self.vis, f, w * 0.92, 0.36, 0.44, "walnut")
                z = 0.46
                on_something = True
                self.notes.append("a TV away from any wall gets a low bench the plan doesn't show")
            else:
                on_something = base is not None
                z = base.z + 0.002 if base else 0.8
            h = P.tv(self.vis, f, rect["w"], z, on_something)
            self.boxes.append(P.Box("tv", (*rect["c"], z + h / 2), (rect["w"] / 2, 0.04, h / 2), rect["yaw"]))

    # ---- dressing
    def _dress(self):
        vis, shell = self.vis, self.shell
        invented = []
        for r in shell.rooms:
            if not r.label:
                continue
            area = r.interior.area
            if r.kind == "bedroom":
                for p in [q for q in self.beds if q.room is r][:1]:
                    if P.style("rugs", "yes") != "no":
                        self._bed_rug(p)
                    if P.style("rugs", "yes") != "no":
                        invented.append("rugs")
            if r.kind in ("living", "kitchen", "dining"):
                for p in [q for q in self.placed if q.room is r and q.type in ("table_dining", "table_coffee")]:
                    if p.type == "table_coffee":
                        if P.style("rugs", "yes") != "no":
                            P.rug(vis, p.frame, p.width + 1.1, p.depth + 1.3, "rug_dark" if self.seed % 2 else "rug")
                            invented.append("rugs")
        for o in shell.openings:
            if o.kind != "window":
                continue
            r = shell.room_at(*(o.centre + o.v * shell._inside_sign(o) * 0.3))
            if r and r.kind in ("living", "bedroom", "dining", "other") and o.width > 0.5:
                if P.style("curtains", "yes") != "no":
                    self._curtains(o, r)
                    invented.append("curtains")
            if r and r.kind in ("living", "bedroom", "dining", "kitchen") and o.width > 0.5 and o.z0 > 0.55:
                self._heater(o)
                invented.append("panel heaters")
        placed = self._art()
        if placed:
            invented.append("pictures")
        if P.style("plant", "yes") != "no" and self._plants():
            invented.append("a plant")
        for r in shell.rooms:
            if r.kind == "bathroom" and r.label:
                invented += self._bath_things(r)
        kinds = sorted(set(invented))
        if kinds:
            self.notes.append("invented dressing, not in the plan: " + ", ".join(kinds))

    def _bed_rug(self, p: Placed):
        f = P.Frame(*p.frame.point((0, p.depth / 2 - 0.25, 0))[:2], p.frame.yaw)
        P.rug(self.vis, f, p.width + 0.5, 1.0, "rug" if self.seed % 2 else "rug_dark")

    def _curtains(self, o: S.Opening, r: S.Room):
        s = self.shell._inside_sign(o)
        for side in (-1, 1):
            at = o.centre + o.u * side * (o.width / 2 + 0.03) + o.v * s * (max(o.rect["d"], 0.06) / 2 + 0.05)
            f = P.Frame(at[0], at[1], math.atan2(o.u[1], o.u[0]))
            top = min(o.z1 + 0.14, self.shell._ceiling_over(o) - 0.04)
            low = 0.02 if r.kind in ("living", "bedroom") else o.z0 - 0.05
            P.mat(self.vis, "curtain").add(f.m(M.moved(M.curtain(0.34, top - low, 4, 0.03, 48), t=(0, 0, low))))
        rail = P.Frame(*(o.centre + o.v * s * (max(o.rect["d"], 0.06) / 2 + 0.05)), math.atan2(o.u[1], o.u[0]))
        P.mat(self.vis, "black").add(rail.m(M.z_box(o.width / 2 + 0.22, 0.008, top - 0.012, top + 0.002)))

    def _heater(self, o: S.Opening):
        s = self.shell._inside_sign(o)
        at = o.centre + o.v * s * (max(o.rect["d"], 0.06) / 2 + 0.04)
        f = P.Frame(at[0], at[1], math.atan2(o.u[1], o.u[0]))
        w = min(o.width * 0.8, 1.0)
        solid_hit = any(plan_dxf.rect_polygon({"c": list(at), "w": w, "d": 0.1, "yaw": math.atan2(o.u[1], o.u[0])}).intersects(self._box_poly(b)) for b in self.boxes if b.c[2] - b.h[2] < 0.5 and not structural(b))
        if solid_hit:
            return
        P.mat(self.vis, "heater").add(f.m(M.rounded_box((w / 2, 0.022, 0.2), 0.008, 1, (0, 0, 0.42))))
        self.boxes.append(P.Box("heater", (at[0], at[1], 0.42), (w / 2, 0.03, 0.22), f.yaw))

    @staticmethod
    def _box_poly(b: P.Box) -> Polygon:
        return plan_dxf.rect_polygon({"c": [b.c[0], b.c[1]], "w": 2 * b.h[0], "d": 2 * b.h[1], "yaw": b.yaw})

    def _wall_spots(self, r: S.Room, min_len: float = 1.1) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Long stretches of wall in a room with nothing tall against them and no opening: (midpoint on the wall face, normal into the room, length)."""
        out = []
        shell = self.shell
        tall = [self._box_poly(b).buffer(0.12) for b in self.boxes if b.c[2] + b.h[2] > 1.3 and not structural(b)]
        for piece in M.polygons(r.interior):
            ring = np.array(piece.exterior.coords)
            for a, b in zip(ring[:-1], ring[1:]):
                e = b - a
                length = float(np.linalg.norm(e))
                if length < min_len:
                    continue
                mid = (a + b) / 2
                n = np.array([-e[1], e[0]]) / length
                if not piece.contains(Point(*(mid + n * 0.05))):
                    n = -n
                if not piece.contains(Point(*(mid + n * 0.05))):
                    continue
                if not shell.solid.buffer(0.01).contains(Point(*(mid - n * 0.03))):        # a room's edge with no wall on it: the opening between two rooms
                    continue
                line = Polygon([a, b, b + n * 0.08, a + n * 0.08])
                if any(line.intersects(q) for q in tall) or any(line.distance(o.cut) < 0.12 for o in shell.openings):
                    continue
                out.append((mid, n, length))
        out.sort(key=lambda s: -s[2])
        return out

    def _art(self) -> int:
        count = 0
        for r in self.shell.rooms:
            if r.kind not in ("living", "bedroom", "dining", "hall", "kitchen") or not r.label:
                continue
            spots = self._wall_spots(r)
            for k, (mid, n, length) in enumerate(spots[:(2 if r.kind == "living" else 1)]):
                f = P.Frame(mid[0], mid[1], math.atan2(n[1], n[0]) - math.pi / 2)
                w = min(length * 0.45, 0.9)
                if self.shell.ceiling_at(*mid) < 1.48 + w * 0.5:      # the wall is cut off by a slope here
                    continue
                P.picture(self.vis, f, w, w * 0.72, 1.48, "art_a" if (count + self.seed) % 2 else "art_b")
                count += 1
        return count

    def _plants(self) -> bool:
        """In the corner of the living room furthest from the door, if it's free."""
        for r in self.shell.rooms:
            if r.kind != "living":
                continue
            ring = np.array(M.polygons(r.interior)[0].exterior.coords)[:-1]
            obstacles = unary_union([self._box_poly(b) for b in self.boxes if b.c[2] - b.h[2] < 1.2]) if self.boxes else Polygon()
            for corner in sorted(ring, key=lambda c: -min((np.linalg.norm(c - o.centre) for o in self.shell.openings if o.kind != "window"), default=0)):
                inward = np.array(r.interior.representative_point().coords[0]) - corner
                inward /= max(np.linalg.norm(inward), 1e-6)
                at = corner + inward * 0.32
                near_door = any(np.linalg.norm(at - o.centre) < o.width / 2 + 0.9 for o in self.shell.openings if o.kind != "window")
                if r.interior.buffer(-0.18).contains(Point(*at)) and obstacles.distance(Point(*at)) > 0.3 and not near_door:
                    self.boxes += P.plant(self.vis, P.Frame(at[0], at[1], 0.4), self.seed)
                    return True
        return False

    def _bath_things(self, r: S.Room) -> list[str]:
        spots = self._wall_spots(r, 0.7)
        if not spots:
            return []
        mid, n, length = spots[0]
        f = P.Frame(mid[0], mid[1], math.atan2(n[1], n[0]) - math.pi / 2)
        P.towel_on_rail(self.vis, f, min(length * 0.6, 0.7), 1.15)
        return ["a towel rail"]
