"""A scripted player: a stand-in for a person with a headset, so the pipeline has data when nobody can play. Its output is head and hand poses, through the real Mapper, Walker
and IK, and it steers by eye as a person does: it reads where its hand and the things really are (true state, which no real robot has) and corrects. Marked person: "scripted".

Seeds vary the starts (TaskMirror), the timing and the tremor. `dart` adds slow drifts of the hand that it then has to correct, so a dataset shows recoveries, not one path.
"""

from __future__ import annotations

import numpy as np

import dex5
import g1_live as L
import person as P
import retarget as RT
import scene as Sc
import tasks as T

SIDES = ("left", "right")
DT = 0.02
ABOVE = 0.08
REACH = 0.36            # m ahead of the base, comfortably: 0.40 is where IK runs out
PRESS_M = float(__import__("os").environ.get("R1AI_PRESS_M", "0.018"))     # how far below the sponge's resting height the hand is sent: how hard it presses
RESTAND_M = 0.05        # pushed back this far from where it stood: step it back in
RESTAND_PAST = 0.2      # m past where it stood the person steps: further than Walker's START_M (0.15), so it walks
INTEGRAL_GAIN = 2.5     # 1/s: by eye, not by servo
INTEGRAL_MAX = 0.10     # m


def min_jerk(s: float) -> float:
    s = float(np.clip(s, 0, 1))
    return s * s * s * (10 - 15 * s + 6 * s * s)


class Player:
    """Run a task: each next_input() advances the plan a tick and gives (head, hands) for mirror.step."""

    def __init__(self, mirror, seed: int = 0, tremor: float = 1.0, dart: float = 0.0):
        self.m = mirror
        self.task = mirror.task
        self.rng = np.random.default_rng(seed + 1000)
        self.person = P.FakePerson(mirror)
        self.tremor, self.dart = tremor, dart
        self.pace = float(self.rng.uniform(0.85, 1.15))     # some people are quicker: for the whole attempt, not move by move, which only hides from a policy what comes next
        g = mirror.map.g
        self.rest = {s: Sc.rest_wrist(s, g)[0] for s in SIDES}     # wrist, Mapper's frame
        self.body = {s: self.rest[s].copy() for s in SIDES}
        self.world = {"left": None, "right": None}     # the grasp point's goal in the world; None: the hand stays where it is on the body
        self.R = {s: P.tilt_down(P.PALM_DOWN[s], 1.2) for s in SIDES}
        self.closed = {"left": 0.0, "right": 0.0}
        self.integ = {s: np.zeros(3) for s in SIDES}
        self.noise = {s: np.zeros(3) for s in SIDES}
        self.drift = {s: np.zeros(3) for s in SIDES}
        self.press = {s: False for s in SIDES}
        self.done = False
        self.events = []
        self.post = None        # (xy, yaw) where the robot should stand now, set once it has settled and after each walk
        self.script = self._run()
        wrist = {s: mirror.m.body(f"{s}_wrist_yaw_link").id for s in SIDES}
        self.wrist_id = wrist
        self.frame = T.Frame.from_dict(self.task["plan"].get("frame"))
        self.work_tilt = 0.1     # nearly flat: the grasp point is 8 cm under the palm and 16 ahead of the wrist; tilted more, the wrist has to be higher and nearer, which costs reach

    def w(self, x: float, y: float, z: float) -> np.ndarray:
        """A plan's point, in the task's own coordinates, in the world."""
        if self.frame:
            x, y = self.frame.xy(x, y)
        return np.array([x, y, z])

    def note(self, *what):
        self.events.append((round(self.m.t, 2), *what))

    # ---- each tick ---------------------------------------------------------------------------------------------------------------------
    def next_input(self):
        if not self.done:
            try:
                next(self.script)
            except StopIteration:
                self.done = True
        return self._pose()

    def _pose(self):
        m = self.m
        head = self.person.head()
        center, Rbody = self.person.body_frame(head)
        hands = {}
        for s in SIDES:
            self.noise[s] += (-self.noise[s] / 0.25) * DT + 0.0035 * self.tremor * np.sqrt(2 * DT / 0.25) * self.rng.standard_normal(3)
            self.drift[s] += (-self.drift[s] / 1.2) * DT + 0.012 * self.dart * np.sqrt(2 * DT / 1.2) * self.rng.standard_normal(3)
            if self.world[s] is not None:
                goal = self.world[s]
                site = m.grasp(s)
                e = goal - site
                if np.linalg.norm(e) < 0.10:       # near the goal the eye corrects; on the way it doesn't wind up
                    self.integ[s] = np.clip(self.integ[s] + INTEGRAL_GAIN * DT * e, -INTEGRAL_MAX, INTEGRAL_MAX)
                if self.press[s]:                  # pressing on something: the height is the pressing, not a miss to correct
                    self.integ[s][2] = 0.0
                # from the hand as it should be turned, not as it is: while it's still hanging down the wrist would be sent 17 cm above the goal, up by the shoulder, where the
                # arm flips over to get there and stays flipped
                lever = RT.rotz(m.base()[1]) @ self.R[s] @ np.asarray(dex5.GRASP[s], float)
                self.body[s] = m.to_robot_frame(goal + self.integ[s] - lever)
            target = self.body[s] + self.noise[s] + self.drift[s]
            # a forearm, as ARKit tracks most of the time: where a relaxed person's elbow would be. Without one the IK has the arm's free turn to itself. Which works better is
            # measured per task (wipe 4/12 -> 11/12 with it, strip 11/12 -> 4/12): a real person's forearm will be in the recording whichever
            sign = 1.0 if s == "left" else -1.0
            shoulder = np.array([-0.05, sign * 0.13, 1.07])
            elbow = L.natural_elbow(shoulder, target, np.array([0.0, sign, 0.0]), m.ik.upper, m.ik.fore) if self.task["plan"].get("forearm") else None
            hands[s] = (self.person.hand(s, target, self.R[s], self.closed[s], center, Rbody, elbow), True)
        return head, hands

    # ---- building blocks: each is a generator, one yield a tick --------------------------------------------------------------------------
    def wait(self, seconds: float):
        for _ in range(max(1, int(seconds / self.pace / DT))):
            yield

    def to(self, goals: dict, speed: float = 0.35, tol: float = 0.025, timeout: float = 3.0):
        """Hands to world points, along a smooth path, then until they're there or the patience runs out."""
        starts = {s: (self.world[s].copy() if self.world[s] is not None else self.m.grasp(s)) for s in goals}
        dist = max(float(np.linalg.norm(np.asarray(goals[s]) - starts[s])) for s in goals)
        n = max(5, int(dist / (speed * self.pace) / DT))
        for s in goals:
            if self.world[s] is None:
                self.integ[s] = np.zeros(3)
        for i in range(1, n + 1):
            a = min_jerk(i / n)
            for s in goals:
                self.world[s] = starts[s] + a * (np.asarray(goals[s], float) - starts[s])
            yield
        for _ in range(int(timeout / DT)):
            if all(np.linalg.norm(self.m.grasp(s) - goals[s]) < tol for s in goals):
                return
            yield

    def over(self, side: str, point, clear_z: float, speed: float = 0.35):
        """To a point from above: up and ahead of the body, across at clear_z, down. A hand going straight there from its side hits the chest, or the edge of what it's reaching over."""
        yield from self.restand()
        base, yaw = self.m.base()
        Rz = RT.rotz(yaw)
        sign = 1.0 if side == "left" else -1.0
        here = self.m.grasp(side) if self.world[side] is None else self.world[side]
        local = Rz.T @ (here - base)
        want = Rz.T @ (np.asarray(point, float) - base)
        if here[2] < clear_z - 0.03:
            # fingers still down, close to the body, until it's above what it's reaching over: a hand coming up ahead of it catches the underside of a counter. But not far with
            # them down: the wrist is 17 cm above the fingers then, and at shoulder height the arm flips over backwards to get it there (IK at its limits, and it stays there)
            out = base + Rz @ np.array([max(local[0], 0.08), sign * max(sign * local[1], 0.2), 0.0])
            mid = min(clear_z, max(here[2] + 0.15, 0.82))
            yield from self.to({side: np.array([out[0], out[1], mid])}, speed=speed, tol=0.05, timeout=0.8)
            self.R[side] = P.tilt_down(P.PALM_DOWN[side], self.work_tilt)
            yield from self.to({side: np.array([out[0], out[1], clear_z])}, speed=speed, tol=0.05, timeout=1.0)
            local = Rz.T @ (self.world[side] - base)
        self.R[side] = P.tilt_down(P.PALM_DOWN[side], self.work_tilt)
        # ahead first, then across: the straight line across the body runs into it
        if abs(want[1] - local[1]) > 0.1 and local[0] < want[0] - 0.05:
            ahead = base + Rz @ np.array([want[0], local[1], 0.0])
            yield from self.to({side: np.array([ahead[0], ahead[1], clear_z])}, speed=speed, tol=0.05, timeout=0.6)
        yield from self.to({side: np.array([point[0], point[1], clear_z])}, speed=speed, tol=0.04, timeout=1.5)
        yield from self.to({side: np.asarray(point, float)}, speed=0.2, tol=0.02, timeout=2.0)

    def rest_hand(self, side: str):
        """Up off what it let go of, back towards the body, down at its side."""
        here = self.m.grasp(side)
        up = here + [0, 0, 0.12]
        yield from self.to({side: up}, speed=0.3, tol=0.05, timeout=0.3)
        base, yaw = self.m.base()
        back = base + RT.rotz(yaw) @ np.array([0.16, (1 if side == "left" else -1) * 0.26, 0.0])
        yield from self.to({side: np.array([back[0], back[1], up[2]])}, speed=0.3, tol=0.06, timeout=0.3)
        self.world[side] = None
        self.R[side] = P.tilt_down(P.PALM_DOWN[side], 1.2)
        self.body[side] = self.rest[side].copy()
        yield from self.wait(0.3)

    def pinch(self, sides, on: bool):
        for i in range(1, 16):
            for s in sides:
                self.closed[s] = i / 15 if on else 1 - i / 15
            yield

    def carry(self, sides=SIDES, at_z: float | None = None):
        """The hands stay where they are relative to the body: walking, a person's arms go with them. at_z: the grasp point's height they should hold, if a load has them sagging."""
        for s in sides:
            self.world[s] = None
            w = self.m.d.xpos[self.wrist_id[s]].copy()
            if at_z is not None:
                w[2] += at_z - self.m.grasp(s)[2]
            self.body[s] = self.m.to_robot_frame(w)

    def go_room(self, x: float, y: float, yaw: float, speed: float = 0.3, tol: float = 0.08, timeout: float = 15.0):
        """Walk to a world point. The person walks there in their room: the robot follows via Walker."""
        w = self.m.walker
        while w.origin is None:
            yield
        h = self.m.home[2]
        c, s = np.cos(h), np.sin(h)
        d = np.array([x, y]) - w.start
        room = w.origin + np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        start, start_h = self.person.neck[:2].copy(), self.person.heading
        want_h = (yaw - h + np.pi) % (2 * np.pi) - np.pi
        dh = (want_h - start_h + np.pi) % (2 * np.pi) - np.pi
        dist = float(np.linalg.norm(room - start))
        n = max(10, int(max(dist / speed, abs(dh) / 0.85) / DT))
        for i in range(1, n + 1):
            a = i / n
            self.person.neck[:2] = start + a * (room - start)
            self.person.heading = start_h + a * dh
            yield
        for _ in range(int(timeout / DT)):
            base, now = self.m.base()
            turned = abs((yaw - now + np.pi) % (2 * np.pi) - np.pi) < 0.2
            if not w.walking and w.goal is not None and np.linalg.norm(base[:2] - w.goal) < tol + 0.04 and np.linalg.norm(w.wanted - w.rest) < 0.05 and turned:
                self.post = (base[:2].copy(), now)
                return      # it's where it's going, or as near as Clearance lets it: a person sees that and goes on from there
            yield

    def restand(self, drift: float = RESTAND_M):
        """Back to where it stood, if it has been pushed off: with no spring at the pelvis, pressing on a counter shoves the robot back 15 cm, out of reach (measured), and a person sees that and
        steps in. The person steps a little past it, so Walker starts, and Walker stops the robot where Clearance lets it."""
        if self.post is None:
            self.post = (self.m.base()[0][:2].copy(), self.m.base()[1])
            return
        (x0, yaw0), (base, _) = (self.post[0], self.post[1]), self.m.base()
        ahead = np.array([np.cos(yaw0), np.sin(yaw0)])
        off = x0 - base[:2]
        if float(off @ ahead) < drift and float(np.linalg.norm(off)) < 1.5 * drift:
            return
        self.note("restand", np.round(off, 3).tolist())
        post = self.post
        target = x0 + ahead * RESTAND_PAST
        yield from self.go_room(target[0], target[1], yaw0, speed=0.25, tol=0.06, timeout=6.0)
        self.post = post        # still where it should stand, not where Clearance stopped it

    def crouch(self, m: float, rate: float = 0.12):
        z0 = self.person.neck[2]
        z1 = self.person.stand_z - m
        for i in range(1, max(2, int(abs(z1 - z0) / rate / DT)) + 1):
            self.person.neck[2] = z0 + (z1 - z0) * i / max(2, int(abs(z1 - z0) / rate / DT))
            yield

    def pos(self, name: str) -> np.ndarray:
        return self.m.d.xpos[self.m.m.body(name).id].copy()

    # ---- the tasks ------------------------------------------------------------------------------------------------------------------------
    def _run(self):
        yield from self.wait(0.3)
        self.post = (self.m.base()[0][:2].copy(), self.m.base()[1])
        yield from getattr(self, "_" + self.task["plan"]["kind"])(self.task["plan"])
        yield from self.wait(0.5)

    def _top_of(self, name: str, tools: dict | None = None) -> float:
        tools = tools or self.m.hands.sizes
        return float(self.pos(name)[2] + tools[name][2])

    def _pick(self, side: str, name: str, above: float = ABOVE, into: float = 0.02, clear_z: float | None = None):
        """Over it, down onto it, pinch, up."""
        if self.m.hands.holding[side] == name:     # taken over with it in the hand
            return
        if self.m.hands.holding[side] is not None:
            yield from self.pinch([side], False)
        self.note("pick", name)
        at = self.pos(name)
        top = self._top_of(name)
        # a big thing is taken at its near side: its middle may be out of reach, and a hand grips what's within its own size
        base, _ = self.m.base()
        half = self.m.hands.sizes[name]
        toward = base[:2] - at[:2]
        toward = toward / max(float(np.linalg.norm(toward)), 1e-6)
        near = at[:2] + toward * max(0.0, min(half[0], half[1]) - 0.07)
        for attempt in range(3):
            yield from self.over(side, np.array([near[0], near[1], top + into]), clear_z or top + above)
            yield from self.pinch([side], True)
            yield from self.wait(0.15)
            if self.m.hands.holding[side] == name:
                self.note("held", name, attempt)
                return
            self.note("missed", name, attempt, self.m.hands.holding[side], np.round(self.m.grasp(side) - np.array([near[0], near[1], top + into]), 3).tolist())
            yield from self.pinch([side], False)      # a person sees it didn't come: open, up, look again
            yield from self.to({side: self.m.grasp(side) + [0, 0, 0.08]}, speed=0.3, tol=0.05, timeout=0.4)
            at = self.pos(name)
            top = self._top_of(name)
            near = at[:2] + toward * max(0.0, min(half[0], half[1]) - 0.07)

    def _place(self, plan):
        side = plan["hand"]
        slots = plan.get("slots")
        for k, name in enumerate(plan["items"]):
            pickup_z = plan.get("pickup_z") or (plan["drop_z"] + 0.04 if plan["source_z"] is None else plan["source_z"] + 0.16)
            yield from self._pick(side, name, clear_z=pickup_z)
            at = self.m.grasp(side)
            lift = plan.get("lift_z") or (plan["drop_z"] + 0.04 if plan["source_z"] is None else max(plan["drop_z"] + 0.04, plan["source_z"] + 0.2))
            yield from self.to({side: np.array([at[0], at[1], pickup_z])}, speed=0.2, tol=0.04, timeout=1.5)
            if plan.get("walk_to"):
                base, yaw = self.m.base()
                # Tucked right in front of the torso (elbow bent, close to CoM) instead of high and straight out
                ahead = float(plan.get("carry_ahead", 0.17))
                across = float(plan.get("carry_side", 0.11)) * (1.0 if side == "left" else -1.0)
                carry_z = max(0.84, float(base[2] + plan.get("carry_z_rel", 0.11)))
                near = base + RT.rotz(yaw) @ np.array([ahead, across, 0.0])
                yield from self.to({side: np.array([near[0], near[1], max(pickup_z, carry_z)])}, speed=0.2, tol=0.04, timeout=1.8)
                self.carry([side], max(pickup_z, carry_z))
                legs = plan["walk_to"] if isinstance(plan["walk_to"], list) else [plan["walk_to"]]
                for li, w in enumerate(legs):
                    yield from self.go_room(w["x"], w["y"], w["yaw"])
                    if li == 0 and len(legs) > 1 and carry_z < pickup_z:
                        b_now, y_now = self.m.base()
                        tuck = b_now + RT.rotz(y_now) @ np.array([ahead, across, 0.0])
                        yield from self.to({side: np.array([tuck[0], tuck[1], carry_z])}, speed=0.2, tol=0.04, timeout=0.9)
                        self.carry([side], carry_z)
                    self.note("walked", np.round(self.m.base()[0], 3).tolist(), w)
                yield from self.wait(0.35)
                b_now, y_now = self.m.base()
                pre = b_now + RT.rotz(y_now) @ np.array([ahead + 0.03, across, 0.0])
                yield from self.to({side: np.array([pre[0], pre[1], lift])}, speed=0.22, tol=0.04, timeout=1.2)
            else:
                yield from self.to({side: np.array([at[0], at[1], lift])}, speed=0.2, tol=0.04, timeout=1.2)
            xy = np.array(slots[k] if slots else plan["release_xy"], float)
            if not slots:       # the near part of the opening, if the middle is further than an arm: it only has to go in
                base2 = self.m.base()[0][:2]
                far = float(np.linalg.norm(xy - base2)) - REACH
                region = self.task["success"]["region"]
                room = min(region["half"][:2]) - max(self.m.hands.sizes[name][:2]) - 0.02
                if far > 0 and room > 0:
                    xy = xy + (base2 - xy) / np.linalg.norm(xy - base2) * min(far, room)
            # the thing goes over the target, not the hand: it hangs where it was gripped (a person sees that)
            off = (self.pos(name) - self.m.grasp(side))[:2]
            over = np.array([*(xy - off), self.m.grasp(side)[2]])
            yield from self.to({side: over}, speed=0.25, tol=0.04, timeout=2.0)
            off = (self.pos(name) - self.m.grasp(side))[:2]
            yield from self.to({side: np.array([*(xy - off), plan["drop_z"]])}, speed=0.15, tol=0.03, timeout=1.0)
            yield from self.wait(0.3)
            self.note("release", name, np.round(self.m.grasp(side), 3).tolist(), np.round(self.pos(name), 3).tolist(), self.m.hands.holding[side])
            yield from self.pinch([side], False)
            yield from self.wait(0.4)
            if k == len(plan["items"]) - 1:
                yield from self.rest_hand(side)
            else:           # straight on to the next: nobody puts their arm down between two things
                yield from self.to({side: self.m.grasp(side) + [0, 0, 0.13]}, speed=0.3, tol=0.05, timeout=0.3)
            yield from self.wait(0.5)
            self.note("landed", name, np.round(self.pos(name), 3).tolist())

    def _wipe(self, plan):
        side = plan["hand"]
        name = "sponge"
        yield from self._pick(side, name, into=0.02, above=0.07)
        over = self.m.grasp(side)[2] - self.pos(name)[2]            # the hand's height above the sponge's middle
        z_press = plan["top"] + 0.02 + over - PRESS_M                # pressed: the counter lays it flat
        z_lift = z_press + 0.07
        cx, cy = plan["crumb_center"]
        hx, hy = plan["crumb_half"]
        x0 = cx - hx - 0.08
        x1 = plan["edge_x"] + 0.04
        rows = np.linspace(cy - hy, cy + hy, 3)
        for _pass in range(3):
            for y in rows:
                y = y + self.rng.uniform(-0.008, 0.008)
                self.press[side] = False
                yield from self.to({side: self.w(x0, y, z_lift + 0.04)}, speed=0.35, tol=0.05, timeout=0.6)
                yield from self.restand()
                yield from self.to({side: self.w(x0, y, z_lift)}, speed=0.35, tol=0.04, timeout=1.0)
                yield from self.to({side: self.w(x0, y, z_press)}, speed=0.2, tol=0.03, timeout=0.6)
                self.press[side] = True
                yield from self.to({side: self.w(x1, y, z_press)}, speed=0.22, tol=0.04, timeout=0.6)
                self.press[side] = False
                yield from self.to({side: self.w(x1, y, z_lift)}, speed=0.25, tol=0.05, timeout=0.5)
        yield from self.pinch([side], False)

    def _sweep(self, plan):
        """A hand brush, drawn back over the near edge in lanes. (A bare hand rakes badly: crumbs go between the fingers and under the palm, 3-5 of 8 in 80 s.)"""
        side = plan["hand"]
        name = plan["tool"]
        yield from self._pick(side, name, into=0.02, above=0.07)
        over = self.m.grasp(side)[2] - self.pos(name)[2]
        z_press = plan["top"] + 0.02 + over - 0.016
        z_lift = z_press + 0.06
        cx, cy = plan["crumb_center"]
        hx, hy = plan["crumb_half"]
        y_far, y_off = cy + hy + 0.05, plan["edge_y"] + 0.02
        lanes = np.linspace(cx - hx + 0.03, cx + hx - 0.03, 3)
        for _pass in range(3):
            for x in lanes:
                x = x + self.rng.uniform(-0.008, 0.008)
                self.press[side] = False
                yield from self.restand()
                yield from self.to({side: self.w(x, y_far, z_lift)}, speed=0.35, tol=0.04, timeout=1.0)
                yield from self.to({side: self.w(x, y_far, z_press)}, speed=0.2, tol=0.03, timeout=0.5)
                self.press[side] = True
                yield from self.to({side: self.w(x, y_off, z_press)}, speed=0.2, tol=0.03, timeout=0.6)
                self.press[side] = False
                yield from self.to({side: self.w(x, y_off, z_lift)}, speed=0.25, tol=0.05, timeout=0.4)
        yield from self.pinch([side], False)

    def _strip(self, plan):
        cx, foot, top = plan["center_x"], plan["foot_y"], plan["top"]
        yield from self.crouch(0.08)
        self.R = {s: P.tilt_down(P.PALM_DOWN[s], self.work_tilt) for s in SIDES}
        goals = {"left": self.w(cx - 0.22, foot + 0.04, top + 0.04), "right": self.w(cx + 0.22, foot + 0.04, top + 0.04)}
        first = {"left": self.w(cx - 0.22, foot - 0.06, top + 0.16), "right": self.w(cx + 0.22, foot - 0.06, top + 0.16)}
        for s in SIDES:
            yield from self.to({s: first[s]}, speed=0.3, tol=0.06, timeout=1.0)
        yield from self.to(goals, speed=0.2, tol=0.05, timeout=2.0)
        yield from self.pinch(SIDES, True)
        yield from self.wait(0.2)
        self.carry()
        yield from self.crouch(0.0)
        _, yaw = self.m.base()
        back = self.w(cx, plan["back_to_y"], 0.0)
        yield from self.go_room(back[0], back[1], yaw, speed=0.25, tol=0.15, timeout=30.0)
        yield from self.wait(1.0)
        yield from self.pinch(SIDES, False)


class Takeover(Player):
    """Takes over from whatever just had the robot, as it stands, hands where they are. For learning from the states a policy gets itself into, where demonstrations never went."""

    def __init__(self, mirror, seed: int = 0, tremor: float = 1.0, dart: float = 0.0):
        super().__init__(mirror, seed, tremor, dart)
        for s in SIDES:
            self.body[s] = mirror.to_robot_frame(mirror.d.xpos[self.wrist_id[s]])
            self.closed[s] = float(mirror.last_targets.closed[s])
            self.R[s] = mirror.last_targets.wrist_R[s].copy()
            if mirror.hands.holding[s] is None:
                self.closed[s] = 0.0


class NoOne:
    """The do-nothing baseline: nobody in the headset. Mapper holds the hands at rest; nothing is pinched. If this ever passes, the check is wrong."""

    HEAD = np.array([0, 1.5, 0, 0, 0, 0, 1.0])

    def __init__(self, mirror, seed: int = 0):
        self.done = True

    def next_input(self):
        return self.HEAD, {"left": (None, False), "right": (None, False)}
