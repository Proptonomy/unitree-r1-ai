"""The simulated G1 walking with the person, through Session as the page drives it, no sockets. With the simulator's Python:

    sim/household/.venv/bin/python avp/tests/test_walk.py [--all]

A person's head (with the bob and sway of walking) and two moving hands, in each station and on the bare floor. Prints a line per walk:
how far the robot's base is from where the person's walk puts it and from where it's allowed to go, falls, tilt, tick time.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "avp/mac"), str(ROOT / "avp/tests"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import numpy as np  # noqa: E402
import test_xr_server as T  # noqa: E402
import walk as W  # noqa: E402
import xr_server as X  # noqa: E402

EYE = 1.65
DT = 0.02
HANDS_UP = float(os.environ.get("HANDS_UP", "0.2"))     # 0 is at counter height, and has them on it at the kitchen station


class Person:
    """x right, y up, -z forward: WebXR's axes, as the page sends them. Eyes 9 cm ahead of the neck they turn about."""

    def __init__(self, session):
        self.s = session
        self.x, self.z, self.yaw = 0.0, 0.0, 0.0
        self.eye = EYE
        self.t = 0.0
        self.closed = False
        self.reach = 0.0
        self.hands_up = 0.0     # above where they start, which at a station is on the counter
        self.pitch = 0.0        # looking down, radians

    def message(self, moving: bool) -> dict:
        t = self.t
        bob = 0.02 * np.sin(2 * np.pi * 2 * t) if moving else 0.0
        sway = 0.025 * np.sin(2 * np.pi * t) if moving else 0.012 * np.sin(2 * np.pi * 0.31 * t)
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        right, ahead = np.array([c, 0, -s]), np.array([-s, 0, -c])
        neck = np.array([self.x, self.eye - 0.08, self.z]) + sway * right
        # R = yaw about y, then pitch about the head's x: the eyes swing about the neck, as they do
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        up_head = cp * np.array([0, 1.0, 0]) + sp * ahead * -1 * -1
        ahead_head = cp * ahead - sp * np.array([0, 1.0, 0])
        eye = neck + np.array([0, bob, 0]) + 0.08 * up_head + 0.09 * ahead_head
        cy2, sy2, cp2, sp2 = np.cos(self.yaw / 2), np.sin(self.yaw / 2), np.cos(-self.pitch / 2), np.sin(-self.pitch / 2)
        quat = [cy2 * sp2, sy2 * cp2, -sy2 * sp2, cy2 * cp2]    # yaw * pitch, xyzw
        m = {"head": [*np.round(eye, 4).tolist(), *np.round(quat, 5).tolist()]}
        for side, sign in (("left", -1), ("right", 1)):     # hands moving in front of them, carried along with them
            local = np.array([sign * (0.28 + 0.06 * np.cos(t * 1.3)), 0.45 + 0.08 * np.sin(t * 1.3 + sign), -(0.32 + self.reach)])
            wrist = neck + np.array([0, -0.35 + self.hands_up, 0]) + local[0] * right + (local[1] - 0.45) * np.array([0, 1, 0]) - local[2] * ahead
            j = T.relaxed_hand(side, wrist)[0]
            rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            j[:25, :3] = wrist + (j[:25, :3] - wrist) @ rot.T
            if self.closed:
                j[4, :3] = j[9, :3]
            m[side] = j[:25].round(4).reshape(-1).tolist()
        return m

    def step(self, moving: bool = False):
        self.t += DT
        self.s.receive(self.message(moving))
        t0 = time.perf_counter()
        self.s.tick()
        return time.perf_counter() - t0


class Log:
    def __init__(self, person):
        self.p, self.s = person, person.s
        self.wall = []
        self.lag = []
        self.gap = []
        self.tilt = 0.0
        self.walk_ticks = 0
        self.ticks = 0
        self.wrist = []
        self.start_resets = self.s.resets
        self.s.mirror.max_tilt = 0.0

    def tick(self, moving=False):
        self.wall.append(self.p.step(moving))
        m = self.s.mirror
        base = m.d.qpos[m.r.root_q:m.r.root_q + 2]
        w = m.walker
        if w and w.wanted is not None:
            self.lag.append(float(np.linalg.norm(base - w.wanted)))
            self.gap.append(float(np.linalg.norm(base - w.goal)))
        self.walk_ticks += bool(np.linalg.norm(m.r.cmd) >= 0.05)
        self.ticks += 1
        if m.err:
            self.wrist.append(max(m.err[-1]["left"], m.err[-1]["right"]))

    def hold(self, seconds, moving=False):
        for _ in range(int(seconds / DT)):
            self.tick(moving)

    def go(self, dx, dz, speed=0.8):
        """In the room's axes: dx to the right, dz back."""
        n = max(1, int(np.hypot(dx, dz) / speed / DT))
        for _ in range(n):
            self.p.x += dx / n
            self.p.z += dz / n
            self.tick(True)

    def turn(self, deg, rate=60.0):
        n = max(1, int(abs(deg) / rate / DT))
        for _ in range(n):
            self.p.yaw += np.radians(deg) / n
            self.tick(False)

    def summary(self) -> dict:
        m = self.s.mirror
        w = m.walker
        base = m.d.qpos[m.r.root_q:m.r.root_q + 2]
        home = np.array(m.home[:2])
        wall = np.array(self.wall) * 1000
        return {"falls": self.s.resets - self.start_resets, "tilt": round(float(m.max_tilt), 1),
                "end_from_wanted_cm": round(100 * float(np.linalg.norm(base - w.wanted)), 1) if w else None,
                "end_from_goal_cm": round(100 * float(np.linalg.norm(base - w.goal)), 1) if w else None,
                "max_lag_cm": round(100 * max(self.lag or [0]), 1), "moved_cm": round(100 * float(np.linalg.norm(base - home)), 1),
                "yaw_err_deg": round(float(np.degrees(W.wrap(w.wanted_yaw - m.r.yaw(m.d)))), 1) if w else None,
                "walk_ticks": self.walk_ticks, "ticks": self.ticks, "tick_ms_p50": round(float(np.percentile(wall, 50)), 1),
                "tick_ms_p95": round(float(np.percentile(wall, 95)), 1), "tick_ms_max": round(float(wall.max()), 1),
                "wrist_cm_p50": round(100 * float(np.median(self.wrist)), 1) if self.wrist else None}


def fresh(s, room=None, hands_up=0.0):
    """A new person, at a station."""
    if room and room != s.station:
        s.station = s.wanted = room
        s.tick()
    s.mirror.new_person()
    p = Person(s)
    p.hands_up = hands_up
    for _ in range(int(0.5 / DT)):
        p.step()
    return p, Log(p)


SCENARIOS = {
    # the three things in front of a station are all within reach: that's what makes it a station
    "forward 1 m and back": lambda l: (l.go(0, -1), l.hold(4), l.go(0, 1), l.hold(4)),
    "back 1 m and return": lambda l: (l.go(0, 1), l.hold(4), l.go(0, -1), l.hold(4)),
    "left step 0.5 m": lambda l: (l.go(-0.5, 0), l.hold(4)),
    "right step 0.5 m": lambda l: (l.go(0.5, 0), l.hold(4)),
    "turn 45 and back": lambda l: (l.turn(45), l.hold(6), l.turn(-45), l.hold(6)),
    "turn 90, walk 0.6 m": lambda l: (l.turn(90), l.hold(5), l.go(-0.6, 0), l.hold(4)),
    "stop mid-walk": lambda l: (l.go(0, 0.4), l.hold(0.1), l.go(0.2, 0.2), l.hold(5)),
    "into the wall, 3 m": lambda l: (l.go(0, -3, 1.0), l.hold(4)),
    "backing away 3 m": lambda l: (l.go(0, 3, 1.0), l.hold(4)),
    "sideways 3 m": lambda l: (l.go(3, 0, 1.0), l.hold(4)),
}


def run_all() -> list[dict]:
    rows = []
    house = X.Session(None, in_house=True)
    floor = X.Session(None, in_house=False, walk=True)
    for where, s, rooms in (("floor", floor, [None]), ("house", house, list(house.stations))):
        for room in rooms:
            for name, script in SCENARIOS.items():
                if where == "floor" and name.startswith("into"):
                    continue
                _, log = fresh(s, room, HANDS_UP)
                script(log)
                row = {"where": room or where, "walk": name, **log.summary()}
                rows.append(row)
                print(json.dumps(row), flush=True)
    return rows


def still(room=None, seconds=30.0, hands_up=None) -> dict:
    """Standing, hands going, the head swaying: Balance throughout, feet where they were."""
    s = X.Session(None, in_house=room is not None, walk=True)
    p, log = fresh(s, room, HANDS_UP if hands_up is None else hands_up)
    m = s.mirror
    feet = [m.m.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    at = m.d.xpos[feet].copy()
    base0 = m.d.qpos[m.r.root_q:m.r.root_q + 2].copy()
    worst, lift = 0.0, 0.0
    for _ in range(int(seconds / DT)):
        log.tick(False)
        worst = max(worst, float(np.linalg.norm((m.d.xpos[feet] - at)[:, :2], axis=1).max()))
        lift = max(lift, float((m.d.xpos[feet] - at)[:, 2].max()))
    out = {"room": room or "floor", "walk_ticks": log.walk_ticks, "of": log.ticks, "drift_cm": round(100 * float(np.linalg.norm(m.d.qpos[m.r.root_q:m.r.root_q + 2] - base0)), 1),
           "foot_moved_cm": round(100 * worst, 1), "foot_lift_cm": round(100 * lift, 1), "tilt": round(float(m.max_tilt), 1), "falls": s.resets,
           "wrist_cm_p50": round(100 * float(np.median(log.wrist)), 1), "hands_up": p.hands_up,
           "tick_ms_p95": round(float(np.percentile(np.array(log.wall) * 1000, 95)), 1)}
    print(json.dumps(out), flush=True)
    return out


def random_walks(room, count=20, seconds=20.0, seed=1) -> dict:
    """A person wandering: to a random spot within the headset's 1.5 m, at a walking pace, turning, pausing, hands moving. How often does it fall?"""
    s = X.Session(None, in_house=room is not None, walk=True)
    rng = np.random.default_rng(seed)
    falls = tilts = worst = 0
    ends, lags, walked, ticks = [], [], 0, []
    for _ in range(count):
        p, log = fresh(s, room, float(rng.choice([0.0, 0.1, 0.2, 0.3])))
        p.t = float(rng.uniform(0, 100))
        while log.ticks * DT < seconds:
            r, a = 1.5 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            dx, dz = r * np.sin(a) - p.x, r * np.cos(a) - p.z
            log.go(dx, dz, float(rng.uniform(0.4, 1.0)))
            if rng.uniform() < 0.5:
                log.turn(float(rng.uniform(-70, 70)), 80.0)
            log.hold(float(rng.uniform(0.0, 3.0)))
        log.hold(4)
        out = log.summary()
        falls += out["falls"]
        tilts += out["tilt"] > 25
        worst = max(worst, out["tilt"])
        ends.append(out["end_from_goal_cm"])
        lags.append(out["max_lag_cm"])
        walked += log.walk_ticks
        ticks += log.wall
    row = {"where": room or "floor", "walks": count, "seconds_each": seconds, "falls": falls, "over_25_deg": tilts, "worst_tilt": round(float(worst), 1),
           "end_from_goal_cm_median": round(float(np.median(ends)), 1), "end_from_goal_cm_worst": round(float(max(ends)), 1),
           "tick_ms_p95": round(float(np.percentile(np.array(ticks) * 1000, 95)), 1)}
    print(json.dumps(row), flush=True)
    return row


def not_walking() -> list[dict]:
    """A person who isn't going anywhere: none of these starts a walk."""
    s = X.Session(None, in_house=True)
    rows = []
    def glance(l):
        for _ in range(2):
            l.turn(40, 150)
            l.hold(0.8)
            l.turn(-40, 150)
            l.hold(0.8)
    def nod(l):
        for _ in range(3):
            for a in np.linspace(0, 0.8, 30):
                l.p.pitch = a
                l.tick()
            for a in np.linspace(0.8, 0, 30):
                l.p.pitch = a
                l.tick()
    def bend(l):       # over a bed: the head drops and goes forward together
        for a in np.linspace(0, 1, 60):
            l.p.eye, l.p.z, l.p.pitch = EYE - 0.45 * a, -0.3 * a, 0.9 * a
            l.tick()
        l.hold(2)
        for a in np.linspace(1, 0, 60):
            l.p.eye, l.p.z, l.p.pitch = EYE - 0.45 * a, -0.3 * a, 0.9 * a
            l.tick()
        l.hold(2)
    def lean(l):       # reaching without bending the knees: forward less than a step
        for a in np.concatenate([np.linspace(0, 1, 40), np.linspace(1, 0, 40)]):
            l.p.z, l.p.eye = -0.12 * a, EYE - 0.03 * a
            l.tick()
    for name, script in (("glance 40 deg", glance), ("nod", nod), ("bend over", bend), ("lean 12 cm", lean)):
        _, log = fresh(s, "bedroom", HANDS_UP)
        script(log)
        rows.append({"not walking": name, "walk_ticks": log.walk_ticks, "of": log.ticks, "falls": log.s.resets, "tilt": round(float(log.s.mirror.max_tilt), 1)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def carrying() -> list[dict]:
    """Walking with something in the hand, the real strain of it. The sheet is held by the bed; the rest come along."""
    import test_xr_server as TX
    rows = []
    s = X.Session(None, in_house=True)
    for room, what, aim, side in (("bedroom", "sheet", None, "left"), ("bedroom", "pillow", None, "right"), ("kitchen", "sponge", None, "right")):
        if room != s.station:
            s.station = s.wanted = room
            s.tick()
        s.mirror.new_person()
        g = TX.Guest(s)
        import mujoco
        b = mujoco.mj_name2id(s.mirror.m, mujoco.mjtObj.mjOBJ_BODY, what)
        pts = s.mirror.d.xpos[b] + [0, -0.03, 0.04]
        if what == "sheet":     # away from the pillow, as in test_house
            ids = np.array([mujoco.mj_name2id(s.mirror.m, mujoco.mjtObj.mjOBJ_BODY, f"sheet_{k}") for k in range(s.mirror.m.flex_vertnum[0])])
            pillow = s.mirror.d.xpos[mujoco.mj_name2id(s.mirror.m, mujoco.mjtObj.mjOBJ_BODY, "pillow")]
            clear = ids[np.abs(s.mirror.d.xpos[ids][:, 0] - pillow[0]) > 0.55]
            pts = s.mirror.d.xpos[clear[np.argmin(np.linalg.norm(s.mirror.d.xpos[clear] - g.grasp(side), axis=1))]].copy()
        off = g.steer(side, pts, 8.0)
        g.pinch[side] = True
        g.tick(0.3)
        held = s.mirror.hands.holding[side]
        before = s.mirror.max_tilt
        s.mirror.max_tilt = 0.0
        # then the person takes their pose with them: step back a metre and return, in the Guest's own frame
        base0 = s.mirror.d.qpos[s.mirror.r.root_q:s.mirror.r.root_q + 2].copy()
        def tick(z, n=1):
            for _ in range(n):
                m = {"head": [0, g.eye, float(z), 0, 0, 0, 1]}
                for sd in g.at:
                    j = TX.relaxed_hand(sd, g.at[sd] + [0, 0, float(z)])[0]
                    if g.pinch[sd]:
                        j[4, :3] = j[9, :3]
                    m[sd] = j[:25].round(4).reshape(-1).tolist()
                s.receive(m)
                s.tick()
        for z in np.linspace(0, 1, 75):
            tick(z)
        tick(1.0, 200)
        far = float(np.linalg.norm(s.mirror.d.qpos[s.mirror.r.root_q:s.mirror.r.root_q + 2] - base0))
        for z in np.linspace(1, 0, 75):
            tick(z)
        tick(0.0, 200)
        rows.append({"carrying": what, "room": room, "held": held, "hand_off_cm": round(100 * off, 1), "backed_cm": round(100 * far, 1), "falls": s.resets, "tilt": round(float(s.mirror.max_tilt), 1),
                     "still_held": s.mirror.hands.holding[side], "tilt_before": round(float(before), 1)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def test_fall():
    """A fall mid-walk: up again in front of the person, not locked up. Again straight after: home, and the next person from there."""
    s = X.Session(None, in_house=True)
    p, log = fresh(s, "bedroom", HANDS_UP)
    log.go(0, 0.6)
    log.hold(3)
    m = s.mirror
    at = m.d.qpos[m.r.root_q:m.r.root_q + 2].copy()
    m.d.qpos[m.r.root_q + 2] = 0.3
    s.tick()
    assert s.resets == 1
    assert np.linalg.norm(m.d.qpos[m.r.root_q:m.r.root_q + 2] - at) < 0.25, "not where the person left it"
    log.hold(3)
    assert s.resets == 1 and not m.fell(), "fell again"
    m.d.qpos[m.r.root_q + 2] = 0.3
    s.tick()
    assert s.resets == 2 and np.linalg.norm(m.d.qpos[m.r.root_q:m.r.root_q + 2] - np.array(m.home[:2])) < 0.25, "a second fall goes home"
    log.hold(3)
    assert s.resets == 2 and not m.walker.walking, "it should stand there, not march after them"
    # tipped onto the bed: its pelvis stays up, and nothing else would ever stand it up again
    m.tipped = 2.0
    s.tick()
    assert s.resets == 3 and m.tipped == 0.0, "tipped over and left there"
    print("fall ok")


def test_clearance():
    s = X.Session(None, in_house=True)
    c = s.mirror.walker.clear
    st = s.stations["bedroom"]
    a = np.array([st.x, st.y])
    keep = c.keep(a)
    assert c.at(np.array([1.7, 5.5])) == 0.0, "the bed"
    assert np.linalg.norm(c.reach(a, a + [0, 2], keep) - a) < 0.05, "walked into the bed"
    assert np.allclose(c.reach(a + [0, -0.5], a, keep), a), "kept from its own station"
    assert abs(c.reach(a, a + [-0.3, 0], keep)[0] - (a[0] - 0.3)) < 0.01, "kept from walking along the bed"
    st = s.stations["stairs"]
    a = np.array([st.x, st.y - 0.11])       # where it stands after settling
    keep = c.keep(a)
    got = c.reach(a, a + [0, 2], keep)
    assert got[1] < a[1] + 0.1, f"towards the stairs: {got}"
    assert c.reach(np.array([8.95, 2.2]), np.array([8.95, 3.2]), 0.21)[1] <= 2.2, "over the bottom step, it mustn't go on up"
    assert a[1] + 0.27 < 1.99, "the toes reach the bottom step from where it stands"
    assert c.reach(a, a + [0, 2], keep)[1] + 0.27 < 1.99, "the toes reach the bottom step from where it stops"
    print("clearance ok")


def test_walk():
    """A metre out and back on the bare floor, and each station's free way: no falls, and it ends up where the person is."""
    s = X.Session(None, in_house=False, walk=True)
    p, log = fresh(s)
    log.go(0, -1)
    log.hold(4)
    out = log.summary()
    print("floor, a metre forward:", out)
    assert out["falls"] == 0 and out["end_from_wanted_cm"] < 10, out
    base = s.mirror.d.qpos[s.mirror.r.root_q] - s.mirror.walker.start[0]
    assert abs(base - 1.0) < 0.1, f"not ahead the way they walked: {base}"
    log.go(0, 1)
    log.hold(4)
    out = log.summary()
    assert out["falls"] == 0 and out["end_from_wanted_cm"] < 10, out
    # someone new: from home, not from where the last one left it
    s.mirror.new_person()
    assert np.linalg.norm(s.mirror.d.qpos[s.mirror.r.root_q:s.mirror.r.root_q + 2] - np.array(s.mirror.home[:2])) < 0.2     # settles 13 cm behind it
    assert s.mirror.walker.origin is None
    print("walk ok")


def test_started_turned():
    """Someone not facing the XR space's -z when they start: the walk is the same walk in the world the page draws (robot +x is XR -z)."""
    s = X.Session(None, in_house=False, walk=True)
    s.mirror.new_person()
    p = Person(s)
    p.hands_up, p.yaw = 0.2, np.radians(30)
    for _ in range(50):
        p.step()
    m = s.mirror
    log = Log(p)
    start = m.d.qpos[m.r.root_q:m.r.root_q + 2].copy()
    walked = np.array([-np.sin(p.yaw), -np.cos(p.yaw)])     # XR x, z
    log.go(*walked, 0.8)
    log.hold(4)
    d = m.d.qpos[m.r.root_q:m.r.root_q + 2] - start
    miss = float(np.linalg.norm(np.array([-d[1], -d[0]]) - walked))
    print(f"started turned 30 degrees: {100 * miss:.1f} cm from the person's walk")
    assert miss < 0.15 and s.resets == 0, (miss, s.resets)
    assert not X.Session(None, in_house=True, from_app=True).mirror.walker, "--app's picture is placed by heading: it doesn't walk"


def test_reading_a_menu():
    """Turning the head to the menu and keeping it there isn't turning round. A person really turning, the same way, still is."""
    s = X.Session(None, in_house=True)
    def stay_turned(menu):
        p, log = fresh(s, "bedroom", HANDS_UP)
        p.yaw = np.radians(40)
        for _ in range(int(6 / DT)):
            m = p.message(False)
            if menu:
                m["menu"] = True
            p.t += DT
            s.receive(m)
            s.tick()
            log.walk_ticks += bool(np.linalg.norm(s.mirror.r.cmd) >= 0.05)
        return log.walk_ticks
    reading, turning = stay_turned(True), stay_turned(False)
    print(f"head turned 40 degrees for 6 s: {reading} walking ticks reading the menu, {turning} otherwise")
    assert reading == 0 and turning > 20, (reading, turning)


def test_still():
    out = still(None, 15.0)
    assert out["walk_ticks"] == 0, out
    assert out["drift_cm"] < 2 and out["foot_moved_cm"] < 1.5, out


if __name__ == "__main__":
    if "--all" in sys.argv:
        run_all()
        for room in (None, "bedroom", "kitchen", "stairs"):
            still(room)
        for room in ("kitchen", "stairs"):
            still(room, hands_up=0.0)
        not_walking()
        carrying()
        for room in (None, "bedroom", "kitchen", "stairs"):
            random_walks(room)
    else:
        test_clearance()
        test_still()
        test_walk()
        test_started_turned()
        test_reading_a_menu()
        test_fall()
        for row in not_walking():
            assert row["walk_ticks"] == 0 and row["falls"] == 0, row
        print("ok")
