"""The simulated G1 walks where the person walks: GR00T's Walk policy through its velocity command, never a teleport. Simulation only.

The world is still in VR, so the person's walk carries straight over: a metre forward in the room is a metre further on for the robot's
feet, which stay ahead of them. The target is the neck's displacement since they started, not the eyes': turning or nodding swings the
eyes about the neck. A person leaning to reach, or bending over a bed, is not walking: under START_M nothing happens, and the target
stays put while their head is low.

Only the person moving starts a walk: not the robot being somewhere else, which it is all the time, settled 13 cm behind where it was
placed, or shoved by the furniture its hands are in (hold_at sees to that). So standing still stays on the Balance policy (G1 picks it by
the command being zero), and a sway of the head does nothing.

The robot keeps out of what it would walk into (Clearance), which also keeps it off the stairs: the policy was trained on flat ground.
The person isn't stopped, of course: they can walk past where it stopped, and through it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

# Measured on the plain floor, base velocity for a command: forward 0.1-0.8 m/s within 3 cm/s, back about 0.9 of it, sideways 0.75,
# turning 0.6, and not at all under about 0.3 rad/s.
START_M, STOP_M = 0.15, 0.05
START_RAD, STOP_RAD = np.radians(25), np.radians(6)
GAIN = 2.0                  # 1/s
LAG_S = 0.4                 # the policy's response to a command: steer on where it'll be by then, or it arrives at 0.4 m/s and steps 13 cm past
STOP_SPEED = 0.2            # m/s
FORWARD_MAX, BACK_MAX = 0.8, 0.4        # m/s, a command
SIDE_MAX = 0.3              # the policy's own limit
SIDE_GAIN = 1 / 0.75
SPEED_MIN = 0.12            # m/s: slower and the last few centimetres take forever
TURN_GAIN, TURN_MAX = 1.5, 1.0
TURN_MIN = 0.5              # the least that turns it, standing
ACCEL, TURN_ACCEL = 2.5, 3.0            # per second, on the command
LOW_M = 0.12                # the head this far below standing: bending or crouching, not walking
JUMP_M = 0.8                # further than that between two poses: tracking was reset, not a step
ROBOT_R = 0.3               # m from the pelvis to what it shouldn't touch: a stride ahead of it the toes reach this
SWAY_M = 0.06               # its gait sways this much, and that mustn't count as walking into the bed it starts beside
TRIP_M = 0.25               # further still from a step, which catches its toes: they clipped the bottom stair and it fell up them
STUCK_S = 1.5               # s of being told to go without moving
AGAIN_S = 5.0               # falling again this soon: not the same place a third time

CELL = 0.02                 # m
HEIGHTS = (0.03, 1.45)      # what's above the floor and below the top of its head


def wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


class Clearance:
    """How far each spot on the floor is from anything fixed the robot could walk into, from the model's own colliders."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData):
        boxes = []
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        for g in range(m.ngeom):
            if m.body_weldid[m.geom_bodyid[g]] != 0 or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            world = d.geom_xpos[g] + (corners * h + c) @ d.geom_xmat[g].reshape(3, 3).T
            lo, hi = world.min(axis=0), world.max(axis=0)
            if hi[2] > HEIGHTS[0] and lo[2] < HEIGHTS[1]:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                step = name == "landing" or (name.startswith("stair_") and name[6:].isdigit())
                margin = np.array([TRIP_M, TRIP_M, 0]) if step else 0.0
                boxes.append((lo - margin, hi + margin))
        self.grid = None
        if not boxes:       # a bare floor
            return
        from scipy.ndimage import distance_transform_edt
        self.lo = np.min([b[0][:2] for b in boxes], axis=0) - 1.0
        size = np.ceil((np.max([b[1][:2] for b in boxes], axis=0) + 1.0 - self.lo) / CELL).astype(int)
        free = np.ones(size, bool)
        for lo, hi in boxes:
            i0, j0 = np.maximum(((lo[:2] - self.lo) / CELL).astype(int), 0)
            i1, j1 = np.ceil((hi[:2] - self.lo) / CELL).astype(int)
            free[i0:i1, j0:j1] = False
        self.grid = distance_transform_edt(free) * CELL

    def at(self, p: np.ndarray) -> float:
        if self.grid is None:
            return np.inf
        i, j = ((p - self.lo) / CELL).astype(int)
        if not (0 <= i < self.grid.shape[0] and 0 <= j < self.grid.shape[1]):
            return 0.0
        return float(self.grid[i, j])

    def _along(self, a: np.ndarray, b: np.ndarray, keep: float) -> np.ndarray:
        """The furthest point on the way from a to b that's at least keep from everything; closer than that, it may only move away."""
        n = int(np.linalg.norm(b - a) / CELL) + 1
        last, clear = a, self.at(a)
        for i in range(1, n + 1):
            p = a + (b - a) * i / n
            here = self.at(p)
            if here < keep and here <= clear:
                return last
            last, clear = p, here
        return b

    def reach(self, a: np.ndarray, b: np.ndarray, keep: float) -> np.ndarray:
        """Where the robot should head for at a, wanting b: as far as it can go, sliding along what stops it."""
        if self.grid is None:
            return b
        options = [self._along(a, b, keep), self._along(a, np.array([b[0], a[1]]), keep), self._along(a, np.array([a[0], b[1]]), keep)]
        return min(options, key=lambda p: float(np.linalg.norm(b - p)))

    def keep(self, start: np.ndarray) -> float:
        """How clear to stay for someone starting here: ROBOT_R, or the station's own clearance, a station being within reach of the bed.
        Fixed for the walk: taken from where the robot is now, every sway of its gait would let it creep closer, and once a stumble had it
        over the bottom step it could go up the stairs (it did)."""
        return max(CELL, min(ROBOT_R, self.at(start) - SWAY_M))


@dataclass
class Walker:
    clear: Clearance
    origin: np.ndarray | None = None      # the neck when they started, in the robot's axes
    start: np.ndarray | None = None       # where the robot stood then, world
    keep: float = 0.0                     # how clear it stays of everything (Clearance.keep)
    last: np.ndarray | None = None
    wanted: np.ndarray | None = None      # where they'd have the robot, world
    rest: np.ndarray | None = None        # what they wanted when it last stopped: only a change from this starts a walk
    rest_yaw: float | None = None
    goal: np.ndarray | None = None        # as far as that as it can go
    wanted_yaw: float | None = None
    walking: bool = False
    held: bool = False                    # it stopped short of where they wanted it
    reading: bool = False                 # they're looking at a menu: turning their head to it isn't turning round
    anchor: tuple | None = None           # where hold_at keeps it while it stands
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(3))
    last_fall: float = -1e9
    chased: tuple | None = None           # where it was when it last got anywhere
    stuck: float = 0.0

    def forget(self):
        """Someone new, or another station: from here, as they stand now."""
        self.origin = self.start = self.last = self.wanted = self.rest = self.rest_yaw = self.goal = self.wanted_yaw = self.anchor = None
        self.walking = self.held = False
        self.cmd = np.zeros(3)
        self.last_fall = -1e9
        self.chased = None

    def stood_up(self, home: tuple, now: float) -> tuple:
        """After a fall: where to stand it up. Where it was going, in front of the person, or home if that's where it just fell."""
        self.walking = False
        self.cmd = np.zeros(3)
        if self.goal is None:       # someone new, or just placed
            return tuple(home)
        again = now - self.last_fall < AGAIN_S
        self.last_fall = now
        if again:
            self.forget()
            self.last_fall = now
            return tuple(home)
        self.rest = self.anchor = None
        return (float(self.goal[0]), float(self.goal[1]), float(self.wanted_yaw))

    def _rest(self, at: np.ndarray, yaw: float, person_yaw: float) -> np.ndarray:
        self.walking = False
        self.anchor = (float(at[0]), float(at[1]), float(yaw))
        self.rest, self.rest_yaw = self.wanted.copy(), person_yaw
        self.held = float(np.linalg.norm(self.wanted - at)) > START_M
        self.cmd = np.zeros(3)
        return self.cmd

    def _no_nearer(self, at: np.ndarray, yaw: float, dt: float) -> bool:
        """Told to go and going nowhere, whatever the person's doing: a hand caught on a counter holds it there, tilting. So it gives up, and
        lets go of the target until the person has moved on again."""
        if self.chased is None or np.linalg.norm(at - self.chased[:2]) > 0.04 or abs(wrap(yaw - self.chased[2])) > 0.08:
            self.chased, self.stuck = (*at, yaw), 0.0
        else:
            self.stuck += dt
        return self.stuck > STUCK_S

    def update(self, neck: np.ndarray, low: bool, person_yaw: float, heading: float, home: tuple, base: np.ndarray, velocity: np.ndarray, yaw: float,
               dt: float) -> np.ndarray:
        """neck: the person's, in the XR space's own axes (retarget.AR2R), which is how the page draws the world whatever way the person faces at
        the start: don't turn it by their first heading. A picture placed by that heading (RobotPicture) would need it, so --app doesn't walk. person_yaw: how far they've turned since then, slowly followed
        so a glance doesn't count: that starts a turn. heading: the same now: that's where it ends, or it stops short of a slow number
        still on its way. velocity: the base's, world. Returns (vx, vy, wz)."""
        at = np.array(base[:2], float)
        if self.origin is None:
            self.origin, self.start, self.keep = neck[:2].copy(), at.copy(), self.clear.keep(at)
        if self.anchor is None:     # where it stands, not where it was placed: 13 cm from there, a constant tug has it stepping on the spot
            self.anchor = (float(at[0]), float(at[1]), float(yaw))
        if self.last is not None and np.linalg.norm(neck[:2] - self.last) > JUMP_M:
            self.origin = self.origin + (neck[:2] - self.last)
        self.last = neck[:2].copy()
        if not low or self.wanted is None:
            c, s = np.cos(home[2]), np.sin(home[2])
            d = neck[:2] - self.origin
            self.wanted = self.start + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        self.wanted_yaw = wrap(home[2] + heading)
        if self.rest is None:
            self.rest, self.rest_yaw = self.wanted.copy(), person_yaw
        # over a step, or inside something, after a stumble: not on from there, back where it came from
        self.goal = self.clear.reach(at, self.wanted, self.keep) if self.clear.at(at) >= CELL else self.start.copy()
        e = self.goal - at
        dist = float(np.linalg.norm(e))
        turn = wrap(self.wanted_yaw - yaw)
        if self.walking:
            slow = np.linalg.norm(velocity[:2]) < STOP_SPEED
            if (dist < STOP_M and abs(turn) < STOP_RAD and slow) or self._no_nearer(at, yaw, dt):
                return self._rest(at, yaw, person_yaw)
        elif (np.linalg.norm(self.wanted - self.rest) > START_M or (abs(wrap(person_yaw - self.rest_yaw)) > START_RAD and abs(turn) > START_RAD and not self.reading)
              or (self.held and dist > START_M)):     # it stopped short of where they wanted, and the way is clear now
            self.walking = True
            self.held = False
            self.chased = None
        if not self.walking:
            return self.cmd
        want = self._command(e - LAG_S * velocity[:2], dist, turn, yaw)
        step = np.array([ACCEL, ACCEL, TURN_ACCEL]) * dt
        self.cmd = self.cmd + np.clip(want - self.cmd, -step, step)
        return self.cmd

    @staticmethod
    def _command(e: np.ndarray, dist: float, turn: float, yaw: float) -> np.ndarray:
        c, s = np.cos(yaw), np.sin(yaw)
        v = GAIN * np.array([c * e[0] + s * e[1], -s * e[0] + c * e[1]])
        speed = float(np.linalg.norm(v))
        if dist >= STOP_M and 0 < speed < SPEED_MIN and float(np.linalg.norm(e)) >= STOP_M:     # not while it's still coasting there
            v *= SPEED_MIN / speed
        v[1] *= SIDE_GAIN
        over = max(1.0, v[0] / FORWARD_MAX, -v[0] / BACK_MAX, abs(v[1]) / SIDE_MAX)     # slower, the same way
        v /= over
        w = TURN_GAIN * turn
        if dist < STOP_M and abs(turn) >= STOP_RAD:     # turning on the spot
            w = np.sign(turn) * max(TURN_MIN, abs(w))
        return np.array([v[0], v[1], float(np.clip(w, -TURN_MAX, TURN_MAX))])
