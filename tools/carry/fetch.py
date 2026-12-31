"""The whole trip in the simulator: to the fridge shelf, hook the can by its loop, lift, back out, to the couch, hold it out.

    python fetch.py --net PACK_FOLDER [--trips 40] [--video FILE]

The robot has no fingers, so it wears a straight peg with a small knob on its right fist, and the can wears a stiff loop that faces the
room. Where the loop is comes from a pretend camera: 5 looks a second, 0.2 s old, shaky and off by a constant error per trip.

Small commands do nothing (under about 0.3 m/s it stands still, like the real robot) and it can't step sideways. What works, measured with
this network: 0.4 m/s for 0.8 s = 17 cm forward, back 14 cm, a turn of 0.3 rad/s for 0.4 s = 5 degrees. So it walks up while steering, stops,
looks, corrects with single steps and turns, and starts reaching once the arm can get there.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from carry import *

SHELF, LOOP, PEG = .85, dict(w=.14, h=.09, r=.003), dict(l=.10, r=.005, knob=.009)
SLEEVE = .075                                                                 # the can stands in a square sleeve (a cut milk carton); a bare round can spins when nudged and the loop turns away
FRIDGE_X, COUCH = 1.35, np.array([-1.2, 1.3])                                 # front edge of the shelf; where the person sits
HANG = np.array([.2, -.2, 0.0, .9]); TUCK = np.array([[1.0, -.25, 0.0, .5], [.75, -.25, 0.0, -.75]]); CARRY = np.array([0.1, -.2, 0.0, -.75]); OUT = np.array([-1.0, -.1, 0.0, .3])      # both keep the peg about 40 degrees up, so the loop stays on


@lru_cache(None)
def room(friction=1.0, mass=1.0, handle=True, soft_floor=False, load=.55):
    def add(spec):
        tip = fist(build()); a = tip / np.linalg.norm(tip); e = spec.body("right_elbow_link"); CY, CA, SP, BO = (getattr(mujoco.mjtGeom, "mjGEOM_" + n) for n in ("CYLINDER", "CAPSULE", "SPHERE", "BOX"))
        e.add_geom(name="peg", type=CA, fromto=[*(tip - .01 * a), *(tip + PEG["l"] * a)], size=[PEG["r"], 0, 0], mass=.03, rgba=[1, .45, .1, 1]); e.add_geom(name="knob", type=SP, pos=tip + PEG["l"] * a, size=[PEG["knob"], 0, 0], mass=.01, rgba=[1, .45, .1, 1])
        w = spec.worldbody
        for n, z in (("shelf", SHELF), ("shelf_low", SHELF - .35), ("shelf_top", SHELF + .40)): w.add_geom(name=n, type=BO, pos=[FRIDGE_X + .2, 0, z - .01], size=[.2, .28, .01], rgba=[.8, .85, .9, .6])
        for n, y in (("side_l", .3), ("side_r", -.3)): w.add_geom(name=n, type=BO, pos=[FRIDGE_X + .22, y, .75], size=[.25, .02, .75], rgba=[.95, .95, .95, .18])
        w.add_geom(name="couch", type=BO, pos=[COUCH[0] - .75, COUCH[1], .2], size=[.35, .6, .2], rgba=[.3, .4, .6, 1], contype=0, conaffinity=0)
        c = w.add_body(name="can", pos=[FRIDGE_X + .06, 0, SHELF + CAN["h"] / 2 + .001]); c.add_freejoint(name="can_free"); t = CAN["h"] / 2; W, H, R = LOOP["w"] / 2, LOOP["h"], LOOP["r"]
        c.add_geom(name="can", type=BO, size=[SLEEVE / 2, SLEEVE / 2, t], mass=load, rgba=[.85, .65, .1, 1]) if SLEEVE else c.add_geom(name="can", type=CY, size=[CAN["r"], t, 0], mass=load, rgba=[.85, .65, .1, 1])
        for n, p in (("lo", [0, -W, t + R, 0, W, t + R]), ("l", [0, W, t + R, 0, W, t + H]), ("r", [0, -W, t + R, 0, -W, t + H]), ("top", [0, -W, t + H, 0, W, t + H])): c.add_geom(name="loop_" + n, type=CA, fromto=p, size=[R, 0, 0], mass=.005, rgba=[.1, .1, .1, 1])
    m = hold_still(build(friction, mass, handle, soft_floor, extra=add)); real = sim.build; sim.build = lambda *a, **k: m
    try: return sim._model.__wrapped__(friction, mass, handle, soft_floor, 1.0)
    finally: sim.build = real


class Fetcher(Walker):
    def __init__(self, net, cfg, seed=0, blind=.01, **w):
        import carry; real = carry.world; carry.world = lambda load, *a: room(*a)
        try: super().__init__(net, cfg, seed=seed, **w)
        finally: carry.world = real
        self.can = self.m.body("can").id; self.el = self.m.body("right_elbow_link").id; self.off = self.rng.normal(0, blind, 3); self.seen = []; self.shadow = mujoco.MjData(self.m); self.hold(CARRY); self.arm[1] = CARRY
        t = fist(self.m); self.tipl = t + (PEG["l"] - .02) * t / np.linalg.norm(t); self.axis = t / np.linalg.norm(t); self.rq = self.ids["qa"][self.arms[1]]; self.rv = self.ids["va"][self.arms[1]]
        lo, hi = self.ids["lim"]; self.lo, self.hi = lo[self.arms[1]] + .05, hi[self.arms[1]] - .05

    def loop(self): return self.d.xpos[self.can] + self.d.xmat[self.can].reshape(3, 3) @ [0, 0, CAN["h"] / 2 + LOOP["h"] / 2]
    def step(self, *v):
        film, self.frames = self.frames, None; super().step(*v); self.frames = film
        if film is not None and self.now % 2 == 0: self.shoot()
        if self.now % 10 == 0:                                                # the camera runs all the time: 5 pictures a second
            c, s = np.cos(self.yaw), np.sin(self.yaw); w = self.loop() - self.d.qpos[:3]; self.seen.append((self.now, np.array([c * w[0] + s * w[1], -s * w[0] + c * w[1], w[2]]) + self.off + self.rng.normal(0, .004, 3)))
    def shoot(self):
        """25 pictures a second from the side the arm is on, following the robot loosely."""
        if not hasattr(self, "ren2"):
            self.m.vis.global_.offwidth, self.m.vis.global_.offheight = 960, 540; self.ren2 = mujoco.Renderer(self.m, 540, 960); self.cam2 = mujoco.MjvCamera(); self.cam2.distance, self.cam2.elevation, self.cam2.azimuth = 2.6, -14, 62; self.at = self.d.qpos[:2].copy()
        self.at += .03 * (self.d.qpos[:2] - self.at); self.cam2.lookat[:] = [self.at[0] + .25, self.at[1], .72]; self.ren2.update_scene(self.d, self.cam2); self.frames.append(self.ren2.render())
    def look(self):
        """Where the loop is according to the newest picture that is at least 0.2 s old, relative to the body."""
        return next((p for t, p in reversed(self.seen) if t <= self.now - 10), self.seen[0][1])

    def reach(self, target, up):
        """Arm angles that put the peg's end at `target` (body heading frame) with the peg pointing `up` rad above level."""
        d, m = self.shadow, self.m; d.qpos[:] = self.d.qpos; d.qpos[:3] = 0; c, s = np.cos(self.yaw), np.sin(self.yaw); T = np.array([c * target[0] - s * target[1], s * target[0] + c * target[1], target[2]]); q = self.goal[1].copy(); jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(60):
            d.qpos[self.rq] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); R = d.xmat[self.el].reshape(3, 3); p = d.xpos[self.el] + R @ self.tipl; a = R @ self.axis
            mujoco.mj_jac(m, d, jp, jr, p, self.el); e = np.append(T - p, .15 * (np.sin(up) - a[2])); K = np.vstack([jp[:, self.rv], .15 * np.cross(jr[:, self.rv].T, a).T[2]])
            q = np.clip(q + np.clip(K.T @ np.linalg.solve(K @ K.T + 1e-4 * np.eye(4), e), -.1, .1), self.lo, self.hi)
            if np.linalg.norm(e) < .002: break
        return q, float(np.linalg.norm(e[:3]))

    def through(self):
        """Is the peg really inside the loop? Measured in the can's own frame, for the report only; the robot doesn't get to know."""
        E = self.d.xmat[self.el].reshape(3, 3); C = self.d.xmat[self.can].reshape(3, 3); a, b = (C.T @ (self.d.xpos[self.el] + E @ (self.tipl + k * self.axis) - self.d.xpos[self.can]) for k in (-.08, .02))
        if a[0] * b[0] > 0: return False
        w = a + (b - a) * a[0] / (a[0] - b[0]); return abs(w[1]) < LOOP["w"] / 2 and CAN["h"] / 2 < w[2] < CAN["h"] / 2 + LOOP["h"]
    def held(self): p = self.d.xpos[self.el] + self.d.xmat[self.el].reshape(3, 3) @ self.tipl; return np.linalg.norm(self.loop() - p) < .20 and self.d.xpos[self.can][2] > .35


SEARCH = [(0, 0), (.03, 0), (-.03, 0), (0, .03), (0, -.03)]
DEPTH = .03                                                                   # how far the peg goes past the loop; deeper and the fist tips the can over
LIFT = .11                                                                    # enough to clear the shelf it stands on; more and the knob catches under the shelf above
AHEAD, RIGHT, BACK, COAST = .40, .15, .25, .37                                                      # where the loop should end up: ahead, and to the right in front of the shoulder


def fetch(folder, seed=0, frames=None, world_name="normal", blind=.01, still=False):
    """The whole trip, or with `still` only the first real test: already standing at the shelf, hook the can, lift it, hold it for 3 s."""
    r = Fetcher(*load_net(folder), seed=seed, blind=blind, **WORLDS[world_name]); r.frames = frames; rng = np.random.default_rng(100 + seed); log = []
    y, a = rng.uniform(-.25, .25), rng.uniform(-.25, .25)
    if still: y, a = RIGHT + rng.uniform(-.06, .06), rng.uniform(-.1, .1); r.d.qpos[0] = FRIDGE_X + .06 - AHEAD + rng.uniform(-.04, .02); r.hold(HANG); r.arm[1] = HANG
    r.d.qpos[1] = y; r.d.qpos[3:7] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]; mujoco.mj_forward(r.m, r.d); r.hist = [r.frame()] * 10; T = [0]
    def go(n, *v):
        for _ in range(n):
            r.step(*v); T[0] += 1
            if r.height < .5: raise RuntimeError("fell")
    def note(s): log.append((round(T[0] / FPS, 1), s))
    def walk(aim, stop, limit=25.0):
        """Walks up to a point (body frame) while steering; ends about `stop` m short of it. Pushes harder when the feet don't start."""
        t = still = 0; last = None
        while t < limit * FPS:
            x, y = aim(); b = np.arctan2(y, x); still = 0 if last is None or abs(last - x) > .012 else still + 1; last = x
            if x - stop < .08: go(60); return True
            if abs(b) > .45 and x - stop > .25: turn(b); t += 60; still = 0; continue
            go(10, .8 if still > 4 else .5, 0, np.clip(2 * b, -.5, .5)); t += 10
        return False
    def turn(rad):
        """Turns until the heading says so (the robot's own IMU), then lets it settle."""
        y0, w = r.yaw, np.sign(rad)
        for _ in range(60):
            left = abs(rad) - w * ((r.yaw - y0 + np.pi) % (2 * np.pi) - np.pi)
            if left < .05: break
            go(4, 0, 0, w * (.8 if left > .5 else .4))
        go(50)
    def back(m):
        """Backs away by its own odometry: `m` metres, pushing harder while the feet don't start. False if it's still standing there."""
        p0 = r.d.qpos[:2].copy(); gone = lambda: np.linalg.norm(r.d.qpos[:2] - p0)
        for n in range(120):
            go(5, -.6 if gone() > .08 else -min(1.2, .6 + .02 * n), 0, .4 * np.sign(np.sin(n)) if n > 30 and gone() < .08 else 0)
            if gone() > m - .06: break
        go(50); return gone() > .6 * m
    def again(): go(50) if still else back(.55)                                             # standing at a table it only pulls the arm back; otherwise it walks in again
    try:
        go(50); done = False; k = 0; see = lambda: np.median([(go(2), r.look())[1] for _ in range(20)], 0)
        def side(): v = r.look(); return v[0], v[1] + RIGHT
        def ready(p): r.hold(r.reach(np.array([BACK, np.clip(p[1], -.28, .02), p[2]]), .15)[0])      # arm up, peg level with the loop, still well short of it
        def come_in():
            """One steady walk, arm already up, that stops by coasting. Raising the arm later makes the body shuffle; tiny steps don't work."""
            p = see(); ready(p); go(100); t = 0; b = np.arctan2(p[1] + RIGHT, max(p[0] - AHEAD, .3))
            if abs(b) > .2: turn(b)
            while t < 15 * FPS:
                p = r.look(); x = p[0] - AHEAD - COAST
                if x < 0: go(90); return True
                go(5, .5, 0, np.clip(1.5 * np.arctan2(p[1] + RIGHT, max(x, .15) + .25), -.6, .6)); t += 5
            return False
        def pull():
            q = r.reach(np.array([BACK, p[1], p[2] - .005]), .15)[0]; a = r.goal[1].copy()
            for i in range(20): r.hold(a + (q - a) * (i + 1) / 20); go(4)
            go(40)
        for tries in range(6 if still else 8):
            if still and tries: ready(see()); go(60)
            elif still: r.hold(TUCK[0]); go(110); r.hold(TUCK[1]); go(110); ready(see()); go(120)     # elbow back, forearm up, and only then forward: straight up would hit the shelf from below
            elif not come_in(): note("could not get to the shelf"); break
            p = see(); ex, ey = p[0] - AHEAD, p[1] + RIGHT
            if not (-.08 < ex < .04 and -.12 < ey < .16): note("stopped %.0f cm off, %.0f to the side" % (100 * ex, 100 * ey)); again(); continue
            q = p
            aim = np.array([0, *SEARCH[k % len(SEARCH)]]); k += 1; p = q; note("in reach"); lost = False         # missed before? then the eyes are a bit off: aim beside it
            for i in range(20): p = .7 * p + .3 * r.look(); ready(p + aim); go(5)
            start = p.copy(); n = 30
            for i in range(n):
                # only the last bit forward, watching the loop all the way
                p = .7 * p + .3 * r.look(); x = BACK + (p[0] + DEPTH - BACK) * (i + 1) / n; q, miss = r.reach(np.array([x, p[1], p[2] - .005]) + aim, .15)
                if miss > .015 or np.linalg.norm(p - start) > .09: lost = True; break
                r.hold(q); go(5)
            if lost: note("loop moved, pulling back"); pull(); again(); continue
            go(15); note("peg through the loop" if r.through() else "peg beside the loop"); p = see()
            for i in range(14): r.hold(r.reach(np.array([p[0] + DEPTH - .010 * max(0, i - 3), p[1], p[2] + LIFT * (i + 1) / 14]) + aim, .15 + .025 * (i + 1))[0]); go(6)
            go(30)
            if r.d.xpos[r.can][2] > SHELF + CAN["h"] / 2 + .03 and r.held(): done = True; note("lifted"); break
            note("missed"); pull(); again()
            if r.held(): done = True; note("it came along after all"); break               # the can follows the hand: it hangs on the peg
            if k >= 5 or r.d.xpos[r.can][2] < SHELF: break
        if not done: note("can fell off the shelf" if r.d.xpos[r.can][2] < SHELF else "no luck with the loop" if k else "never got in reach"); return dict(ok=False, why=log[-1][1], log=log, tries=k)
        if still: go(150); ok = r.held(); note("held for 3 s" if ok else "dropped"); return dict(ok=ok, why=log[-1][1], log=log, tries=k, time=T[0] / FPS)
        if not back(.5) and not back(.5): note("could not back away with the can"); return dict(ok=False, why=log[-1][1], log=log, tries=k)
        r.hold(CARRY); go(60)
        if not r.held(): note("dropped while backing out"); return dict(ok=False, why=log[-1][1], log=log, tries=k)
        def home(): v = COUCH - r.d.qpos[:2]; c, z = np.cos(r.yaw), np.sin(r.yaw); return c * v[0] + z * v[1], -z * v[0] + c * v[1]
        if not walk(home, 0.0, 40): note("did not reach the couch"); return dict(ok=False, why=log[-1][1], log=log, tries=k)
        for _ in range(12):
            h = (np.pi - r.yaw + np.pi) % (2 * np.pi) - np.pi
            if abs(h) < .15: break
            turn(h)
        note("at the couch"); r.hold(OUT); go(150); ok = r.held(); note("beer held out" if ok else "dropped on the way"); return dict(ok=ok, why=log[-1][1], log=log, tries=k, time=T[0] / FPS)
    except RuntimeError as e: note(str(e)); return dict(ok=False, why="fell", log=log, tries=0)


def one(a): return a, fetch(a[0], seed=a[1], world_name=a[2], blind=a[3], still=len(a) > 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--net", required=True); p.add_argument("--trips", type=int, default=22); p.add_argument("--blind", type=float, default=.01); p.add_argument("--video"); p.add_argument("--seed", type=int, default=0); p.add_argument("--normal", action="store_true"); p.add_argument("--still", action="store_true", help="only hook and lift, already standing at the shelf"); p.add_argument("--workers", type=int, default=7); a = p.parse_args()
    if a.video: f = []; r = fetch(a.net, seed=a.seed, frames=f, blind=a.blind, still=a.still); print(r); video(a.video, f, 25); raise SystemExit
    W = ["normal"] if a.normal else list(WORLDS)
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(one, [(a.net, a.seed + s, W[s % len(W)], a.blind, *([1] if a.still else [])) for s in range(a.trips)]))
    import collections; ok = [r for _, r in R if r["ok"]]; print("%d/%d beers delivered, in %s s, first try on the loop: %d" % (len(ok), len(R), "%.0f-%.0f" % (min(r["time"] for r in ok), max(r["time"] for r in ok)) if ok else "-", sum(r["tries"] == 1 for r in ok))); print(collections.Counter(r["why"] for _, r in R).most_common())
    for x, r in R:
        if not r["ok"]: print("  ", x[1], x[2], r["log"][-4:])
