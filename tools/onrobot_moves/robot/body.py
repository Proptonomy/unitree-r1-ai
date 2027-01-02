"""Small moves for the standing robot that start at once: one program stays connected and takes one command per line.

    body.py                      look only: is it standing, in walking mode and still?
    body.py --go turn 45         one move, measured, then done
    body.py --live               stays awake and reads commands from standard input until that closes

    turn <degrees>     on the spot, plus = left, 5 to 180, measured with the body's own sense of direction
    stride <metres>    the same with bigger, quicker steps, for a door sill;  back <metres>  0.2 to 0.5 backwards, blind
    walk <metres>      straight ahead, 0.2 to 1.0, measured with the legs' own odometry. It can't see: look before every step
    nudge <ahead> <left> <seconds> [brake]    a short push of the stick, then let go: for the last centimetres in front of a chair or a table. ahead and left are parts of
                       full stick, -0.8 to 0.8 (below about half it only marches), 0.05 to 1 s; brake = seconds of the opposite push. Says how far it really went
    flow <x> <y> [big] walk towards a spot and keep going: every new flow line moves the spot while it walks, so it goes in curves without stopping.
                       x, y are metres in the frame of the pose lines. It ends at the spot, or by itself when no new line has come for 0.8 s
    gesture <name>     one of the robot's own arm gestures (GESTURES below)
    stop               ends a turn or a walk at once, lets go of a held gesture and drops what is waiting; a wave plays to its end (tried)
    state              one line about how the body is doing

Every move answers with one line of JSON. With --live there are also pose lines, 20 a second: {"pose": [time, x, y, direction, upright, forward tilt, tilt to
the right]}, felt through the legs since the program started. Runs ON the robot over root SSH, around the bridge and its limits: only with nobody within arm's reach
and someone in the room with the remote (hold L2 + B > 5 s = emergency stop). It never changes the mode, and one command never walks further than a metre.
When standard input closes (laptop gone, Wi-Fi gone), the stick is centred and the program ends.
"""
import collections, json, math, os, signal, struct, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feet import Feet

GESTURES = {"wave": 26, "low_wave": 25, "high_five": 18, "handshake": 27, "hug": 19, "hands_up": 15, "right_hand_up": 23, "hand_on_heart": 33,
            "blow_kiss": 11, "refuse": 22, "emphasize": 35, "arm_forward": 31}
HOLDS, HOLD_S, RELEASE = {"high_five", "handshake", "hug", "hands_up", "right_hand_up", "arm_forward", "hand_on_heart"}, 3.0, 99     # these stay until let go
STICK, EVERY, LEAN, WALKING, COAST = .3, .05, 14, 830, .14          # of full stick, s, degrees, mode number, s that a turn runs on (measured)
QUICK, HOLD, PULL = .5, 2.5, .4                                         # turn: stick until shortly before the end, stick per metre it has drifted off its spot, the most of that. Without HOLD a quarter turn ended 10 to 20 cm away, with it 5
BACK, SHORT, PACE = .6, (.6, .18), .78                                  # backwards: stick; a push of .6 s goes .18 m; every second more goes .78 m. Measured 31.12.2026: .6 s 17 to 19 cm, 1.1 s 56 (middle of 14), 1.2 s 70
STRIDE, STEER, BUMP = .8, .3, 15                                       # stick for big steps, the most it steers while walking, degrees off course that mean it hit something
SWING = 48                                                              # flow: degrees/s my body turns by itself when a side has caught on something
QUIET, FAR, ASIDE, NEAR = .8, 1.6, 40, .12                            # flow: s without a new line, m the spot may be away, degrees to the side from which it turns on the spot first, m that count as there
TRAIL, FORWARD, GLIDE = os.environ.get("BODY_TRAIL"), .5, .30                                            # stick (below half it doesn't start walking), s that a walk runs on
wrap = lambda a: (a + 180) % 360 - 180


class Taken(Exception): pass


def hand(m):
    """Somebody uses the real remote: a button, or a stick off the centre. That person steers then, and my own move ends."""
    b = bytes(bytearray(m.wireless_remote)); return b[:2] == b"\x55\x51" and bool(b[2] or b[3] or any(abs(struct.unpack("<f", b[i:i + 4])[0]) > .08 for i in (4, 8, 12, 20)))


def wrong(e): return str(e) if isinstance(e, Taken) else "error: %s" % e


def yaw(m): w, x, y, z = m.imu_state.quaternion; return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
def tip(m): w, x, y, z = m.imu_state.quaternion; return math.degrees(math.asin(max(-1, min(1, 1 - 2 * (x * x + y * y)))))      # 90 = upright
def tilt(m):                                                              # degrees forward, degrees to the right
    w, x, y, z = m.imu_state.quaternion; s = lambda v: math.degrees(math.asin(max(-1, min(1, v)))); return s(2 * (w * y - x * z)), s(2 * (w * x + y * z))
def moving(m): return max(abs(c.dq) for c in m.motor_state[:12])


def parse(line):
    """'turn 45' -> ('turn', 45.0). Says what is wrong instead of guessing."""
    w = line.strip().lower().split()
    if w in (["stop"], ["state"]): return w[0], None
    if len(w) == 2 and w[0] == "gesture" and w[1] in GESTURES: return "gesture", w[1]
    if len(w) == 2 and w[0] == "turn":
        try: d = float(w[1])
        except ValueError: d = math.nan
        if math.isfinite(d) and 5 <= abs(d) <= 180: return "turn", d
        raise ValueError("turn takes 5 to 180 degrees, plus = left")
    if len(w) == 2 and w[0] in ("walk", "stride", "back"):
        try: d = float(w[1])
        except ValueError: d = math.nan
        most = .5 if w[0] == "back" else 1.0
        if math.isfinite(d) and .2 <= d <= most: return w[0], d
        raise ValueError("%s takes 0.2 to %.1f metres" % (w[0], most))
    if len(w) in (4, 5) and w[0] == "nudge":
        try: v = [float(x) for x in w[1:]] + [0.0] * (5 - len(w))
        except ValueError: v = [math.nan] * 4
        if all(map(math.isfinite, v)) and max(abs(v[0]), abs(v[1])) <= .8 and max(abs(v[0]), abs(v[1])) > 0 and .05 <= v[2] <= 1 and 0 <= v[3] <= .6: return "nudge", tuple(v)
        raise ValueError("nudge takes ahead and left (-0.8 to 0.8), 0.05 to 1 seconds and up to 0.6 seconds of brake")
    if w and w[0] == "flow" and (len(w) == 3 or len(w) == 4 and w[3] == "big"):
        try: x, y = float(w[1]), float(w[2])
        except ValueError: x = y = math.nan
        if math.isfinite(x) and math.isfinite(y): return "flow", (x, y, len(w) == 4)
        raise ValueError("flow takes a spot: x y")
    raise ValueError("unknown command: " + line.strip()[:60])


class Body:
    """state(wait) -> newest LowState or an error, stick(turn, forward), mode() -> number, arm(action id, timeout) -> (code, text), feet() -> a fresh sense of how far the legs have carried the body."""
    def __init__(self, state, stick, mode, arm, feet=Feet, now=time.time, sleep=time.sleep):
        self.state, self.stick, self.mode, self.arm, self.feet, self.now, self.sleep, self.halt = state, stick, mode, arm, feet, now, sleep, threading.Event()
        self.spot, self.pose = None, None                               # flow: (x, y, big, when it came); pose(): newest (time, x, y, direction, upright, tilt forward, tilt right)

    def look(self):
        m = self.state(1.0); t, f = tip(m), self.mode()
        bad = [w for ok, w in ((t > 78, "not upright (%.0f deg)" % t), (f == WALKING, "mode %s, not %d" % (f, WALKING)), (moving(m) < .8, "legs moving")) if not ok]
        return m, dict(upright=round(t), mode=f, legs=round(moving(m), 2), hottest=max(int(max(c.temperature)) for c in m.motor_state[:29]), ready=not bad, why=", ".join(bad))

    def centre(self):
        for _ in range(12): self.stick(0.0, 0.0); self.sleep(.04)

    def turn(self, want):
        m, s = self.look()
        if not s["ready"]: return dict(done=False, why=s["why"])
        t0, last, turned, lean0, worst, sent, why, feet, x, y0 = self.now(), yaw(m), 0.0, tip(m), 0.0, 0.0, "arrived", self.feet(), 0.0, 0.0; way = math.copysign(1, want)
        pull = lambda v: max(-PULL, min(PULL, HOLD * v))
        try:
            while True:
                m = self.state(.1); now = self.now(); y = yaw(m); turned += wrap(y - last); last = y; worst = max(worst, abs(tip(m) - lean0)); rate = math.degrees(m.imu_state.gyroscope[2])
                x, y0 = feet.feel([c.q for c in m.motor_state[:12]], m.imu_state.quaternion); left = (want - turned) * way
                if self.halt.is_set(): why = "stopped"; break
                if worst > LEAN: why = "leaning too much"; break
                if left - rate * way * COAST <= 0: break
                if now - t0 > 9: why = "took too long"; break
                if now - t0 > 2.5 and abs(turned) < 4: why = "not turning"; break
                if now - sent > EVERY:                                                                                       # right stick to the left = turn left; the other stick keeps it on its spot
                    sent = now; a = math.radians(y); self.stick(-way * (QUICK if left > 20 + abs(rate) * .5 else STICK), pull(-x * math.cos(a) - y0 * math.sin(a)), pull(x * math.sin(a) - y0 * math.cos(a)))
                self.sleep(.01)
        except Exception as e: why = wrong(e)
        finally: self.centre()
        self.sleep(.6)
        try: turned += wrap(yaw(self.state(.5)) - last)
        except Exception: pass
        return dict(done=why == "arrived", why=why, turned=round(turned), leaned=round(worst), seconds=round(self.now() - t0, 1))

    def nudge(self, how):
        """ahead and left: parts of full stick, for `s` seconds, then the opposite for `brake` seconds, then nothing. Measured until the legs stand still again."""
        ahead, left, s, brake = how; m, st = self.look()
        if not st["ready"]: return dict(done=False, why=st["why"])
        t0 = self.now(); lean0, yaw0, worst, sent, why, feet, x, y, still = tip(m), yaw(m), 0.0, 0.0, "arrived", self.feet(), 0.0, 0.0, None
        try:
            while True:
                m = self.state(.1); now = self.now(); t = now - t0; x, y = feet.feel([c.q for c in m.motor_state[:12]], m.imu_state.quaternion); worst = max(worst, abs(tip(m) - lean0))
                if self.halt.is_set(): why = "stopped"; break
                if worst > LEAN: why = "leaning too much"; break
                k = 1 if t < s else -1 if t < s + brake else 0
                if not k: still = (still or now) if moving(m) < .5 else None
                if t > s + brake + 5 or still and now - still > .3 and t > s + brake + .8: break
                if now - sent > EVERY: sent = now; self.stick(max(-STEER, min(STEER, wrap(yaw(m) - yaw0) * .03)) if k else 0.0, k * ahead, k * left)
                self.sleep(.01)
        except Exception as e: why = wrong(e)
        finally: self.centre()
        a = math.radians(yaw0); return dict(done=why == "arrived", why=why, ahead=round(x * math.cos(a) + y * math.sin(a), 3), left=round(y * math.cos(a) - x * math.sin(a), 3), turned=round(wrap(yaw(m) - yaw0), 1), leaned=round(worst), seconds=round(self.now() - t0, 1))

    def stride(self, want): return self.walk(want, STRIDE)                   # bigger, quicker steps: over a door sill
    def back(self, want):
        """It can't see behind itself: only where it just came from. A timed push: feeling the distance first let go at full speed, and then it ran on 40 cm."""
        return self.walk(want, -BACK, SHORT[0] + (want - SHORT[1]) / PACE)

    def walk(self, want, stick=FORWARD, push=None):
        m, s = self.look()
        if not s["ready"]: return dict(done=False, why=s["why"])
        t0 = self.now(); lean0, yaw0, worst, sent, why, speed, old, feet, trail = tip(m), yaw(m), 0.0, 0.0, "arrived", 0.0, (t0, 0.0), self.feet(), []

        def feel(m):
            far = math.hypot(*feet.feel([c.q for c in m.motor_state[:12]], m.imu_state.quaternion)); trail.append([round(self.now() - t0, 3), round(far, 4)]); return far
        try:
            while True:
                m = self.state(.1); now = self.now(); far = feel(m); worst = max(worst, abs(tip(m) - lean0))
                if now - old[0] > .3: speed = max(0.0, far - old[1]) / (now - old[0]); old = (now, far)
                if self.halt.is_set(): why = "stopped"; break
                if worst > LEAN: why = "leaning too much"; break
                if abs(wrap(yaw(m) - yaw0)) > BUMP: why = "something turned me"; break                                      # a foot or an arm has caught on something
                if far + speed * GLIDE >= want or push and now - t0 >= push: break
                if now - t0 > 1.5 + want / .2: why = "took too long"; break
                if now - t0 > 2.5 and far < .05: why = "not walking"; break
                if now - sent > EVERY: sent = now; self.stick(max(-STEER, min(STEER, wrap(yaw(m) - yaw0) * .03)), stick)         # keep the direction
                self.sleep(.01)
        except Exception as e: why = wrong(e)
        finally: self.stick(0.0, 0.0)
        cut, off = round(trail[-1][1], 2) if trail else 0.0, None
        try:
            end = self.now() + 1.6                                          # it takes another step or two: keep feeling, and keep the stick centred
            while self.now() < end: self.stick(0.0, 0.0); m = self.state(.5); far = feel(m); self.sleep(.01)
            off = round(wrap(yaw(m) - yaw0))
            if push and why == "arrived" and far < .05: why = "not walking"
        except Exception as e: why = wrong(e)
        finally: self.centre()
        if TRAIL: json.dump(trail, open(TRAIL, "w"))
        return dict(done=why == "arrived", why=why, walked=trail[-1][1] if trail else None, let_go_at=cut, drifted=off, leaned=round(worst), seconds=round(self.now() - t0, 1))

    def aim(self, spot):
        """Moves the spot of a flow that is under way. Too far away counts as an error, not as a long walk."""
        t, x, y, *_ = self.pose()
        if math.hypot(spot[0] - x, spot[1] - y) > FAR: return "the spot is more than %.1f m away" % FAR
        self.spot = (*spot, self.now())

    def flow(self, spot):
        m, s = self.look() if self.pose else (None, dict(ready=False, why="no sense of place"))
        if not s["ready"]: return dict(done=False, why=s["why"])
        why = self.aim(spot)
        if why: return dict(done=False, why=why)
        t0 = self.now(); lean0, worst, sent, why = tip(m), 0.0, 0.0, "arrived"; _, x0, y0, a0, *_ = self.pose(); gone, last, turn, still = 0.0, (x0, y0), False, (t0, x0, y0, a0); trail, calm, side, pull = collections.deque(), t0, None, {True: -9.0, False: -9.0}
        try:
            while True:
                m = self.state(.1); now = self.now(); at, x, y, a, *_ = self.pose(); worst = max(worst, abs(tip(m) - lean0)); tx, ty, big, came = self.spot
                if math.hypot(x - last[0], y - last[1]) > .03: gone += math.hypot(x - last[0], y - last[1]); last = (x, y)
                far, off = math.hypot(tx - x, ty - y), wrap(math.degrees(math.atan2(ty - y, tx - x)) - a)
                if self.halt.is_set(): why = "stopped"; break
                if worst > LEAN: why = "leaning too much"; break
                if now - at > .3: why = "lost my sense of place"; break
                if now - came > QUIET: why = "no new spot"; break
                if far < NEAR + .4 * GLIDE or far < .35 and abs(off) > 70: break                                          # there, or just past it
                # something caught my side: my body swings round to that side, away from the spot I head for. Felt within a fifth of a second (31.12.2026: four touches, 49 to 88 degrees/s)
                trail.append((now, a))
                if abs(off) > 12: pull[off > 0] = now                                                                  # I am steering to that side myself: a swing that way is mine, also just after
                while trail[0][0] < now - .2: trail.popleft()
                swing = wrap(a - trail[0][1]) / max(.05, now - trail[0][0])
                if turn: calm = now + .8
                elif now > calm and now - trail[0][0] > .15 and abs(swing) > SWING and now - pull[swing > 0] > .5: why = "something turned me"; side = "left" if swing > 0 else "right"; break
                if math.hypot(x - still[1], y - still[2]) > .08 or abs(wrap(a - still[3])) > 8: still = (now, x, y, a)
                elif now - still[0] > 3: why = "not moving"; break
                if now - sent > EVERY:
                    sent = now; turn = abs(off) > (ASIDE if not turn else 15)                                             # a big angle: on the spot; a small one: while walking
                    if turn: self.stick(-math.copysign(STICK, off), 0.0)
                    else: self.stick(-max(-STEER, min(STEER, off * .03)), STRIDE if big else FORWARD)
                self.sleep(.01)
        except Exception as e: why = wrong(e)
        finally: self.centre()
        self.spot = None; _, x, y, a, *_ = self.pose()
        return dict(done=why == "arrived", why=why, walked=round(gone, 2), turned=round(wrap(a - a0)), leaned=round(worst), seconds=round(self.now() - t0, 1), **(dict(side=side) if side else {}))

    def gesture(self, name):
        _, s = self.look()
        if not s["ready"]: return dict(done=False, why=s["why"])
        q0, t0, code, text = [c.q for c in self.state(.5).motor_state[:29]], self.now(), None, ""
        far, box = [0.0] * 29, []
        th = threading.Thread(target=lambda: box.append(self.arm(GESTURES[name], 12)), daemon=True); th.start(); calm = None; let_go = False
        while self.now() - t0 < 14:
            m = self.state(.5); far = [max(f, abs(c.q - q)) for f, c, q in zip(far, m.motor_state, q0)]; now = self.now()
            if max(abs(c.dq) for c in m.motor_state[12:29]) > .3: calm = None
            elif calm is None: calm = now
            held = name in HOLDS and calm and now - calm > HOLD_S and now - t0 > 1.5
            if (self.halt.is_set() or held) and not let_go: let_go = True; calm = None; self.arm(RELEASE, .5); t_go = now
            if calm and now - calm > 1 and now - t0 > 2 and (let_go and now - t_go > 1.5 or name not in HOLDS): break
            self.sleep(.01)
        code, text = box[0] if box else (None, "no answer")
        return dict(done=code == 0 and max(far[12:]) > .15, why="stopped" if self.halt.is_set() else "" if code == 0 else "answer %s %s" % (code, text),
                    arm_moved=round(math.degrees(max(far[12:]))), seconds=round(self.now() - t0, 1))

    def do(self, what, arg):
        if what == "state": return self.look()[1]
        self.halt.clear(); return getattr(self, what)(arg)


def live(body, lines, say):
    """One move at a time in the order they come (three may wait); 'stop' overtakes everything; the end of the input stops and ends."""
    jobs, there, over = collections.deque(), threading.Condition(), []

    def listen():
        for line in lines:
            if not line.strip(): continue
            try: job = parse(line)
            except ValueError as e: say(dict(move=line.strip()[:60], done=False, why=str(e))); continue
            with there:
                if job[0] == "stop": jobs.clear(); body.halt.set(); say(dict(move="stop", done=True))
                elif job[0] == "flow" and body.spot:                    # it is walking: just move the spot
                    wrong = body.aim(job[1])
                    if wrong: say(dict(move=line.strip(), done=False, why=wrong))
                elif len(jobs) >= 3: say(dict(move=line.strip(), done=False, why="three moves are waiting already"))
                else: jobs.append((line.strip(), job)); there.notify()
        with there: over.append(1); jobs.clear(); body.halt.set(); there.notify()

    threading.Thread(target=listen, daemon=True).start()
    while True:
        with there:
            while not jobs and not over: there.wait(.5)
            if over: break
            line, job = jobs.popleft()
            body.halt.clear()                                       # under the lock, so a stop that comes later isn't lost
        say(dict(move=line, started=True))
        try: r = body.look()[1] if job[0] == "state" else getattr(body, job[0])(job[1])
        except Exception as e: body.centre(); r = dict(done=False, why=wrong(e))
        say(dict(move=line, **r))
    body.centre()


def place(read, feet, now=time.time, sleep=time.sleep):
    """Always feels where the legs have carried the body, in a thread of its own. -> a function that gives the newest (time, x, y, direction, lean)"""
    box = []
    def feel():
        while True:
            m = read()
            if m is None: sleep(.002); continue
            x, y = feet.feel([c.q for c in m.motor_state[:12]], m.imu_state.quaternion); box[:] = [(now(), x, y, yaw(m), tip(m), *tilt(m))]; sleep(.004)
    threading.Thread(target=feel, daemon=True).start(); t0 = time.time()
    while not box and time.time() - t0 < 3: time.sleep(.01)
    return (lambda: box[0]) if box else None


def connect():
    sys.path.insert(0, "/root/r1exp")
    from lowlib import reader, writer, latest, LowState, Api
    from unitree_dds_wrapper.idl import unitree_go
    WC = unitree_go.msg.dds_.WirelessController_; pad, r, sport, arm = writer("rt/wirelesscontroller", WC), reader("rt/lowstate", LowState), Api("sport"), Api("arm")

    def state(wait):
        t0 = time.time()
        while time.time() - t0 < wait:
            m = latest(r)
            if m is not None:
                if hand(m): raise Taken("somebody steers me with the remote")
                return m
            time.sleep(.002)
        raise RuntimeError("no state from the body")

    def mode():
        try: return json.loads(sport.call(7001, timeout=.4, tries=3)[1])["data"]
        except Exception: return None

    b = Body(state, lambda turn, ahead, left=0.0: pad.write(WC(lx=-float(left), ly=float(ahead), rx=float(turn), ry=0.0, keys=0)), mode,
                lambda i, timeout: arm.call(7106, json.dumps({"action_id": i}), timeout=timeout, tries=1))
    r2 = reader("rt/lowstate", LowState); b.pose = place(lambda: latest(r2), Feet()); return b


mouth = threading.Lock()
def say(d):
    try:
        with mouth: print(json.dumps(d), flush=True)
    except OSError: pass                                            # the listener is gone; the move still has to end properly


if __name__ == "__main__":
    args = sys.argv[1:]; job = parse(" ".join(args[1:])) if args[:1] == ["--go"] else None
    if args == ["--live"]:
        import fcntl
        lock = open("/tmp/body.lock", "w")
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: say(dict(awake=False, done=False, why="another program is moving this body already")); sys.exit(1)
    body = connect()
    def bye(*_): body.halt.set()
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(s, bye)
    def tell():
        while True: say(dict(pose=[round(v, 3) for v in body.pose()])); time.sleep(.05)
    if args == ["--live"] and body.pose: threading.Thread(target=tell, daemon=True).start()
    if args == ["--live"]: say(dict(awake=True, **body.look()[1])); live(body, sys.stdin, say)
    else: say(body.do(*job) if job else body.look()[1])
    sys.stdout.flush(); os._exit(0)
