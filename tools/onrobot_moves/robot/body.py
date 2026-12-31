"""Small moves for the standing robot that start at once: one program stays connected and takes one command per line.

    body.py                      look only: is it standing, in walking mode and still?
    body.py --go turn 45         one move, measured, then done
    body.py --live               stays awake and reads commands from standard input until that closes

    turn <degrees>     on the spot, plus = left, 5 to 180, measured with the body's own sense of direction
    gesture <name>     one of the robot's own arm gestures (GESTURES below)
    stop               ends a turn at once, lets go of a held gesture and drops what is waiting; a wave plays to its end (tried)
    state              one line about how the body is doing

Every move answers with one line of JSON. Runs ON the robot over root SSH, around the bridge and its limits: only with nobody within arm's reach
and someone in the room with the remote (hold L2 + B > 5 s = emergency stop). It never changes the mode and never makes the robot walk away.
When standard input closes (laptop gone, Wi-Fi gone), the stick is centred and the program ends.
"""
import collections, json, math, os, signal, sys, threading, time

GESTURES = {"wave": 26, "low_wave": 25, "high_five": 18, "handshake": 27, "hug": 19, "hands_up": 15, "right_hand_up": 23, "hand_on_heart": 33,
            "blow_kiss": 11, "refuse": 22, "emphasize": 35, "arm_forward": 31}
HOLDS, HOLD_S, RELEASE = {"high_five", "handshake", "hug", "hands_up", "right_hand_up", "arm_forward", "hand_on_heart"}, 3.0, 99     # these stay until let go
STICK, EVERY, LEAN, WALKING, COAST = .3, .05, 14, 830, .12          # of full stick, s, degrees, mode number, s that a turn runs on (measured)
wrap = lambda a: (a + 180) % 360 - 180


def yaw(m): w, x, y, z = m.imu_state.quaternion; return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
def tip(m): w, x, y, z = m.imu_state.quaternion; return math.degrees(math.asin(max(-1, min(1, 1 - 2 * (x * x + y * y)))))      # 90 = upright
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
    raise ValueError("unknown command: " + line.strip()[:60])


class Body:
    """state(wait) -> newest LowState or an error, stick(rx), mode() -> number, arm(action id, timeout) -> (code, text)."""
    def __init__(self, state, stick, mode, arm, now=time.time, sleep=time.sleep):
        self.state, self.stick, self.mode, self.arm, self.now, self.sleep, self.halt = state, stick, mode, arm, now, sleep, threading.Event()

    def look(self):
        m = self.state(1.0); t, f = tip(m), self.mode()
        bad = [w for ok, w in ((t > 78, "not upright (%.0f deg)" % t), (f == WALKING, "mode %s, not %d" % (f, WALKING)), (moving(m) < .8, "legs moving")) if not ok]
        return m, dict(upright=round(t), mode=f, legs=round(moving(m), 2), hottest=max(int(max(c.temperature)) for c in m.motor_state[:29]), ready=not bad, why=", ".join(bad))

    def centre(self):
        for _ in range(12): self.stick(0.0); self.sleep(.04)

    def turn(self, want):
        m, s = self.look()
        if not s["ready"]: return dict(done=False, why=s["why"])
        t0, last, turned, lean0, worst, sent, why = self.now(), yaw(m), 0.0, tip(m), 0.0, 0.0, "arrived"
        try:
            while True:
                m = self.state(.1); now = self.now(); y = yaw(m); turned += wrap(y - last); last = y; worst = max(worst, abs(tip(m) - lean0))
                if self.halt.is_set(): why = "stopped"; break
                if worst > LEAN: why = "leaning too much"; break
                if (want - turned - math.degrees(m.imu_state.gyroscope[2]) * COAST) * math.copysign(1, want) <= 0: break
                if now - t0 > 9: why = "took too long"; break
                if now - t0 > 2.5 and abs(turned) < 4: why = "not turning"; break
                if now - sent > EVERY: sent = now; self.stick(-math.copysign(STICK, want))                                     # right stick to the left = turn left
                self.sleep(.01)
        except Exception as e: why = "error: %s" % e
        finally: self.centre()
        self.sleep(.6)
        try: turned += wrap(yaw(self.state(.5)) - last)
        except Exception: pass
        return dict(done=why == "arrived", why=why, turned=round(turned), leaned=round(worst), seconds=round(self.now() - t0, 1))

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
        except Exception as e: body.centre(); r = dict(done=False, why="error: %s" % e)
        say(dict(move=line, **r))
    body.centre()


def connect():
    sys.path.insert(0, "/root/r1exp")
    from lowlib import reader, writer, latest, LowState, Api
    from unitree_dds_wrapper.idl import unitree_go
    WC = unitree_go.msg.dds_.WirelessController_; pad, r, sport, arm = writer("rt/wirelesscontroller", WC), reader("rt/lowstate", LowState), Api("sport"), Api("arm")

    def state(wait):
        t0 = time.time()
        while time.time() - t0 < wait:
            m = latest(r)
            if m is not None: return m
            time.sleep(.002)
        raise RuntimeError("no state from the body")

    def mode():
        try: return json.loads(sport.call(7001, timeout=.4, tries=3)[1])["data"]
        except Exception: return None
    return Body(state, lambda rx: pad.write(WC(lx=0.0, ly=0.0, rx=float(rx), ry=0.0, keys=0)), mode,
                lambda i, timeout: arm.call(7106, json.dumps({"action_id": i}), timeout=timeout, tries=1))


def say(d):
    try: print(json.dumps(d), flush=True)
    except OSError: pass                                            # the listener is gone; the move still has to end properly


if __name__ == "__main__":
    args = sys.argv[1:]; job = parse(" ".join(args[1:])) if args[:1] == ["--go"] else None
    body = connect()
    def bye(*_): body.halt.set()
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(s, bye)
    if args == ["--live"]: say(dict(awake=True, **body.look()[1])); live(body, sys.stdin, say)
    else: say(body.do(*job) if job else body.look()[1])
    sys.stdout.flush(); os._exit(0)
