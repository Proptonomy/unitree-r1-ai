"""Sitting down in the armchair and getting up from it, on the real robot. Runs ON the robot, next to run_motion.py. Without --go / --yes every step only looks.

    chair_motion.py status             which files are in the two slots, and what is possible now
    chair_motion.py load [--yes]       lying or sitting limp: sitting-down into the lie-down slot (702), Unitree's own get-up in the get-up slot (701)
    chair_motion.py up [--floor] [--go]      on the back (--floor: or sitting on the floor with free floor behind; stance lays it down first), with `load` done: stand up with Unitree's get-up (stand.py refuses while our file is in a slot)
    (walk to the chair, turn round, walk backwards until the calves touch it)
    chair_motion.py sit [--go]         standing with the chair behind the legs: sit down, ends limp
    chair_motion.py ready [--yes]      sitting limp: Unitree's own lie-down back into 702, getting-off into 701
    chair_motion.py rise [--go]        sitting limp: stance, get off the chair, walking mode
    chair_motion.py put NAME [--yes]   sitting limp: a gesture (new/chair_NAME.csv/.onnx, legs hold the seat, arms move) into 702, Unitree's own get-up in 701
    chair_motion.py gesture NAME [--go]      sitting limp: do it, ends limp and seated
    chair_motion.py restore [--yes]    lying or sitting limp: both slots back to Unitree's own files

New files only take effect when the controller restarts, and a restart lets go of all motors. So files change only while the robot lies or sits limp, never standing.
While our files are in a slot the remote's L2 + X (long) starts OUR motion: with `load` done it sits down where it stands, with `ready` done the get-up is the one from the chair.
"""
import sys, time, json, math, os
A = sys.argv[1:]; sys.argv = ["run_motion.py", "legs_lying"]; sys.path.insert(0, "/root/r1legs"); import run_motion as R

UP = R.UP
ours = lambda rows, name: [(rows[0][0], R.H + "new/%s.csv" % name), (rows[1][0], R.H + "new/%s.onnx" % name)]
SIT, RISE = ours(R.ORIG, "chair_sit"), ours(UP, "chair_rise"); LIM = dict(gesture=dict(tau=45, speed=11), sit=dict(tau=58, speed=10), rise=dict(tau=80, speed=18, arms=40), up=dict(tau=99, speed=30))      # the trained motions stay well under this. rise, arms: the walking controller snaps the arms home at 18.0 rad/s when it takes over, and a stop there would drop a robot that already stands


same = R.same
def slots(): return ("Unitree's lie-down" if same(R.ORIG) else "SITTING DOWN" if same(SIT) else "something else (a gesture?)"), ("Unitree's get-up" if same(UP) else "GETTING OFF THE CHAIR" if same(RISE) else "something else")


def lean(m):
    """(back, side): how far the body leans back and to its left, in degrees. 0 = upright, 90 back = lying on the back."""
    w, x, y, z = m.imu_state.quaternion; gx, gy, gz = -2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y)); return R.deg(math.atan2(-gx, -gz)), R.deg(math.asin(max(-1, min(1, gy))))


def check(rows):
    for k, v in rows: print("ok  " if v else "NO  ", k, flush=True)
    if not all(v for _, v in rows): sys.exit("NOT READY")


def swap(low, up, where):
    m, f = R.state(), R.fsm(tries=2); b, s = lean(m); sitting = 5 < b < 60 and abs(s) < 20; lying = b > 75 and abs(s) < 30
    check([("our and Unitree's files are here", all(os.path.exists(b_) and os.path.getsize(b_) > 0 for _, b_ in low + up)), ("limp or damped (mode %s)" % f, f in (0, 1)), ("%s (leans back %.0f, to the side %.0f)" % (where, b, s), sitting and "sitting" in where or lying and "lying" in where or f == 0 and "lying" in where), ("still", R.moving(m) < .5)])
    if "--yes" not in A: sys.exit("READY (nothing was changed)")
    t = time.time()
    try: R.put(low); R.put(up); R.restart()
    except BaseException as e: print("PROBLEM:", e, "-> Unitree's own files back", flush=True); R.put(R.ORIG); R.put(UP); R.restart()
    R.step("files swapped, controller restarted", t); print("702: %s | 701: %s | mode %s" % (slots() + (R.fsm(tries=3),))); print("DONE", flush=True)


def door(slot, tries=5):
    """Starts a slot from the chair. The controller takes a motion only from stance (from limp or damping: error 1001), and stance straightens the legs within two seconds and pushes me off the
    seat. So: stance, and the motion as soon as it is real. The controller keeps a flag for this. With the flag off, asking for stance turns it on and starts a hidden slow mode that drops every
    motion and reads as a nonsense number; damping cuts that short and leaves the flag on. With the flag on, stance is real at once. So when the mode is not 4 right away: damping, stance, motion.
    Tried lying on the floor on 2027-01-01: in 9 times out of 9, 40 to 125 ms after asking; the motion straight after stance came in only every second time."""
    for k in range(tries):
        a = R.set_fsm(4, timeout=.5)[0]
        if R.fsm() != 4: R.set_fsm(1, timeout=.5); a = R.set_fsm(4, timeout=.5)[0]
        b_, t, f = R.set_fsm(slot, timeout=.3)[0], time.time(), None
        while time.time() - t < .16:
            f = R.fsm()
            if f == slot: print("in at try %d" % (k + 1), flush=True); return True
            time.sleep(.02)
        R.set_fsm(1); print("try %d: answers %s %s, mode %s -> damping" % (k + 1, a, b_, f), flush=True); time.sleep(.35)
    R.set_fsm(1); return False


def follow(what, slot, over, most, started=False):
    """Starts the slot (unless `door` already has) and watches it: too much force, speed or a wrong tilt ends it in damping. over(t, back, mode) = finished."""
    L = LIM[what]; t = time.time(); print("robot's answer to '%s': %s" % (what, "running" if started else R.set_fsm(slot, timeout=.5)), flush=True); log, asked, f, why, bump = [], 0, None, None, 0.
    while time.time() - t < most:
        m = R.latest(R.r)
        if m is None: time.sleep(.003); continue
        now = time.time() - t; M = m.motor_state; b, s = lean(m); a = m.imu_state.accelerometer; g = sum(x * x for x in a) ** .5 / 9.81; bump = max(bump, g); tau = max(abs(c.tau_est) for c in M[:12]); v, va = max(abs(M[i].dq) for i in range(12)), max(abs(M[i].dq) for i in R.ARMS)
        log.append([round(now, 3), round(b, 1), round(s, 1), round(tau, 1), round(max(v, va), 2), round(g, 2)] + [round(c.q, 4) for c in M[:29]])
        if f == slot or f is None:
            why = "motor force %.0f Nm" % tau if tau > L["tau"] else "leg joint speed %.1f rad/s" % v if v > L["speed"] else "arm joint speed %.1f rad/s" % va if va > L.get("arms", L["speed"]) else "leans %.0f deg to the side" % s if abs(s) > 35 and what != "up" else None
            if why: print("STOP:", why, "-> damping", R.set_fsm(1), flush=True); break
        if what == "rise" and now > 3.3 and abs(b) > 25:      # the walking controller takes over now, and it must never start walking half seated or falling
            why = "leans %.0f deg when I should stand" % b; print("STOP:", why, "-> damping", R.set_fsm(1), flush=True); break
        if now - asked > .3: asked = now; k = R.fsm(); f = k if k is not None else f
        if over(now, b, f): break
        time.sleep(.003)
    json.dump({"motion": what, "stopped": why, "cols": "t back side tau speed g q0..q28", "log": log}, open(R.H + "last_chair_%s.json" % what, "w")); e = log[-1]
    print("after %.1f s: leans back %.0f, to the side %.0f, mode %s | strongest leg motor %.0f Nm, fastest joint %.1f rad/s, hardest bump %.1f g, stopped: %s" % (e[0], e[1], e[2], f, max(l[3] for l in log), max(l[4] for l in log), bump, why), flush=True); return why, f


def sit():
    m, f = R.state(), R.fsm(tries=2); b, s = lean(m); check([("sitting-down is in the slot", same(SIT)), ("walking mode (%s)" % f, f == 830), ("upright (leans back %.0f, to the side %.0f)" % (b, s), -14 < b < 9 and abs(s) < 5), ("standing still", R.moving(m) < .8)])
    if "--go" not in A: sys.exit("READY (nothing was moved)")
    follow("sit", 702, lambda t, b, f: t > 7.5 and f in (0, 1) or t > 4 and f == 830, 11); print("DONE", flush=True)


def stance():
    t = time.time(); c = None
    for _ in range(8):
        c = R.set_fsm(4)
        if c[0] == 0: break
        time.sleep(.5)
    while time.time() - t < 6 and not (R.fsm() == 4 and R.moving(R.state()) < .1): time.sleep(.1)
    return c


def rise():
    m, f = R.state(), R.fsm(tries=2); b, s = lean(m); check([("getting-off is in the get-up slot", same(RISE)), ("limp, damped or stance (%s)" % f, f in (0, 1, 4)), ("sitting (leans back %.0f, to the side %.0f)" % (b, s), 5 < b < 60 and abs(s) < 15), ("still", R.moving(m) < .5)])
    if "--go" not in A: sys.exit("READY (nothing was moved)")
    if not door(701): print("PROBLEM: the get-up did not start | damping", R.set_fsm(1)); print("DONE"); return
    follow("rise", 701, lambda t, b, f: t > 6 and f not in (701, None), 9, True); print("DONE", flush=True)


def gesture(name):
    m, f = R.state(), R.fsm(tries=2); b, s = lean(m); check([("chair_%s is in the lie-down slot" % name, same(ours(R.ORIG, "chair_" + name))), ("limp or damped (%s)" % f, f in (0, 1)), ("sitting (leans back %.0f, to the side %.0f)" % (b, s), 5 < b < 60 and abs(s) < 15), ("still", R.moving(m) < .5)])
    if "--go" not in A: sys.exit("READY (nothing was moved)")
    if not door(702): print("PROBLEM: it did not start | damping", R.set_fsm(1)); print("DONE"); return
    follow("gesture", 702, lambda t, b, f: t > 5 and f in (0, 1), 9, True); print("DONE", flush=True)


def up():
    m, f = R.state(), R.fsm(tries=2); turn, tip = R.lying(m); b, s = lean(m); seat = "--floor" in A and -20 < b < 75 and abs(s) < 20; check([("Unitree's own get-up is in the get-up slot", same(UP)), ("limp, damped or stance (%s)" % f, f in (0, 1, 4)), ("on its back (turned %.0f, head end %.0f deg up)" % (turn, tip), R.flat(turn, tip, 30) or seat), ("still", R.moving(m) < .5)])
    if "--go" not in A: sys.exit("READY (nothing was moved)")
    stance(); turn, tip = R.lying(R.state())
    if R.fsm(tries=2) != 4 or not R.flat(turn, tip): print("PROBLEM: no stance flat on the back (%.0f, %.0f) | damping" % (turn, tip), R.set_fsm(1)); print("DONE"); return
    time.sleep(1.5); follow("up", 701, lambda t, b, f: t > 5 and f not in (701, None), 9); print("DONE", flush=True)


w = A[0] if A else ""
if w == "status":
    m = R.state(); b, s = lean(m); print("702: %s | 701: %s | mode %s | leans back %.0f, to the side %.0f" % (slots() + (R.fsm(tries=3), b, s)))
elif w == "load": swap(SIT, UP, "lying or sitting")
elif w == "ready": swap(R.ORIG, RISE, "sitting")
elif w == "restore": swap(R.ORIG, UP, "lying or sitting")
elif w == "put": swap(ours(R.ORIG, "chair_" + A[1]), UP, "sitting")
elif w == "gesture": gesture(A[1])
elif w == "sit": sit()
elif w == "up": up()
elif w == "rise": rise()
else: sys.exit(__doc__)
