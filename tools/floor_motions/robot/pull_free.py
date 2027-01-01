"""pull_free.py [NAME] [--times N] [--go]: half sitting on the floor, leaning on something and unable to lie flat: pull myself forward with my heels (new/NAME.csv and .onnx, default pull_free) until I lie flat.
Runs ON the robot, start it with setsid nohup. Our files go into the lie-down slot once, the motion runs up to N times (stance before each, damping after), Unitree's files go back at the end, whatever happens.
Ends a go in damping at 50 Nm in a leg, 9 rad/s, or more than 35 degrees to a side. Stops when I lie flat."""
import sys, time, json, os
go, A = "--go" in sys.argv, [a for a in sys.argv[1:] if not a.startswith("--")]; times = int(sys.argv[sys.argv.index("--times") + 1]) if "--times" in sys.argv else 1; name = A[0] if A and not A[0].isdigit() else "pull_free"
sys.argv = ["run_motion.py", "legs_lying"]; sys.path.insert(0, "/root/r1legs"); import run_motion as R
from feet import Feet
NEW = [(R.ORIG[0][0], R.H + "new/%s.csv" % name), (R.ORIG[1][0], R.H + "new/%s.onnx" % name)]; TAU, SPEED, SIDE = 50, 9, 35
m, f = R.state(), R.fsm(tries=2); turn, tip = R.lying(m)
rows = [("Unitree's own files are in both slots", R.same(R.ORIG) and R.same(R.UP)), ("our files are here", all(os.path.exists(s) and os.path.getsize(s) > 0 for _, s in NEW)), ("limp or damped (%s)" % f, f in (0, 1)), ("half sitting or lying on my back (turned %.0f, head end %.0f up)" % (turn, tip), abs(turn) < 25 and -10 < tip < 75), ("still", R.moving(m) < .5)]
for k, v in rows: print("ok  " if v else "NO  ", k, flush=True)
if not all(v for _, v in rows): sys.exit("NOT READY")
if not go: sys.exit("READY (nothing was moved)")
t00, all_ = time.time(), []
def stance():
    R.set_fsm(4); t = time.time(); calm = 0
    while time.time() - t < 6 and calm < 4: time.sleep(.1); calm = calm + 1 if R.fsm() == 4 and R.moving(R.state()) < .1 else 0
    return R.fsm(tries=2) == 4
try:
    t = time.time(); R.put(NEW); R.restart(); R.step("our files in, controller restarted", t)
    for k in range(times):
        if not stance(): raise RuntimeError("no stance")
        u, p = R.lying(R.state()); print("go %d: in stance, head end %.0f up, turned %.0f" % (k + 1, p, u), flush=True); time.sleep(.2); log, why = [], None; way0 = R.feet(R.state())
        a = R.set_fsm(702, timeout=.5); t = time.time(); seen = None
        while time.time() - t < 7.2:
            m = R.latest(R.r)
            if m is None: time.sleep(.003); continue
            M = m.motor_state; u, p = R.lying(m); tau = max(abs(c.tau_est) for c in M[:12]); v = max(abs(M[i].dq) for i in list(range(12)) + R.ARMS); log.append([round(time.time() - t, 3), round(u, 1), round(p, 1), round(tau, 1), round(v, 2)] + [round(c.q, 3) for c in M[:29]])
            why = "motor force %.0f Nm" % tau if tau > TAU else "joint speed %.1f rad/s" % v if v > SPEED else "%.0f degrees on my side" % u if abs(u) > SIDE and p < 65 else None
            if why: print("STOP:", why, "-> damping", R.set_fsm(1), flush=True); break
            if seen is None and time.time() - t > .3: seen = R.fsm()
            if time.time() - t > 6.3 and R.fsm() in (0, 1): break
            time.sleep(.003)
        R.set_fsm(1); time.sleep(1.0); u2, p2 = R.lying(R.state()); way = (R.feet(R.state()) - way0 + 180) % 360 - 180; all_.append(dict(answer=a, seen=seen, stopped=why, log=log))
        print("go %d: answer %s, mode %s | %.1f s | strongest leg motor %.0f Nm, fastest joint %.1f rad/s | feet turned %.0f | now: head end %.0f up, turned %.0f | stopped: %s" % (k + 1, a, seen, log[-1][0], max(l[3] for l in log), max(l[4] for l in log), way, p2, u2, why), flush=True)
        if why or abs(u2) < 20 and p2 < 20: break
except BaseException as e: print("PROBLEM:", repr(e), "| damping", R.set_fsm(1), flush=True)
finally:
    json.dump(all_, open(R.H + "last_%s.json" % name, "w")); t = time.time()
    try: R.put(R.ORIG); R.restart()
    except Exception as e: print("PROBLEM after restore:", e, flush=True)
    time.sleep(1); u, p = R.lying(R.state()); print("Unitree's files back: %s, mode %s, head end %.0f up, turned %.0f, %.0f s in all" % (R.same(R.ORIG), R.fsm(tries=3), p, u, time.time() - t00)); print("DONE", flush=True)
