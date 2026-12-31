"""Plays one of our floor motions on the real robot, timed, and always puts Unitree's own files back.

    run_motion.py legs_lying|roll_left|roll_right|to_back          look only: is everything ready?
    run_motion.py legs_lying|roll_left|roll_right|to_back --go     swap files, restart controller, stance, 3-2-1, motion, damping, swap back

    run_motion.py soft_liedown              look only
    run_motion.py soft_liedown --install    robot lying limp: put our softer lie-down in the slot. The person with the remote then stands it up
                                            (L2 + Up, L2 + X long) and lays it down (L2 + X long); this script never starts that.
    run_motion.py soft_liedown --watch      follow and time a lie-down that the person starts; sends nothing
    run_motion.py soft_liedown --restore    robot lying limp: Unitree's own lie-down back

Runs ON the robot (start it with setsid nohup, so a Wi-Fi drop can't leave our files in the lie-down slot). Only with the robot
on its back (to_back: on its stomach), a person beside it with the remote (hold L2 + B > 5 s = emergency stop), and that person's go for this run.
"""
import sys, time, math, json, subprocess, filecmp, shutil
sys.path.insert(0, "/root/r1exp")
from lowlib import reader, latest, LowState, Api

A, H = "/unitree/module/ai_sport/", "/root/r1legs/"
LOG = A + "build/humanoid.INFO"
ORIG = [(A + "config/trajs/tangxia/r1_air_tangxia_qili.csv", H + "originals/r1_air_tangxia_qili.csv"),
        (A + "net/motions/tangxia/r1_tangxia_qili.onnx", H + "originals/r1_tangxia_qili.onnx")]
# limits that end the motion in damping. Simulated worst cases: legs 24 % motor and 2.8 rad/s, roll 61 % (37 Nm) and 4.0 rad/s
LIMITS = {"legs_lying": dict(tau=45, speed=9, turn=20), "roll_left": dict(tau=50, speed=9, turn=None), "roll_right": dict(tau=50, speed=9, turn=None),
          "to_back": dict(tau=55, speed=9, turn=None), "soft_liedown": None}
name = next((a for a in sys.argv[1:] if a in LIMITS), None)
if name is None: sys.exit(__doc__)
go, lim, deg = "--go" in sys.argv, LIMITS[name], math.degrees
FACE_DOWN = name == "to_back"
NEW = [(ORIG[0][0], H + "new/%s.csv" % name), (ORIG[1][0], ORIG[1][1] if name == "soft_liedown" else H + "new/%s.onnx" % name)]      # the lie-down keeps Unitree's network
t_start = time.time()
r, sport = reader("rt/lowstate", LowState), Api("sport")


def step(what, t0): print("%6.2f s  %s" % (time.time() - t0, what), flush=True)


def state(wait=2.0):
    t0 = time.time()
    while time.time() - t0 < wait:
        m = latest(r)
        if m is not None: return m
        time.sleep(.003)
    raise RuntimeError("no state from the robot")


def lying(m):
    """(turn, tip): turn 0 = on its back, +90 on its left side, 180 on its stomach; tip = head axis above horizontal (deg)."""
    w, x, y, z = m.imu_state.quaternion
    gx, gy, gz = -2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))      # gravity in the body frame
    return deg(math.atan2(gy, -gx)), deg(math.asin(max(-1, min(1, -gz))))


def fsm(tries=1):
    try: return json.loads(sport.call(7001, timeout=0.8, tries=tries)[1])["data"]
    except Exception: return None


def set_fsm(i, timeout=0.8): return sport.call(7101, json.dumps({"data": i}), timeout=timeout, tries=1)
def same(rows): return all(filecmp.cmp(a, b, False) for a, b in rows)
def moving(m): return max(abs(c.dq) for c in m.motor_state[:12])
def pid(): return subprocess.run(["pgrep", "-x", "r1_controller"], stdout=subprocess.PIPE).stdout.decode().split()


def put(rows):
    for dst, src in rows:
        with open(src, "rb") as a, open(dst, "wb") as b: shutil.copyfileobj(a, b)      # keeps owner and mode
    if not same(rows): raise RuntimeError("copy failed")


def restart():
    old, stamp = pid(), time.strftime("%Y-%m-%d %H:%M:%S")
    subprocess.run(["/unitree/sbin/mscli", "restartservice", "ai_sport"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    t0 = time.time()
    while time.time() - t0 < 150:
        new = pid()
        if new and new != old:
            try: lines = open(LOG, errors="replace").read().splitlines()
            except IOError: lines = []
            if any("ZeroTorque Enter" in l and l[:19] >= stamp and "[%s]" % new[0] in l for l in lines): return
        time.sleep(.1)
    raise RuntimeError("controller did not come back within 150 s")


def flat(turn, tip): return (abs(turn) > 160 if FACE_DOWN else abs(turn) < 15) and (-25 if FACE_DOWN else -10) < tip < 25


def ready(slot=None):
    m, f = state(), fsm(tries=2); turn, tip = lying(m)
    checks = [("Unitree's own files are in the slot", same(ORIG)) if slot is None else slot, ("our files are on the robot", all(filecmp.cmp(s, s, False) for _, s in NEW)),
              ("mode is limp, damping or stance (now %s)" % f, f in (0, 1, 4)), ("on its %s (turned %.0f deg, head end %.0f deg up)" % ("stomach" if FACE_DOWN else "back", turn, tip), flat(turn, tip)),
              ("lying still", moving(m) < 0.5)]
    for k, v in checks: print("ok  " if v else "NO  ", k, flush=True)
    return all(v for _, v in checks)


def motion():
    m = state(); log, why, peak = [], None, 0.0; turn0, _ = lying(m); code = set_fsm(702, timeout=0.5); t0 = time.time()
    print("          robot's answer to 'start 702':", code, flush=True)
    while time.time() - t0 < 7.5:
        m = latest(r)
        if m is None: time.sleep(.003); continue
        M = m.motor_state; tau = max(abs(c.tau_est) for c in M[:12]); v = max(abs(M[i].dq) for i in list(range(12)) + [15, 16, 17, 18, 22, 23, 24, 25]); turn, tip = lying(m)
        log.append([round(time.time() - t0, 4), round(turn, 2), round(tip, 2), round(tau, 2), round(v, 3)] + [round(c.q, 4) for c in M[:29]]); peak = max(peak, tau)
        if tau > lim["tau"]: why = "motor force %.0f Nm" % tau
        elif v > lim["speed"]: why = "joint speed %.1f rad/s" % v
        elif abs(tip) > 45: why = "head end %.0f deg up" % tip
        elif lim["turn"] and abs(turn - turn0) > lim["turn"]: why = "body turned %.0f deg" % (turn - turn0)
        if why: print("STOP:", why, "-> damping", set_fsm(1), flush=True); break
        time.sleep(.003)
    json.dump({"motion": name, "code": code, "stopped": why, "cols": "t turn tip tau speed q0..q28", "log": log}, open(H + "last_%s.json" % name, "w"))
    side = next((l[0] for l in log if (abs(l[1]) < 90) == FACE_DOWN), None)
    print("          turned from %.0f to %.0f deg (180 = stomach)%s" % (turn0, log[-1][1], ", on its side at %.1f s" % side if side else ""), flush=True)
    try: cut = [l.split("] ")[-1] for l in open(LOG, errors="replace").read().splitlines() if "safety triggered" in l]
    except IOError: cut = []
    if cut: print("          THE CONTROLLER STOPPED IT:", cut[-1], flush=True)
    print("          strongest leg motor %.0f Nm, fastest joint %.1f rad/s, stopped early: %s" % (peak, max(l[4] for l in log), why), flush=True)


def lie_down():
    if "--watch" in sys.argv: return watch()
    put_in, back = "--install" in sys.argv, "--restore" in sys.argv
    if not ready(("our lie-down is in the slot", same(NEW)) if back else None): sys.exit("NOT READY")
    if not (put_in or back): sys.exit("READY (nothing was moved or changed)")
    m, f = state(), fsm(tries=2)
    if f not in (0, 1): sys.exit("NOT READY: it has to be limp or damped, the restart lets go of the motors")
    t = time.time()
    try: put(NEW if put_in else ORIG); restart()
    except BaseException as e: print("PROBLEM:", e, "-> Unitree's own files back"); put(ORIG); restart()
    step("files swapped, controller restarted", t); print("our lie-down in the slot:", same(NEW), "| Unitree's own:", same(ORIG), "| mode now", fsm(tries=3)); print("DONE", flush=True)


def watch(limit=120):
    """Only reads. Waits until the lie-down runs (mode 702), records it, prints the times."""
    print("watching for %d s, start the lie-down with the remote" % limit, flush=True); t0 = time.time(); log, start, asked = [], None, 0.0
    while time.time() - t0 < limit:
        now = time.time()
        if start is None or now - start > 6.0:
            if now - asked > .15:
                asked = now; f = fsm()
                if start is None and f == 702: start = now; step("lie-down started", t0)
                elif start is not None and f not in (702, None): step("lie-down over, mode %s" % f, start); break
        m = latest(r)
        if start is None or m is None: time.sleep(.003); continue
        M = m.motor_state; turn, tip = lying(m); a = m.imu_state.accelerometer; log.append([round(now - start, 4), round(turn, 2), round(tip, 2), round(max(abs(c.tau_est) for c in M[:12]), 2), round(max(abs(c.dq) for c in M[:26]), 3), round(math.sqrt(sum(v * v for v in a)), 2)] + [round(c.q, 4) for c in M[:29]]); time.sleep(.003)
    if not log: sys.exit("no lie-down seen")
    json.dump({"motion": name, "cols": "t turn tip tau speed accel q0..q28", "log": log}, open(H + "last_%s.json" % name, "w"))
    print("          strongest leg motor %.0f Nm, fastest joint %.1f rad/s, hardest bump %.0f m/s2 (9.8 = standing still), ends turned %.0f deg" % (max(l[3] for l in log), max(l[4] for l in log), max(l[5] for l in log), log[-1][1])); print("DONE", flush=True)


def main():
    if name == "soft_liedown": return lie_down()
    t = time.time(); ok = ready(); step("safety check", t)
    if not ok: sys.exit("NOT READY")
    if not go: sys.exit("READY (nothing was moved or changed)")
    try:
        t = time.time(); put(NEW); step("copy %s in" % name, t)
        t = time.time(); restart(); step("restart controller (limp)", t)
        t = time.time(); turn, tip = lying(state())
        if not flat(turn, tip): raise RuntimeError("robot is no longer flat (turned %.0f deg)" % turn)
        c = None
        for _ in range(8):
            c = set_fsm(4)
            if c[0] == 0: break
            time.sleep(.5)
        while time.time() - t < 20 and not (fsm() == 4 and moving(state()) < 0.1): time.sleep(.1)
        if fsm(tries=2) != 4: raise RuntimeError("did not reach stance, answer %s" % (c,))
        step("back to stance", t)
        t = time.time()
        for i in (3, 2, 1): print("          %d" % i, flush=True); time.sleep(1)
        step("countdown", t)
        t = time.time(); motion(); step("motion (watched for 7.5 s)", t)
        t = time.time()
        if fsm(tries=2) != 1: print("          asking for damping:", set_fsm(1), flush=True)
        while time.time() - t < 4 and fsm() != 1: time.sleep(.1)
        step("motors relaxed (mode %s)" % fsm(tries=2), t)
        time.sleep(1.5)                                          # let it settle before the restart makes it limp
    except BaseException as e:
        print("PROBLEM:", e, "| damping:", set_fsm(1), flush=True)
    finally:
        t = time.time(); put(ORIG); step("copy originals back", t)
        t = time.time()
        try: restart(); step("restart controller with originals", t)
        except Exception as e: print("PROBLEM after restore:", e, flush=True)
        print("originals in place:", same(ORIG), "| mode now", fsm(tries=3)); print("%6.2f s  TOTAL" % (time.time() - t_start)); print("DONE", flush=True)


if __name__ == "__main__":
    main()
