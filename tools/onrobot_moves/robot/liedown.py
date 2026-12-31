"""liedown.py: look only.  liedown.py --go: from walking mode, Unitree's own lie-down onto the back (mode 702), followed and timed. Runs ON the robot.
Needs 1.3 m free behind the robot, nobody within a metre, Unitree's own files in the slot. It isn't interrupted on the way: letting go halfway would be a fall."""
import sys, time, json
go = "--go" in sys.argv; sys.argv = ["run_motion.py", "legs_lying"]
sys.path.insert(0, "/root/r1legs"); import run_motion as R

m = R.state(); turn, tip = R.lying(m); f = R.fsm(tries=2)
checks = [("Unitree's own files are in the slot", R.same(R.ORIG)), ("standing (%.0f deg)" % tip, tip > 78), ("walking mode (%s)" % f, f == 830), ("standing still", R.moving(m) < .8)]
for k, v in checks: print("ok  " if v else "NO  ", k, flush=True)
if not all(v for _, v in checks): sys.exit("NOT READY")
if not go: sys.exit("READY (nothing was moved)")
t = time.time(); print("answer to 'lie down':", R.set_fsm(702, timeout=.5), flush=True); log, asked, f, down, hit = [], 0, None, None, 0.0
while time.time() - t < 14:
    m = R.latest(R.r)
    if m is None: time.sleep(.003); continue
    now = time.time() - t; turn, tip = R.lying(m); a = m.imu_state.accelerometer; g = (a[0] ** 2 + a[1] ** 2 + a[2] ** 2) ** .5 / 9.81; hit = max(hit, g)
    log.append([round(now, 3), round(turn, 1), round(tip, 1), round(max(abs(x.tau_est) for x in m.motor_state[:12]), 1), round(g, 2)] + [round(x.q, 4) for x in m.motor_state[:29]])
    if down is None and tip < 20: down = now
    if now - asked > .5: asked = now; k = R.fsm(); f = k if k is not None else f
    if down is not None and f in (0, 1) and now > down + 1: break
    if down is None and now > 4 and f == 830: print("PROBLEM: it stayed in walking mode"); break
    time.sleep(.003)
json.dump({"cols": "t turn tip tau g q0..q28", "log": log}, open(R.H + "last_liedown.json", "w"))
print("on its back at %s s, now turned %.0f, head end %.0f deg up, strongest leg motor %.0f Nm, hardest bump %.1f g, mode %s" % (None if down is None else round(down, 1), log[-1][1], log[-1][2], max(l[3] for l in log), hit, f)); print("DONE", flush=True)
