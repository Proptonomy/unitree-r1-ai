"""stand.py: look only.  stand.py --go: stance, 2 s, then Unitree's own get-up (mode 701), followed and timed. Runs ON the robot, robot on its back.
Only with Unitree's own files in the slot, nobody within a metre, and someone in the room with the remote (hold L2 + B > 5 s = emergency stop)."""
import sys, time, json
go = "--go" in sys.argv; sys.argv = ["run_motion.py", "legs_lying"]
sys.path.insert(0, "/root/r1legs"); import run_motion as R

if not R.ready(): sys.exit("NOT READY")
if not go: sys.exit("READY (nothing was moved)")
t = time.time(); c = None
for _ in range(8):
    c = R.set_fsm(4)
    if c[0] == 0: break
    time.sleep(.5)
while time.time() - t < 10 and not (R.fsm() == 4 and R.moving(R.state()) < 0.1): time.sleep(.1)
if R.fsm(tries=2) != 4: print("PROBLEM: no stance, answer", c, "| damping", R.set_fsm(1)); sys.exit("DONE")
R.step("stance", t); time.sleep(2); turn, tip = R.lying(R.state())
if not R.flat(turn, tip): print("PROBLEM: not flat on the back (%.0f, %.0f)" % (turn, tip), "| damping", R.set_fsm(1)); sys.exit("DONE")
t = time.time(); print("          robot's answer to 'get up':", R.set_fsm(701, timeout=.5), flush=True); log, asked, f, up = [], 0, None, None
while time.time() - t < 14:
    m = R.latest(R.r)
    if m is None: time.sleep(.003); continue
    now = time.time() - t; turn, tip = R.lying(m); log.append([round(now, 3), round(turn, 1), round(tip, 1), round(max(abs(x.tau_est) for x in m.motor_state[:12]), 1)] + [round(x.q, 4) for x in m.motor_state[:29]])
    if up is None and tip > 75: up = now
    if now - asked > .5: asked = now; g = R.fsm(); f = g if g is not None else f
    if up is not None and now > up + 3 and f not in (701, None): break
    time.sleep(.003)
json.dump({"cols": "t turn tip tau q0..q28", "log": log}, open(R.H + "last_stand.json", "w"))
print("          upright at %s s, now %.0f deg (90 = standing), strongest leg motor %.0f Nm, mode %s" % (None if up is None else round(up, 1), log[-1][2], max(l[3] for l in log), f)); print("DONE", flush=True)
