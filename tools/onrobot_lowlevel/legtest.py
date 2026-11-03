"""Small leg moves in Debug Mode, robot hanging in the frame. Plain rt/lowcmd with CRC at 200 Hz.
Hips/knees: PD on the measured start pose (gains ramp in), then one joint at a time moves a little and back.
Ankles, waist, arms: damping only. Any breach -> damping (kp 0, kd 2) for 1 s, then stop publishing.
Usage: legtest.py [--dry-run] [--log out.csv]"""
import math, sys, time, csv
from lowlib import *

DRY = "--dry-run" in sys.argv
LOG = sys.argv[sys.argv.index("--log") + 1] if "--log" in sys.argv else "/root/r1exp/legtest.csv"
HZ = 200.0
NAMES = ["L_hip_p", "L_hip_r", "L_hip_y", "L_knee", "L_ank_p", "L_ank_r", "R_hip_p", "R_hip_r", "R_hip_y", "R_knee", "R_ank_p", "R_ank_r"]
KP = [40, 40, 30, 40, 0, 0, 40, 40, 30, 40, 0, 0]
KD = [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0]
# (joint, offset rad): knee + = bend; hip pitch - = leg forward (URDF)
MOVES = [(3, 0.30), (9, 0.30), (0, -0.20)]
RAMP, MOVE_S, HOLD_S = 1.5, 2.0, 1.0
MAX_ERR, MAX_TAU, MAX_DQ, MAX_SWING, STALE = 0.35, 20.0, 4.0, 0.15, 0.05

rs = reader("rt/lowstate", LowState, 50)
w = None if DRY else writer("rt/lowcmd", LowCmd)
time.sleep(2.5)
st = None; t0 = time.time()
while st is None and time.time() - t0 < 3: st = latest(rs); time.sleep(0.01)
assert st is not None, "no lowstate"
q0 = [st.motor_state[i].q for i in range(12)]
rpy0 = list(st.imu_state.rpy); mm = st.mode_machine
assert all(math.isfinite(x) for x in q0)
print("start q", [round(x, 3) for x in q0], "mode_machine", mm, "dry" if DRY else "LIVE")

# schedule: ramp, then for each move: out (cos), hold, back (cos), hold
plan = [("ramp", RAMP, None)]
for j, d in MOVES: plan += [("out", MOVE_S, (j, d)), ("hold", HOLD_S, (j, d)), ("back", MOVE_S, (j, d)), ("rest", HOLD_S, (j, 0.0))]
T_END = sum(p[1] for p in plan)

def targets(t):
    qd = list(q0); gain = 1.0; tt = t
    for name, dur, arg in plan:
        if tt < dur:
            s = 0.5 - 0.5 * math.cos(math.pi * tt / dur)
            if name == "ramp": gain = s
            elif name == "out": qd[arg[0]] += arg[1] * s
            elif name == "hold": qd[arg[0]] += arg[1]
            elif name == "back": qd[arg[0]] += arg[1] * (1 - s)
            return qd, gain, name
        tt -= dur
    return qd, 1.0, "end"

def make(qd, gain, damp_only=False):
    m = LowCmd(); m.mode_pr = 0; m.mode_machine = mm
    for i, c in enumerate(m.motor_cmd):
        c.dq = 0.0; c.tau = 0.0
        if i < 12:
            c.mode = 1; c.q = float(qd[i]); c.kp = 0.0 if damp_only else float(KP[i] * gain); c.kd = 2.0 if damp_only else float(KD[i])
        elif i < 29:
            c.mode = 1; c.q = 0.0; c.kp = 0.0; c.kd = 0.5
        else:
            c.mode = 0; c.q = 0.0; c.kp = 0.0; c.kd = 0.0
    m.crc = lowcmd_crc(m)
    return m

f = open(LOG, "w", newline=""); log = csv.writer(f)
log.writerow(["t", "phase", "gain"] + ["qd_" + n for n in NAMES] + ["q_" + n for n in NAMES] + ["tau_" + n for n in NAMES])
reason = None; t_start = time.time(); nxt = t_start; last_state = time.time(); n = 0
try:
    while True:
        t = time.time() - t_start
        if t > T_END: break
        s = latest(rs)
        if s is not None: st = s; last_state = time.time()
        if time.time() - last_state > STALE: reason = "state stale"; break
        qd, gain, phase = targets(t)
        q = [st.motor_state[i].q for i in range(12)]; dq = [st.motor_state[i].dq for i in range(12)]
        tau = [st.motor_state[i].tau_est for i in range(12)]; rpy = list(st.imu_state.rpy)
        if not all(math.isfinite(x) for x in q + dq + tau + rpy): reason = "non-finite state"; break
        for i in range(12):
            if KP[i] and gain > 0.5 and abs(q[i] - qd[i]) > MAX_ERR: reason = "tracking %s %.2f" % (NAMES[i], q[i] - qd[i])
            if abs(tau[i]) > MAX_TAU: reason = "torque %s %.1f" % (NAMES[i], tau[i])
            if abs(dq[i]) > MAX_DQ: reason = "speed %s %.1f" % (NAMES[i], dq[i])
        if max(abs(rpy[k] - rpy0[k]) for k in range(3)) > MAX_SWING: reason = "body swing"
        if reason: break
        m = make(qd, gain)
        if w is not None: w.write(m)
        if n % 10 == 0: log.writerow(["%.3f" % t, phase, "%.2f" % gain] + ["%.4f" % x for x in qd] + ["%.4f" % x for x in q] + ["%.2f" % x for x in tau])
        if DRY and n % 200 == 0: print("%.1f s %s gain %.2f knee L qd %.3f" % (t, phase, gain, qd[3]))
        n += 1; nxt += 1 / HZ; time.sleep(max(0.0, nxt - time.time()))
except KeyboardInterrupt:
    reason = "interrupted"
finally:
    # wind down: gains to 0 over 0.5 s with damping, then 0.5 s damping only, then stop publishing
    t1 = time.time()
    while time.time() - t1 < 1.0:
        a = max(0.0, 1 - (time.time() - t1) / 0.5)
        s = latest(rs); st = s or st
        q = [st.motor_state[i].q for i in range(12)]
        if w is not None: w.write(make(q, a, damp_only=(a == 0)))
        time.sleep(1 / HZ)
    f.close()
    print("done:", reason or "completed", "| %d cycles, %.1f s, %.0f Hz" % (n, time.time() - t_start, n / max(1e-3, t1 - t_start)))
