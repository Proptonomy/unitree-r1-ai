"""Everything his body reports, every message (about 1000 a second; the queue holds 4 s, so a pause of this program loses nothing): gyro, tilt, acceleration, and angle, speed and torque of the twelve leg motors. Only listens, moves nothing. Runs ON the robot.

record.py SECONDS NAME      -> logs/NAME.npz: t (s, clock of this computer), gyro, quat (w x y z), acc, q, dq, tau (left leg first: hip pitch, roll, yaw, knee, ankle pitch, roll)
Start it before a lift and let it run out; live_posture.py goes on beside it. Times are the same clock as the t0 in last_posture.json.
"""
import gc, os, sys, time
import numpy as np
sys.path.insert(0, "/root/r1exp"); import lowlib as L
SEC, NAME = min(float(sys.argv[1]), 120), os.path.basename(sys.argv[2]); HERE = os.path.dirname(os.path.abspath(__file__)) + "/logs/"
gc.disable(); r = L.reader("rt/lowstate", L.LowState, 4000); rows = []; end = time.time() + SEC
while time.time() < end:
    got = r.take(400); now = time.time()
    for m in got:
        if not hasattr(m, "imu_state"): continue
        i, j = m.imu_state, m.motor_state; rows.append([now, m.tick, *i.gyroscope, *i.quaternion, *i.accelerometer, *[c.q for c in j[:12]], *[c.dq for c in j[:12]], *[c.tau_est for c in j[:12]]])
    time.sleep(.004)
if not rows: sys.exit("NOTHING heard from his body")
X = np.array(rows, float); tick = X[:, 1]; X[:, 0] = np.median(X[:, 0] - tick / 1000) + tick / 1000          # his own millisecond counter gives the even spacing, our clock the start
os.makedirs(HERE, exist_ok=True); np.savez_compressed(HERE + NAME + ".npz", t=X[:, 0], gyro=X[:, 2:5], quat=X[:, 5:9], acc=X[:, 9:12], q=X[:, 12:24], dq=X[:, 24:36], tau=X[:, 36:48])
d = np.diff(tick); print("%d messages in %.1f s, %.0f a second, longest gap %.0f ms, gyro shake %.4f rad/s -> %s\nDONE" % (len(X), SEC, len(X) / max(1e-3, (tick[-1] - tick[0]) / 1000), d.max(), X[:, 2:5].std(0).max(), HERE + NAME + ".npz"))
