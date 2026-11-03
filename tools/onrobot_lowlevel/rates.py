"""Read-only: rt/lowcmd and rt/lowstate rates over 2 s, plus the leg state."""
import time
from lowlib import *
rc = reader("rt/lowcmd", LowCmd, 1000); rs = reader("rt/lowstate", LowState, 1000)
time.sleep(2.5); rc.take(N=1000); rs.take(N=1000)
nc = ns = 0; ls = None; t0 = time.time()
while time.time() - t0 < 2.0:
    nc += len(rc.take(N=1000)); s = rs.take(N=1000); ns += len(s); ls = s[-1] if s else ls; time.sleep(0.01)
print("lowcmd %.0f Hz  lowstate %.0f Hz" % (nc / 2, ns / 2))
if ls is not None:
    print("mode_machine", ls.mode_machine, "rpy", [round(x, 3) for x in ls.imu_state.rpy])
    print("leg q  ", [round(ls.motor_state[i].q, 3) for i in range(12)])
    print("leg tau", [round(ls.motor_state[i].tau_est, 2) for i in range(12)])
