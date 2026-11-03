"""Emulate the remote's Debug Mode combo on rt/wirelesscontroller: L2+R2 held 3 s, release, L2+A 1 s, release."""
import time
from lowlib import *
from unitree_dds_wrapper.idl import unitree_go
WC = unitree_go.msg.dds_.WirelessController_
w = writer("rt/wirelesscontroller", WC)
R2, L2, A = 1 << 4, 1 << 5, 1 << 8
time.sleep(2.5)
def hold(keys, s):
    t = time.time()
    while time.time() - t < s:
        w.write(WC(lx=0.0, ly=0.0, rx=0.0, ry=0.0, keys=keys)); time.sleep(0.05)
hold(0, 0.5); hold(L2 | R2, 3.0); hold(0, 0.8); hold(L2 | A, 1.0); hold(0, 1.0)
print("combo sent")
