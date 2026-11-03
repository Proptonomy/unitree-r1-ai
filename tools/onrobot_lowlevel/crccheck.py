"""Read-only: does our CRC match the controller's rt/lowcmd (is it plain with a valid CRC, or encrypted)?"""
import time
from lowlib import *
r = reader("rt/lowcmd", LowCmd, depth=20)
time.sleep(2.5); r.take(N=500); time.sleep(0.2)
ok = n = 0
for s in r.take(N=20):
    n += 1; ok += (lowcmd_crc(s) == s.crc)
print("lowcmd samples", n, "crc matches", ok, "motors", len(s.motor_cmd), "reserve", len(s.reserve))
t = time.perf_counter(); [lowcmd_crc(s) for _ in range(20)]; print("crc %.2f ms" % ((time.perf_counter() - t) / 20 * 1e3))
