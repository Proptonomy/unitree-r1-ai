"""On the robot: a picture from the head camera five times a second, for as long as someone reads: 4 bytes length, the JPEG, and two times of this
computer (asked, answered; 8 bytes each). Without them a picture held up on the way looks fresh when it arrives (31.12.2026: one in ten turns 1.4 s late)."""
import os, struct, sys, time
sys.path.insert(0, "/root/r1exp"); out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1)
from lowlib import *
a = Api("videohub")
while True:
    rid = int(time.time() * 1e6) & 0x7FFFFFFFFFFF; t = time.time(); b = None
    a.w.write(api.Request_(header=api.RequestHeader_(identity=api.RequestIdentity_(id=rid, api_id=1001), lease=api.RequestLease_(id=0), policy=api.RequestPolicy_(priority=0, noreply=False)), parameter="", binary=[]))
    while time.time() - t < 1 and b is None:
        for s in a.r.take(N=20):
            if hasattr(s, "header") and s.header.identity.id == rid: b = bytes(bytearray(s.binary))
        time.sleep(.004)
    if b and len(b) > 1000: b += struct.pack(">dd", t, time.time()); out.write(len(b).to_bytes(4, "big") + b); out.flush()
    time.sleep(max(0, .2 - (time.time() - t)))
