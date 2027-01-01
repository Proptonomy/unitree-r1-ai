"""On the robot: a picture from the head camera five times a second, for as long as someone reads: 4 bytes length, the JPEG, and two times of this
computer (asked, answered; 8 bytes each). Without them a picture held up on the way looks fresh when it arrives (31.12.2026: one in ten turns 1.4 s late)."""
import os, struct, sys, time
sys.path.insert(0, "/root/r1exp"); out = os.fdopen(os.dup(1), "wb"); os.dup2(2, 1)
from lowlib import *
import io
try: from PIL import Image
except ImportError: Image = None
def small(b):
    """The camera's own JPEG is 300 kB; five of those a second waited in line on the Wi-Fi (31.12.2026: half of them older than 0.55 s). The same picture at 88 % is about 90 kB and costs 18 ms; at 75 % small faces lost too much (people/small.py)."""
    try:
        im = Image.open(io.BytesIO(b)); g = im.resize((32, 18)).convert("L").tobytes(); dark = sum(g) / len(g) < 60      # in a dark room the extra sharpness shows only grain
        o = io.BytesIO(); im.save(o, "JPEG", quality=68 if dark else 88); return o.getvalue()
    except Exception: return b
a = Api("videohub")
while True:
    rid = int(time.time() * 1e6) & 0x7FFFFFFFFFFF; t = time.time(); b = None
    a.w.write(api.Request_(header=api.RequestHeader_(identity=api.RequestIdentity_(id=rid, api_id=1001), lease=api.RequestLease_(id=0), policy=api.RequestPolicy_(priority=0, noreply=False)), parameter="", binary=[]))
    while time.time() - t < 1 and b is None:
        for s in a.r.take(N=20):
            if hasattr(s, "header") and s.header.identity.id == rid: b = bytes(bytearray(s.binary))
        time.sleep(.004)
    if b and len(b) > 1000: done = time.time(); b = small(b) + struct.pack(">dd", t, done); out.write(len(b).to_bytes(4, "big") + b); out.flush()
    time.sleep(max(0, .2 - (time.time() - t)))
