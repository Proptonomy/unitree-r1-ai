"""The music dips while I talk: AirPlay's sound goes through here on its way to the speaker. /run/r1airplay/duck holds the loudness I want (0..1); runs on the robot, Python 3.8."""
import audioop, os, sys
F, g, want, n = "/run/r1airplay/duck", 1.0, 1.0, 0; i, o = os.open(sys.argv[1], os.O_RDWR), sys.stdout.buffer; left = b""
while True:
    d = left + os.read(i, 4096); k = len(d) - len(d) % 4; left, d = d[k:], d[:k]
    try: want = max(0., min(1., float(open(F).read() or 1)))
    except (OSError, ValueError): want = 1.
    g += max(-.3, min(.06, want - g))      # down in 60 ms, back up in 0.3 s
    if d: o.write(d if g > .99 else audioop.mul(d, 2, g)); o.flush()
