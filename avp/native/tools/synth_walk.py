"""A person who isn't there: a head walking a fixed route, written as a tracks.avp, so Python and Swift can be run on exactly the same walk.

    sim/household/.venv/bin/python avp/native/tools/synth_walk.py <out.avp>

Starts facing -z (heading 0), because avp/mac's walking wiring reads the head in ARKit's axes as they are.
"""

import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mac"))
import wire  # noqa: E402

LEGS = [(2, 0, 0), (5, 0.6, 0), (2, 0, 0), (3, 0.5, 0.4), (2, 0, 0), (3, -0.3, 0), (2, 0, 0), (2, 0, math.pi / 4), (3, 0, 0), (4, 0.4, 0), (3, 0, 0)]    # seconds, m/s, rad/s


def main():
    x = z = heading = t = 0.0
    dt = 1 / 90
    out = bytearray()
    seq = 0
    for seconds, speed, turn in LEGS:
        for _ in range(int(seconds / dt)):
            heading += turn * dt
            x += -math.sin(heading) * speed * dt
            z += -math.cos(heading) * speed * dt
            t += dt
            seq += 1
            packet = wire.encode(wire.HEAD, t, struct.pack("<7f", x, 1.6, z, 0, math.sin(heading / 2), 0, math.cos(heading / 2)), source=wire.SYNTHETIC, tracked=1, seq=seq)
            out += struct.pack("<H", len(packet)) + packet
    Path(sys.argv[1]).write_bytes(out)
    print(f"{t:.1f} s, ended at ({x:.2f}, {z:.2f}), heading {math.degrees(heading):.0f} deg")


if __name__ == "__main__":
    main()
