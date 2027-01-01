"""Where a spot in my own picture is on the floor: metres ahead and to the left of me.  floor.py [lean] u,v [u,v ...]  (pixels of the 1280x720 picture)"""
import math, sys
F, DOWN, UP = 1.02 * 640 / math.radians(73), 17.16, 1.115
def floor(u, v, lean=-3.5):
    x, y = u - 640, v - 360; r = math.hypot(x, y) or 1e-9; s = math.sin(r / F); xc, yc, zc = s * x / r, s * y / r, math.cos(r / F); p = math.radians(DOWN + lean)
    ahead, left, up = zc * math.cos(p) - yc * math.sin(p), -xc, -zc * math.sin(p) - yc * math.cos(p)
    return (ahead * UP / -up, left * UP / -up) if up < -.02 else None
if __name__ == "__main__":
    a = sys.argv[1:]; lean = float(a.pop(0)) if "," not in a[0] else -3.5
    for t in a:
        u, v = map(float, t.split(",")); q = floor(u, v, lean); print(t, "above the horizon" if not q else "%.2f m ahead, %.2f m %s (%.0f deg)" % (q[0], abs(q[1]), "left" if q[1] > 0 else "right", math.degrees(math.atan2(q[1], q[0]))))
