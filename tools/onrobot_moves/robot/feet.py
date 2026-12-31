"""How far the body has moved, felt through the legs: the foot on the floor stands still, so the joint angles tell how the body moves over it."""
import math
C, N = .9763, .21644                                                                      # the hip's built-in tilt (half-angle cos, sin)
LEG = lambda s: (((.0325, s * .07047, -.09024), -s * 2 * math.atan2(N, C), 1), ((.0248, s * .045, -.053), s * 2 * math.atan2(N, C), 0), ((-.01945, -s * .0006, -.0618), 0, 2),
                 ((-.02315, s * .01866, -.1593), 0, 1), ((-.01681, -s * .02058, -.30917), 0, 1), ((0, 0, 0), 0, 0))     # to the next joint, tilt about x, axis it turns about
SOLE = [(x, y, -.055) for x in (-.04, .115) for y in (-.025, .025)]                       # corners of the sole, from the ankle


def turned(v, axis, a):
    c, s = math.cos(a), math.sin(a); i, j = (axis + 1) % 3, (axis + 2) % 3; w = list(v); w[i], w[j] = c * v[i] - s * v[j], s * v[i] + c * v[j]; return w


def corners(q, quat):
    """The eight sole corners seen from the pelvis, level with the floor. q: 12 leg joints (left, right), quat: the IMU's w x y z."""
    w, x, y, z = quat; out = []
    R = ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
    for side, s in enumerate((1, -1)):
        for p in SOLE:
            v = list(p)
            for (at, tilt, axis), a in reversed(list(zip(LEG(s), q[6 * side:6 * side + 6]))):
                v = turned(turned(v, axis, a), 0, tilt); v = [b + c for b, c in zip(v, at)]
            out.append([sum(r * c for r, c in zip(row, v)) for row in R])
    return out


class Feet:
    def __init__(self): self.x = self.y = 0.0; self.old = None
    def feel(self, q, quat):
        new = corners(q, quat)
        if self.old:
            low = min(c[2] for c in new); on = [i for i, c in enumerate(new) if c[2] < low + .004]
            self.x += sum(self.old[i][0] - new[i][0] for i in on) / len(on); self.y += sum(self.old[i][1] - new[i][1] for i in on) / len(on)
        self.old = new; return self.x, self.y
