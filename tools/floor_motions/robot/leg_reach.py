"""Where a lifted leg ends up, and whether that is a place for it. Plain Python, runs on the robot (live_posture.py) and on the Mac. The numbers are the joint positions of the R1 model and the lifted pose of ../../posture_rl."""
import math
REACH = (.7, .35, .5, .9, .45, .25); NEAR, LOW, SPARE = .13, .05, .03          # m between the feet and shins (centre lines), m from the floor to the sole, rad left to the end of a joint: as in training (env.bank)
LEG = {
    'left': dict(chain=[([0.0325, 0.07047, -0.09024], [1.0, -0.0, 0.0, 0.0, 0.90631, 0.42262, -0.0, -0.42262, 0.90631], [0.0, 1.0, 0.0]), ([0.0248, 0.045, -0.053], [1.0, 0.0, 0.0, 0.0, 0.90631, -0.42262, 0.0, 0.42262, 0.90631], [1.0, 0.0, 0.0]), ([-0.01945, -0.0006, -0.0618], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0]), ([-0.02315, 0.01866, -0.1593], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), ([-0.01681, -0.02058, -0.30917], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0])],
                  lifted=[-1.05291, -0.02466, -0.62231, 1.45321, -0.53872, -0.25352], other=[-0.19608, 0.19539, 0.05342, 0.12163, 0.06469, -0.19291], lo=[-2.93215, -1.0472, -2.7402, -0.17453, -0.87266, -0.2618], hi=[2.54818, 1.74533, 2.7402, 2.42601, 0.57596, 0.2618],
                  balls=[[-0.04, 0.025, -0.045], [-0.04, -0.025, -0.045], [0.115, 0.025, -0.045], [0.115, -0.025, -0.045]]),
    'right': dict(chain=[([0.0325, -0.07047, -0.09024], [1.0, 0.0, 0.0, 0.0, 0.90631, -0.42262, 0.0, 0.42262, 0.90631], [0.0, 1.0, 0.0]), ([0.0248, -0.045, -0.053], [1.0, -0.0, 0.0, 0.0, 0.90631, 0.42262, -0.0, -0.42262, 0.90631], [1.0, 0.0, 0.0]), ([-0.01945, 0.0006, -0.0618], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0]), ([-0.02315, -0.01866, -0.1593], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), ([-0.01681, 0.02058, -0.30917], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0])],
                  lifted=[-1.05364, 0.02584, 0.62173, 1.45476, -0.53902, 0.25342], other=[-0.20069, -0.19413, -0.05485, 0.1294, 0.06129, 0.19147], lo=[-2.93215, -1.74533, -2.7402, -0.17453, -0.87266, -0.2618], hi=[2.54818, 1.0472, 2.7402, 2.42601, 0.57596, 0.2618],
                  balls=[[-0.04, 0.025, -0.045], [-0.04, -0.025, -0.045], [0.115, 0.025, -0.045], [0.115, -0.025, -0.045]]),
}


def mul(a, b): return [sum(a[3 * i + k] * b[3 * k + j] for k in range(3)) for i in range(3) for j in range(3)]
def at(R, p, v): return [p[i] + sum(R[3 * i + k] * v[k] for k in range(3)) for i in range(3)]


def turn(a, q):
    c, s, (x, y, z) = math.cos(q), math.sin(q), a; d = 1 - c; return [c + x * x * d, x * y * d - z * s, x * z * d + y * s, y * x * d + z * s, c + y * y * d, y * z * d - x * s, z * x * d - y * s, z * y * d + x * s, c + z * z * d]


def points(side, q):
    """Knee, ankle and the lowest point of the sole, seen from the hips, for the six joint angles of that leg."""
    R, p, knee = [1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0], None
    for n, ((pos, rot, axis), a) in enumerate(zip(LEG[side]["chain"], q)):
        p = at(R, p, pos); R = mul(mul(R, rot), turn(axis, a)); knee = p if n == 3 else knee
    return knee, p, min(at(R, p, b)[2] for b in LEG[side]["balls"])


def problem(side, v):
    """None when the lifted leg (side) can be at v (-1..1 of REACH for its six joints), else the reason."""
    L, o = LEG[side], "left" if side == "right" else "right"; q = [a + x * r for a, x, r in zip(L["lifted"], v, REACH)]
    for n, a, lo, hi, l in zip(("hip", "out", "twist", "knee", "toes", "edge"), q, L["lo"], L["hi"], L["lifted"]):
        if not min(lo + SPARE, l) <= a <= max(hi - SPARE, l): return "%s goes past the end of that joint" % n
    knee, foot, sole = points(side, q); knee2, foot2, floor = points(o, L["other"]); near = min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in (knee, foot) for b in (knee2, foot2))
    if near < NEAR: return "the legs come within %.0f cm of each other" % (100 * near)
    if sole - floor < LOW: return "the foot is only %.0f cm up" % (100 * (sole - floor))


def way(side, a, b):
    """The same for the whole way from a to b, all joints at the same share of their reach per second as live_posture.py moves them."""
    a = list(a)
    while True:
        p = problem(side, a)
        if p or a == list(b): return p
        a = [x + max(-.05, min(.05, y - x)) for x, y in zip(a, b)]
