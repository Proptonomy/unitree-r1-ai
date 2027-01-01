"""Postures with his weight over his feet: hips, knees and ankles solved so that the soles stay flat where they are, the body leans as asked and the centre of mass stays over the feet (or over one foot)."""
import sys, numpy as np, mujoco; sys.path.insert(0, "/Users/njaleliasson/projects/unitree-r1-ai-floor/tools/floor_motions"); import fw; from posture import REST, legs; from slot import J
from scipy.optimize import least_squares
r = fw.Robot(); m, d, qa = r.m, r.d, r.ids["qa"]; F = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]; LEG = [i for i, n in enumerate(J) if "hip" in n or "knee" in n or "ankle" in n]; lo, hi = r.ids["lim"]; root = m.jnt_bodyid[0]
def pose(pitch, xyz, q):
    d.qpos[:3] = xyz; d.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]; d.qpos[qa] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    return d.xpos[F].copy(), d.xmat[F].reshape(2, 3, 3).copy(), d.subtree_com[root].copy()
P0 = least_squares(lambda p: [pose(p[0], [0, 0, .73], REST)[1][0][2, 0]], [0.03]).x[0]; f0, R0, c0 = pose(P0, [0, 0, .73], REST); mid = f0.mean(0)
def solve(lean=0., drop=0., sway=0., lift=0., x0=None):
    """lean rad, drop m, sway -1..1 (1 = weight over the left foot), lift m (the foot that carries nothing). -> joint offsets, how well it fits"""
    side = 1 if sway < 0 else 0; want = f0.copy(); want[1 - side, 2] += lift; com = np.array([c0[0], c0[1] + abs(sway) * (f0[side, 1] - c0[1])])
    def err(v):
        q = REST.copy(); q[LEG] += v[3:]; f, R, c = pose(P0 + lean, v[:3], q); e = []
        for i in (0, 1): e += list((f[i] - want[i]) * 20) + list((R[i] - R0[i]).ravel()[[1, 2, 5]] * 8)
        over = np.maximum(0, lo - q + .03) + np.maximum(0, q - hi + .03); return np.array(e + list((c[:2] - com) * 30) + [(v[2] - .73 + drop) * (20 if lift == 0 else 4)] + list(over[LEG] * 20) + list(v[3:] * .02))
    s = least_squares(err, np.r_[0, 0, .73 - drop, np.zeros(12)] if x0 is None else x0, max_nfev=200); off = np.zeros(20); off[LEG] = s.x[3:]; return off, s.x, np.abs(err(s.x)[:12]).max() / 20, np.abs(err(s.x)[12:14]).max() / 30
if __name__ == "__main__":
    n = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]; print("rest pitch %.3f, weight %.1f cm ahead of the ankles, feet %.1f cm apart" % (P0, 100 * (c0[0] - mid[0]), 100 * (f0[0, 1] - f0[1, 1])))
    for a in (dict(drop=.1), dict(drop=.21), dict(lean=.3), dict(drop=.21, lean=.3), dict(drop=.15, lean=.5), dict(sway=.8), dict(drop=.12, sway=.8), dict(sway=1, lift=.05), dict(sway=1, lift=.15), dict(sway=-1, lift=.15)):
        o, x, e1, e2 = solve(**a); print(a, "| fits within %.1f mm, weight within %.1f mm |" % (1e3 * e1, 1e3 * e2), " ".join("%s %.2f/%.2f" % (k, o[J.index("left_" + k)], o[J.index("right_" + k)]) for k in n))
