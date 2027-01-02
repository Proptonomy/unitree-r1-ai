"""The nominal postures: joint offsets from inverse kinematics plus the motor torque each pose needs, fitted by a small polynomial.

p = [lean 0..1, crouch 0..1, shift -1..1 (1 = weight over the left foot), left foot up 0..1, right foot up 0..1]
off_q(p): where the joints should be, relative to REST. off_t(p): what to ask of the PD loop so they get there (off_q + torque / KP).
Both are polynomial(p) @ coefficients, so numpy, jax and ONNX compute the same numbers. Writes assets/poses.npz and assets/r1_posture.xml.
IK idea from the parent project (soles flat, lean as asked, centre of mass over the feet or over one foot).

    .venv/bin/python nominal.py
"""
import itertools, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "floor_motions"))
LEAN, DROP, UP = 0.30, 0.21, 0.16
MONO = [c for d in (1, 2, 3) for c in itertools.combinations_with_replacement(range(5), d)
        if not ({3, 4} <= set(c)) and not (1 in c and ({3, 4} & set(c)))]      # never both feet up, never crouch and lift together


def basis(xp, p): return xp.stack([xp.prod(p[..., list(c)], axis=-1) if False else _mul(p, c) for c in MONO], -1)
def _mul(p, c):
    out = p[..., c[0]]
    for i in c[1:]: out = out * p[..., i]
    return out


def main():
    import fw
    from posture import REST, KP, KD
    from slot import J, LIMIT
    r = fw.Robot(); m, d, qa, va = r.m, r.d, r.ids["qa"], r.ids["va"]; root = m.jnt_bodyid[0]
    F = [m.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    LEG = np.array([i for i, n in enumerate(J) if "hip" in n or "knee" in n or "ankle" in n]); lo, hi = r.ids["lim"]

    def pose(pitch, xyz, q):
        d.qpos[:3] = xyz; d.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]; d.qpos[qa] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        return d.xpos[F].copy(), d.xmat[F].reshape(2, 3, 3).copy(), d.subtree_com[root].copy()
    P0 = least_squares(lambda p: [pose(p[0], [0, 0, .73], REST)[1][0][2, 0]], [0.03]).x[0]; f0, R0, c0 = pose(P0, [0, 0, .73], REST); mid = f0.mean(0)

    def solve(p, x0):
        lean, drop, sway, lift = p[0] * LEAN, p[1] * DROP + .025 * p[2] ** 2, p[2], UP * max(p[3], p[4]); side = 1 if sway < 0 else 0; want = f0.copy()
        want[0, 2] += UP * p[3]; want[1, 2] += UP * p[4]; com = np.array([c0[0], mid[1] + abs(sway) * (f0[side, 1] - mid[1])])
        def err(v):
            q = REST.copy(); q[LEG] += v[3:]; f, R, c = pose(P0 + lean, v[:3], q); e = []
            for i in (0, 1): e += list((f[i] - want[i]) * 20) + list((R[i] - R0[i]).ravel()[[1, 2, 5]] * 8)
            over = np.maximum(0, lo - q + .01) + np.maximum(0, q - hi + .01)
            return np.array(e + list((c[:2] - com) * 30) + [(v[2] - .73 + drop) * (20 if lift == 0 else 6)] + list(over[LEG] * 20) + list(v[3:] * .02))
        s = least_squares(err, x0, max_nfev=60); off = np.zeros(20); off[LEG] = s.x[3:]; e = err(s.x); return off, s.x, np.abs(e[:12]).max() / 20

    def torque(x, off, swing):
        """Static joint torque: gravity, held by the foot or feet on the floor, forces preferred to moments."""
        lean = None; d.qvel[:] = 0; mujoco.mj_forward(m, d); g = d.qfrc_bias.copy(); A = []
        for i in (0, 1):
            if swing == i: continue
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); point = d.xpos[F[i]] + d.xmat[F[i]].reshape(3, 3) @ [.0375, 0, -.055]
            mujoco.mj_jac(m, d, jp, jr, point, F[i]); A += [jp, jr / 20]
        A = np.vstack(A); w = np.linalg.lstsq(A[:, :6].T, g[:6], rcond=None)[0]; return (g - A.T @ w)[va]

    S, Q, T, worst = [], [], [], 0
    pts = [(l, c, s, 0, 0) for l in (0, .5, 1) for c in (0, .33, .67, 1) for s in (-1, -.5, -.25, 0, .25, .5, 1) if not (abs(s) == 1 and c > .5)]
    pts += [(l, 0, sg * s, u if sg < 0 else 0, u if sg > 0 else 0) for l in (0, .5, 1) for s in (.6, .8, 1) for u in (.15, .5, 1) for sg in (-1, 1)]
    base = None
    for p in [(0, 0, 0, 0, 0)] + pts:
        x0 = np.r_[0, 0, .73 - DROP * p[1], np.zeros(12)]; x0[3:] = [(-.75 if "hip_pitch" in J[i] else 1.3 if "knee" in J[i] else -.5 if "ankle_pitch" in J[i] else 0) * (p[1] if p[1] else p[3] if "left" in J[i] else p[4]) for i in LEG]
        off, x, e = solve(p, x0); t = torque(x, off, 0 if p[3] else 1 if p[4] else None)
        if base is None: base = t
        if e > .01: print("poor fit", p, "%.0f mm" % (1e3 * e)); 
        S.append(p); Q.append(off); T.append(off + (t - base) / KP); worst = max(worst, np.abs(t / LIMIT).max())
    S, Q, T = np.array(S, float), np.array(Q), np.array(T); X = basis(np, S); W = np.ones(len(S)); W[0] = 20
    fit = lambda Y: np.linalg.solve((X * W[:, None]).T @ X + 1e-4 * np.eye(X.shape[1]), (X * W[:, None]).T @ Y)
    cq, ct = fit(Q), fit(T); print("%d poses, %d terms, fit error q max %.3f rms %.4f | t max %.3f rms %.4f | largest static torque %.0f %%" % (len(S), X.shape[1], np.abs(X @ cq - Q).max(), (X @ cq - Q).std(), np.abs(X @ ct - T).max(), (X @ ct - T).std(), 100 * worst))
    (HERE / "assets").mkdir(exist_ok=True); np.savez(HERE / "assets/poses.npz", cq=cq.astype(np.float32), ct=ct.astype(np.float32), J=np.array(J), REST=REST, KP=KP, KD=KD, LIMIT=LIMIT, LO=lo, HI=hi, P0=P0)
    for p in ((0, 1, 0, 0, 0), (1, 1, 0, 0, 0), (0, 0, 1, 0, 1)):
        i = [tuple(s) for s in S].index(tuple(map(float, p))); print(p); [print("   %-20s q %+.2f  t %+.2f" % (J[j], Q[i, j], T[i, j])) for j in LEG]


def training_xml():
    """The judge's robot without meshes: same masses, joints and the same four contact balls per sole, as explicit floor pairs."""
    from model import SCENE
    from posture import KP, KD
    from slot import J, LIMIT
    s = mujoco.MjSpec.from_file(str(SCENE))
    for g in list(s.geoms):
        if g.type != mujoco.mjtGeom.mjGEOM_SPHERE and g.name != "floor": s.delete(g)
    for x in list(s.meshes): s.delete(x)
    for x in list(s.materials): s.delete(x)
    for x in list(s.textures): s.delete(x)
    for a in list(s.actuators): s.delete(a)
    for x in list(s.sensors): s.delete(x)
    for x in list(s.keys): s.delete(x)
    f = next(g for g in s.geoms if g.name == "floor"); f.material = ""; f.contype = f.conaffinity = 0
    for side in ("left", "right"):
        b = s.body(side + "_ankle_roll_link"); k = 0
        for g in s.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and g.parent.name == b.name:
                g.name = "%s_foot_%d" % (side, k); k += 1; g.contype = g.conaffinity = 0; g.mass = 0
                s.add_pair(name="floor_" + g.name, geomname1="floor", geomname2=g.name, condim=3, friction=[1, 1, .005, .0001, .0001])
        assert k == 4, k; b.add_site(name=side + "_sole", pos=[.0375, 0, -.055], size=[.01] * 3)
    o = s.option; o.timestep = .004; o.iterations, o.ls_iterations = 4, 6; o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST; o.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    for j, n in enumerate(J):
        a = s.add_actuator(name=n, target=n + "_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT); a.set_to_position(kp=float(KP[j]), kv=float(KD[j])); a.forcelimited = True; a.forcerange = [-LIMIT[j], LIMIT[j]]; a.ctrllimited = False
    s.meshdir = ""; m = s.compile(); xml = s.to_xml(); (HERE / "assets/r1_posture.xml").write_text(xml); m = mujoco.MjModel.from_xml_string(xml)
    print("training model: mass %.3f, nq %d, nu %d, pairs %d, geoms %d" % (m.body_subtreemass[0], m.nq, m.nu, m.npair, m.ngeom))


if __name__ == "__main__": main(); training_xml()
