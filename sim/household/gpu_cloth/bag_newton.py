"""Duvet-in-cover test in NVIDIA Newton (SolverVBD, cloth self-contact), at our MuJoCo resolution or finer.

The cover is the same two-layer sleeve as sim/household/bags.py (5 x 11 grid, joined on both long sides and the closed
end); the duvet a flat 4 x 10 grid inside it, on a bed box. Settle, then pull the cover's opening edge (kinematic
vertices) 0.375 m away from the closed end, which drags the cover along the duvet. Reports containment (duvet vertices
that left the space between the two cover layers) and throughput for N worlds.

    python bag_newton.py --res 1 --worlds 1,64,256,1024
"""
import argparse, json, time
import numpy as np
import warp as wp
import newton
from newton import ParticleFlags

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=int, default=1, help="grid refinement: 1 = our MuJoCo resolution")
ap.add_argument("--worlds", default="1,64,256,1024")
ap.add_argument("--dt", type=float, default=0.0025)
ap.add_argument("--iters", type=int, default=10)
ap.add_argument("--settle", type=float, default=0.5)
ap.add_argument("--pull", type=float, default=1.5)
ap.add_argument("--speed", type=float, default=0.25)
ap.add_argument("--bench-frames", type=int, default=20)
a = ap.parse_args()
wp.init()

BED_TOP = 0.5


def bag_points(size, count, gap):  # as sim/household/bags.py
    (sx, sy), (nx, ny) = size, count
    xs, ys = np.linspace(-sx / 2, sx / 2, nx), np.linspace(-sy / 2, sy / 2, ny)
    pts, top, bot = [], np.zeros((nx, ny), int), np.zeros((nx, ny), int)
    for i in range(nx):
        for j in range(ny):
            seam = i == 0 or i == nx - 1 or j == ny - 1
            top[i, j] = len(pts); pts.append((xs[i], ys[j], 0.0 if seam else gap))
            if seam:
                bot[i, j] = top[i, j]
            else:
                bot[i, j] = len(pts); pts.append((xs[i], ys[j], -gap))
    tris = []
    for grid, flip in ((top, False), (bot, True)):
        for i in range(nx - 1):
            for j in range(ny - 1):
                p, q, r, s = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
                tris += [(p, r, q), (p, s, r)] if flip else [(p, q, r), (p, r, s)]
    return np.array(pts), np.array(tris), top, bot


def grid(size, count):
    (sx, sy), (nx, ny) = size, count
    xs, ys = np.linspace(-sx / 2, sx / 2, nx), np.linspace(-sy / 2, sy / 2, ny)
    P = np.array([(x, y, 0.0) for x in xs for y in ys])
    idx = lambda i, j: i * ny + j
    T = [t for i in range(nx - 1) for j in range(ny - 1)
         for t in ((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)))]
    return P, np.array(T)


r = a.res
cover_count = (4 * r + 1, 10 * r + 1)     # 5 x 11 at res 1
duvet_count = (3 * r + 1, 9 * r + 1)      # 4 x 10 at res 1
CP, CT, ctop, cbot = bag_points((0.86, 2.02), cover_count, 0.035)
DP, DT = grid((0.74, 1.85), duvet_count)
z0 = BED_TOP + 0.05
cover_area, duvet_area = 2 * 0.86 * 2.02, 0.74 * 1.85

w = newton.ModelBuilder()
w.add_shape_box(-1, xform=wp.transform((0, 0, BED_TOP / 2), wp.quat_identity()), hx=0.8, hy=1.2, hz=BED_TOP / 2)
common = dict(rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0, 0, 0), tri_ke=5e3, tri_ka=5e3, tri_kd=1e-3,
              edge_ke=1e-2, edge_kd=1e-3, particle_radius=0.006)
w.add_cloth_mesh(pos=wp.vec3(0, 0, z0), vertices=[wp.vec3(*p) for p in CP], indices=CT.ravel().tolist(),
                 density=0.5 / cover_area, **common)
nC = len(CP)
w.add_cloth_mesh(pos=wp.vec3(0, 0.04, z0), vertices=[wp.vec3(*p) for p in DP], indices=DT.ravel().tolist(),
                 density=0.9 / duvet_area, **common)
nP = w.particle_count
opening = sorted({int(ctop[i, 0]) for i in range(cover_count[0])} | {int(cbot[i, 0]) for i in range(cover_count[0])})


def build(nw):
    b = newton.ModelBuilder()
    b.replicate(w, nw, spacing=(3.0, 0.0, 0.0))   # apart: the self-contact BVH spans all particles
    b.add_ground_plane()
    b.color()
    m = b.finalize()
    m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_mu = 1e4, 1e-2, 0.35
    flags = m.particle_flags.numpy()
    pin = np.array([wi * nP + v for wi in range(nw) for v in opening], dtype=np.int32)
    flags[pin] &= ~ParticleFlags.ACTIVE
    m.particle_flags = wp.array(flags, device=m.device)
    return m, wp.array(pin, dtype=wp.int32)


@wp.kernel
def move_pins(pin: wp.array[wp.int32], v: wp.vec3, dt: float, q0: wp.array[wp.vec3], q1: wp.array[wp.vec3]):
    i = pin[wp.tid()]
    q0[i] = q0[i] + v * dt
    q1[i] = q0[i]


class Sim:
    def __init__(self, nw):
        self.nw = nw
        self.m, self.pin = build(nw)
        self.solver = newton.solvers.SolverVBD(self.m, iterations=a.iters, particle_enable_self_contact=True,
                                               particle_self_contact_radius=0.006, particle_self_contact_margin=0.012)
        self.s0, self.s1, self.ctl = self.m.state(), self.m.state(), self.m.control()
        self.pipe = newton.CollisionPipeline(self.m)
        self.con = self.pipe.contacts()
        self.v = wp.vec3(0, 0, 0)
        self.graphs = {}

    def frame(self, sub=10):
        self.pipe.collide(self.s0, self.con)
        self.solver.rebuild_bvh(self.s0)
        for _ in range(sub):
            self.s0.clear_forces()
            wp.launch(move_pins, dim=self.pin.shape[0], inputs=[self.pin, self.v, a.dt, self.s0.particle_q,
                                                                  self.s1.particle_q])
            self.solver.step(self.s0, self.s1, self.ctl, self.con, a.dt)
            self.s0, self.s1 = self.s1, self.s0

    def run_frame(self):
        key = (self.v[0], self.v[1], self.v[2])
        if key not in self.graphs:   # 10 substeps is even, so s0/s1 are back in place after a frame
            with wp.ScopedCapture() as cap:
                self.frame()
            self.graphs[key] = cap.graph
        wp.capture_launch(self.graphs[key])


def containment(q, nw):
    """Duvet vertices outside the space between the cover's layers (a vertical ray test against each layer)."""
    out, below_top, above_bot = 0, 0, 0
    tri_layers = []
    for layer, flip in ((ctop, False), (cbot, True)):
        L = []
        for i in range(cover_count[0] - 1):
            for j in range(cover_count[1] - 1):
                p, s_, rr, t = layer[i, j], layer[i + 1, j], layer[i + 1, j + 1], layer[i, j + 1]
                L += [(p, s_, rr), (p, rr, t)]
        tri_layers.append(np.array(L))
    for wi in range(nw):
        Q = q[wi * nP:(wi + 1) * nP]
        C, D = Q[:nC], Q[nC:]
        for d in D:
            zs = []
            for L in tri_layers:
                A, B, Cc = C[L[:, 0]], C[L[:, 1]], C[L[:, 2]]
                v0, v1, v2 = B[:, :2] - A[:, :2], Cc[:, :2] - A[:, :2], d[None, :2] - A[:, :2]
                den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
                den = np.where(np.abs(den) < 1e-12, 1e-12, den)
                u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
                v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
                hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
                zs.append((A[hit, 2] + u[hit] * (B[hit, 2] - A[hit, 2]) + v[hit] * (Cc[hit, 2] - A[hit, 2])))
            if len(zs[0]) == 0 or len(zs[1]) == 0:
                out += 1; continue
            zt, zb = zs[0].max(), zs[1].min()
            if d[2] > zt + 0.005:
                below_top += 1
            elif d[2] < zb - 0.005:
                above_bot += 1
    nd = nP - nC
    return dict(duvet_verts=nd * nw, outside_footprint=out, through_top=below_top, through_bottom=above_bot)


res = dict(res=a.res, cover_verts=nC, duvet_verts=nP - nC, tris=len(CT) + len(DT), dt=a.dt, iters=a.iters)
print(json.dumps(res), flush=True)

# physics: one world, settle then pull, check containment every 0.25 s
t0 = time.perf_counter()
S = Sim(1)
print(json.dumps({"build_s": round(time.perf_counter() - t0, 1)}), flush=True)
frame_t = 10 * a.dt
t0 = time.perf_counter()
log, sim_t = [], 0.0
S.v = wp.vec3(0, 0, 0)
for k in range(int(round(a.settle / frame_t))):
    S.run_frame(); sim_t += frame_t
wp.synchronize()
first = time.perf_counter() - t0
S.v = wp.vec3(0, -a.speed, 0)
for k in range(int(round(a.pull / frame_t))):
    S.run_frame(); sim_t += frame_t
    if (k + 1) % max(1, int(round(0.25 / frame_t))) == 0:
        q = S.s0.particle_q.numpy()
        c = containment(q, 1)
        c.update(t=round(sim_t, 2), finite=bool(np.isfinite(q).all()),
                 duvet_y_shift_cm=round(100 * float(q[nC:, 1].mean() - 0.04), 1),
                 cover_y_shift_cm=round(100 * float(q[:nC, 1].mean()), 1))
        log.append(c)
print(json.dumps({"physics": log, "wall_incl_compile_s": round(time.perf_counter() - t0, 1),
                  "settle_wall_incl_compile_s": round(first, 1)}), flush=True)

for nw in [int(x) for x in a.worlds.split(",")]:
    try:
        S = Sim(nw)
        S.v = wp.vec3(0, -a.speed, 0)
        S.run_frame(); wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(a.bench_frames):
            S.run_frame()
        wp.synchronize()
        dt = time.perf_counter() - t0
        steps = a.bench_frames * 10
        q = S.s0.particle_q.numpy()
        print(json.dumps(dict(worlds=nw, substeps_per_s=round(steps / dt, 1),
                              x_realtime_total=round(nw * steps * a.dt / dt, 2),
                              finite=bool(np.isfinite(q).all()))), flush=True)
        del S
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"worlds": nw, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
        break
