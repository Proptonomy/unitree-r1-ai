"""The pillow bench (sim/household/pillow_bench.py) in many worlds at once on the GPU (MuJoCo Warp), with the same
verbs: wrists placed directly (mocap), the Dex5 fingers PD-driven to a pose, cloth pinched by the bench's own
inactive `connect` equalities (nearest points, anchored where they are, sliding past manip.SLIP_N per point or
manip.FIST_N per hand exactly as manip.Pinch.slip), the pillow held by its weld. Every world can take its own
parameters (here: the stroke length of pillow_bench.demo_off).

It runs the exported model (export_bench.py), so the GPU and the CPU step the identical .mjb. The same driver also
runs on CPU MuJoCo (--engine cpu): that is the reference the GPU results are checked against (--cpu-check), and on
the Mac it reproduces pillow_bench.Bench step for step (--vs-bench).

    run_pc.sh --model out/gpu/pillow_on batch_bench.py models/pillow_on --worlds 256 --cpu-check 2
    sim/household/.venv/bin/python gpu_cloth/batch_bench.py out/gpu/pillow_on --engine cpu --worlds 1 --vs-bench
"""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import mujoco
import numpy as np

HH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HH)
import bags         # noqa: E402
import linen as L   # noqa: E402

EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)


def load(stem: str):
    m = mujoco.MjModel.from_binary_path(stem + ".mjb")
    st = np.load(stem + ".npz")
    with open(stem + ".json") as fh:
        meta = json.load(fh)
    m.eq_data[:] = st["eq_data"]
    return m, st, meta


def start_data(m, st) -> mujoco.MjData:
    d = mujoco.MjData(m)
    for k in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat", "eq_active"):
        getattr(d, k)[:] = st[k]
    mujoco.mj_forward(m, d)
    return d


def stiffen_cloth_contacts(m, dup: float):
    """A copy of m whose cloth contacts are as stiff as CPU MuJoCo's duplicated ones: CPU MuJoCo makes one contact per
    (triangle, geom), so a cloth vertex resting on a box gets about `dup` identical rows (measured 4-5x); MuJoCo Warp
    keeps one per point. `dup` identical rows act like one row with its regularizer R divided by `dup`; R scales with
    (1 - d) / d (d = the solimp impedance), so d is raised to match. Applied to the cloth's solimp and to the solimp of
    every geom whose priority wins over a cloth (those decide the mixed contact)."""
    import copy
    m = copy.deepcopy(m)

    def harden(si):
        for j in (0, 1):
            r = (1 - si[j]) / si[j] / dup
            si[j] = 1 / (1 + r)

    for f in range(m.nflex):
        harden(m.flex_solimp[f])
        for g in np.nonzero(m.geom_priority > m.flex_priority[f])[0]:
            harden(m.geom_solimp[g])
    return m


# Compliant hands (--comply K): the wrist gives way to the load from its pinches and tool welds, offset = F / K,
# reached with time constant COMPLY_TAU, at most COMPLY_MAX. Fitted to the R1's hands in the passing pillow_off run
# (20261103-122620-219, rerun with logging): under 7-22 N the hand lagged its IK goal by 7-11 cm, along the load
# (cos -0.84 to the constraint force), K = F / lag ~ 190 N/m for the pinching hand and ~150 for the pillow hand.
COMPLY_K = 170.0
COMPLY_TAU = 0.02
COMPLY_MAX = 0.3


def set_robot_hands(engine, comply_k: float = COMPLY_K):
    """The bench's hands as the robot's: compliant (comply_k N/m; 0 keeps them rigid) and slip checked once per
    policy step (every 5 physics steps), as in sim.Sim.tick."""
    engine.comply_k = comply_k
    engine.slip_every = 5
    engine.tool_slip_n = float(engine.meta.get("tool_slip_n", 80.0))
    return engine


class _Common:
    """What both engines share: the pinch bookkeeping arrays and the host copies of mocap, eq_data, finger targets."""

    def _setup(self, m, st, meta, n):
        self.m, self.meta, self.n = m, meta, n
        self.dt = m.opt.timestep
        self.hands = meta["hands"]
        f = [x for s in self.hands for x in meta["fingers"][s]]
        self.f_q, self.f_v, self.f_a = (np.array([x[i] for x in f], dtype=np.int32) for i in range(3))
        self.kp, self.kd = meta["hand_kp"], meta["hand_kd"]
        self.eq_side = np.full(m.neq, -1, dtype=np.int32)
        self.eq_body = np.full(m.neq, -1, dtype=np.int32)
        for c in meta["cloth"].values():
            for si, s in enumerate(self.hands):
                for k, e in enumerate(c["pinch_eq"][s]):
                    self.eq_side[e], self.eq_body[e] = si, c["bodies"][k]
        self.site = np.array([meta["grasp_site"][s] for s in self.hands], dtype=np.int32)
        # every constraint that loads a hand (pinches and tool welds): the compliant hand gives way to their pull
        self.eq_hand = self.eq_side.copy()
        for tool in meta["grip"].values():
            for si, s in enumerate(self.hands):
                self.eq_hand[tool[s]] = si
        self.mocap_idx = np.array([meta["mocap"][s] for s in self.hands], dtype=np.int32)
        self.comply_k, self.comply_tau, self.comply_max = 0.0, COMPLY_TAU, COMPLY_MAX
        # the robot scenes check pinch and tool slip once per policy step (sim.Sim.tick: every 5 physics steps);
        # pillow_bench.Bench after every physics step. set_robot_hands() switches to the robot's way.
        self.slip_every = 1
        # a held tool is let go above this force (sim.TOOL_SLIP_N: a hand cannot hold on with unlimited force)
        self.tool_slip_n = np.inf      # set_robot_hands: meta["tool_slip_n"] (pillow_bench.Bench has no limit)
        self.is_tool = (self.eq_hand >= 0) & (self.eq_side < 0)
        self.off = np.zeros((n, len(self.hands), 3))
        self.geom_hand = np.full(m.ngeom, -1, dtype=np.int32)      # contacts on the hands load them too
        for si, s in enumerate(self.hands):
            self.geom_hand[meta.get("hand_geoms", {}).get(s, [])] = si
        self.mocap_pos = np.repeat(st["mocap_pos"][None], n, 0).astype(np.float64)
        self.mocap_quat = np.repeat(st["mocap_quat"][None], n, 0).astype(np.float64)
        self.target = np.zeros((n, len(self.f_q)))
        self.hand_limit = np.zeros((n, len(self.hands)))


class CpuEngine(_Common):
    """n separate MjData on CPU MuJoCo; the model's eq_data is swapped per world (pinch anchors are per world)."""
    name = "cpu"

    def __init__(self, m, st, meta, n=1, threads=0, noise=0.0):
        self._setup(m, st, meta, n)
        self.ds = [start_data(m, st) for _ in range(n)]
        if noise:   # the chaos floor: the same run with tiny start-velocity noise
            rng = np.random.default_rng(0)
            for d in self.ds:
                d.qvel[:] += rng.normal(0, noise, m.nv)
                mujoco.mj_forward(m, d)
        if threads:
            for d in self.ds:
                mujoco.mju_threadpool(d, threads)
        self.eqd = np.repeat(m.eq_data[None], n, 0)
        self.steps = 0

    def pull(self, *names):
        return {k: np.stack([getattr(d, k).copy() for d in self.ds]) for k in names}

    def eq_get(self):
        return self.eqd.copy(), np.stack([d.eq_active.copy() for d in self.ds]).astype(np.uint8)

    def set_qpos(self, q):
        for w, d in enumerate(self.ds):
            d.qpos[:] = q[w]
            mujoco.mj_forward(self.m, d)

    def eq_set(self, eqd, act):
        self.eqd[:] = eqd
        for w, d in enumerate(self.ds):
            d.eq_active[:] = act[w]

    def push_controls(self):
        for w, d in enumerate(self.ds):
            d.mocap_pos[:], d.mocap_quat[:] = self.mocap_pos[w], self.mocap_quat[w]

    def step(self, k: int):
        m = self.m
        self.push_controls()
        for w, d in enumerate(self.ds):
            m.eq_data[:] = self.eqd[w]
            for i in range(k):
                d.ctrl[self.f_a] = self.kp * (self.target[w] - d.qpos[self.f_q]) - self.kd * d.qvel[self.f_v]
                mujoco.mj_step(m, d)
                if (self.steps + i + 1) % self.slip_every == 0:
                    self._slip(w, d)
                    self._tool_slip(d)
                if self.comply_k:
                    self._comply(w, d)
            self.eqd[w] = m.eq_data
        self.steps += k

    def _tool_slip(self, d):
        n = d.nefc
        for e in np.nonzero(self.is_tool)[0]:
            if d.eq_active[e]:
                r = np.nonzero((d.efc_type[:n] == EQ) & (d.efc_id[:n] == e))[0]
                if len(r) >= 3 and np.linalg.norm(d.efc_force[r[:3]]) > self.tool_slip_n:
                    d.eq_active[e] = 0

    def _contact_load(self, d, si):
        """World-frame contact force on this hand's geoms (contact normal from geom 0 to geom 1)."""
        F, f6 = np.zeros(3), np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g0, g1 = c.geom
            h0 = self.geom_hand[g0] == si if g0 >= 0 else False
            h1 = self.geom_hand[g1] == si if g1 >= 0 else False
            if h0 == h1:
                continue
            mujoco.mj_contactForce(self.m, d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            F += fw if h1 else -fw
        return F

    def _comply(self, w, d):
        n = d.nefc
        rows = d.efc_type[:n] == EQ
        a = min(1.0, self.dt / self.comply_tau)
        for si in range(len(self.hands)):
            F = np.zeros(3)
            for e in np.nonzero(self.eq_hand == si)[0]:
                if d.eq_active[e]:
                    r = np.nonzero(rows & (d.efc_id[:n] == e))[0]
                    if len(r) >= 3:
                        F += d.efc_force[r[:3]]
            F += self._contact_load(d, si)
            o = self.off[w, si] + (F / self.comply_k - self.off[w, si]) * a
            norm = np.linalg.norm(o)
            self.off[w, si] = o * (self.comply_max / norm if norm > self.comply_max else 1.0)
            i = self.mocap_idx[si]
            d.mocap_pos[i] = self.mocap_pos[w, i] + self.off[w, si]

    def _slip(self, w, d):
        """manip.Pinch.slip, with `held` = the side's active pinch equalities."""
        m = self.m
        for si in range(len(self.hands)):
            held = [e for e in np.nonzero(self.eq_side == si)[0] if d.eq_active[e]]
            if not held:
                continue
            rows = d.efc_type[:d.nefc] == EQ
            forces = {}
            for e in held:
                r = np.nonzero(rows & (d.efc_id[:d.nefc] == e))[0]
                forces[e] = d.efc_force[r] if len(r) == 3 else np.zeros(3)
            lim = self.hand_limit[w, si]
            if lim > 0:
                over = held if float(np.linalg.norm(sum(forces.values()))) > lim else []
            else:
                over = [e for e in held if float(np.linalg.norm(forces[e])) > self.meta["slip_n"]]
            gp = d.site_xpos[self.site[si]]
            for e in over:
                off = gp - d.xpos[self.eq_body[e]]
                if np.linalg.norm(off) > 0.5:
                    d.eq_active[e] = 0
                else:
                    m.eq_data[e, 3:6] = off

    def overflow(self):
        return 0


class GpuEngine(_Common):
    """nworld copies in MuJoCo Warp; one captured graph per physics step: finger PD, mjw.step, the slip rule."""
    name = "gpu"

    def __init__(self, m, st, meta, n, nconmax=600, njmax=0, dup=1.0):
        import warp as wp
        import mujoco_warp as mjw
        self.wp, self.mjw = wp, mjw
        wp.init()
        if dup != 1.0:
            m = stiffen_cloth_contacts(m, dup)
        self._setup(m, st, meta, n)
        d0 = start_data(m, st)
        self.mm = mjw.put_model(m, batch_sizes={"eq_data": n})
        self.mm.eq_data.assign(np.repeat(m.eq_data[None], n, 0).astype(np.float32))
        self.nconmax = nconmax
        self.d = mjw.put_data(m, d0, nworld=n, nconmax=nconmax, njmax=njmax or int(2 * max(d0.nefc, 100) + 3 * m.neq + 300))
        dev = lambda a, t=wp.int32: wp.array(a, dtype=t)
        self.g_fq, self.g_fv, self.g_fa = dev(self.f_q), dev(self.f_v), dev(self.f_a)
        self.g_side, self.g_body, self.g_site = dev(self.eq_side), dev(self.eq_body), dev(self.site)
        self.g_hand, self.g_midx = dev(self.eq_hand), dev(self.mocap_idx)
        self.g_tool = dev(self.is_tool.astype(np.int32))
        self.g_ghand = dev(self.geom_hand)
        self.g_cload = wp.zeros((n, len(self.hands)), dtype=wp.vec3)
        self.g_off = wp.zeros((n, len(self.hands)), dtype=wp.vec3)
        self.g_base = wp.zeros((n, m.nmocap), dtype=wp.vec3)
        self.g_target = wp.zeros((n, len(self.f_q)), dtype=wp.float32)
        self.g_limit = wp.zeros((n, len(self.hands)), dtype=wp.float32)
        self.g_f = wp.zeros((n, m.neq, 3), dtype=wp.float32)
        self.graph = None
        self.steps = 0
        self._kernels()

    def _kernels(self):
        wp = self.wp
        kp, kd, slip_n = float(self.kp), float(self.kd), float(self.meta["slip_n"])
        vec12 = self.mm.eq_data.dtype
        from mujoco_warp._src.types import vec5 as Vec5

        @wp.kernel
        def pd(fq: wp.array(dtype=wp.int32), fv: wp.array(dtype=wp.int32), fa: wp.array(dtype=wp.int32),
               target: wp.array2d(dtype=wp.float32), qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
               ctrl: wp.array2d(dtype=float)):
            w, j = wp.tid()
            ctrl[w, fa[j]] = kp * (target[w, j] - qpos[w, fq[j]]) - kd * qvel[w, fv[j]]

        @wp.kernel
        def collect(nefc: wp.array(dtype=int), etype: wp.array2d(dtype=int), eid: wp.array2d(dtype=int),
                    force: wp.array2d(dtype=float), side: wp.array(dtype=wp.int32), f: wp.array3d(dtype=wp.float32)):
            w, r = wp.tid()
            if r >= nefc[w] or etype[w, r] != EQ:
                return
            e = eid[w, r]
            if side[e] < 0:
                return
            c = int(0)      # the row's place in its constraint's block (a weld has 6 rows: the first 3 are force)
            while c < 3 and r - c - 1 >= 0 and etype[w, r - c - 1] == EQ and eid[w, r - c - 1] == e:
                c += 1
            if c < 3:
                f[w, e, c] = force[w, r]

        @wp.kernel
        def slip(side: wp.array(dtype=wp.int32), body: wp.array(dtype=wp.int32), site: wp.array(dtype=wp.int32),
                 limit: wp.array2d(dtype=wp.float32), f: wp.array3d(dtype=wp.float32),
                 site_xpos: wp.array2d(dtype=wp.vec3), xpos: wp.array2d(dtype=wp.vec3),
                 eq_active: wp.array2d(dtype=bool), eq_data: wp.array2d(dtype=vec12)):
            w, s = wp.tid()
            neq = side.shape[0]
            lim = limit[w, s]
            total = wp.vec3(0.0)
            nheld = int(0)
            for e in range(neq):
                if side[e] == s and eq_active[w, e]:
                    total += wp.vec3(f[w, e, 0], f[w, e, 1], f[w, e, 2])
                    nheld += 1
            if nheld == 0:
                return
            all_over = lim > 0.0 and wp.length(total) > lim
            gp = site_xpos[w, site[s]]
            for e in range(neq):
                if side[e] != s or not eq_active[w, e]:
                    continue
                over = all_over
                if lim <= 0.0:
                    over = wp.length(wp.vec3(f[w, e, 0], f[w, e, 1], f[w, e, 2])) > slip_n
                if over:
                    off = gp - xpos[w, body[e]]
                    if wp.length(off) > 0.5:
                        eq_active[w, e] = False
                    else:
                        v = eq_data[w, e]
                        v[3] = off[0]
                        v[4] = off[1]
                        v[5] = off[2]
                        eq_data[w, e] = v

        @wp.kernel
        def comply(hand: wp.array(dtype=wp.int32), midx: wp.array(dtype=wp.int32), f: wp.array3d(dtype=wp.float32),
                   eq_active: wp.array2d(dtype=bool), cload: wp.array2d(dtype=wp.vec3), k: float, a: float, omax: float,
                   off: wp.array2d(dtype=wp.vec3),
                   base: wp.array2d(dtype=wp.vec3), mocap_pos: wp.array2d(dtype=wp.vec3)):
            w, s = wp.tid()
            F = wp.vec3(0.0)
            for e in range(hand.shape[0]):
                if hand[e] == s and eq_active[w, e]:
                    F += wp.vec3(f[w, e, 0], f[w, e, 1], f[w, e, 2])
            F += cload[w, s]
            o = off[w, s] + (F / k - off[w, s]) * a
            n = wp.length(o)
            if n > omax:
                o = o * (omax / n)
            off[w, s] = o
            mocap_pos[w, midx[s]] = base[w, midx[s]] + o

        cone = int(self.m.opt.cone)
        from mujoco_warp._src.support import contact_force_fn

        @wp.kernel
        def contact_load(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), cworld: wp.array(dtype=int),
                         frame: wp.array(dtype=wp.mat33), friction: wp.array(dtype=Vec5), dim: wp.array(dtype=int),
                         efc_address: wp.array2d(dtype=int), adhesion: wp.array(dtype=float),
                         efc_force: wp.array2d(dtype=float), njmax: int, geom_hand: wp.array(dtype=wp.int32),
                         load: wp.array2d(dtype=wp.vec3)):
            i = wp.tid()
            if i >= nacon[0]:
                return
            g = geom[i]
            h0 = int(-1)
            h1 = int(-1)
            if g[0] >= 0:
                h0 = geom_hand[g[0]]
            if g[1] >= 0:
                h1 = geom_hand[g[1]]
            if h0 == h1:
                return
            w = cworld[i]
            f = contact_force_fn(cone, frame, friction, dim, efc_address, adhesion, efc_force, njmax, nacon, w, i, True)
            fw = wp.spatial_top(f)
            if h1 >= 0:
                wp.atomic_add(load, w, h1, fw)
            if h0 >= 0:
                wp.atomic_add(load, w, h0, -fw)

        @wp.kernel
        def tool_slip(is_tool: wp.array(dtype=wp.int32), f: wp.array3d(dtype=wp.float32), lim: float,
                      eq_active: wp.array2d(dtype=bool)):
            w, e = wp.tid()
            if is_tool[e] != 0 and eq_active[w, e]:
                if wp.length(wp.vec3(f[w, e, 0], f[w, e, 1], f[w, e, 2])) > lim:
                    eq_active[w, e] = False

        self.k_pd, self.k_collect, self.k_slip, self.k_comply = pd, collect, slip, comply
        self.k_tool_slip, self.k_contact_load = tool_slip, contact_load

    def _block(self):
        for j in range(self.slip_every):
            self._one(slip=j == self.slip_every - 1)

    def _one(self, slip=True):
        wp, d, mm = self.wp, self.d, self.mm
        wp.launch(self.k_pd, dim=(self.n, len(self.f_q)), inputs=[self.g_fq, self.g_fv, self.g_fa, self.g_target,
                                                                  d.qpos, d.qvel, d.ctrl])
        self.mjw.step(mm, d)
        self.g_f.zero_()
        wp.launch(self.k_collect, dim=(self.n, d.njmax), inputs=[d.nefc, d.efc.type, d.efc.id, d.efc.force,
                                                                 self.g_hand, self.g_f])
        if slip:
            wp.launch(self.k_slip, dim=(self.n, len(self.hands)), inputs=[self.g_side, self.g_body, self.g_site,
                                                                         self.g_limit, self.g_f, d.site_xpos, d.xpos,
                                                                         d.eq_active, mm.eq_data])
            wp.launch(self.k_tool_slip, dim=(self.n, self.m.neq),
                      inputs=[self.g_tool, self.g_f, float(min(self.tool_slip_n, 1e30)), d.eq_active])
        if self.comply_k:
            self.g_cload.zero_()
            wp.launch(self.k_contact_load, dim=d.naconmax,
                      inputs=[d.nacon, d.contact.geom, d.contact.worldid, d.contact.frame, d.contact.friction,
                              d.contact.dim, d.contact.efc_address, d.contact.adhesion, d.efc.force, d.njmax,
                              self.g_ghand, self.g_cload])
            wp.launch(self.k_comply, dim=(self.n, len(self.hands)),
                      inputs=[self.g_hand, self.g_midx, self.g_f, d.eq_active, self.g_cload, float(self.comply_k),
                              float(min(1.0, self.dt / self.comply_tau)), float(self.comply_max), self.g_off,
                              self.g_base, d.mocap_pos])

    def pull(self, *names):
        return {k: getattr(self.d, k).numpy().astype(np.float64) for k in names}

    def eq_get(self):
        return self.mm.eq_data.numpy().astype(np.float64), self.d.eq_active.numpy().astype(np.uint8)

    def set_qpos(self, q):
        self.d.qpos.assign(q.astype(np.float32))
        self.mjw.forward(self.mm, self.d)

    def eq_set(self, eqd, act):
        self.mm.eq_data.assign(eqd.astype(np.float32))
        self.d.eq_active.assign(act.astype(bool))

    def push_controls(self):
        self.g_base.assign(self.mocap_pos.astype(np.float32))
        self.d.mocap_pos.assign(self.mocap_pos.astype(np.float32))
        self.d.mocap_quat.assign(self.mocap_quat.astype(np.float32))
        self.g_target.assign(self.target.astype(np.float32))
        self.g_limit.assign(self.hand_limit.astype(np.float32))

    def step(self, k: int):
        wp = self.wp
        self.push_controls()
        se = self.slip_every
        nb = k // se            # BatchBench.step rounds k up to whole blocks
        if self.graph is None and nb < 2:
            for _ in range(nb):
                self._block()
            self.steps += nb * se
            return
        if self.graph is None:
            self._block(); wp.synchronize()
            with wp.ScopedCapture() as cap:
                self._block()
            self.graph = cap.graph
            nb -= 2
            self.steps += 2 * se
        for _ in range(max(0, nb)):
            wp.capture_launch(self.graph)
        self.steps += max(0, nb) * se

    def overflow(self):
        return int(self.d.overflow.numpy().max())


class BatchBench:
    """pillow_bench.Bench's verbs over n worlds: points are (n, 3) arrays (a (3,) is broadcast)."""

    def __init__(self, engine):
        self.e, self.meta, self.m, self.n = engine, engine.meta, engine.m, engine.n
        self.t = 0.0
        self.trace = []

    def _b(self, x, width=3):
        x = np.asarray(x, dtype=np.float64)
        return np.broadcast_to(x, (self.n, width)).copy() if x.ndim == 1 else x

    def _mq(self, s):
        return self.meta["mocap"][s]

    def set_wrist(self, side, pos, quat=None):
        i = self._mq(side)
        self.e.mocap_pos[:, i] = self._b(pos)
        self.e.mocap_quat[:, i] = self._b(self.meta["palm_down_quat"][side] if quat is None else quat, 4)

    def grasp_point(self, side):
        return self.e.pull("site_xpos")["site_xpos"][:, self.meta["grasp_site"][side]]

    def wrist_for_grasp(self, side, point):
        R = np.zeros((self.n, 9))
        for w in range(self.n):
            mujoco.mju_quat2Mat(R[w], self.e.mocap_quat[w, self._mq(side)])
        return self._b(point) - np.einsum("nij,j->ni", R.reshape(-1, 3, 3), np.array(self.meta["grasp_offset"][side]))

    def step(self, sec=0.004):
        k = max(1, int(round(sec / self.e.dt)))
        se = self.e.slip_every
        k = -(-k // se) * se
        self.e.step(k)
        self.t += k * self.e.dt

    def move(self, goals: dict, sec: float):
        start = {s: self.grasp_point(s) for s in goals}
        nt = max(1, int(round(sec / 0.02)))
        for k in range(1, nt + 1):
            u = k / nt
            u = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            for s, g in goals.items():
                self.set_wrist(s, self.wrist_for_grasp(s, start[s] + u * (self._b(g) - start[s])),
                               self.e.mocap_quat[:, self._mq(s)].copy())
            self.step(0.02)

    def hand(self, side, closed, sec=0.3):
        si = self.hands_index(side)
        nf = len(self.e.f_q) // len(self.e.hands)
        c = np.broadcast_to(np.asarray(closed, dtype=np.float64), (self.n,))
        self.e.target[:, si * nf:(si + 1) * nf] = c[:, None] * np.array(self.meta["hand_closed"][side])[None]
        self.step(sec)

    def hands_index(self, side):
        return self.e.hands.index(side)

    # ---- pinch and hold (events: computed on the host from one pull, written as eq rows) ---------------------------
    def open(self, side, eqd=None, act=None):
        own = eqd is None
        if own:
            eqd, act = self.e.eq_get()
        act[:, self.e.eq_side == self.hands_index(side)] = 0
        if own:
            self.e.eq_set(eqd, act)
        return eqd, act

    def close(self, side, cloth, verts=None, radius=None, max_pts=None, groups=None, active=None, box=None):
        """manip.Pinch.close in every world: up to max_pts cloth vertices within radius of the grasp point, anchored
        where they are; with groups (lists of vertex indices, e.g. a bag's two layers) an even share from each.
        radius, max_pts, verts and groups may differ per world (an array, or a list with one entry per world);
        worlds where `active` is False are left open. box (hx, hy, hz), or one row per world (a row of zeros: no
        box): every candidate within that box around the grasp point instead of within radius (manip.Pinch.close)."""
        meta = self.meta
        per_world = lambda x: x if isinstance(x, list) and len(x) == self.n and (x[0] is None or not np.isscalar(x[0])) else [x] * self.n
        radius = np.broadcast_to(np.asarray(meta["pinch_r"] if radius is None else radius, dtype=float), (self.n,))
        max_pts = np.broadcast_to(np.asarray(meta["pinch_max"] if max_pts is None else max_pts, dtype=int), (self.n,))
        verts, groups = per_world(verts), per_world(groups)
        active = np.ones(self.n, bool) if active is None else np.asarray(active, bool)
        box = None if box is None else np.broadcast_to(np.asarray(box, dtype=float), (self.n, 3))
        eqd, act = self.open(side, *self.e.eq_get())
        st = self.e.pull("xpos", "xmat", "site_xpos")
        c = meta["cloth"][cloth]
        bodies = np.array(c["bodies"])
        eqs = np.array(c["pinch_eq"][side])
        w_b, site = meta["wrist_body"][side], meta["grasp_site"][side]
        got = np.zeros(self.n, dtype=int)
        for w in np.nonzero(active)[0]:
            ks = np.asarray(verts[w] if verts[w] is not None else range(len(bodies)))
            gp = st["site_xpos"][w, site]
            dist = np.linalg.norm(st["xpos"][w, bodies[ks]] - gp, axis=1)
            order = np.argsort(dist, kind="stable")
            r, mp, gs = radius[w], int(max_pts[w]), groups[w]
            if box is not None and box[w].max() > 0:
                inbox = np.all(np.abs(st["xpos"][w, bodies[ks]] - gp) <= box[w], axis=1)
                order = np.array([i for i in order if inbox[i]], dtype=int)
                r = np.inf
            if gs:
                per = -(-mp // len(gs))
                pick = []
                for g in gs:
                    gset = set(g)
                    pick += [i for i in order if ks[i] in gset and dist[i] <= r][:per]
                cand = sorted(pick, key=lambda i: (dist[i], i))
            else:
                cand = order[:mp]
            R = st["xmat"][w, w_b].reshape(3, 3)
            for i in cand:
                if dist[i] > r or got[w] >= mp:
                    continue
                k = ks[i]
                e = eqs[k]
                eqd[w, e, 0:3] = R.T @ (gp - st["xpos"][w, w_b])
                eqd[w, e, 3:6] = gp - st["xpos"][w, bodies[k]]
                act[w, e] = 1
                got[w] += 1
        fist = radius > meta["pinch_r"]
        if box is not None:
            fist = fist | (box.max(1) > 0)
        self.e.hand_limit[:, self.hands_index(side)] = np.where(fist, meta["fist_n"], 0.0)
        self.e.eq_set(eqd, act)
        return got

    def grip_tool(self, tool, side, on=True, active=None):
        e = self.meta["grip"][tool][side]
        eqd, act = self.e.eq_get()
        if not on:
            act[:, e] = 0
            self.e.eq_set(eqd, act)
            return
        st = self.e.pull("xpos", "xmat", "xquat")
        w_b, t = self.meta["wrist_body"][side], self.meta["pillow"][tool]
        for w in (range(self.n) if active is None else np.nonzero(active)[0]):
            Rw = st["xmat"][w, w_b].reshape(3, 3)
            qinv, rq = np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(qinv, st["xquat"][w, w_b])
            mujoco.mju_mulQuat(rq, qinv, st["xquat"][w, t])
            eqd[w, e, 0:3] = 0.0
            eqd[w, e, 3:6] = Rw.T @ (st["xpos"][w, t] - st["xpos"][w, w_b])
            eqd[w, e, 6:10] = rq
            eqd[w, e, 10] = 1.0
            act[w, e] = 1
        self.e.eq_set(eqd, act)

    def pinch_case(self, side, k, radius=0.2, max_pts=6, opening=True):
        self.hand(side, 1.0)
        return self.close(side, f"case{k}", self.meta["opening"] if opening else None, radius, max_pts)

    def hold_pillow(self, side, k, on=True):
        self.hand(side, 1.0 if on else 0.0, 0.2)
        self.grip_tool(f"pillow{k}", side, on)

    def let_go(self, side):
        self.open(side)
        for k in self.meta["ks"]:
            self.grip_tool(f"pillow{k}", side, False)
        self.hand(side, 0.0, 0.2)

    def shift_case(self, shift):
        """Move the case's vertices by shift (n, 3) in each world (its slide joints), e.g. start-position noise."""
        m = self.m
        c = self.meta["cloth"]["case1"]
        st = self.e.pull("qpos")["qpos"]
        for v in range(c["vertnum"]):
            b = m.flex_vertbodyid[c["vertadr"] + v]
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                st[:, m.jnt_qposadr[j]] += np.asarray(shift) @ m.jnt_axis[j]
        self.e.set_qpos(st)

    # ---- measures ---------------------------------------------------------------------------------------------------
    def pillow(self, k):
        return self.e.pull("xpos")["xpos"][:, self.meta["pillow"][f"pillow{k}"]]

    def case_xyz(self, k):
        c = self.meta["cloth"][f"case{k}"]
        return self.e.pull("flexvert_xpos")["flexvert_xpos"][:, c["vertadr"]:c["vertadr"] + c["vertnum"]]

    def inside(self, k):
        """Share of the pillow's length the case encloses: bags.enclosed per world (as Bench.inside)."""
        st = self.e.pull("xpos", "xmat")
        b = self.meta["pillow"][f"pillow{k}"]
        C = self.case_xyz(k)
        return np.array([bags.enclosed(C[w], st["xpos"][w, b], st["xmat"][w, b], self.meta["pillow_half"])
                         for w in range(self.n)])

    def inside_lengthwise(self, k):
        fv = self.e.pull("flexvert_xpos")["flexvert_xpos"]
        P = self.pillow(k)
        return np.array([L.inside(self.m, SimpleNamespace(flexvert_xpos=fv[w]), f"case{k}", L.S.case_count, P[w], 0.0,
                                  self.meta["pillow_half"][1]) for w in range(self.n)])

    def on_bed(self, k):
        (cx, cy), (bw, bl) = self.meta["bed_center"], self.meta["bed_size"]
        p = self.pillow(k)
        return (np.abs(p[:, 0] - cx) < bw / 2 + 0.05) & (np.abs(p[:, 1] - cy) < bl / 2 + 0.05) & (p[:, 2] > self.meta["mattress_top"])


def demo_off(b: BatchBench, k=1, strokes=4, pull=0.35) -> dict:
    """pillow_bench.demo_off over all worlds; `pull` may be one value per world. Returns (strokes, worlds) arrays:
    inside (the pillow-frame measure), inside_lengthwise (Bench.inside's) and on_bed, after each stroke."""
    log = {"inside": [], "inside_lengthwise": [], "on_bed": []}
    half = b.meta["pillow_half"]
    pull = np.broadcast_to(np.asarray(pull, dtype=np.float64), (b.n,))
    for _ in range(strokes):
        p = b.pillow(k)
        C = b.case_xyz(k)
        closed = C[:, b.meta["closed_end"]].mean(axis=1)
        b.move({"left": closed + [0, -0.05, 0.03], "right": p + [0, -half[1] + 0.08, half[2] + 0.01]}, 0.6)
        got = b.pinch_case("left", k, radius=0.15, opening=False)
        b.hold_pillow("right", k)
        gp = b.grasp_point("right")
        b.move({"right": gp + np.stack([np.zeros(b.n), -pull, np.full(b.n, 0.03)], 1)}, 0.8)
        _, act = b.e.eq_get()
        b.trace.append({"pinched": got, "still_pinched": act[:, b.e.eq_side == 0].sum(1),
                        "pillow_y": b.pillow(k)[:, 1].copy()})
        b.let_go("right")
        b.let_go("left")
        log["inside"].append(b.inside(k))
        log["inside_lengthwise"].append(b.inside_lengthwise(k))
        log["on_bed"].append(b.on_bed(k))
    return {key: np.array(v) for key, v in log.items()}


def score(log: dict) -> np.ndarray:
    """Per world: the mean inside share over the strokes (lower: the case came off sooner); NaN where the pillow left
    the bed at any stroke (a pillow pulled off the bed also reads as out of its case: not a win)."""
    sc = log["inside"].mean(0)
    sc[~log["on_bed"].all(0)] = np.nan
    return sc


def best(pulls, sc):
    return None if np.isnan(sc).all() else round(float(pulls[int(np.nanargmin(sc))]), 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="export stem (export_bench.py)")
    ap.add_argument("--engine", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--pull", default="0.2,0.5", help="stroke length per world: lo,hi spread over the worlds")
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--nconmax", type=int, default=600)
    ap.add_argument("--dup", type=float, default=2.0, help="GPU only: cloth contacts as stiff as CPU's duplicates "
                    "(calibrate_dup.py); 1 = stock MuJoCo Warp")
    ap.add_argument("--cpu-check", type=int, default=0, help="rerun this many worlds (evenly spaced) on CPU MuJoCo")
    ap.add_argument("--vs-bench", action="store_true", help="CPU only, on the Mac: compare with pillow_bench.Bench")
    a = ap.parse_args()
    m, st, meta = load(a.model)
    lo, hi = (float(x) for x in a.pull.split(","))
    pulls = np.linspace(lo, hi, a.worlds) if a.worlds > 1 else np.array([lo])
    t0 = time.perf_counter()
    eng = GpuEngine(m, st, meta, a.worlds, a.nconmax, dup=a.dup) if a.engine == "gpu" else CpuEngine(m, st, meta, a.worlds)
    b = BatchBench(eng)
    b.step(a.settle)
    t1 = time.perf_counter()
    log = demo_off(b, pull=pulls)
    t2 = time.perf_counter()
    ins, sc = log["inside"], score(log)
    sim_s = b.t - a.settle
    out = {"engine": eng.name, "worlds": a.worlds, "dup": a.dup, "pull_m": [lo, hi], "settle_and_compile_s": round(t1 - t0, 1),
           "demo_sim_s": round(sim_s, 2), "demo_wall_s": round(t2 - t1, 1),
           "x_realtime_total": round(a.worlds * sim_s / (t2 - t1), 1), "overflow_bits": eng.overflow(),
           "inside_end": {"min": round(float(ins[-1].min()), 3), "median": round(float(np.median(ins[-1])), 3),
                          "max": round(float(ins[-1].max()), 3)},
           "on_bed_per_stroke": [round(float(x), 3) for x in log["on_bed"].mean(1)],
           "valid_share": round(float((~np.isnan(sc)).mean()), 3),
           "score_median": None if np.isnan(sc).all() else round(float(np.nanmedian(sc)), 3),
           "best_pull_m": best(pulls, sc)}
    picks = np.unique(np.linspace(0, a.worlds - 1, max(1, a.cpu_check)).round().astype(int)) if a.cpu_check else []
    out["per_stroke"] = {f"pull {pulls[w]:.3f}": {"inside": [round(float(x), 3) for x in ins[:, w]],
                                                  "on_bed": [bool(x) for x in log["on_bed"][:, w]]}
                         for w in (picks if len(picks) else [0, a.worlds - 1])}
    print(json.dumps(out), flush=True)
    if len(picks):
        # the GPU against CPU MuJoCo on the same model and schedule, beside the CPU's own chaos floor (CPU against
        # CPU with 1e-4 m/s start noise)
        t0 = time.perf_counter()
        runs = {}
        for name, noise in (("cpu", 0.0), ("cpu_noisy", 1e-4)):
            cb = BatchBench(CpuEngine(m, st, meta, len(picks), noise=noise))
            cb.step(a.settle)
            runs[name] = (demo_off(cb, pull=pulls[picks]), cb.case_xyz(1))
        gl = {key: v[:, picks] for key, v in log.items()}
        (cl, cC), (nl, nC) = runs["cpu"], runs["cpu_noisy"]
        gC = b.case_xyz(1)[picks]

        def rank_corr(x, y):
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
            return round(float(np.corrcoef(rx, ry)[0, 1]), 2) if len(x) > 2 and rx.std() and ry.std() else None

        sg, sc_, sn = score(gl), score(cl), score(nl)
        r3 = lambda v: [None if np.isnan(x) else round(float(x), 3) for x in v]
        print(json.dumps({"cpu_check": {
            "pulls_m": [round(float(x), 3) for x in pulls[picks]],
            "inside_abs_diff_per_stroke": {"gpu_vs_cpu": r3(np.abs(gl["inside"] - cl["inside"]).mean(1)),
                                           "cpu_floor": r3(np.abs(nl["inside"] - cl["inside"]).mean(1))},
            "on_bed_agree_per_stroke": {"gpu_vs_cpu": r3((gl["on_bed"] == cl["on_bed"]).mean(1)),
                                        "cpu_floor": r3((nl["on_bed"] == cl["on_bed"]).mean(1))},
            "case_vertex_cm_end": {"gpu_vs_cpu": round(100 * float(np.linalg.norm(gC - cC, axis=2).mean()), 1),
                                   "cpu_floor": round(100 * float(np.linalg.norm(nC - cC, axis=2).mean()), 1)},
            "score_rank_corr": {"gpu_vs_cpu": rank_corr(sg, sc_), "cpu_floor": rank_corr(sn, sc_)},
            "best_pull_m": {"gpu": best(pulls[picks], sg), "cpu": best(pulls[picks], sc_),
                            "cpu_noisy": best(pulls[picks], sn)},
            "score": {"gpu": r3(sg), "cpu": r3(sc_), "cpu_noisy": r3(sn)}},
            "cpu_wall_s": round(time.perf_counter() - t0, 1)}), flush=True)
    if a.vs_bench:
        import pillow_bench as PB
        ref = PB.Bench(meta["state"])
        ref.step(a.settle)
        rlog = PB.demo_off(ref, pull=float(pulls[0]))
        dC = np.linalg.norm(ref.case_xyz(1) - b.case_xyz(1)[0], axis=1).mean()
        print(json.dumps({"vs_bench": {"bench": rlog,
                                       "batch_bench_world0": [round(float(x), 3) for x in log["inside"][:, 0]],
                                       "case_vertex_cm": round(100 * float(dC), 4)}}), flush=True)


if __name__ == "__main__":
    main()
