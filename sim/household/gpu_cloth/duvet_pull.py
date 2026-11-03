"""Duvet vs duvet cover: how hard the cloth resists a slow pull, on CPU MuJoCo (the physics the robots and the teleop
game use), against a first-principles estimate. One duvet and its cover centred on the bed (linen's side model,
mocap helpers "pin" and "pull" tied to cloth vertices by connect constraints, as linen.prepare does). Cases:

  1 cover_on    the cover started (linen.prepare: 42 % on), the duvet held at one row inside the cover (held_row);
                the opening (both layers) drawn 0.4 m toward the foot: the put-on stroke
  6 cover_off   the cover fully on, the whole duvet pinned; the cover's closed end (both layers) drawn 0.6 m toward
                the head, so the cover slides off over the held duvet (pure sliding: nothing catches)
  7 jam         the cover fully on, the duvet pinned, the opening drawn toward the foot: the closed end meets the
                duvet's head end after ~8 cm and the cover locks (what a "held pull" from the fully-on start measures)
  2 duvet_out   the cover pinned at its closed end; the duvet drawn out through the opening by its foot end
  3 free_duvet  a duvet alone on the mattress, dragged 0.6 m by its foot end
  4 top_layer   the cover started, the duvet held as in 1; only the top layer's opening edge drawn 0.3 m toward the foot
  5 squeeze     nothing held: summed normal force between duvet and cover (and duvet and mattress) at rest

The pull is a constant 0.1 m/s. Force = the pull helper's constraint force (sum over its tied vertices), as its
component along the pull; median over 0.1-0.5 m (0.1-0.25 m for case 4) and peak.

    sim/household/.venv/bin/python gpu_cloth/duvet_pull.py [--spec S|NORDIC] [--cover-mu 0.35] [--support-mu 0.9]
        [--edge-tc 0.008] [--over '{"cover_gap": 0.05}'] [--cases 1,2,3,4,5]
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import mujoco
import numpy as np

HH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HH)
import apartment as A   # noqa: E402
import bags             # noqa: E402
import linen as L       # noqa: E402

SPEED = 0.1


def started_state(spec, place):
    """linen.prepare's started cover (duvet 1 and cover 1), moved to `place`."""
    st = L.prepare("cover", A.L, spec)
    their = L.cover_places(A.L)[0]
    off = np.asarray(place) - np.asarray(their)
    return {k: (np.asarray(st[k]) + off).tolist() for k in ("duvet1", "cover1")}


def build(spec, with_cover=True, support_mu=None):
    lay = A.L
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    top = lay.mattress_top
    # high enough that the cover's bottom layer starts clear of the mattress (as sim/teleop/scene._support)
    place = [cx, cy, top + L.SHEET_T + max(0.06, spec.cover_gap + spec.cover_radius + 0.015, spec.duvet_radius + 0.02)]
    support = {"half": [bw / 2, bl / 2, (top + L.SHEET_T) / 2], "center": [cx, cy], "places": [place], "ids": [1]}
    if with_cover:
        s = L._side_model("cover", spec, support)
    else:
        s = L._with_flex(L._side_model("none", spec, support), [L.duvet_xml(spec, place, "duvet1")])
    m0 = s.compile()
    names = ["duvet1", "cover1"] if with_cover else ["duvet1"]
    for nm in names:
        f = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_FLEX, nm)
        for k in range(m0.flex_vertnum[f]):
            for h in ("pin", "pull"):
                s.add_equality(name=f"{h}_{nm}_{k}", type=mujoco.mjtEq.mjEQ_CONNECT, name1=h, name2=f"{nm}_{k}",
                               objtype=mujoco.mjtObj.mjOBJ_BODY, active=False, solref=[0.02, 1], data=np.zeros(12))
    m = s.compile()
    if support_mu is not None:
        m.geom_friction[m.geom("support").id, 0] = support_mu
    return m, mujoco.MjData(m), place


class Run:
    def __init__(self, m, d):
        self.m, self.d = m, d

    def steps(self, sec):
        for _ in range(int(round(sec / self.m.opt.timestep))):
            mujoco.mj_step(self.m, self.d)

    def verts(self, cloth):
        f = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_FLEX, cloth)
        a, n = self.m.flex_vertadr[f], self.m.flex_vertnum[f]
        return self.d.flexvert_xpos[a:a + n].copy()

    def attach(self, helper, cloth, ks):
        m, d = self.m, self.d
        i = m.body(helper).mocapid[0]
        P = self.verts(cloth)
        d.mocap_pos[i] = P[list(ks)].mean(0)
        mujoco.mj_forward(m, d)
        eqs = []
        for k in ks:
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{helper}_{cloth}_{k}")
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{cloth}_{k}")
            m.eq_data[e, 0:3] = d.xpos[b] - d.mocap_pos[i]
            m.eq_data[e, 3:6] = 0
            d.eq_active[e] = 1
            eqs.append(e)
        return eqs

    def eq_force(self, eqs):
        d = self.d
        n = d.nefc
        rows = d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        F = np.zeros(3)
        for e in eqs:
            r = np.nonzero(rows & (d.efc_id[:n] == e))[0]
            if len(r) == 3:
                F += d.efc_force[r]
        return F

    def pull(self, eqs, dist, axis=(0.0, -1.0, 0.0)):
        m, d = self.m, self.d
        i = m.body("pull").mocapid[0]
        p0 = d.mocap_pos[i].copy()
        ax = np.asarray(axis)
        n = int(round(dist / SPEED / m.opt.timestep))
        out = []
        t0 = time.perf_counter()
        for k in range(1, n + 1):
            d.mocap_pos[i] = p0 + ax * SPEED * m.opt.timestep * k
            mujoco.mj_step(m, d)
            if k % 5 == 0:
                out.append((SPEED * m.opt.timestep * k, abs(float(self.eq_force(eqs) @ ax)), d.ncon, d.nefc))
        self.rt = n * m.opt.timestep / (time.perf_counter() - t0)
        return np.array(out)

    def squeeze(self):
        """Summed normal force: duvet-cover and duvet-support contacts, and cover-support."""
        m, d = self.m, self.d
        fd = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "duvet1")
        fc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "cover1")
        sup = m.geom("support").id
        out = {"duvet_cover": 0.0, "duvet_support": 0.0, "cover_support": 0.0, "n_duvet_cover": 0}
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            flexes = {c.flex[0], c.flex[1]}
            geoms = {c.geom[0], c.geom[1]}
            mujoco.mj_contactForce(m, d, i, f6)
            if fd in flexes and fc in flexes:
                out["duvet_cover"] += f6[0]
                out["n_duvet_cover"] += 1
            elif fd in flexes and sup in geoms:
                out["duvet_support"] += f6[0]
            elif fc in flexes and sup in geoms:
                out["cover_support"] += f6[0]
        return {k: round(float(v), 2) for k, v in out.items()}


def summary(trace, lo, hi, run=None):
    x, f = trace[:, 0], trace[:, 1]
    sel = (x >= lo) & (x <= hi)
    out = {"median_n": round(float(np.median(f[sel])), 2), "peak_n": round(float(f.max()), 2),
           "ncon_mean": int(trace[:, 2].mean()), "nefc_mean": int(trace[:, 3].mean())}
    if run is not None:
        out["x_realtime"] = round(run.rt, 2)
    return out


def held_row(spec):
    """Where a hand holds the duvet inside a started cover: its grid row 0.4 m from the head end (covered), across
    the width. Pinning every duvet vertex instead wedges the cover's bottom layer between the pinned duvet and the
    mattress (75 N median, 150 N peaks: measured), a lock no hand makes: the rest of a held duvet can lift."""
    nx, ny = spec.duvet_count
    j = ny - 1 - int(round(0.4 / (spec.duvet_size[1] / (ny - 1))))
    return [i * ny + j for i in range(nx)]


def foot_row(spec):
    """The duvet grid's vertices at its foot end (-y): flexcomp grid order is x-major, y inner."""
    nx, ny = spec.duvet_count
    return [i * ny for i in range(nx)]


def case(n, spec, a):
    with_cover = n != 3
    m, d, place = build(spec, with_cover, a.support_mu)
    r = Run(m, d)
    if n in (1, 4):               # the started cover
        L.apply(m, d, started_state(spec, place))
        mujoco.mj_forward(m, d)
    r.steps(2.0)
    nx = spec.cover_count[0]
    all_duvet = range(len(r.verts("duvet1")))
    if n == 5:
        t0 = time.perf_counter()
        r.steps(1.0)
        rt = 1.0 / (time.perf_counter() - t0)
        return {"case": "squeeze", **r.squeeze(), "ncon": int(d.ncon), "nefc": int(d.nefc), "x_realtime": round(rt, 2)}
    if n == 1:
        r.attach("pin", "duvet1", held_row(spec))
        eqs = r.attach("pull", "cover1", bags.opening(spec.cover_count))
        return {"case": "cover_on", **summary(r.pull(eqs, 0.4), 0.1, 0.35, r)}
    if n == 6:
        r.attach("pin", "duvet1", all_duvet)
        eqs = r.attach("pull", "cover1", bags.closed_end(spec.cover_count))
        return {"case": "cover_off", **summary(r.pull(eqs, 0.6, (0.0, 1.0, 0.0)), 0.1, 0.5, r)}
    if n == 7:
        r.attach("pin", "duvet1", all_duvet)
        eqs = r.attach("pull", "cover1", bags.opening(spec.cover_count))
        return {"case": "jam", **summary(r.pull(eqs, 0.3), 0.1, 0.25, r)}
    if n == 2:
        r.attach("pin", "cover1", bags.closed_end(spec.cover_count))
        eqs = r.attach("pull", "duvet1", foot_row(spec))
        return {"case": "duvet_out", **summary(r.pull(eqs, 0.6), 0.1, 0.5, r)}
    if n == 3:
        eqs = r.attach("pull", "duvet1", foot_row(spec))
        return {"case": "free_duvet", **summary(r.pull(eqs, 0.6), 0.1, 0.5, r)}
    if n == 4:
        r.attach("pin", "duvet1", held_row(spec))
        eqs = r.attach("pull", "cover1", bags.opening(spec.cover_count)[:nx])
        return {"case": "top_layer", **summary(r.pull(eqs, 0.3), 0.1, 0.25, r)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default="S", choices=["S", "NORDIC"])
    ap.add_argument("--cover-mu", type=float, default=None, help="the cover's friction (bags.BAG_FRICTION)")
    ap.add_argument("--support-mu", type=float, default=None, help="the mattress/sheet's friction (side model: 0.9)")
    ap.add_argument("--edge-tc", type=float, default=None, help="the cover's edge time constant (bags.EDGE_SOLREF)")
    ap.add_argument("--over", default="{}", help="linen.Spec fields to override, as JSON")
    ap.add_argument("--cases", default="1,6,7,2,3,4,5")
    a = ap.parse_args()
    spec = getattr(L, a.spec)
    over = json.loads(a.over)
    if over:
        spec = dataclasses.replace(spec, **{k: tuple(v) if isinstance(v, list) else v for k, v in over.items()})
    if a.cover_mu is not None:
        dflt = list(bags.bag_xml.__defaults__)
        dflt[-1] = a.cover_mu
        bags.bag_xml.__defaults__ = tuple(dflt)
    if a.edge_tc is not None:
        bags.EDGE_SOLREF = a.edge_tc
    variant = {"spec": a.spec, "cover_mu": a.cover_mu, "support_mu": a.support_mu, "edge_tc": a.edge_tc, **over}
    for n in (int(x) for x in a.cases.split(",")):
        print(json.dumps({"variant": {k: v for k, v in variant.items() if v is not None}, **case(n, spec, a)}), flush=True)


if __name__ == "__main__":
    main()
