"""A finer pillowcase, tested against the game's: does the pillow still pass through the fabric, and how fast is it?

The game's case is 6 x 8 points a layer (triangles ~15 cm) with no self-collision. Its points stay outside the pillow,
but the 12 cm pillow fits between them: in the best case_on_started run (s14) its triangles cut up to 6 cm (half the
pillow's thickness) into it in every frame. This re-runs a saved episode's actions (open loop) on a case of another
resolution and self-collision setting, and measures per run: how deep the case's triangles go into the pillow, the
speed (real-time factor), and the coverage at the end (the game's slice score and the area score: 5 x 12 cells over
the pillow, each needing case above and below).

    sim/household/.venv/bin/python sim/teleop/fine_case.py <episode_dir> --count 14 20 --selfcollide auto [--secs 20]

The game's settings stay untouched: the variant is built with a patched CASE_SPEC and its own cache directory.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import scene as S
import bags

BARY = np.array([[a, b, 1 - a - b] for a in np.linspace(0, 1, 7) for b in np.linspace(0, 1, 7) if a + b <= 1 + 1e-9])


def variant(count, selfcollide: str, threads: int, radius: float | None = None, solref: float | None = None):
    S.CASE_SPEC = dataclasses.replace(S.CASE_SPEC, case_count=tuple(count))
    orig = bags.bag_xml.__wrapped__ if hasattr(bags.bag_xml, "__wrapped__") else bags.bag_xml

    def bag_xml(*a, **k):
        if radius:
            k["radius"] = radius
        x = orig(*a, **k).replace('selfcollide="none"', f'selfcollide="{selfcollide}"')
        return x.replace('solref="0.01 1" selfcollide', f'solref="{solref} 1" selfcollide') if solref else x
    bag_xml.__wrapped__ = orig
    bags.bag_xml = bag_xml
    S.CACHE = S.L.CACHE.parent / f"teleop-case-{count[0]}x{count[1]}-{selfcollide}-r{radius}-s{solref}"
    return S.make_scene("case_on_started", threads=threads)


def depth(sc) -> tuple[float, float]:
    """How deep the case goes into the pillow box (m): its deepest vertex, and the deepest point on its triangles."""
    m, d = sc.m, sc.d
    f = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "case1")
    va, vn = m.flex_vertadr[f], m.flex_vertnum[f]
    da, en = m.flex_elemdataadr[f], m.flex_elemnum[f]
    tri = m.flex_elem[da:da + 3 * en].reshape(-1, 3) - va
    b = m.body("pillow1").id
    half = m.geom_size[m.geom("pillow1").id]
    V = (d.flexvert_xpos[va:va + vn] - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
    inside = lambda P: np.min(half - np.abs(P), axis=-1)       # > 0: inside the box, by that much
    return float(inside(V).max()), float(inside(np.einsum("sk,ekd->esd", BARY, V[tri])).max())


def area(sc, nx=5, ny=12) -> float:
    m, d = sc.m, sc.d
    b = m.body("pillow1").id
    hx, hy, hz = m.geom_size[m.geom("pillow1").id]
    Q = (sc.cloth("case1") - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
    ok = 0
    for x in np.linspace(-hx + .03, hx - .03, nx):
        for y in np.linspace(-hy + .04, hy - .04, ny):
            n = (np.abs(Q[:, 0] - x) < .07) & (np.abs(Q[:, 1] - y) < .07)
            ok += bool((n & (Q[:, 2] > hz - .04)).any() and (n & (Q[:, 2] < -hz + .04)).any())
    return ok / (nx * ny)


def run(ep: Path, count, selfcollide: str, secs: float | None, threads: int, radius=None, solref=None) -> dict:
    meta = json.loads((ep / "meta.json").read_text())
    rows = [json.loads(line) for line in open(ep / "episode.jsonl")]
    if secs:
        rows = [r for r in rows if r["t"] <= secs]
    t0 = time.time()
    sc = variant(count, selfcollide, threads, radius, solref)
    sc.reset(meta["task"], meta["seed"])
    build = time.time() - t0
    f = mujoco.mj_name2id(sc.m, mujoco.mjtObj.mjOBJ_FLEX, "case1")
    vd = td = 0.0
    deep_frames = 0
    t1 = time.time()
    for k, r in enumerate(rows):
        sc.tick(r["action"])
        if k % 5 == 0:
            v, t = depth(sc)
            vd, td = max(vd, v), max(td, t)
            deep_frames += t > 0.01
    wall = time.time() - t1
    return {"case": f"{count[0]}x{count[1]}", "selfcollide": selfcollide, "radius": radius, "solref": solref, "vertices": int(sc.m.flex_vertnum[f]),
            "sim_s": round(rows[-1]["t"], 1), "rtf": round(rows[-1]["t"] / wall, 3), "build_s": round(build, 1),
            "vertex_depth_cm": round(100 * vd, 1), "triangle_depth_cm": round(100 * td, 1),
            "frames_triangle_over_1cm": f"{deep_frames}/{(len(rows) + 4) // 5}",
            "score_end": sc.score(), "area_end": round(area(sc), 2),
            "recorded_score_end": rows[-1]["score"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode")
    ap.add_argument("--count", type=int, nargs=2, default=list(S.CASE_SPEC.case_count))
    ap.add_argument("--selfcollide", default="none", help="MuJoCo flex selfcollide: none, narrow, bvh, sap, auto")
    ap.add_argument("--secs", type=float, help="only the first SECS of the episode")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--radius", type=float, help="the case's flex radius (m; the game's: 0.006)")
    ap.add_argument("--solref", type=float, help="the case's contact time constant (s; the game's: 0.01, >= 0.008)")
    a = ap.parse_args()
    print(json.dumps(run(Path(a.episode), a.count, a.selfcollide, a.secs, a.threads, a.radius, a.solref)), flush=True)


if __name__ == "__main__":
    main()
