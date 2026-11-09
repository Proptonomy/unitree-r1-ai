"""Policies trained on the synthetic apartment, scored in the worlds built from real plans, on this Mac only. Simulation only.

    sim/household/.venv/bin/python avp/training/world_eval.py --policies <dir with <task>.pt> [--worlds all] [--seeds 9000:9020] --out <dir>

A policy's state has its own size for its own task, so the task comes along: its generic props are moved onto a real counter (rubbish_to_bin), or onto a free patch of a real floor (laundry_to_basket), by one rotation and
translation. What's new is the world around them: walls, what's near, a different floor plan under the same few props. This doesn't test a policy on a different task, or on a counter it hasn't seen the like of.
Prints world ids only; those and the numbers stay on this machine (avp/worlds/FORMAT.md).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("R1AI_G1_POLICY", "groot")

WORLDS = Path.home() / ".cache/r1ai/avp_worlds"
ROBOT_R = 0.1       # clear floor around where the robot stands and walks: it stands 0.13 m from a counter


def rot(theta: float):
    c, s = math.cos(theta), math.sin(theta)
    return lambda x, y: (c * x - s * y, s * x + c * y)


class Frame:
    """Synthetic coordinates to the world's: (ax, ay) goes to (ex, ey), and +y to `face`."""

    def __init__(self, ax: float, ay: float, ex: float, ey: float, face: float, dz: float = 0.0):
        self.a, self.e, self.theta, self.dz = (ax, ay), (ex, ey), face - math.pi / 2, dz
        self.r = rot(self.theta)

    def xy(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = self.r(x - self.a[0], y - self.a[1])
        return (self.e[0] + dx, self.e[1] + dy)

    def yaw(self, a: float) -> float:
        return a + self.theta


def aabb_region(region: dict, f: Frame, dz: float) -> dict:
    """The region's box, turned, as an axis-aligned box around it: FORMAT.md's regions are axis-aligned, so off a right angle it's a little generous."""
    cx, cy, cz = region["center"]
    hx, hy, hz = region["half"]
    x, y = f.xy(cx, cy)
    c, s = abs(math.cos(f.theta)), abs(math.sin(f.theta))
    return {"center": [x, y, cz + dz], "half": [c * hx + s * hy, s * hx + c * hy, hz]}


def transplant(task: dict, world_dir: Path, f: Frame, prop_dz: dict | None = None) -> dict:
    t = copy.deepcopy(task)
    t["world_dir"] = str(world_dir)
    st = t["stand"]
    st["x"], st["y"] = f.xy(st["x"], st["y"])
    st["yaw"] = f.yaw(st["yaw"])
    prop_dz = prop_dz or {}
    for p in t["props"]:
        p["pos"][0], p["pos"][1] = f.xy(p["pos"][0], p["pos"][1])
        p["pos"][2] += prop_dz.get(p["name"], 0.0)
        p["yaw"] = f.theta
    pl = t["plan"]
    if pl.get("source_z") is not None:
        pl["source_z"] += f.dz
    for k in ("release_xy",):
        if pl.get(k):
            pl[k] = list(f.xy(*pl[k]))
    if pl.get("slots"):
        pl["slots"] = [list(f.xy(*s)) for s in pl["slots"]]
    if pl.get("walk_to"):
        legs = pl["walk_to"] if isinstance(pl["walk_to"], list) else [pl["walk_to"]]
        moved = []
        for w in legs:
            x, y = f.xy(w["x"], w["y"])
            moved.append({"x": x, "y": y, "yaw": f.yaw(w["yaw"])})
        pl["walk_to"] = moved
    t["success"]["region"] = aabb_region(t["success"]["region"], f, 0.0)
    return t


def clear_for(task: dict, world_dir: Path) -> bool:
    """The fixed things of the world leave room: for the robot where it stands and walks, for what the task brings."""
    import mujoco
    import numpy as np
    import walk as W
    spec = mujoco.MjSpec.from_file(str(world_dir / "scene.xml"))
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cl = W.Clearance(m, d)
    pts = [(task["stand"]["x"], task["stand"]["y"], ROBOT_R)]
    legs = task["plan"].get("walk_to") or []
    last = pts[0][:2]
    for w in legs:
        for a in np.linspace(0, 1, 8):
            pts.append((last[0] + a * (w["x"] - last[0]), last[1] + a * (w["y"] - last[1]), ROBOT_R))
        last = (w["x"], w["y"])
    for p in task["props"]:
        if p["fixed"]:
            pts.append((p["pos"][0], p["pos"][1], math.hypot(p["half"][0], p["half"][1])))
    return all(cl.at(np.array(q[:2])) >= q[2] for q in pts)


def worlds_for(names: list[str]) -> dict:
    """world id -> {task id: task}: where a transplant fits. A world where nothing fits says so."""
    import scene  # noqa: F401
    import tasks as T
    base = T.synthetic_by_id()
    out = {}
    for w in names:
        d = WORLDS / w
        meta = json.loads((d / "world.json").read_text())
        if meta.get("kind") == "synthetic" or not (d / "scene.xml").exists():
            continue
        got = {}
        spawns = {s["id"]: s for s in meta["spawns"]}
        wipe = next((t for t in meta["tasks"] if t["id"] == "wipe_counter"), None)
        if wipe and wipe["spawn"] in spawns:
            c = wipe["success"]["region"]["center"]
            s = spawns[wipe["spawn"]]
            face = math.atan2(c[1] - s["y"], c[0] - s["x"])
            face = round(face / (math.pi / 2)) * (math.pi / 2) if abs(((face + math.pi / 4) % (math.pi / 2)) - math.pi / 4) < 0.25 else face
            ex, ey = c[0] - 0.16 * math.cos(face), c[1] - 0.16 * math.sin(face)
            dz = (c[2] - 0.05) - 0.90
            f = Frame(5.1, 6.4, ex, ey, face, dz)
            t = transplant(base["rubbish_to_bin"], d, f, {"rubbish0": dz})
            if clear_for(t, d):
                got["rubbish_to_bin"] = t
        # laundry: a free patch of floor, wherever one is
        import mujoco
        import numpy as np
        import walk as W
        m = mujoco.MjSpec.from_file(str(d / "scene.xml")).compile()
        data = mujoco.MjData(m)
        mujoco.mj_forward(m, data)
        cl = W.Clearance(m, data)
        lt = base["laundry_to_basket"]
        basket = T.open_box("laundry_basket", (2.4, 4.45), (0.25, 0.18), 0.34)
        lt = {**lt, "props": lt["props"] + [basket]}
        for s in meta["spawns"]:
            done = False
            for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
                f = Frame(2.3, 3.55, s["x"], s["y"], yaw)
                t = transplant(lt, d, f)
                extra = [(f.xy(x, y)) for x in (2.0, 2.65, 3.2) for y in (3.3, 3.8, 4.3, 4.65)]
                if clear_for(t, d) and all(cl.at(np.array(q)) > 0.08 for q in extra):
                    got["laundry_to_basket"] = t
                    done = True
                    break
            if done:
                break
        out[w] = got
    return out


_policies = {}


def _one(job: dict) -> dict:
    import scene  # noqa: F401
    import play as PL
    import scripted as B
    import evaluate as E
    import train_bc as TB
    task = job["taskdef"]
    try:
        if job["who"] == "policy":
            if job["policy"] not in _policies:
                _policies[job["policy"]] = TB.Policy(job["policy"])
            res = PL.Attempt(task, job["seed"], lambda m, s: E.PolicyDriver(m, _policies[job["policy"]], s), "policy").run()
        elif job["who"] == "scripted":
            res = PL.Attempt(task, job["seed"], PL.scripted_driver(), "scripted").run()
        else:
            res = PL.Attempt(task, job["seed"], lambda m, s: B.NoOne(m, s), "noone", grace=task["seconds"]).run()
    except Exception as e:  # noqa: BLE001
        res = {"task": task["id"], "seed": job["seed"], "who": job["who"], "success": False, "reason": f"error: {type(e).__name__}: {e}"[:300], "counted": 0, "total": 0}
    res["world"] = job["world"]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--worlds", default="all")
    ap.add_argument("--seeds", default="9000:9020")
    ap.add_argument("--who", default="policy,scripted")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import collect as C
    names = sorted(p.parent.name for p in WORLDS.glob("*/world.json")) if a.worlds == "all" else a.worlds.split(",")
    chosen = worlds_for(names)
    jobs = []
    for w, ts in chosen.items():
        print(w, "takes", sorted(ts) or "nothing", flush=True)
        for tid, t in ts.items():
            for who in a.who.split(","):
                p = Path(a.policies).expanduser() / f"{tid}.pt"
                if who == "policy" and not p.exists():
                    continue
                jobs += [{"world": w, "taskdef": t, "seed": s, "who": who, "policy": str(p)} for s in C.parse_seeds(a.seeds)]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, maxtasksperchild=20) as pool, open(out / "results.jsonl", "a") as f:
        for r in pool.imap_unordered(_one, jobs, chunksize=1):
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if len(rows) % max(1, len(jobs) // 10) == 0:
                print(f"{len(rows)}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)
    agg = {}
    for r in rows:
        k = (r["world"], r["task"], r["who"])
        x = agg.setdefault(k, [0, 0, 0])
        x[0] += bool(r["success"])
        x[1] += 1
        x[2] += bool(r.get("fell"))
    lines = [f"{w:16s} {t:20s} {who:9s} {ok:3d}/{n:<3d} fell {fell}" for (w, t, who), (ok, n, fell) in sorted(agg.items())]
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
