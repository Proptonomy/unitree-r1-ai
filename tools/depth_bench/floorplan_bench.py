"""Live floor plans per depth model against the simulator's true floor plan (Framdrift 3rd floor), 2026-10-31.

One deterministic walk is recorded in the R1 AIR simulator (fake clock, no people, fixed seed): A* on the true layout
from the start through rooms, a full turn at each stop, driven along the path. The bridge's own Memory records the
keyframes, so the frames and poses are what the live worker sees. Two recordings of the same walk:
- truth: the sim's odometry with every error set to zero, so poses are exact and only depth differs;
- odom: the sim's default odometry errors (a few % of distance, slow yaw drift), as the robot would have.
Each model then runs the live worker (`python -m r1ai.recon.live <copy> --model X`) on its own copy, and its
topdown.json/png (floor, clutter, straight walls) is scored against the true layout rasterised at 10 cm:
- truth occupied: walls (glass too) and solids reaching 0.10-1.60 m above the floor; everything else in bounds is free;
- only inside the observed region (what the model mapped, dilated 0.3 m): recall over the whole building is meaningless;
- wall precision: points every 5 cm along the predicted walls within 0.2 m / 0.35 m of truth occupied;
- wall recall: true wall cells in the observed region within 0.2 m / 0.35 m of a predicted wall (also without glass);
- floor IoU: predicted floor vs true free cells in the observed region; main direction error vs the building's.

usage: floorplan_bench.py record <out dir> | run <session> <model> [plan_every] [suffix [live flags...]] | score <session copy> | all <out dir>
"""
import heapq
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from r1ai.simworld import scene as sc  # noqa: E402

SCENE = "framdrift_3etg"
RES = 0.10
BAND = (0.10, 1.60)
GOALS = [(11.0, 12.6), (8.0, 7.5), (5.2, 8.6), (5.2, 4.0), (8.0, 3.0), (12.6, 5.2), (13.6, 7.2), (13.0, 11.0), (11.0, 9.6)]


def load_scene(people: bool = False) -> "sc.Scene":
    s = sc.load(SCENE)
    if not people:
        s.people = []
    return s


# -- truth -----------------------------------------------------------------------------------------------------------
def truth_raster(s: "sc.Scene", res: float = RES, glass: bool = True):
    """Occupied cells (walls and solids in the band) on a grid over the scene bounds: (mask, x0, y0)."""
    x0, x1, y0, y1 = s.bounds
    nx, ny = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    cx = x0 + (np.arange(nx) + 0.5) * res
    cy = y0 + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    occ = np.zeros((nx, ny), bool)
    half = res * 0.5
    for w in s.walls:
        if (not glass and w.transparent) or w.z0 > BAND[1]:
            continue
        (ax, ay), (bx, by) = w.p1, w.p2
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy or 1e-9
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
        occ |= np.hypot(X - (ax + t * dx), Y - (ay + t * dy)) < half + 0.02
    for so in s.solids:
        if not (so.z0 < BAND[1] and so.z1 > BAND[0]):
            continue
        if so.kind == "circle":
            occ |= np.hypot(X - so.cx, Y - so.cy) < so.r + half * 0.5
        else:
            c, sn = math.cos(so.yaw), math.sin(so.yaw)
            lx, ly = c * (X - so.cx) + sn * (Y - so.cy), -sn * (X - so.cx) + c * (Y - so.cy)
            occ |= (np.abs(lx) < so.hw + half * 0.5) & (np.abs(ly) < so.hd + half * 0.5)
    return occ, x0, y0


def dist_to(mask: np.ndarray, res: float = RES) -> np.ndarray:
    """Distance (m) from every cell to the nearest set cell."""
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~mask) * res if mask.any() else np.full(mask.shape, np.inf)


# -- the walk --------------------------------------------------------------------------------------------------------
def astar(free: np.ndarray, a, b):
    """4/8-connected A* on a boolean grid; returns cells from a to b, or None."""
    nx, ny = free.shape
    openq = [(0.0, a)]
    g = {a: 0.0}
    came = {}
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == b:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if not dx and not dy:
                    continue
                n = (cur[0] + dx, cur[1] + dy)
                if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n]:
                    continue
                ng = g[cur] + math.hypot(dx, dy)
                if ng < g.get(n, 1e18):
                    g[n], came[n] = ng, cur
                    heapq.heappush(openq, (ng + math.hypot(b[0] - n[0], b[1] - n[1]), n))
    return None


def plan_route(s: "sc.Scene"):
    occ, x0, y0 = truth_raster(s, RES)
    free = dist_to(occ) > 0.38  # the robot is 0.25 m round: keep a margin
    cell = lambda p: (int((p[0] - x0) / RES), int((p[1] - y0) / RES))  # noqa: E731
    centre = lambda c: (x0 + (c[0] + 0.5) * RES, y0 + (c[1] + 0.5) * RES)  # noqa: E731

    def nearest_free(c):
        ix, iy = np.nonzero(free)
        k = int(np.argmin((ix - c[0]) ** 2 + (iy - c[1]) ** 2))
        return (int(ix[k]), int(iy[k]))

    here = nearest_free(cell(s.start[:2]))
    legs = []
    for gl in GOALS:
        p = astar(free, here, nearest_free(cell(gl)))
        if p is None:
            print("unreachable:", gl)
            continue
        pts = [centre(c) for c in p[::5]] + [centre(p[-1])]  # a waypoint every 0.5 m
        legs.append(pts)
        here = p[-1]
    return legs


def record(out: Path, odom_errors: bool, seed: int = 11) -> Path:
    from r1ai.backends.sim_r1air import R1AirProfile, R1AirSim
    from r1ai.camera import SimCamera
    from r1ai.memory import Memory

    class Clock:
        t = 1000.0

        def __call__(self):
            return self.t

    s = load_scene()
    prof = R1AirProfile()
    if not odom_errors:
        prof = replace(prof, odom_scale_sigma=0.0, odom_lateral_sigma=0.0, odom_yaw_drift_deg=0.0, odom_pos_noise_m=0.0,
                       odom_gap_prob=0.0)
    clock = Clock()
    sim = R1AirSim(profile=prof, scene=s, seed=seed, clock=clock, sleep=lambda x: None, start_thread=False)
    out.mkdir(parents=True, exist_ok=True)
    m = Memory(sim, SimCamera(sim), root=out, clock=clock)
    truth = []

    def run(seconds):
        for _ in range(int(round(seconds / 0.02))):
            clock.t += 0.02
            sim.advance(0.02, clock.t)
            if round(clock.t * 50) % 5 == 0:
                n = m.frames
                m.tick()
                if m.frames != n:
                    truth.append({"i": m.frames, "x": sim.x, "y": sim.y, "heading": sim.heading})

    def go(vx, wz, d):
        sim.walk(vx, 0.0, wz, d)
        m.on_walk(vx, 0.0, wz, d)
        run(d + 0.4)

    run(0.6)
    m.set_recording(True)
    run(0.6)
    for leg in plan_route(s):
        for wx, wy in leg[1:]:
            for _ in range(3):  # turn to face the waypoint (open loop, so check and turn again), then walk to it
                err = (math.atan2(wy - sim.y, wx - sim.x) - sim.heading + math.pi) % (2 * math.pi) - math.pi
                if abs(err) < math.radians(6):
                    break
                go(0.0, math.copysign(0.8, err), min(abs(err) / 0.8, 2.0))
            dist = math.hypot(wx - sim.x, wy - sim.y)
            if dist > 0.05:
                go(0.4, 0.0, dist / 0.4)
        for _ in range(8):  # look around: a full turn in 45 degree steps
            go(0.0, 0.8, math.radians(45) / 0.8)
    m.set_recording(False)
    sess = Path(m.session) if m.session else sorted(out.iterdir())[-1]
    (sess / "truth.jsonl").write_text("".join(json.dumps(t) + "\n" for t in truth))
    print("recorded", sess, m.frames, "keyframes; bumped" if sim.bumped else "")
    return sess


# -- runs and scores -------------------------------------------------------------------------------------------------
def run_model(session: Path, model: str, plan_every: int = 0, extra: list = (), suffix: str = "") -> Path:
    """The live worker on a copy of the session; `extra` are more live-worker flags, `suffix` tells such a run apart."""
    tag = model + (f"-p{plan_every}" if plan_every else "") + (f"-{suffix}" if suffix else "")
    dst = session.parent / f"{session.name}--{tag}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(session, dst, ignore=shutil.ignore_patterns("live"))
    cmd = [str(REPO / ".venv/bin/python"), "-m", "r1ai.recon.live", str(dst), "--model", model, "--fresh"]
    if plan_every:
        cmd += ["--plan-every", str(plan_every)]
    cmd += list(extra)
    t0 = time.time()
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout
    res = json.loads(out[out.index("{"):])
    (dst / "bench_run.json").write_text(json.dumps({"tag": tag, "wall_s": round(time.time() - t0, 1), "load": os.getloadavg(),
                                                    "ms_per_frame": res.get("ms_per_frame")}, indent=1))
    return dst


def score(copy: Path) -> dict:
    s = load_scene()
    meta = json.loads((copy / "live" / "topdown.json").read_text())
    img = np.asarray(Image.open(copy / "live" / "topdown.png").convert("RGBA"))
    # session map frame -> scene frame: the session starts at the sim's start pose (heading = map yaw 0)
    sx, sy, sh = s.start
    c, sn = math.cos(sh), math.sin(sh)
    to_scene = lambda x, y: (sx + c * x - sn * y, sy + sn * x + c * y)  # noqa: E731
    occ, x0, y0 = truth_raster(s, RES)
    occ_ng, _, _ = truth_raster(s, RES, glass=False)
    nx, ny = occ.shape
    cx = x0 + (np.arange(nx) + 0.5) * RES
    cy = y0 + (np.arange(ny) + 0.5) * RES
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    # predicted floor / clutter on the truth grid: sample the topdown image at each truth cell (scene -> map -> pixel)
    mx, my = c * (X - sx) + sn * (Y - sy), -sn * (X - sx) + c * (Y - sy)
    col = np.floor((meta["left_y"] - my) / meta["res"]).astype(int)
    row = np.floor((meta["top_x"] - mx) / meta["res"]).astype(int)
    inside = (row >= 0) & (row < meta["h"]) & (col >= 0) & (col < meta["w"])
    px = np.zeros(X.shape + (4,), np.uint8)
    px[inside] = img[row[inside], col[inside]]
    floor_p = inside & (px[..., 3] > 0) & (px[..., 3] < 100)
    clutter_p = inside & (px[..., 3] >= 100)
    # predicted walls: points every 5 cm, in scene coordinates
    wpts = []
    for ax, ay, bx, by in meta.get("walls", []):
        n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05) + 1)
        for t in np.linspace(0, 1, n):
            wpts.append(to_scene(ax + t * (bx - ax), ay + t * (by - ay)))
    wpts = np.array(wpts) if wpts else np.zeros((0, 2))
    wall_p = np.zeros_like(occ)
    if len(wpts):
        wi = np.clip(((wpts - [x0, y0]) / RES).astype(int), 0, [nx - 1, ny - 1])
        wall_p[wi[:, 0], wi[:, 1]] = True
    from scipy.ndimage import binary_dilation

    observed = binary_dilation(floor_p | clutter_p | wall_p, iterations=3)
    d_truth = dist_to(occ)
    d_truth_ng = dist_to(occ_ng)
    d_pred_wall = dist_to(wall_p)
    d_pred_any = dist_to(wall_p | clutter_p)
    r = {"walls": len(meta.get("walls", [])), "wall_m": round(float(sum(math.hypot(w[2] - w[0], w[3] - w[1]) for w in meta.get("walls", []))), 1)}
    if len(wpts):
        wi = np.clip(((wpts - [x0, y0]) / RES).astype(int), 0, [nx - 1, ny - 1])
        dw = d_truth[wi[:, 0], wi[:, 1]]
        r.update(wall_precision_20=round(float(np.mean(dw <= 0.2)), 3), wall_precision_35=round(float(np.mean(dw <= 0.35)), 3),
                 wall_to_truth_median_cm=round(float(np.median(dw)) * 100, 1))
    tw = occ & observed
    tw_ng = occ_ng & observed
    r.update(wall_recall_20=round(float(np.mean(d_pred_wall[tw] <= 0.2)), 3) if tw.any() else None,
             wall_recall_35=round(float(np.mean(d_pred_wall[tw] <= 0.35)), 3) if tw.any() else None,
             wall_recall_35_no_glass=round(float(np.mean(d_pred_wall[tw_ng] <= 0.35)), 3) if tw_ng.any() else None,
             obstacle_recall_35=round(float(np.mean(d_pred_any[tw] <= 0.35)), 3) if tw.any() else None)
    tf = observed & ~occ & (d_truth > 0.1)
    inter, union = float((floor_p & tf).sum()), float((floor_p | tf).sum())
    r["floor_iou"] = round(inter / union, 3) if union else None
    r["floor_outside_truth_pct"] = round(100 * float((floor_p & (occ | ~observed)).sum()) / max(1, floor_p.sum()), 1)
    true_dir = (-math.degrees(sh)) % 90
    if meta.get("main_deg") is not None:
        e = abs(((meta["main_deg"] - true_dir) + 45) % 90 - 45)
        r["main_dir_err_deg"] = round(e, 1)
    r["observed_m2"] = round(float(observed.sum()) * RES * RES, 1)
    run = json.loads((copy / "bench_run.json").read_text()) if (copy / "bench_run.json").exists() else {}
    r["ms_per_frame"] = (run.get("ms_per_frame") or {})
    r["load"] = [round(v, 1) for v in run.get("load", [])][:1]
    # overlay: the prediction in the scene frame, true layout in blue
    S = 30
    W, H = int((s.bounds[1] - s.bounds[0]) * S), int((s.bounds[3] - s.bounds[2]) * S)
    canvas = np.zeros((nx, ny, 3), np.uint8)
    canvas[:] = (24, 26, 30)
    canvas[floor_p] = (52, 82, 72)
    canvas[clutter_p] = (150, 130, 95)
    im = Image.fromarray(canvas.transpose(1, 0, 2)[::-1]).resize((W, H), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    P = lambda x, y: ((x - x0) * S, (s.bounds[3] - y) * S)  # noqa: E731
    for w in s.walls:
        dr.line([P(*w.p1), P(*w.p2)], fill=(80, 150, 255), width=2)
    for so in s.solids:
        if so.kind == "rect" and so.z0 < BAND[1] and so.z1 > BAND[0]:
            cc, ss = math.cos(so.yaw), math.sin(so.yaw)
            pts = [(so.cx + dx * cc - dy * ss, so.cy + dx * ss + dy * cc) for dx, dy in ((-so.hw, -so.hd), (so.hw, -so.hd), (so.hw, so.hd), (-so.hw, so.hd))]
            dr.polygon([P(*p) for p in pts], outline=(60, 110, 200))
    for ax, ay, bx, by in meta.get("walls", []):
        dr.line([P(*to_scene(ax, ay)), P(*to_scene(bx, by))], fill=(245, 215, 155), width=4)
    dr.text((8, 8), copy.name.split("--")[-1], fill=(255, 255, 255))
    im.save(copy / "overlay.png")
    (copy / "score.json").write_text(json.dumps(r, indent=1))
    return r


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "record":
        out = Path(args[0]).expanduser()
        print(record(out / "truth", odom_errors=False), record(out / "odom", odom_errors=True))
    elif cmd == "run":
        # run <session> <model> [plan_every] [suffix [live flags...]]
        print(run_model(Path(args[0]).expanduser(), args[1], int(args[2]) if len(args) > 2 else 0, args[4:], args[3] if len(args) > 3 else ""))
    elif cmd == "score":
        print(json.dumps(score(Path(args[0]).expanduser()), indent=1))
