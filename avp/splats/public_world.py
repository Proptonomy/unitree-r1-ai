"""A public splat scene as a Robot World package: the scene's mesh reduced to colliders, chores, physics, and its trained splat.

    PY=sim/household/.venv/bin/python
    $PY avp/splats/public_world.py WORLD_ID SET [--splat finished.spz] [--no-physics]

SET is prep_eyeful.py's output folder (robot/ points from the scan mesh, transform.json). The world is built the way avp/worlds/office.py builds the
Framdrift office, from tools/scan_scene/build_scene.py's reduction of the points: walls, flat tops (desks, tables: the chores' surfaces), the rest as
cells against the walls. Its colliders are boxes; the splat is only what's drawn. world.json says where the scene comes from, under which licence, and
whether it may be used commercially (`source`): a scene that isn't commercial-friendly says `"use": "internal research only"`.

Scenes, licences and the parts this reads are in PUBLIC_SCENES below; the raw files stay in ~/.cache/r1ai/avp_worlds/_src/ and out of git.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "avp/worlds"), str(HERE), str(ROOT / "tools/scan_scene")]

import deps  # noqa: E402

deps.ready()

EYEFUL = {"licence": "MIT", "holder": "Meta Platforms, Inc. and affiliates", "commercial": True, "use": "any, keep the copyright and MIT notice",
          "attribution": "Eyeful Tower dataset, Meta Platforms, Inc. (MIT). Xu et al., VR-NeRF: High-Fidelity Virtualized Walkable Spaces, SIGGRAPH Asia 2023",
          "url": "https://github.com/facebookresearch/EyefulTower", "relicensed": "2026-03-11, all content under MIT (the repo's changelog)"}
PUBLIC_SCENES = {
    "eyeful_playroom": {"name": "Eyeful playroom (public)", "label": "Playroom", "kind": "living", "scene": "playroom_small", **EYEFUL, "windows": False},
    # room: x0, x1, y0, y1 in the world's frame, read off a top view of the mesh. Outside it the mesh is photogrammetry's guess at what the rig never saw (behind the sofa), and
    # build_scene.py would read those blobs as walls and close the room through the middle of it
    "eyeful_lounge": {"name": "Eyeful lounge (public)", "label": "Lounge", "kind": "living", "scene": "lounge_room", **EYEFUL, "windows": False, "room": [2.0, 6.25, 3.25, 6.8]},
}


def crop(set_dir: Path, room: list[float]) -> Path:
    """robot/ with only the points inside the room (a margin of 5 cm keeps its walls), and the room's rectangle as a wall of points: where the capture saw no wall
    (behind the sofa), office.py would otherwise close the outline through the room."""
    from prep_eyeful import write_points
    from prep_scan import read_ply_points

    P, C = read_ply_points(set_dir / "robot/points.ply")
    x0, x1, y0, y1 = room
    keep = (P[:, 0] > x0 - 0.05) & (P[:, 0] < x1 + 0.05) & (P[:, 1] > y0 - 0.05) & (P[:, 1] < y1 + 0.05)
    import numpy as np

    zs = np.arange(0.0, float(np.percentile(P[keep, 2], 99.5)), 0.02)
    ring = []
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        t = np.linspace(0, 1, int(np.hypot(bx - ax, by - ay) / 0.02))
        xy = np.stack([ax + t * (bx - ax), ay + t * (by - ay)], 1)
        ring.append(np.concatenate([np.repeat(xy, len(zs), 0), np.tile(zs, len(xy))[:, None]], 1))
    ring = np.concatenate(ring).astype(np.float32)
    out = set_dir / "robot_room"
    out.mkdir(exist_ok=True)
    write_points(out / "points.ply", np.concatenate([P[keep], ring]), np.concatenate([C[keep], np.full((len(ring), 3), 0.8, np.float32)]))
    for f in ("trajectory.json", "summary.json"):
        shutil.copy2(set_dir / "robot" / f, out / f)
    print(f"room crop {room}: {int(keep.sum())} of {len(P)} points")
    return out


CELL = 0.1          # m, furniture cells
TOP_MIN = 0.12      # m: lower than this is the floor (a rug, a cable)
TOP_MAX = 1.8       # m: what's higher is a wall fixture or the ceiling
WALL_BAND = 0.14    # m from a wall: the wall's own collider covers it
MIN_POINTS = 12     # per 10 x 10 x 5 cm voxel, for it to count as solid


def mesh_furniture(points_dir: Path, walls: list[dict]) -> list[tuple[float, float, float, float, float]]:
    """What stands on the floor, as boxes from the floor to its top: per 10 cm cell, the highest solid voxel under TOP_MAX; cells of the same top (to 10 cm) merged into
    rectangles. build_scene.py keeps furniture only against walls or when tall (an office's desks and chairs it replaces by type), so a sofa or a coffee table in
    the open would be walked through: here every solid thing is a box of its footprint and height. A table is solid down to the floor, which is right for walking."""
    import numpy as np
    from build_scene import max_rects
    from prep_scan import read_ply_points

    P, _ = read_ply_points(points_dir / "points.ply")
    P = P[(P[:, 2] > 0.04) & (P[:, 2] < TOP_MAX)]
    lo = np.floor(P[:, :2].min(0) / CELL) * CELL
    ij = ((P[:, :2] - lo) / CELL).astype(int)
    k = ((P[:, 2]) / 0.05).astype(int)
    nx, ny, nz = ij[:, 0].max() + 1, ij[:, 1].max() + 1, k.max() + 1
    cnt = np.zeros((ny, nx, nz), np.int32)
    np.add.at(cnt, (ij[:, 1], ij[:, 0], k), 1)
    solid = cnt >= MIN_POINTS
    top = np.where(solid.any(2), (nz - np.argmax(solid[:, :, ::-1], 2)) * 0.05, 0.0)
    cx, cy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * CELL, lo[1] + (np.arange(ny) + 0.5) * CELL)
    near = np.zeros_like(top, bool)
    for w in walls:
        if w["z"][0] > 1.3:
            continue
        a, b = np.array(w["from"], float), np.array(w["to"], float)
        d = b - a
        t = np.clip(((cx - a[0]) * d[0] + (cy - a[1]) * d[1]) / max(float(d @ d), 1e-9), 0, 1)
        near |= np.hypot(cx - a[0] - t * d[0], cy - a[1] - t * d[1]) < WALL_BAND
    q = np.where((top >= TOP_MIN) & ~near, np.ceil(top / CELL) * CELL, 0.0)
    out = []
    for h in sorted(set(np.unique(q)) - {0.0}, reverse=True):
        for x, y, w, hh in max_rects(q == h, 1):
            out.append((float(lo[0] + x * CELL), float(lo[0] + (x + w) * CELL), float(lo[1] + y * CELL), float(lo[1] + (y + hh) * CELL), float(h)))
    return out


def reduce(set_dir: Path, name: str, windows: bool, room: list[float] | None = None) -> Path:
    """build_scene.py on the mesh's points. A mesh has no drift and no people, so no walkers; white walls the mesh left lumpy read as windows, so a room
    known to have none gets painted walls instead."""
    out = set_dir / "scene.json"
    points = crop(set_dir, room) if room else set_dir / "robot"
    subprocess.run(["uv", "run", "--with", "scipy", "python", str(ROOT / "tools/scan_scene/build_scene.py"), str(points), str(out), "--name", name,
                    "--people", "0", "--debug", str(set_dir / "debug")], check=True, cwd=ROOT)
    scene = json.loads(out.read_text())
    if not windows:
        n = sum(w.get("mat") == "window" for w in scene["walls"])
        for w in scene["walls"]:
            if w.get("mat") == "window":
                w["mat"] = "painted"
        scene["comment"] += f" {n} wall stretches the reduction read as windows are painted: the room has none, its white walls came out lumpy in the mesh."
    scene["buttons"] = []
    scene["objects"] = []
    scene["mesh_furniture"] = mesh_furniture(points, scene["walls"])
    scene["comment"] += f" Furniture: {len(scene['mesh_furniture'])} boxes from the mesh's height map (public_world.mesh_furniture), not the reduction's objects."
    out.write_text(json.dumps(scene, indent=1))
    return out


def furnish_from_mesh(office, scene: dict):
    """office.py's furnisher, with the mesh's boxes as the furniture: colliders, and plain blocks in the fallback drawing."""
    import mesh as M
    import pieces as P

    def run(self):
        from shapely.geometry import box

        inside = self.shell.outline.buffer(-0.02)
        kept = [b for b in scene["mesh_furniture"] if inside.intersects(box(b[0], b[2], b[1], b[3]))]       # what the mesh guessed beyond the walls stays out
        for i, (x0, x1, y0, y1, h) in enumerate(kept):
            f = P.Frame((x0 + x1) / 2, (y0 + y1) / 2, 0.0)
            hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
            P.mat(self.vis, "oak" if h < 1.0 else "cabinet").add(f.m(M.z_box(hx, hy, 0.0, h)))
            self.boxes.append(P.Box(f"mesh{i}", (f.t[0], f.t[1], h / 2), (hx, hy, h / 2), 0.0))
        self.notes.append(f"furniture: {len(kept)} boxes ({len(scene['mesh_furniture']) - len(kept)} outside the walls dropped), floor to top, from the mesh's 10 cm height map: a sofa is its seat and back as blocks, "
                          "a table solid to the floor; nothing in the scene is a typed piece, so no counters or beds for the chores")

    office.OfficeFurnisher.run = run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("world_id", choices=sorted(PUBLIC_SCENES))
    ap.add_argument("set", type=Path)
    ap.add_argument("--splat", type=Path, default=None, help="the finished splat (.spz), in the set's frame")
    ap.add_argument("--trained", default="", help="how the splat was made, for world.json: trainer, steps, cap, held-out PSNR")
    ap.add_argument("--no-physics", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    info = PUBLIC_SCENES[a.world_id]
    scene = reduce(a.set, info["name"], info["windows"], info.get("room"))

    sys.modules.setdefault("build_world", __import__("build_world"))
    import office

    source = {"name": info["name"], "kind": "scan", "scene": str(scene)}
    before = deps.CACHE / a.world_id / "world.json"
    kept = json.loads(before.read_text()) if before.exists() else {}
    furnish_from_mesh(office, json.loads(scene.read_text()))
    world = office.build(a.world_id, source, physics=not a.no_physics, render=not a.no_render)
    out = deps.CACHE / a.world_id
    world["kind"] = "splat"
    for r in world["rooms"]:
        r["label"], r["kind"] = info["label"], info["kind"]
    xf = json.loads((a.set / "transform.json").read_text())
    world["source"] = {k: info[k] for k in ("licence", "holder", "commercial", "use", "attribution", "url", "relicensed") if k in info}
    world["source"].update({"scene": info["scene"], "mj_from_source": xf["mj_from_eyeful"]})
    world["notes"] = [f"a public scene: {info['attribution']}; licence {info['licence']}, " + ("commercial use allowed" if info["commercial"] else "internal research only, never commercial"),
                      "what's drawn is the splat; the colliders are the scene's own textured mesh (photogrammetry, metric) reduced to walls, tops and cells by "
                      "tools/scan_scene/build_scene.py, so a chair or a pouf is a box of its size, not its shape",
                      f"the mesh's floor is moved to z = 0 ({xf['floor_eyeful_y'] * 100:+.1f} cm) and its y-up frame turned to z-up; no scale change: the source is in metres",
                      "the room's id is office (office.py's), its label and kind the scene's"] + world["notes"]
    if info.get("room"):
        world["notes"].insert(1, f"invented: the room is closed at the rectangle {info['room']} (x0, x1, y0, y1) where the capture saw no wall (behind the sofa); outside it the mesh is guesswork and is dropped")
    for sp in world["spawns"]:
        if sp["id"] == "office":
            sp["label"] = info["label"]
    if a.splat:
        shutil.copy2(a.splat, out / "splat.spz")
        world["splat"] = {"file": "splat.spz", "bytes": (out / "splat.spz").stat().st_size, "trained": a.trained}
    if kept.get("checks", {}).get("splat_bench"):        # measured by hand on a quiet machine: a rebuild doesn't redo it
        world["checks"]["splat_bench"] = kept["checks"]["splat_bench"]
    if not a.splat and kept.get("splat"):
        world["splat"] = kept["splat"]
    (out / "world.json").write_text(json.dumps(world, indent=1))
    print(a.world_id, "->", out, f"{len(world['tasks'])} tasks, movables {world['movables']}")


if __name__ == "__main__":
    main()
