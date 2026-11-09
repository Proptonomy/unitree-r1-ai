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
sys.path.insert(0, str(ROOT / "avp/worlds"))

import deps  # noqa: E402

deps.ready()

EYEFUL = {"licence": "MIT", "holder": "Meta Platforms, Inc. and affiliates", "commercial": True, "use": "any, keep the copyright and MIT notice",
          "attribution": "Eyeful Tower dataset, Meta Platforms, Inc. (MIT). Xu et al., VR-NeRF: High-Fidelity Virtualized Walkable Spaces, SIGGRAPH Asia 2023",
          "url": "https://github.com/facebookresearch/EyefulTower", "relicensed": "2026-03-11, all content under MIT (the repo's changelog)"}
PUBLIC_SCENES = {
    "eyeful_playroom": {"name": "Eyeful playroom (public)", "label": "Playroom", "kind": "living", "scene": "playroom_small", **EYEFUL, "windows": False},
    "eyeful_lounge": {"name": "Eyeful lounge (public)", "label": "Lounge", "kind": "living", "scene": "lounge_room", **EYEFUL, "windows": True},
}


def reduce(set_dir: Path, name: str, windows: bool) -> Path:
    """build_scene.py on the mesh's points. A mesh has no drift and no people, so no walkers; white walls the mesh left lumpy read as windows, so a room
    known to have none gets painted walls instead."""
    out = set_dir / "scene.json"
    subprocess.run(["uv", "run", "--with", "scipy", "python", str(ROOT / "tools/scan_scene/build_scene.py"), str(set_dir / "robot"), str(out), "--name", name,
                    "--people", "0", "--debug", str(set_dir / "debug")], check=True, cwd=ROOT)
    scene = json.loads(out.read_text())
    if not windows:
        n = sum(w.get("mat") == "window" for w in scene["walls"])
        for w in scene["walls"]:
            if w.get("mat") == "window":
                w["mat"] = "painted"
        scene["comment"] += f" {n} wall stretches the reduction read as windows are painted: the room has none, its white walls came out lumpy in the mesh."
    scene["buttons"] = []
    out.write_text(json.dumps(scene, indent=1))
    return out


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
    scene = reduce(a.set, info["name"], info["windows"])

    sys.modules.setdefault("build_world", __import__("build_world"))
    import office

    source = {"name": info["name"], "kind": "scan", "scene": str(scene)}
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
    if a.splat:
        shutil.copy2(a.splat, out / "splat.spz")
        world["splat"] = {"file": "splat.spz", "bytes": (out / "splat.spz").stat().st_size, "trained": a.trained}
    (out / "world.json").write_text(json.dumps(world, indent=1))
    print(a.world_id, "->", out, f"{len(world['tasks'])} tasks, movables {world['movables']}")


if __name__ == "__main__":
    main()
