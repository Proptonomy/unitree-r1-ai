"""What the app carries: worlds from ~/.cache/r1ai/avp_worlds into avp/native/G1Assets/worlds, gitignored, and every world compiled for every robot, from one definition of each (robots.py).

    R1AI_G1_POLICY=groot sim/household/.venv/bin/python avp/native/tools/bundle_assets.py [world ...]     default: every world with a world.json

A generator's own physics/<robot>.mjb stays where it is, for its own checks: the app's are compiled here, when the scene is newer than they are, so a robot's definition is in one place. Hard links where it can.

Then every robot is tried at every chore whose try is stale (`g1sim-check reach`, mac/ReachCheck.swift, built by mac/build.sh if it isn't there), worlds in parallel,
and reach.json goes by what it did where it never got a hand near the thing. REACH_PROBE=0 skips the tries: reach.json is then the estimate plus any tries still current.
"""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SOURCE = Path.home() / ".cache/r1ai/avp_worlds"
DEST = HERE.parent / "G1Assets/worlds"
ROBOTS = HERE.parent / "G1Assets/robots"
SKIP_DIRS = {"previews", "__pycache__"}
NOT_GRIPPED = ("crumb", "dirt")


def link(src: Path, dst: Path):
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime and dst.stat().st_size == src.stat().st_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def bundle(world: str, robots: list[str]) -> int:
    src = SOURCE / world
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if not p.is_file() or set(rel.parts) & SKIP_DIRS or p.name.startswith(".") or p.name == "scene.xml" or p.suffix == ".mjb" or (rel.parts[0] == "physics" and p.suffix == ".json"):
            continue
        link(p, DEST / world / rel)
    out = DEST / world / "physics"
    scene = src / "scene.xml"
    if scene.exists():
        info = json.loads((src / "world.json").read_text())
        def ours(r: str) -> bool:
            """Built here, and not the generator's own model linked in while its scene was being rewritten: that one has no island sleeping."""
            a, b = out / f"{r}.mjb", src / "physics" / f"{r}.mjb"
            return a.exists() and not (b.exists() and a.stat().st_ino == b.stat().st_ino)
        stale = [r for r in robots if not ours(r) or (out / f"{r}.mjb").stat().st_mtime < max(scene.stat().st_mtime, (ROBOTS / r / "robot.json").stat().st_mtime)]
        old_clearance = (out / "clearance.bin").exists() and (out / "clearance.bin").stat().st_mtime < scene.stat().st_mtime
        if old_clearance and not stale:
            stale = robots[:1]
        if stale:
            import mujoco
            import build_world_physics as B
            grips = [m for m in info.get("movables", []) if not m.startswith(NOT_GRIPPED)]
            B.build(world, lambda: mujoco.MjSpec.from_file(str(scene)), stale, grips, out=out, clearance=not (out / "clearance.bin").exists() or (out / "clearance.bin").stat().st_mtime < scene.stat().st_mtime)
    elif json.loads((src / "world.json").read_text()).get("kind") != "synthetic":
        print(f"{world}: no scene.xml just now, being rebuilt? Its physics stay as they were")
    else:
        # no scene: a world whose physics were compiled where it was made (the apartment, from the simulator's own builder)
        for p in (src / "physics").glob("*"):
            link(p, out / p.name)
    write_reach(world, robots)
    return sum(p.stat().st_size for p in (DEST / world).rglob("*") if p.is_file())


def write_reach(world: str, robots: list[str], force: bool = False):
    """reach.json: the estimate, overruled by the robot's own tries where they're current."""
    src, out = SOURCE / world, DEST / world / "physics"
    scene = src / "scene.xml"
    model = scene if scene.exists() else out / f"{robots[0]}.mjb"
    defs = {r: ROBOTS / r / "robot.json" for r in robots}
    reach, probe = out / "reach.json", out / "reach_probe.json"
    newest = max(model.stat().st_mtime, (src / "world.json").stat().st_mtime, *(p.stat().st_mtime for p in defs.values()), probe.stat().st_mtime if probe.exists() else 0) if model.exists() else 0
    if model.exists() and (force or not reach.exists() or reach.stat().st_mtime < newest):
        import task_reach
        task_reach.write(src, out, model, {r: json.loads(p.read_text()) for r, p in defs.items()}, stamps(world, robots))
        return True
    return False


CHECK = Path.home() / ".cache/r1ai/avp_native/bin/g1sim-check"


def tool_hash() -> str:
    import hashlib
    return hashlib.sha1(CHECK.read_bytes()).hexdigest()[:16] if CHECK.exists() else ""


def fresh_check():
    """g1sim-check built from the Swift as it is now: mac/build.sh when any of what it compiles is newer than it."""
    native = HERE.parent
    sources = [*native.glob("G1Sim/Core/*.swift"), *native.glob("G1Sim/Game/*.swift"), *native.glob("mac/*.swift"), native / "G1Sim/RobotView.swift", native / "G1Sim/WorldStage.swift",
               *(native.parent / "house_app/G1House/Logic").glob("*.swift")]
    if not CHECK.exists() or CHECK.stat().st_mtime < max(p.stat().st_mtime for p in sources if p.exists()):
        subprocess.run([str(native / "mac/build.sh")], check=True, capture_output=True)


def stamps(world: str, robots: list[str]) -> dict[str, str]:
    import task_reach
    tool = tool_hash()
    return {r: task_reach.stamp(ROBOTS / r, DEST / world / "physics", r, tool) for r in robots}


def probe_reach(worlds: list[str], robots: list[str]):
    """Try every robot whose try at a world is stale, worlds in parallel, and keep the others' current tries."""
    fresh_check()
    check = CHECK
    jobs = []
    for w in worlds:
        out = DEST / w / "physics"
        info = json.loads((SOURCE / w / "world.json").read_text())
        if not any(t.get("needs") for t in info.get("tasks", [])):
            continue
        st = stamps(w, robots)
        f = out / "reach_probe.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        stale = [r for r in robots if (out / f"{r}.mjb").exists() and old.get("robots", {}).get(r) != st[r]]
        if stale:
            jobs.append((w, stale, st, old))

    def run(job):
        w, stale, st, old = job
        tmp = DEST / w / "physics" / "reach_probe.new.json"
        r = subprocess.run([str(check), "reach", str(DEST.parent), w, str(tmp), "--robots", ",".join(f"{x}={st[x]}" for x in stale)], capture_output=True, text=True)
        if r.returncode or not tmp.exists():
            return f"{w}: reach tries failed: {(r.stdout + r.stderr)[-300:]}"
        new = json.loads(tmp.read_text())
        tmp.unlink()
        keep = {x for x in old.get("robots", {}) if x not in stale and x in robots}
        merged = {**new, "robots": {**{x: old["robots"][x] for x in keep}, **new["robots"]},
                  "tasks": {t: {**{x: v for x, v in old.get("tasks", {}).get(t, {}).items() if x in keep}, **new["tasks"].get(t, {})}
                            for t in set(old.get("tasks", {})) | set(new["tasks"])}}
        (DEST / w / "physics" / "reach_probe.json").write_text(json.dumps(merged, indent=1, sort_keys=True))
        write_reach(w, robots, force=True)
        never = sorted(f"{t}/{x}" for t, rs in new["tasks"].items() for x, v in rs.items() if v["passes"] == 0)
        return f"{w}: tried {', '.join(stale)}; never reached: {', '.join(never) or 'none'}"

    with ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 2)) as pool:
        for line in pool.map(run, jobs):
            print(line)


def licences() -> str:
    """What's in the bundle and under what terms, from the licence files themselves. The app's own README says what isn't settled."""
    cache = Path.home() / ".cache/r1ai/household"
    def text(rel: str) -> str:
        f = cache / rel
        return f.read_text() if f.exists() else f"(not in this cache: {rel})\n"
    parts = [
        ("G1 model and meshes: MuJoCo Menagerie unitree_g1. Dex5-1 hand and the R1 AIR's model (r1_air_description): Unitree unitree_ros, same licence", "mujoco_menagerie/unitree_g1/LICENSE"),
        ("H1 model: MuJoCo Menagerie unitree_h1", "mujoco_menagerie/unitree_h1/LICENSE"),
        ("H1-2 model and the H1 and H1-2 walking policies: Unitree unitree_rl_gym", "unitree_rl_gym/LICENSE"),
        ("T1 model: MuJoCo Menagerie booster_t1", "mujoco_menagerie/booster_t1/LICENSE"),
        ("T1 walking policy: Booster booster_gym", "booster_gym/LICENSE"),
        ("AgiBot X1 model, meshes and walking policy (rl_walk_leg.onnx): AgiBot agibot_x1_infer, Mulan PSL v2. Colours changed, waist welded, collision hulls added on the hands, rotor inertia on the arm joints",
         "agibot_x1/agibot_x1_infer/LICENSE.txt"),
        ("Berkeley Humanoid Lite walking policy (policy_humanoid_legs.onnx): The Berkeley Humanoid Lite Project Developers, https://github.com/HybridRobotics/berkeley-humanoid-lite, MIT",
         "berkeley_humanoid_lite/Berkeley-Humanoid-Lite/main/LICENCE"),
        ("Berkeley Humanoid Lite model and meshes: \"Berkeley Humanoid Lite Assets\" by The Berkeley Humanoid Lite Project Developers (Yufeng Chi, Qiayuan Liao, Junfeng Long, "
         "Xiaoyu Huang, Sophia Shao, Borivoje Nikolic, Zhongyu Li, Koushil Sreenath; Hybrid Robotics, UC Berkeley), https://github.com/HybridRobotics/berkeley-humanoid-lite-assets, "
         "licensed CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/. Changed here: meshes welded at 0.5 mm and decimated, base frame moved to the IMU, collision boxes, "
         "colours. This adapted model, its meshes and its render files (G1Assets/robots/bhl) are licensed CC BY-SA 4.0 in turn", "berkeley_humanoid_lite/Berkeley-Humanoid-Lite-Assets/main/LICENCE"),
    ]
    out = "".join(f"{name}\n\n{text(rel)}\n\n" for name, rel in parts)
    return out + ("G1's GR00T policies: their Hugging Face repo states no licence. The R1 EDU's model and the R1s' walking policies (the AIR's two, 830 and 831): copied from community sources on the GPU PC, not published by Unitree under any licence we've seen. Both are unsettled: "
                  "private devices only until they are.\n\nMuJoCo: Apache-2.0, Google DeepMind. libccd: BSD-3, Daniel Fiser. MetalSplatter: MIT, Sean Cier. spz-swift: MIT, Niantic Labs and Sean Cier.\n")


def main():
    robots = sorted(p.name for p in ROBOTS.iterdir() if (p / "robot.json").exists())
    wanted = sys.argv[1:] or sorted(p.name for p in SOURCE.iterdir() if (p / "world.json").exists() and not p.name.startswith("_"))
    # A smaller first install: ROBOT_WORLD_ONLY="a3_301 t32_201". What's left out goes from the bundle, and a build without it brings it back.
    only = os.environ.get("ROBOT_WORLD_ONLY", "").split()
    if only:
        wanted = [w for w in wanted if w in only]
    DEST.mkdir(parents=True, exist_ok=True)
    total = 0
    for w in wanted:
        size = bundle(w, robots)
        total += size
        print(f"{w}: {size / 1e6:.0f} MB")
    for gone in [p for p in DEST.iterdir() if p.is_dir() and not (SOURCE / p.name / "world.json").exists() or (only and p.is_dir() and p.name not in only)]:
        shutil.rmtree(gone)
        print(f"{gone.name}: gone from the source, removed")
    if os.environ.get("REACH_PROBE", "1") != "0":
        probe_reach(wanted, robots)
    (HERE.parent / "G1Assets/LICENSES-assets.txt").write_text(licences())
    for old_layout in ("g1.mjb", "g1_render.bin", "g1_render.json", "policy_balance.bin", "policy_walk.bin"):     # from before robots/: nothing reads them
        (HERE.parent / "G1Assets" / old_layout).unlink(missing_ok=True)
    print(f"{len(wanted)} worlds, {len(robots)} robots, {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
