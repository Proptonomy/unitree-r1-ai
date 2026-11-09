"""Copies worlds from ~/.cache/r1ai/avp_worlds into avp/native/G1Assets/worlds, which the app bundles, and is gitignored. Previews stay behind.

    python3 avp/native/tools/bundle_assets.py [world ...]     default: every world that has a world.json and a physics folder

Hard links where it can, so a 100 MB model isn't there twice.
"""

import json
import os
import shutil
import sys
from pathlib import Path

SOURCE = Path.home() / ".cache/r1ai/avp_worlds"
DEST = Path(__file__).resolve().parents[1] / "G1Assets/worlds"
SKIP = {"previews", "__pycache__"}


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


def bundle(world: str) -> int:
    src = SOURCE / world
    total = 0
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if p.is_file() and not (set(rel.parts) & SKIP) and not p.name.startswith("."):
            link(p, DEST / world / rel)
            total += p.stat().st_size
    return total


def main():
    wanted = sys.argv[1:] or [p.name for p in SOURCE.iterdir() if (p / "world.json").exists() and (p / "physics").exists()]
    DEST.mkdir(parents=True, exist_ok=True)
    for w in sorted(wanted):
        print(f"{w}: {bundle(w) / 1e6:.0f} MB")
    for gone in [p for p in DEST.iterdir() if p.is_dir() and p.name not in wanted and not (SOURCE / p.name / "world.json").exists()]:
        shutil.rmtree(gone)
        print(f"{gone.name}: gone from the source, removed")


if __name__ == "__main__":
    main()
