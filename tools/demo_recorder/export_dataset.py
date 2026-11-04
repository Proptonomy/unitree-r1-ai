"""Copy the shareable part of the recorded human demonstrations into the repo: everything but the videos.

    uv run python tools/demo_recorder/export_dataset.py [--src sim/household/data/human_demos]
                                                         [--out sim/household/data/human_demo_poses]

Takes that are split into episodes (split.py) and not marked as tests are exported to
<out>/<date>-<take>/: take.json (the take's meta), cameras.json (per camera: device, resolution, codec, clock), and
per episode episode.json, labels_vlm.json (if labelled), <cam>.pose.jsonl.gz (MediaPipe, live) and <cam>.wilor.npz
(WiLoR + YOLO pose, offline). The format is in <out>/README.md. Videos stay on the recording Mac.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def export(src: Path, out: Path) -> list[str]:
    done = []
    for meta_p in sorted(src.glob("*/*/meta.json")):
        meta = json.loads(meta_p.read_text())
        take = meta_p.parent
        if meta.get("outcome") == "test" or not (take / "episodes").is_dir():
            continue
        dst = out / f"{take.parent.name}-{take.name}"
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "take.json").write_text(json.dumps(meta, indent=1))
        cams = {}
        for c in sorted(take.glob("*.json")):
            if c.name != "meta.json":
                info = json.loads(c.read_text())
                cams[info["name"]] = {k: v for k, v in info.items() if k != "user_agent"}
        (dst / "cameras.json").write_text(json.dumps(cams, indent=1))
        for ep in sorted((take / "episodes").iterdir()):
            e = dst / "episodes" / ep.name
            e.mkdir(parents=True, exist_ok=True)
            for f in ep.iterdir():
                if f.suffix == ".mp4":
                    continue
                if f.name.endswith(".pose.jsonl"):
                    with open(f, "rb") as fi, gzip.open(e / (f.name + ".gz"), "wb", compresslevel=9) as fo:
                        shutil.copyfileobj(fi, fo)
                else:
                    shutil.copy2(f, e / f.name)
        done.append(dst.name)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(REPO / "sim" / "household" / "data" / "human_demos"))
    ap.add_argument("--out", default=str(REPO / "sim" / "household" / "data" / "human_demo_poses"))
    a = ap.parse_args()
    for d in export(Path(a.src), Path(a.out)):
        print("exported", d)


if __name__ == "__main__":
    main()
