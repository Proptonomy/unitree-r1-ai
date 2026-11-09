"""Put the headset's lossless copies into the takes they belong to. avp/app/fetch_takes.sh runs this.

    uv run --no-project --with numpy python avp/mac/merge_takes.py <fetched folder> [--data sim/household/data/human_demos]

A take started from the Mac is named <date>-<take> on the headset and lives in <data>/<date>/<take>/ with the cameras. Its tracks.avp
and camera files go there, so everything downstream finds one folder and prefers the lossless copy. The headset's meta.json
becomes headset_meta.json: the take's own stays. Nothing is overwritten with less: an existing file is replaced only by a larger one.
A take recorded on the headset alone has no such folder and stays where it was fetched.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wire  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def merge(fetched: Path, data: Path) -> list[dict]:
    out = []
    for tracks in sorted(Path(fetched).rglob("tracks.avp")):
        src = tracks.parent
        date, _, take = src.name.partition("-")
        dst = Path(data) / date / take
        if not (dst / "meta.json").exists():           # the app restarted mid-take and made <take>-2 rather than overwrite <take>
            dst = Path(data) / date / re.sub(r"-\d+$", "", take)
        row = {"take": src.name, "packets_lossless": sum(1 for _ in wire.iter_file(tracks))}
        if not take or not (dst / "meta.json").exists():
            row["merged"] = False
            out.append(row)
            continue
        for f in sorted(src.iterdir()):
            if not f.is_file():
                continue
            target = dst / ("headset_meta.json" if f.name == "meta.json" else f.name)
            if not target.exists() or target.stat().st_size < f.stat().st_size:
                shutil.copy2(f, target)
        live = dst / "avp.tracks.avp"
        if live.exists():
            row["packets_live"] = sum(1 for _ in wire.iter_file(live))
        row["merged"] = True
        row["into"] = str(dst)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fetched")
    ap.add_argument("--data", default=str(REPO / "sim/household/data/human_demos"))
    a = ap.parse_args()
    for row in merge(Path(a.fetched), Path(a.data)):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
