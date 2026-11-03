"""Split a recorded take into episodes: one folder per episode with every camera's clip cut at the same moment (by the
server clock all cameras share, not by each video's own time), the pose rows inside it, and episode.json.

    uv run python tools/demo_recorder/split.py <take_dir> --ref mac \\
        --segments 3-23:case_off,23-58:case_on [--outcomes success,partial] [--note "..."]

Segment times are seconds in the --ref camera's video (read off its frames). Writes <take>/episodes/<nn>-<task>/:
<cam>.mp4 (re-encoded, so the cut is frame-exact), <cam>.pose.jsonl (rows inside, with `t_ep` seconds from the
episode's start added), episode.json; and the list in the take's meta.json under "episodes".
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def cams(take: Path) -> dict[str, dict]:
    return {json.loads(p.read_text())["name"]: json.loads(p.read_text())
            for p in take.glob("*.json") if p.name != "meta.json"}


def split(take: Path, ref: str, segments: list[tuple[float, float, str]], outcomes: list[str], note: str) -> list[dict]:
    meta = json.loads((take / "meta.json").read_text())
    cs = cams(take)
    r0 = cs[ref]["rec_start_ms"]
    out = []
    for k, (t0, t1, task) in enumerate(segments):
        s0, s1 = r0 + 1000 * t0, r0 + 1000 * t1             # server time
        d = take / "episodes" / f"{k + 1:02d}-{task}"
        d.mkdir(parents=True, exist_ok=True)
        files = {}
        for name, c in cs.items():
            v0 = (s0 - c["rec_start_ms"]) / 1000              # this camera's video time
            if v0 < 0 or not (take / c["file"]).exists():
                continue
            clip = d / f"{name}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{v0:.3f}", "-i", str(take / c["file"]), "-t",
                            f"{t1 - t0:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an",
                            "-movflags", "+faststart", str(clip)], check=True)
            rows = []
            pose = take / f"{name}.pose.jsonl"
            if pose.exists():
                for line in open(pose):
                    r = json.loads(line)
                    if s0 <= r["t"] <= s1:
                        rows.append({"t_ep": round((r["t"] - s0) / 1000, 3), **r})
                (d / f"{name}.pose.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            files[name] = {"video": clip.name, "role": c.get("role"), "video_t0_s": round(v0, 3),
                           "pose_rows": len(rows), "hand_rows": sum(bool(r["hands"]) for r in rows)}
        ep = {"episode": d.name, "task": task, "take": meta["take"], "ref_camera": ref,
              "ref_video_s": [t0, t1], "server_ms": [s0, s1], "duration_s": round(t1 - t0, 3),
              "outcome": outcomes[k] if k < len(outcomes) else None, "note": note, "cameras": files,
              "source": "human demonstration (tools/demo_recorder), not robot data"}
        (d / "episode.json").write_text(json.dumps(ep, indent=1))
        out.append(ep)
    meta["episodes"] = [{k: e[k] for k in ("episode", "task", "ref_video_s", "duration_s", "outcome")} for e in out]
    (take / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--ref", required=True, help="the camera whose video times --segments uses")
    ap.add_argument("--segments", required=True, help="t0-t1:task,... (seconds in the ref camera's video)")
    ap.add_argument("--outcomes", default="", help="success|partial|fail,... one per segment")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    segs = []
    for s in a.segments.split(","):
        span, task = s.split(":")
        t0, t1 = map(float, span.split("-"))
        segs.append((t0, t1, task))
    for e in split(Path(a.take), a.ref, segs, [o for o in a.outcomes.split(",") if o], a.note):
        print(e["episode"], f"{e['duration_s']} s", e["outcome"],
              {n: f"{c['pose_rows']} pose rows, {c['hand_rows']} with hands" for n, c in e["cameras"].items()})


if __name__ == "__main__":
    main()
