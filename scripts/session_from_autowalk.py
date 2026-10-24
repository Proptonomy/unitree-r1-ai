#!/usr/bin/env python3
"""Turn an autowalk run (autowalk-runs/<stamp>/step*.jpg + log.jsonl) into a memory session folder for the 3D tools.

Each stepNN.jpg was taken *before* step NN's move, so its pose is the sum of the moves executed in earlier steps
(the planned forward/left/turn of every move the bridge accepted, dead-reckoned like memory.py does). Steps
whose look failed have no image and no move.

    uv run python scripts/session_from_autowalk.py autowalk-runs/20261024-171834 ~/.r1ai/sessions/autowalk-20261024-171834
"""

import argparse
import json
import math
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    steps = {}
    for line in (args.run / "log.jsonl").read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            steps[e["step"]] = e
    (args.out / "frames").mkdir(parents=True, exist_ok=True)
    x = y = yaw = 0.0
    t = None
    lines = []
    i = 0
    for n in sorted(steps):
        e = steps[n]
        img = args.run / ("step%02d.jpg" % n)
        res = e.get("result") or {}
        t = res.get("t", (t or 0.0) + 8.0)  # steps without a move have no time: assume the ~8 s step cadence
        if img.exists():
            i += 1
            name = "frames/%06d.jpg" % i
            shutil.copyfile(img, args.out / name)
            lines.append({"i": i, "t": round(t - 1.0, 3), "file": name, "x": round(x, 3), "y": round(y, 3),
                          "yaw": round(yaw, 4), "moving": False, "step": n})
        plan = res.get("planned") if res.get("code") == 0 else None
        if plan:
            yaw_mid = yaw + math.radians(plan["turn_deg"]) / 2
            x += plan["forward_m"] * math.cos(yaw_mid) - plan["left_m"] * math.sin(yaw_mid)
            y += plan["forward_m"] * math.sin(yaw_mid) + plan["left_m"] * math.cos(yaw_mid)
            yaw += math.radians(plan["turn_deg"])
    (args.out / "poses.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
    (args.out / "landmarks.json").write_text("[]")
    (args.out / "session.json").write_text(json.dumps({"backend": "webrtc", "from": str(args.run)}))
    print("%d keyframes -> %s (end pose x %.2f y %.2f yaw %.0f deg)" % (i, args.out, x, y, math.degrees(yaw)))


if __name__ == "__main__":
    main()
