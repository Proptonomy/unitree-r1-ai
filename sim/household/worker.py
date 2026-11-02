"""One simulation run, as a worker the web app (server.py) starts: settings in, JSON lines out (stream.py).

    .venv/bin/python worker.py '{"task": "strip_bed", "robot": "g1", "pace": 0}'

Nothing here knows where it runs: the backend reads stdout, so the same worker can run on another machine (a cloud
GPU box) with its output piped back. Settings (all optional except task):
  task       strip_bed | make_bed | wipe_counter
  robot      g1 | r1
  pace       0 = as fast as the machine can; N = held to N x real time
  cloth      sheet grid, e.g. "16x18" (finer = slower)
  fps        frames per simulated second sent to the browser
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import sys
import threading

import apartment as A

TASKS = {"strip_bed": "Strip the bed", "make_bed": "Make the bed (spread a clean sheet)",
         "duvet_cover": "Put the duvet in its cover", "pillowcase": "Pillows into their cases, onto the bed",
         "wipe_counter": "Wipe the kitchen counter"}
ROBOTS = {"g1": "Unitree G1 + hands", "r1": "Unitree R1 EDU + hands"}
SETTINGS = {   # name -> (default, description): the web app builds its form from this
    "task": ("strip_bed", "what the robot does"),
    "robot": ("g1", "which robot"),
    "pace": (0.0, "0 = as fast as possible; N = N x real time"),
    "cloth": ("16x18", "sheet grid: vertices along width x length"),
    "fps": (25.0, "frames per simulated second sent to the browser"),
    "rate": (True, "rate the run at the end: checks against the bars + a vision judge on still frames"),
}

_lock = threading.Lock()


def emit(msg: dict):
    line = json.dumps(msg, separators=(",", ":"))
    with _lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def main():
    cfg = {k: v[0] for k, v in SETTINGS.items()}
    cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
    if cfg["task"] not in TASKS or cfg["robot"] not in ROBOTS:
        raise SystemExit("unknown task or robot")
    nx, ny = (int(v) for v in str(cfg["cloth"]).lower().split("x"))
    if not (4 <= nx <= 40 and 4 <= ny <= 40):
        raise SystemExit("cloth grid between 4x4 and 40x40")
    pace, fps = float(cfg["pace"]), float(cfg["fps"])
    if not all(map(lambda v: v == v and abs(v) != float("inf"), (pace, fps))) or fps <= 0 or pace < 0:
        raise SystemExit("bad numbers")
    layout = dataclasses.replace(A.L, sheet_count=(nx, ny))
    # no video: the run is recorded as movements (the JSON lines the backend keeps) and replayed in the browser
    rid = cfg.get("run_id")
    opts = dict(robot=cfg["robot"], layout=layout, emit=emit, stream_fps=fps,
                realtime=pace > 0, speed=pace if pace > 0 else 1.0, video=None,
                final_prefix=f"out/runs/{rid}" if rid else None)
    task = importlib.import_module(cfg["task"])
    out = task.run(opts, None)
    if cfg.get("rate", True) and out:
        # rate the run: the measured checks against the bars, and a vision judge on the still frames (judge.py)
        import judge
        from pathlib import Path
        imgs = [Path("out/runs", v).read_bytes() for v in out.get("final_views", [])]
        emit({"type": "rating", **judge.rate(cfg["task"], out, imgs)})


if __name__ == "__main__":
    main()
