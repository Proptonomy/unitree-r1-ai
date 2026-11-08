"""One simulation run, as a worker the web app (server.py) starts: settings in, JSON lines out (stream.py).

    .venv/bin/python worker.py '{"task": "strip_bed", "robot": "g1", "pace": 0}'

Nothing here knows where it runs: the backend reads stdout, so the same worker can run on another machine (a cloud
GPU box) with its output piped back. Settings (all optional except task):
  task       strip_bed | make_bed | wipe_counter
  robot      g1 | r1
  pace       0 = as fast as the machine can; N = held to N x real time
  cloth      sheet grid, e.g. "16x18" (finer = slower)
  fps        frames per simulated second sent to the browser
  engine     mujoco (this file) | isaac: NVIDIA Isaac Sim on the GPU PC (sim/isaac/isaac_worker.py, robot h2,
             tasks pillow_off / pillow_on); this worker relays its lines, so the backend needs no change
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
         "wipe_counter": "Wipe the kitchen counter",
         "autonav": "Walk every room on its own camera + lidar (autonav.py)",
         "duvet_trial": "Trial: duvet 2 into its cover, 5 strokes (trials.py)",
         "pillow_trial": "Trial: pillow 2 into its case (trials.py)",
         "sheet_trial": "Trial: one side of the sheet (trials.py)",
         "pillow_off": "Small bed, one pillow: take the dirty pillowcase off (pillow_scenes.py)",
         "pillow_on": "Small bed, one bare pillow: put the clean pillowcase on (pillow_scenes.py)",
         "pillow_place": "Small bed, one bare pillow: move it to the put-on's start (pillow_scenes.py)",
         "pillow_swap": "Small bed, one pillow: take the dirty pillowcase off, put the clean one on (pillow_scenes.py)",
         "uncase_trial": "Trial: pillow 2 out of its old case (trials.py)",
         "uncover_trial": "Trial: duvet 2 out of its old cover (trials.py)",
         "autoclean": "Clean on its own sensors: to the bedroom, strip the bed, to the kitchen, wipe, back (autoclean.py)"}
ROBOTS = {"g1": "Unitree G1 + hands", "r1": "Unitree R1 EDU + hands",
          "h2": "Unitree H2 + SharpaWave hands (engine isaac only, base pinned)"}
SETTINGS = {   # name -> (default, description): the web app builds its form from this
    "task": ("strip_bed", "what the robot does"),
    "robot": ("g1", "which robot"),
    "hands": ("dex3", "hands: dex3 (Unitree Dex3-1, three fingers) | five (Unitree Dex5-1, five fingers)"),
    "pace": (0.0, "0 = as fast as possible; N = N x real time"),
    "cloth": ("16x18", "sheet grid: vertices along width x length"),
    "fps": (25.0, "frames per simulated second sent to the browser"),
    "rate": (True, "rate the run at the end: checks against the bars + a vision judge on still frames"),
    "judge": ("pass", "vision judge: always | pass (only when the measured checks pass) | never"),
    "start": ("hall", "where the robot starts: hall (walks in) | room (next to the bed / counter, saves the walk)"),
    "solver_iters": (30, "MuJoCo solver iterations per step (fewer = faster, less exact contacts)"),
    "params": ({}, "task parameters (the feedback loop's knobs, see each task's PARAMS)"),
    "host": ("local", "where the worker runs: local, or a host from out/hosts.json (ssh)"),
    "rooms": ("task", "furnished rooms: task (only the room the task needs) | all"),
    "engine": ("mujoco", "physics engine: mujoco | isaac (Isaac Sim on the GPU PC; robot h2, pillow_off / pillow_on)"),
}
# in the room, clear of the furniture: east of the bed, level with its foot (a straight line from below the foot to
# the bed's side crossed the bed's corner and tripped the robot: measured)
ROOM_START = {"bed": lambda lay: (lay.bed_center[0] + lay.bed_size[0] / 2 + 0.7, lay.bed_center[1] - lay.bed_size[1] / 2
                                 - 0.3, 1.5708),
              "kitchen": lambda lay: (lay.route_kitchen[-1][0], lay.route_kitchen[-1][1], 1.5708),
              "hall": lambda lay: lay.start}
TASK_ROOM = {"strip_bed": "bed", "make_bed": "bed", "duvet_cover": "bed", "pillowcase": "bed",
             "wipe_counter": "kitchen", "autonav": "hall", "duvet_trial": "bed", "pillow_trial": "bed",
             "sheet_trial": "bed", "autoclean": "hall", "uncase_trial": "bed", "uncover_trial": "bed",
             "pillow_off": "bed", "pillow_on": "bed", "pillow_swap": "bed", "pillow_place": "bed"}

_lock = threading.Lock()
KNOWN_SCENES: set = set()      # scene hashes the backend already has (settings "known_scenes")


def emit(msg: dict):
    line = json.dumps(msg, separators=(",", ":"))
    if msg.get("type") == "scene":
        # the scene (meshes of the whole apartment) is ~6 MB and the same run after run: when the backend already
        # has it, send its hash only (a remote worker's link was throttled to a few runs by it: measured)
        import hashlib
        h = hashlib.sha1(line.encode()).hexdigest()[:16]
        line = (json.dumps({"type": "scene_ref", "hash": h}) if h in KNOWN_SCENES
                else line[:-1] + f',"hash":"{h}"}}')
    _OUT.put(line, frame=msg.get("type") == "frame")


class _Writer:
    """stdout through a buffer the simulation never waits on: when the reader (a slow, relayed ssh link) falls
    behind, frames waiting to be sent are thinned out (every other one dropped); events, the summary and everything
    else always go through. On the 4070 PC, workers spent most of their time blocked on a full pipe (0.3 CPU each)."""

    MAX_FRAMES = 40

    def __init__(self, out=None):
        import collections
        self.out = out                 # a stream other than sys.stdout (the Isaac worker keeps Kit's log off it)
        self.q = collections.deque()
        self.frames = 0
        self.cond = threading.Condition()
        self.closed = False
        self.dropped = 0
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def put(self, line: str, frame: bool = False):
        with self.cond:
            if frame and self.frames >= self.MAX_FRAMES:
                kept, drop = [], True
                for is_frame, ln in self.q:          # thin the queued frames to half
                    if is_frame:
                        drop = not drop
                        if drop:
                            self.dropped += 1
                            continue
                    kept.append((is_frame, ln))
                self.q.clear()
                self.q.extend(kept)
                self.frames = sum(1 for f, _ in kept if f)
            self.q.append((frame, line))
            self.frames += frame
            self.cond.notify()

    def _run(self):
        while True:
            with self.cond:
                while not self.q and not self.closed:
                    self.cond.wait()
                if not self.q and self.closed:
                    return
                frame, line = self.q.popleft()
                self.frames -= frame
            out = self.out or sys.stdout
            out.write(line + "\n")
            out.flush()

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify()
        self.t.join()


_OUT = _Writer()


def main():
    cfg = {k: v[0] for k, v in SETTINGS.items()}
    arg = sys.argv[1] if len(sys.argv) > 1 else "{}"
    if arg.startswith("@"):            # @file.json: settings from a file (shells on remote workers mangle quotes)
        arg = open(arg[1:], encoding="utf-8").read()
    elif arg.startswith("b64:"):       # b64:<base64 JSON>, same reason
        import base64
        arg = base64.b64decode(arg[4:]).decode()
    cfg.update(json.loads(arg))
    KNOWN_SCENES.update(cfg.get("known_scenes") or [])
    if cfg.get("engine", "mujoco") == "isaac":
        return isaac(cfg)
    if cfg["robot"] == "h2":
        raise SystemExit("the h2 runs on the isaac engine only")
    if cfg["task"] not in TASKS or cfg["robot"] not in ROBOTS:
        raise SystemExit("unknown task or robot")
    if cfg["hands"] not in ("dex3", "five"):
        raise SystemExit("hands: dex3 or five")
    nx, ny = (int(v) for v in str(cfg["cloth"]).lower().split("x"))
    if not (4 <= nx <= 40 and 4 <= ny <= 40):
        raise SystemExit("cloth grid between 4x4 and 40x40")
    pace, fps = float(cfg["pace"]), float(cfg["fps"])
    if not all(map(lambda v: v == v and abs(v) != float("inf"), (pace, fps))) or fps <= 0 or pace < 0:
        raise SystemExit("bad numbers")
    layout = dataclasses.replace(A.L, sheet_count=(nx, ny))
    # no video: the run is recorded as movements (the JSON lines the backend keeps) and replayed in the browser
    rid = cfg.get("run_id")
    from pathlib import Path
    Path("out/runs").mkdir(parents=True, exist_ok=True)
    # video_name (letters, digits, _ and - only): also write an mp4 to out/videos/<name>.mp4 (the PC runner's
    # pc_worker.py fetches it; the browser path leaves it out)
    vname = cfg.get("video_name")
    video = None
    if vname is not None:
        import re
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(vname)):
            raise SystemExit("bad video_name")
        Path("out/videos").mkdir(parents=True, exist_ok=True)
        video = f"out/videos/{vname}.mp4"
    opts = dict(robot=cfg["robot"], hands=cfg["hands"], layout=layout, emit=emit, stream_fps=fps,
                realtime=pace > 0, speed=pace if pace > 0 else 1.0, video=video,
                final_prefix=f"out/runs/{rid}" if rid else None, solver_iters=int(cfg["solver_iters"]),
                params=dict(cfg.get("params") or {}))
    if cfg.get("rooms", "task") == "task" and TASK_ROOM.get(cfg["task"]) == "bed":
        opts["rooms"] = ("bedroom",)   # only the bedroom furnished: faster to build, step and send (apartment.build)
    if cfg["start"] == "room":
        opts.update(start=ROOM_START[TASK_ROOM[cfg["task"]]](layout), skip_routes=True)
    import trials
    if cfg["task"] in trials.BASE:
        import types
        task = types.SimpleNamespace(run=trials.runner(cfg["task"]))
    else:
        task = importlib.import_module(cfg["task"])
    out = task.run(opts, None)
    if cfg.get("inline_views") and out:
        # a remote worker: send the still frames back in the stream (the backend writes them next to the run)
        import base64
        from pathlib import Path
        emit({"type": "views", "names": out.get("final_views", []),
              "png": [base64.b64encode(Path("out/runs", v).read_bytes()).decode() for v in out.get("final_views", [])]})
    if cfg.get("rate", True) and out:
        # rate the run: the measured checks against the bars, and a vision judge on the still frames (judge.py)
        import judge
        from pathlib import Path
        imgs = [Path("out/runs", v).read_bytes() for v in out.get("final_views", [])]
        emit({"type": "rating", **judge.rate(cfg["task"], out, imgs, mode=cfg["judge"])})


ISAAC_TASKS = ("pillow_off", "pillow_on")


def isaac(cfg: dict):
    """engine isaac: run sim/isaac/isaac_worker.py in the Isaac Sim venv, here if this machine has it, else over ssh
    on the host in out/hosts.json that has an "isaac" entry ({"dir": ..., "python": ...}), and pass its JSON lines
    through (frames thinned as usual when the reader falls behind). The backend starts this worker as any other."""
    import os
    import subprocess
    from pathlib import Path
    if cfg["task"] not in ISAAC_TASKS or cfg["robot"] != "h2":
        raise SystemExit(f"engine isaac runs robot h2 on {', '.join(ISAAC_TASKS)}")
    here = Path(__file__).parent
    py = Path(os.environ.get("R1AI_ISAAC_PYTHON", "C:/r1ai/isaac/.venv/Scripts/python.exe"))
    scenes = here / "out" / "scenes"
    known = sorted(set(cfg.get("known_scenes") or []) | ({p.stem for p in scenes.glob("*.json")} if scenes.exists()
                                                         else set()))
    import base64
    b64 = base64.b64encode(json.dumps(dict(cfg, known_scenes=known)).encode()).decode()
    if py.exists():
        cmd = [str(py), "-u", str(here.parent / "isaac" / "isaac_worker.py"), f"b64:{b64}"]
    else:
        try:
            hosts = json.loads((here / "out" / "hosts.json").read_text())
        except (OSError, ValueError):
            hosts = {}
        name, h = next(((k, v) for k, v in hosts.items() if v.get("isaac")), (None, None))
        if not h:
            raise SystemExit("engine isaac: no Isaac Sim here and no host with an \"isaac\" entry in out/hosts.json")
        i = h["isaac"]
        env = "; ".join(f"$env:{k}='{v}'" for k, v in {**h.get("env", {}), **i.get("env", {})}.items())
        rc = f"{env}; cd '{i['dir']}'; & '{i['python']}' -u isaac_worker.py b64:{b64}"
        cmd = ["ssh", "-C", "-o", "ControlMaster=no", "-o", "ControlPath=none", "-o", "BatchMode=yes",
               "-o", "ServerAliveInterval=30", h["ssh"], rc]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        for line in p.stdout:
            line = line.rstrip("\n")
            if line.startswith("{"):
                _OUT.put(line, frame=line.startswith('{"type":"frame"'))
            else:                              # Kit's own log lines: to stderr, the stream stays clean JSON
                print(line, file=sys.stderr, flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
    if p.wait():
        raise SystemExit(f"isaac worker exited with {p.returncode}")


if __name__ == "__main__":
    try:
        main()
    finally:
        _OUT.close()
