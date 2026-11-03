"""Skill trials: one piece of a bed task, short, for the feedback loop to tune the strokes quickly (about a minute of
simulation instead of three to five). Each runs the full task's own code with `trial` set, from a start beside the
bed, on one item: duvet 2 with its cover (5 strokes at most), pillow 2 with its case, one side of the sheet.

    worker.py '{"task": "duvet_trial", ...}'   (also pillow_trial, sheet_trial)
"""

from __future__ import annotations

import importlib

import apartment as A

BASE = {"duvet_trial": "duvet_cover", "pillow_trial": "pillowcase", "sheet_trial": "make_bed",
        "uncase_trial": "strip_bed", "uncover_trial": "strip_bed"}


def start(task: str, lay=A.L):
    cx, cy = lay.bed_center
    bw, bl = lay.bed_size
    if task == "pillow_trial":            # behind the foot of the bed, a step from pillow 2
        return (cx + 0.35, cy - bl / 2 - 0.5, 1.5708)
    return (cx + bw / 2 + 0.45, cy - bl / 2 + 0.3, 3.1416)    # beside the bed's right side, near the foot


def runner(task: str):
    base = importlib.import_module(BASE[task])

    def run(opts: dict, summary):
        o = dict(opts, trial=task, start=start(task, opts.get("layout", A.L)), skip_routes=True)
        o["params"] = dict(o.get("params") or {})
        if task == "duvet_trial":        # a trial is short whatever the loop sampled (it ran to 16 strokes, 5 min)
            o["params"]["max_strokes"] = min(5, int(o["params"].get("max_strokes", 5)))
        if task == "pillow_trial":
            o["params"]["strokes"] = min(6, int(o["params"].get("strokes", 6)))
        out = base.run(o, summary)
        out["task"] = task
        return out
    run.PARAMS = getattr(base, "PARAMS", {})
    return run
