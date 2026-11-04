"""What happened in teleop episodes, and why they did or didn't work: one report per episode and a summary across them.

    sim/household/.venv/bin/python sim/teleop/analyze.py [episode dirs or data/teleop] [--since 2026-11-03T16:00] [--md out.md]

Reads each episode's episode.jsonl + meta.json (server.py's recording) and works out, from the rows alone:
- the grip timeline per hand: each hold's start/end, what it caught (hem / cover / duvet / stack / case / pillow) and
  how many points, and holds that ended while the hand was still closed (a slip);
- the score over time (cover share, the duvet on the bed), the step the episode got to, success and when;
- what moved: how far the duvet's and the cover's centres travelled, and how much of the cover's pulled distance the
  duvet came along with (dragged: the cover didn't slide over it);
- a diagnosis in plain words, from those numbers (e.g. "never held the bare duvet", "the duvet was dragged along");
- the bot's own notes (meta.json "note", when it attached them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "household" / "data" / "teleop"
HANDS = ("left", "right")


def _sidecar(eid: str):
    """The bot's notes, when the server didn't store them in meta.json (bot.py writes data/teleop/bot_logs/<id>.json)."""
    p = DATA / "bot_logs" / f"{eid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _who(ops) -> str:
    if isinstance(ops, dict):
        names = set()
        for v in ops.values():
            for x in (v if isinstance(v, list) else [v]):
                names.add(x.get("op", "?") if isinstance(x, dict) else str(x))
        return ",".join(sorted(names)) or "?"
    return str(ops or "?")


def _centre(flat) -> np.ndarray:
    a = np.asarray(flat, float).ravel()
    if a.size == 7:                 # a rigid body's pose (x y z qw qx qy qz): the pillow
        return a[:3]
    return a.reshape(-1, 3).mean(axis=0)


def holds(rows: list, side: str) -> list:
    """Each hold of one hand: [start t, end t, kind, max points, ended by: release | slip | episode end]."""
    out, cur = [], None
    for r in rows:
        n, kind = r["held"].get(side, 0), (r.get("grip_kind") or {}).get(side) or ""
        closed = (r["action"].get(side) or {}).get("grip", 0)
        if n and cur is None:
            cur = {"t0": r["t"], "kind": kind, "pts": n, "kinds": {kind}}
        elif n and cur is not None:
            cur["pts"] = max(cur["pts"], n); cur["kinds"].add(kind)
        elif not n and cur is not None:
            cur.update(t1=r["t"], end="slip" if closed else "release"); out.append(cur); cur = None
    if cur is not None:
        cur.update(t1=rows[-1]["t"], end="episode end"); out.append(cur)
    for h in out:
        h["kinds"] = sorted(k for k in h["kinds"] if k)
    return out


def _on(task: str) -> bool:
    """Is the scored bag going on? (case_swap: the score follows the new case; the old one is old_inside.)"""
    return "_on" in task or task == "case_swap"


def analyze(ep: Path) -> dict:
    meta = json.loads((ep / "meta.json").read_text())
    rows = [json.loads(line) for line in open(ep / "episode.jsonl")]
    task = meta["task"]
    cloths = [k for k in ("duvet", "cover", "pillow", "case") if k in rows[0]]
    inside = np.array([r["score"]["inside"] for r in rows])
    on_bed = np.array([r["score"].get("on_bed", 1.0) for r in rows])
    rep = {"id": meta["episode_id"], "task": task, "tags": meta.get("tags", []), "frames": len(rows),
           "duration_s": round(rows[-1]["t"], 1), "success": bool(meta.get("success")),
           "first_success_t": meta.get("first_success_t"), "operators": meta.get("operators"),
           "inside": {"start": round(float(inside[0]), 3), "end": round(float(inside[-1]), 3),
                      "best": round(float(inside.max() if _on(task) else inside.min()), 3)},
           "on_bed_min": round(float(on_bed.min()), 3), "step_reached": max((r.get("step") or 0) for r in rows),
           "steps_done": meta.get("steps_done"), "note": meta.get("note") or _sidecar(meta["episode_id"]),
           "holds": {s: holds(rows, s) for s in HANDS}}
    # what moved, and how much the inner piece came along with the outer one
    outer, inner = ("cover", "duvet") if "cover" in rows[0] else ("case", "pillow")
    if outer in rows[0] and inner in rows[0]:
        o = np.array([_centre(r[outer]) for r in rows]); i = np.array([_centre(r[inner]) for r in rows])
        o_path = float(np.linalg.norm(np.diff(o[:, :2], axis=0), axis=1).sum())
        i_path = float(np.linalg.norm(np.diff(i[:, :2], axis=0), axis=1).sum())
        rel = float(np.linalg.norm((o[-1] - i[-1])[:2] - (o[0] - i[0])[:2]))
        rep["moved"] = {f"{outer}_path_m": round(o_path, 2), f"{inner}_path_m": round(i_path, 2),
                        f"{inner}_net_m": round(float(np.linalg.norm((i[-1] - i[0])[:2])), 2),
                        "relative_slide_m": round(rel, 2),
                        "dragged_share": round(i_path / o_path, 2) if o_path > 0.05 else None}
    # grip forces against each hold's limit (rows record forces since 96d209e)
    gf = {s: [((r.get("forces") or {}).get(s) or {}).get("grip") for r in rows] for s in HANDS}
    rep["grip_force_max"] = {s: max([v for v in gf[s] if v is not None], default=None) for s in HANDS}
    # the stricter area score (scene VERSION 9+) and the time each hand spent at the robot's full reach
    ar = [r["score"].get("area") for r in rows if r["score"].get("area") is not None]
    rep["area"] = ({"start": ar[0], "end": ar[-1], "best": max(ar) if _on(task) else min(ar)} if ar else None)
    oi = [r["score"].get("old_inside") for r in rows if r["score"].get("old_inside") is not None]
    rep["old_case"] = ({"start": oi[0], "end": oi[-1], "best": min(oi),
                        "area_end": rows[-1]["score"].get("old_area")} if oi else None)
    rc = [r["reach"] for r in rows if r.get("reach")]
    rep["at_reach"] = ({s: round(float(np.mean([x[s]["out"] > 0.99 for x in rc])), 3) for s in HANDS} if rc else None)
    # the bot's strokes: the score after each one, from its events
    ev = (rep["note"] or {}).get("events") or []
    sv = [e["inside"] for e in ev if e.get("inside") is not None and str(e.get("msg", "")).startswith(("stroke", "push"))]
    rep["stroke_scores"] = sv
    rep["stroke_gains"] = [round(b - a, 3) for a, b in zip([rep["inside"]["start"]] + sv[:-1], sv)]
    rep["diagnosis"] = diagnose(rep, outer, inner)
    rep["good"], rep["improve"] = good_and_improve(rep, outer, inner)
    return rep


def good_and_improve(rep: dict, outer: str, inner: str) -> tuple[list, list]:
    """What worked (to keep) and what to change in the next version, from the same numbers as the diagnosis."""
    good, imp, task = [], [], rep["task"]
    on = _on(task)
    kinds = {s: [k for h in rep["holds"][s] for k in h["kinds"]] for s in HANDS}
    gain = (rep["inside"]["best"] - rep["inside"]["start"]) * (1 if on else -1)
    if rep["success"]:
        good.append(f"reached the goal at {rep['first_success_t']} s: keep this strategy and its settings")
    elif gain >= 0.2:
        good.append(f"real progress: the {outer} moved {gain:.0%} of the way ({rep['inside']['start']:.2f} → best {rep['inside']['best']:.2f})")
    if rep["on_bed_min"] >= 0.85:
        good.append(f"the {inner} stayed on the bed (≥ {rep['on_bed_min']:.0%})")
    if not any(h["end"] == "slip" for s in HANDS for h in rep["holds"][s]):
        good.append("no grip slipped")
    long = [(s, h) for s in HANDS for h in rep["holds"][s] if h["t1"] - h["t0"] > 0.5 * rep["duration_s"]]
    for s, h in long:
        good.append(f"the {s} hand kept its {'/'.join(h['kinds']) or '?'} hold for {h['t1'] - h['t0']:.0f} s")
    g = rep["stroke_gains"]
    if g:
        best = int(np.argmax(np.array(g) * (1 if on else -1)))
        good.append(f"best stroke: #{best + 1} ({g[best]:+.2f}); median per stroke {np.median(g):+.3f}")
    # what to change
    pulls = [h for s in HANDS for h in rep["holds"][s] if "hem" in h["kinds"]]
    if pulls and np.median([h["pts"] for h in pulls]) < 3:
        imp.append(f"the opening grips caught only {np.median([h['pts'] for h in pulls]):.0f} points (median): end the "
                   f"approach 2 cm past the edge, level, inside the mouth (the honest win pinches 2-6, median 4)")
    wrong = [k for s in HANDS for k in kinds[s] if k in ("cover", "case")]
    if on and pulls and wrong:
        imp.append(f"{len(wrong)} pull grip(s) caught the {outer}'s body instead of its opening: aim at the edge point "
                   f"(the opening's points), from the foot side at the edge's height")
    if "stack" in kinds["right"] and on:
        imp.append(f"a pulling grip caught {outer} + {inner} together (stack): approach lower, at the edge, not on top")
    if task == "case_on" and any(h["pts"] >= 5 for h in pulls):
        imp.append("the opening hold took both layers: lift only the top layer (mode top, Alt+grip) so the bottom stays "
                   "flat and the pillow slides in over it")
    m = rep.get("moved") or {}
    if m.get("dragged_share") is not None and m["dragged_share"] > 0.6 and not task.startswith("case"):
        imp.append(f"the {inner} came along with the {outer} ({m['dragged_share']:.0%}): hold the {inner} closer to "
                   f"where it's pulled, or with more points; if it persists, the cloth is too grippy (physics)")
    if rep["on_bed_min"] < 0.85:
        imp.append(f"the {inner} left the bed: shorter pulls, or hold it nearer the bed's centre")
    fmax = [v for v in rep["grip_force_max"].values() if v is not None]
    lim = 60 if task.startswith("case") else 40          # a pillow weld slides at 60 N, a fist on cloth at 40 N
    if fmax and max(fmax) > 0.9 * lim:
        imp.append(f"a grip pulled near its limit ({max(fmax):.0f} N of {lim}): pull slower or with a second hand")
    if g and not rep["success"]:
        last = g[-min(4, len(g)):]
        if abs(np.mean(last)) < 0.01:
            imp.append(f"progress stalled over the last {len(last)} strokes ({np.mean(last):+.3f} each): change the "
                       f"stroke (side, length, re-grip point) rather than repeat it")
    if not g and not rep["success"]:
        imp.append("no per-stroke data: record the bot's events (bot.py --save) to see where it stalls")
    if rep.get("at_reach"):
        far = {s: v for s, v in rep["at_reach"].items() if v > 0.1}
        if far:
            imp.append("at the robot's full reach for " + ", ".join(f"{s} {v:.0%}" for s, v in far.items()) +
                       " of the episode: work nearer the body (bring the pillow or case closer first)")
    a = rep.get("area")
    if a and abs(a["best"] - rep["inside"]["best"]) > 0.2:
        imp.append(f"the area score ({a['start']:.2f} → best {a['best']:.2f}) disagrees with the slice score "
                   f"({rep['inside']['best']:.2f}): the case is on askew; pull it straight, both sides")
    return good, imp


def diagnose(rep: dict, outer: str, inner: str) -> list:
    d, task = [], rep["task"]
    kinds = {s: [k for h in rep["holds"][s] for k in h["kinds"]] for s in HANDS}
    allk = kinds["left"] + kinds["right"]
    if not any(rep["holds"][s] for s in HANDS):
        d.append("no grip ever caught anything")
    # (cover_on holds the duvet through a stack on purpose; removal and stuffing need the bare inner piece)
    if inner in ("duvet", "pillow") and inner not in allk and task != "cover_on":
        d.append(f"never held the bare {inner} (only {sorted(set(allk)) or 'nothing'}): it was free to slide with the {outer}")
    if "stack" in allk:
        n = allk.count("stack")
        d.append(f"{n} grip(s) caught {outer} + {inner} together (stack): at that hand they can't slide past each other")
    slips = [(s, h) for s in HANDS for h in rep["holds"][s] if h["end"] == "slip"]
    if slips:
        d.append(f"{len(slips)} hold(s) slipped out while the hand was still closed: the cloth pulled harder than the grip's limit")
    m = rep.get("moved") or {}
    pillow_moves = task.startswith("case")    # the pillow is meant to move: stuffed in, or drawn out
    if m.get("dragged_share") is not None and m["dragged_share"] > 0.6 and not pillow_moves:
        d.append(f"the {inner} was dragged along: it travelled {m['dragged_share']:.0%} as far as the {outer} "
                 f"(it should stay put while the {outer} slides); relative slide only {m['relative_slide_m']} m")
    if rep["on_bed_min"] < 0.8:
        d.append(f"the {inner} partly left the bed (down to {rep['on_bed_min']:.0%} on it)")
    gain = rep["inside"]["best"] - rep["inside"]["start"]
    if _on(task) and gain < 0.1:
        d.append(f"the {outer} barely went on ({rep['inside']['start']:.2f} → best {rep['inside']['best']:.2f})")
    if ("_off" in task) and -gain < 0.1:
        d.append(f"the {outer} barely came off ({rep['inside']['start']:.2f} → best {rep['inside']['best']:.2f})")
    if rep.get("old_case"):
        o = rep["old_case"]
        d.append(f"the old case: {o['start']:.2f} → {o['end']:.2f} on (best {o['best']:.2f}, area {o['area_end']})" +
                 (" — off" if o["end"] <= 0.1 else " — still on: the swap's first half failed"))
    if rep["success"]:
        d.insert(0, f"success at {rep['first_success_t']} s")
    return d


def to_md(reps: list) -> str:
    out = ["# Teleop episodes: what happened", "",
           "| episode | task | who | s | inside start → end (best) | area start → end (best) | at reach L/R | on bed min | dragged | step | result |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in reps:
        who = _who(r["operators"])
        m = r.get("moved") or {}
        a, ar = r.get("area"), r.get("at_reach")
        area = f"{a['start']} → {a['end']} ({a['best']})" if a else "–"
        reach = f"{ar['left']:.0%} / {ar['right']:.0%}" if ar else "–"
        out.append(f"| {r['id']} | {r['task']} | {who} | {r['duration_s']} | {r['inside']['start']} → {r['inside']['end']} "
                   f"({r['inside']['best']}) | {area} | {reach} | "
                   f"{r['on_bed_min']} | {m.get('dragged_share', '–')} | {r['step_reached']} | "
                   f"{'✓' if r['success'] else '✗'} |")
    for r in reps:
        out += ["", f"## {r['id']}", "", "**What happened**", *[f"- {x}" for x in r["diagnosis"]]]
        out += ["", "**What went well**", *([f"- {x}" for x in r["good"]] or ["- nothing yet"])]
        out += ["", "**Improve next version**", *([f"- {x}" for x in r["improve"]] or ["- (none found)"]), ""]
        for s in HANDS:
            hs = r["holds"][s]
            if hs:
                out.append(f"- {s}: " + "; ".join(f"{h['t0']:.1f}-{h['t1']:.1f} s {'/'.join(h['kinds']) or '?'} ({h['pts']} pts, {h['end']})" for h in hs))
        if r.get("note"):
            n = r["note"]
            out.append(f"- bot strategy {n.get('strategy')} with {n.get('settings')}:")
            out += [f"  - {e['t']} s: {e['msg']}" for e in (n.get("events") or [])[:14]]
    # across episodes: what keeps going wrong
    if len(reps) > 1:
        from collections import Counter
        import re
        key = lambda x: re.sub(r"\b\d+(\.\d+)?\b", "#", x.split(":")[0].split("(")[0]).strip()
        c = Counter(key(x) for r in reps for x in r["diagnosis"] if not x.startswith("success"))
        out += ["", "## Across episodes", "", f"- {sum(r['success'] for r in reps)}/{len(reps)} succeeded"]
        out += [f"- {n}×: {k}" for k, n in c.most_common(8)]
        ci = Counter(key(x) for r in reps for x in r["improve"])
        out += ["", "**Top improvements for the next version**"] + [f"- {n}×: {k}" for k, n in ci.most_common(6)]
        best = max(reps, key=lambda r: (r["success"], (r["inside"]["best"] - r["inside"]["start"]) * (1 if _on(r["task"]) else -1)))
        out += ["", f"**Best episode**: {best['id']} ({best['inside']['start']} → best {best['inside']['best']})"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[str(DATA)])
    ap.add_argument("--since", default="", help="only episodes created at/after this time (meta 'created', ISO)")
    ap.add_argument("--md", default="", help="write the report as markdown here")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    eps = []
    for p in map(Path, a.paths):
        eps += [p] if (p / "meta.json").exists() else sorted(q.parent for q in p.rglob("meta.json") if (q.parent / "episode.jsonl").exists())
    reps = []
    for ep in eps:
        meta = json.loads((ep / "meta.json").read_text())
        if a.since and meta.get("created", "") < a.since:
            continue
        try:
            reps.append(analyze(ep))
        except Exception as e:  # noqa: BLE001 - a broken episode shouldn't stop the report
            print(f"skip {ep.name}: {e}")
    reps.sort(key=lambda r: r["id"])
    if a.json:
        print(json.dumps(reps, indent=1, default=list))
    md = to_md(reps)
    if a.md:
        Path(a.md).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
