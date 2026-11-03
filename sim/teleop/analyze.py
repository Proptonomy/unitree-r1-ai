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
    return np.asarray(flat, float).reshape(-1, 3).mean(axis=0)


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
                      "best": round(float(inside.max() if task.endswith("_on") else inside.min()), 3)},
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
    rep["diagnosis"] = diagnose(rep, outer, inner)
    return rep


def diagnose(rep: dict, outer: str, inner: str) -> list:
    d, task = [], rep["task"]
    kinds = {s: [k for h in rep["holds"][s] for k in h["kinds"]] for s in HANDS}
    allk = kinds["left"] + kinds["right"]
    if not any(rep["holds"][s] for s in HANDS):
        d.append("no grip ever caught anything")
    if inner in ("duvet", "pillow") and inner not in allk:
        d.append(f"never held the bare {inner} (only {sorted(set(allk)) or 'nothing'}): it was free to slide with the {outer}")
    if "stack" in allk:
        n = allk.count("stack")
        d.append(f"{n} grip(s) caught {outer} + {inner} together (stack): at that hand they can't slide past each other")
    slips = [(s, h) for s in HANDS for h in rep["holds"][s] if h["end"] == "slip"]
    if slips:
        d.append(f"{len(slips)} hold(s) slipped out while the hand was still closed: the cloth pulled harder than the grip's limit")
    m = rep.get("moved") or {}
    if m.get("dragged_share") is not None and m["dragged_share"] > 0.6:
        d.append(f"the {inner} was dragged along: it travelled {m['dragged_share']:.0%} as far as the {outer} "
                 f"(it should stay put while the {outer} slides); relative slide only {m['relative_slide_m']} m")
    if rep["on_bed_min"] < 0.8:
        d.append(f"the {inner} partly left the bed (down to {rep['on_bed_min']:.0%} on it)")
    gain = rep["inside"]["best"] - rep["inside"]["start"]
    if task.endswith("_on") and gain < 0.1:
        d.append(f"the {outer} barely went on ({rep['inside']['start']:.2f} → best {rep['inside']['best']:.2f})")
    if task.endswith("_off") and -gain < 0.1:
        d.append(f"the {outer} barely came off ({rep['inside']['start']:.2f} → best {rep['inside']['best']:.2f})")
    if rep["success"]:
        d.insert(0, f"success at {rep['first_success_t']} s")
    return d


def to_md(reps: list) -> str:
    out = ["# Teleop episodes: what happened", "",
           "| episode | task | who | s | inside start → end (best) | on bed min | dragged | step | result |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in reps:
        who = _who(r["operators"])
        m = r.get("moved") or {}
        out.append(f"| {r['id']} | {r['task']} | {who} | {r['duration_s']} | {r['inside']['start']} → {r['inside']['end']} "
                   f"({r['inside']['best']}) | {r['on_bed_min']} | {m.get('dragged_share', '–')} | {r['step_reached']} | "
                   f"{'✓' if r['success'] else '✗'} |")
    for r in reps:
        out += ["", f"## {r['id']}", "", *[f"- {x}" for x in r["diagnosis"]]]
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
        c = Counter(x.split(":")[0].split("(")[0].strip() for r in reps for x in r["diagnosis"] if not x.startswith("success"))
        out += ["", "## Across episodes", "", f"- {sum(r['success'] for r in reps)}/{len(reps)} succeeded"]
        out += [f"- {n}×: {k}" for k, n in c.most_common(8)]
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
