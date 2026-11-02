"""Write out/index.html: every recorded task video with its measured outcome, for showing the runs.

    .venv/bin/python gallery.py [--open]
"""

from __future__ import annotations

import html
import json
import sys
import webbrowser
from pathlib import Path

OUT = Path(__file__).parent / "out"
SKIP = {"events", "crumbs_after_stroke", "grasp_targets"}


def card(video: Path) -> str:
    js = video.with_suffix(".json")
    data = json.loads(js.read_text()) if js.exists() else {}
    fell = data.get("fell")
    badge = ("<span class=bad>fell</span>" if fell else "<span class=ok>did not fall</span>") if fell is not None else ""
    rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(json.dumps(v))}</td></tr>"
                   for k, v in data.items() if k not in SKIP)
    events = "".join(f"<li>{html.escape(json.dumps(e))}</li>" for e in data.get("events", []))
    return f"""<section><h2>{html.escape(video.stem.replace('_', ' '))} {badge}</h2>
<video src="{video.name}" controls muted playsinline preload="metadata"></video>
<table>{rows}</table><details><summary>events</summary><ol>{events}</ol></details></section>"""


def main():
    vids = sorted(OUT.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    page = f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Household sim runs</title>
<style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--muted:#6b6b66;--line:#ddd;--ok:#1a7f37;--bad:#b42318}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecece8;--muted:#9a9a94;--line:#333;--ok:#4ac26b;--bad:#ff7b72}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,system-ui,sans-serif;margin:0 auto;max-width:1000px;padding:16px}}
h1{{font-size:22px}} h2{{font-size:18px;margin:28px 0 8px}} video{{width:100%;border-radius:6px;background:#000}}
table{{border-collapse:collapse;margin:8px 0;font-size:13px}} td{{border-bottom:1px solid var(--line);padding:3px 10px 3px 0;vertical-align:top}}
td:first-child{{color:var(--muted)}} .ok{{color:var(--ok);font-size:14px}} .bad{{color:var(--bad);font-size:14px}}
details{{font-size:12px;color:var(--muted)}} p{{color:var(--muted)}}
</style>
<h1>Household simulation: Unitree G1 with hands in MuJoCo</h1>
<p>Each run: Unitree's own walking policy, our arm control on top, a physics-simulated apartment. Videos play faster
than real time (the factor is in the caption). Plan and limits: docs/household-sim.md in the repo.</p>
{''.join(card(v) for v in vids) or '<p>No runs yet: scripts/household.sh all</p>'}
"""
    (OUT / "index.html").write_text(page)
    print(OUT / "index.html")
    if "--open" in sys.argv:
        webbrowser.open((OUT / "index.html").as_uri())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
