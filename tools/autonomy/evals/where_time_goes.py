"""Where the time of a trip goes: walking, turning, standing. where_time_goes.py LOG (what go.mjs printed) -> one line per trip."""
import json, re, sys
L = open(sys.argv[1], errors="ignore").read().split("\n")
sec = lambda l: int(l[:2]) * 3600 + int(l[3:5]) * 60 + int(l[6:8]); t = None
for l in L:
    if not re.match(r"\d\d:\d\d:\d\d", l): continue
    if "[body] -> go to" in l: t = dict(goal=l.split("go to ")[1], at=l[:8], start=sec(l), walk=0.0, turn=0.0, m=0.0, walks=0, turns=0, refused=0, deg=0)
    elif t and '{"move": "' in l:
        d = json.loads(l[l.index("{"):]); k = d["move"].split()[0]
        if k in ("walk", "stride", "back"): t["walk"] += d.get("seconds", 0); t["m"] += abs(d.get("walked") or 0); t["walks"] += 1
        if k == "turn": t["turn"] += d.get("seconds", 0); t["turns"] += 1; t["deg"] += abs(d.get("turned") or 0)
    elif t and "could not walk" in l: t["refused"] += 1
    elif t and re.search(r"\[body\] goto .*: .*walks", l):
        s = sec(l) - t["start"]; print("%s %s: %s | %d s = walking %.0f, turning %.0f, standing %.0f | %.1f m in %d walks, %d turns (%d deg), refused %d" % (t["at"], t["goal"][:40], l.split(": ", 1)[1][:40], s, t["walk"], t["turn"], s - t["walk"] - t["turn"], t["m"], t["walks"], t["turns"], t["deg"], t["refused"])); t = None
