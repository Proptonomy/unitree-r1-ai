"""One line per run of a batch directory (cfgs.json + <i>.jsonl from local_worker / m1_worker): what differed, the outcome."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
keys = sys.argv[2].split(",") if len(sys.argv) > 2 else []
cfgs = json.load(open(d / "cfgs.json"))
pars = [c.get("params", {}) for c in cfgs]
vary = sorted(k for k in set().union(*pars) if len({json.dumps(p.get(k)) for p in pars}) > 1)
for i in range(len(cfgs)):
    f = d / f"{i}.jsonl"
    sm, r, err = None, None, None
    if f.exists():
        for ln in open(f, errors="replace"):
            if '"type":"summary"' in ln:
                sm = json.loads(ln)
            elif '"type":"rating"' in ln:
                r = json.loads(ln)
            elif "Traceback" in ln or "Error" in ln:
                err = ln[:90]
    head = " ".join(f"{k}={pars[i].get(k)}" for k in vary)
    if not sm:
        print(i, head, "NO SUMMARY", err)
        continue
    evs = sm.get("events", [])
    miss = sum(e["event"] == "place miss" for e in evs)
    moves = sum(e["event"] in ("place move", "place hold") for e in evs)
    out = {k: sm.get(k) for k in ("case_cover", "case_bare_m", "case_on_bed", "placed_err_m", "placed_dx_m", "placed_yaw_deg", "placed_z", "fell") if sm.get(k) is not None}
    out = {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}
    print(i, head, "|", "PASS" if r and r.get("pass") else "fail", out, f"moves={moves} miss={miss}", f"t={sm['sim_seconds']:.0f}s wall={sm['wall_seconds']:.0f}s")
    for k in keys:
        for e in evs:
            if e["event"] == k:
                print("    ", json.dumps(e)[:200])
