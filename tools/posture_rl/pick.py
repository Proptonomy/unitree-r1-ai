"""Which checkpoint is best in our own simulator?   .venv/bin/python pick.py runs/NAME [--arms]     (--arms: on arms831, arms moved)"""
import sys
from pathlib import Path
import numpy as np, common as C, export, judge as G
d = Path(sys.argv[1]); arms = "--arms" in sys.argv; base = (C.HERE / "private/arms831.onnx", False) if arms else (); best = None
if __name__ == "__main__":
    for f in sorted(d.glob("params_[0-9]*.pkl"))[1:][-int(next((a.split("=")[1] for a in sys.argv if a.startswith("--last=")), 99)):]:
        o = str(d / (f.stem + ".onnx")); export.build(f, o, *base); cases = G.CASES[:5] if arms else G.CASES[:2]; R = [r for e in ((1.,) if arms else (1.5, 1., .5)) for r in G.table(o, arms=(arms,), cases=cases, seeds=range(2), ease=e, show=False)]
        one = [r for r in R if "one leg" in r["name"]]; still = lambda r: r["ok"] and r["steps"] == 0 and r.get("move", 99) < 2; good = sum(still(r) and r.get("z", -1) > 5 for r in one); up = sum(r["ok"] for r in R); calm = sum(map(still, R)); tau = np.mean([r["tau"] for r in R]); jump = np.nanmedian([r.get("jump", np.nan) for r in R])
        key = (good + calm + up, -tau); best = max(best or (key, o), (key, o)); print("%-18s up %3d of %3d | feet stay put %3d | one leg held, foot over 5 cm, standing foot still: %2d of %2d | motor mean %3.0f%% | usual largest target jump %.2f rad" % (f.stem, up, len(R), calm, good, len(one), tau, jump), flush=True)
    print("best:", best[1])
