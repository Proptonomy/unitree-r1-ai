"""Exam for my distance check: before and after a straight walk the free distance ahead must shrink by the metres my legs walked; and three pictures of one still scene must agree.
   eyes_exam.py free|ground FILM LOG      FILM: a folder of <milliseconds>.jpg (find.swift with a REC file); LOG: what go.mjs printed that day, "HH:MM:SS   [body] {...}" for each walk
   free.py knows no tilt; ground.py gets 4 degrees for every picture here, on the robot it gets the real one"""
import glob, json, os, re, sys, datetime, warnings; warnings.filterwarnings("ignore")
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "../eyes"), os.path.join(HERE, "../../floor_check")]; which, film, log = sys.argv[1:4]
m = __import__(which); look = (lambda im: m.look(im)) if which == "free" else (lambda im: m.look(im, 4.0))
F = sorted((int(os.path.basename(f)[:-4]) / 1000, f) for f in glob.glob(film + "/*.jpg")); T = np.array([f[0] for f in F]); day = datetime.datetime.fromtimestamp(T[0]); walks, seen = [], set()
for l in open(log, errors="ignore"):
    if not re.match(r"\d\d:\d\d:\d\d", l) or '"walked"' not in l or '"move": "back' in l: continue
    d = json.loads(l[l.index("{"):]); h, mi, s = map(int, l[:8].split(":")); end = (day.replace(hour=h, minute=mi, second=s, microsecond=0)).timestamp()
    if d.get("walked") and abs(d["drifted"] or 0) <= 4 and T[0] < end - 6 and end + 2 < T[-1] and int(end) not in seen: seen.add(int(end)); walks.append((l[:8], end, d["seconds"], d["walked"]))
near = lambda t: F[int(np.argmin(np.abs(T - t)))]; rows, spread, bad = [], [], 0
def free(t):
    f = near(t); im = cv2.imread(f[1])
    if im is None or abs(f[0] - t) > .5: return None
    r = look(im); return None if r.get("why") else r["free"]
for at, end, sec, far in walks:
    a = [x for x in (free(end - sec + q) for q in (-.35, .0, .35)) if x is not None]; b = [x for x in (free(end + q) for q in (.7, 1.0)) if x is not None]
    if len(a) == 3: spread.append(max(a) - min(a))
    if not a or not b: continue
    x, y = float(np.median(a)), float(np.median(b))
    if x < 2.9 and x - far > .35: rows.append((at, far, x, y, x - y - far))
e = np.abs([r[4] for r in rows]); print("%s: %d walks towards something | shrinks wrongly by %.2f m in the middle, %.2f m in the worst tenth, more than half a metre wrong in %d | three looks at one still scene differ by %.2f m in the middle, by more than half a metre in %d of %d" % (which, len(rows), np.median(e), np.percentile(e, 90), (e > .5).sum(), np.median(spread), (np.array(spread) > .5).sum(), len(spread)))
for r in rows: print("  %s walked %.2f: %.2f -> %.2f, off by %+.2f" % r)
