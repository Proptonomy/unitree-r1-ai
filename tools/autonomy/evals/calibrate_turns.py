"""Lens, camera tilt and picture delay from turning on the spot: far things must turn exactly as far as my sense of direction says, around the upright axis.
   calibrate_turns.py FILM POSES [seconds the robot clock is ahead]      needs no floor and no leg distance. REST=1: only turns with a rest before and after
   FILM: a folder of <milliseconds>.jpg; POSES: lines of "time x y direction upright", from the pose lines of body.py"""
import glob, math, os, sys; import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
film, poses, off = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.0; cv2.setNumThreads(1)
P = np.array([[float(v) for v in l.split()] for l in open(poses) if len(l.split()) == 5]); P[:, 0] -= off; yaw = np.unwrap(np.radians(P[:, 3])); at = lambda t, k: np.interp(t, P[:, 0], yaw if k == 3 else P[:, k]); T0 = P[0, 0]
LATE = [tuple(map(float, s.split("-"))) for s in os.environ.get("LATE", "").split(",") if s]      # LATE=98-100,128-137: seconds after the first pose when pictures were held up on the way
F = sorted((int(os.path.basename(f)[:-4]) / 1000, f) for f in glob.glob(film + "/*.jpg")); F = [(t, f) for t, f in F if T0 + 1 < t < P[-1, 0] - 1 and not any(a - 1 < t - T0 < b + 2 for a, b in LATE)]
still = lambda t: math.hypot(at(t + .3, 1) - at(t - 1, 1), at(t + .3, 2) - at(t - 1, 2)) < .06; pairs, j = [], 0
for i, (t, f) in enumerate(F):                                            # pairs 6 to 16 degrees apart while I turn on the spot, and pairs across the start and the end of a turn
    if i % 3: continue
    for k in range(i + 1, min(i + 14, len(F))):
        d = abs(math.degrees(at(F[k][0] - .3, 3) - at(t - .3, 3)))
        if F[k][0] - t > .9: break
        if 6 < d < 16:
            if still(t) and still(F[k][0]): pairs.append((i, k))
            break
REST = bool(os.environ.get("REST"))                                       # only pairs where I stood still before and after a turn: then the delay doesn't matter
if REST:
    quiet = lambda t: abs(at(t + .1, 3) - at(t - 1.0, 3)) < .006 and still(t); q = [(i, t) for i, (t, f) in enumerate(F) if i % 2 == 0 and quiet(t)]; pairs, seen = [], {}
    for a in range(len(q)):
        for b in range(a + 1, len(q)):
            i, t = q[a]; k, u = q[b]
            if u - t > 9: break
            d = abs(math.degrees(at(u - .3, 3) - at(t - .3, 3)))
            if 8 < d < 60 and math.hypot(at(u, 1) - at(t, 1), at(u, 2) - at(t, 2)) < .15:
                z = (round(math.degrees(at(t, 3)) / 2), round(math.degrees(at(u, 3)) / 2), int(t / 12))
                if seen.setdefault(z, 0) < 2: seen[z] += 1; pairs.append((i, k))
pairs = pairs[::max(1, len(pairs) // 260)]; sift = cv2.SIFT_create(700); need = sorted({q for p in pairs for q in p})
def feat(i): im = cv2.imread(F[i][1], 0); return i, None if im is None else sift.detectAndCompute(im, None)
with ThreadPoolExecutor(4) as pool: K = dict(pool.map(feat, need))
def ray(p, f): p = p - np.array([640, 360]); r = np.hypot(*p.T) + 1e-9; s = np.sin(r / f); return np.c_[s * p[:, 0] / r, s * p[:, 1] / r, np.cos(r / f)]
def kabsch(a, b): U, _, V = np.linalg.svd(a.T @ b); D = np.diag([1, 1, np.sign(np.linalg.det(V.T @ U.T))]); return V.T @ D @ U.T
M, rng = [], np.random.default_rng(1)
for i, k in pairs:
    if K[i] is None or K[k] is None or K[i][1] is None or K[k][1] is None or min(len(K[i][0]), len(K[k][0])) < 30: continue
    m = [a for a, b in (q for q in cv2.BFMatcher().knnMatch(K[i][1], K[k][1], k=2) if len(q) == 2) if a.distance < .75 * b.distance]
    if len(m) >= 25: M.append((F[i][0], F[k][0], np.array([K[i][0][a.queryIdx].pt for a in m]), np.array([K[k][0][a.trainIdx].pt for a in m])))
def turn(m, f):
    a, b = ray(m[2], f), ray(m[3], f); best = None
    for _ in range(150):
        s = rng.choice(len(a), 3, replace=False); R = kabsch(a[s], b[s]); g = np.linalg.norm(a @ R.T - b, axis=1) < .012
        if best is None or g.sum() > best.sum(): best = g
    if best.sum() < 12: return None
    R = kabsch(a[best], b[best]); v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); w = math.asin(min(1, np.linalg.norm(v) / 2)); res = np.linalg.norm(a[best] @ R.T - b[best], axis=1).mean(); v /= np.linalg.norm(v)
    return w, v, res, best.sum()
print(len(pairs), "pairs,", len(M), "with enough to match", flush=True); base = 640 / math.radians(73)
for x in (.94, .97, 1.0, 1.03, 1.06, 1.1):
    T = [(m, turn(m, base * x)) for m in M]; T = [(m, r) for m, r in T if r]; W = np.array([r[0] * (1 if r[1][1] > 0 else -1) for _, r in T]); t1, t2 = np.array([m[0] for m, _ in T]), np.array([m[1] for m, _ in T]); fits = []
    for d in ([.3] if REST else np.arange(0, .7, .02)):
        y = at(t2 - d, 3) - at(t1 - d, 3); s = (W @ y) / (y @ y); e = np.abs(W - s * y); fits.append((np.sort(e)[:int(.8 * len(e))].mean(), d, s))
    e, d, s = min(fits); each = np.abs(W) / np.abs(at(t2 - d, 3) - at(t1 - d, 3)); up = np.array([r[1] * (-1 if r[1][1] > 0 else 1) for _, r in T]); tilt = np.degrees(np.arctan2(-up[:, 2], -up[:, 1])); roll = np.degrees(np.arctan2(up[:, 0], -up[:, 1])); lean = 90 - at(t1 - d, 4)
    print("lens x %.2f: seen/felt turn %.3f at delay %.2f s (off by %.2f deg) | picture fit %.4f | camera %.1f deg down (middle half %.1f to %.1f), roll %.1f, body lean then %.1f | each turn %.3f (middle half %.3f to %.3f) | %d pairs" % (x, abs(s), d, math.degrees(e), np.mean([r[2] for _, r in T]), np.median(tilt), *np.percentile(tilt, [25, 75]), np.median(roll), np.median(lean), np.median(each), *np.percentile(each, [25, 75]), len(T)), flush=True)
