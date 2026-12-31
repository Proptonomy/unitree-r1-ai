"""What delay, tilt and scale make my eyes agree with my legs? The edges of the floor (seen by the segmentation model) must lie at the same spot in the room, from wherever I look.
   calibrate_eyes.py FILM POSES [seconds the robot clock is ahead]      the masks are kept in KEEP (/tmp), so a second run takes seconds: a new film needs a new KEEP
   Don't believe one free fit of everything: on our film the two halves gave different answers. calibrate_turns.py settles the lens and the tilt first"""
import glob, math, os, sys, time, itertools, warnings; warnings.filterwarnings("ignore")
import numpy as np, cv2
from scipy.spatial import cKDTree
film, poses, off = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
P = np.array([[float(v) for v in l.split()] for l in open(poses) if len(l.split()) == 5]); P[:, 0] -= off; yaw = np.unwrap(np.radians(P[:, 3])); T0 = P[0, 0]
LATE = [tuple(map(float, s.split("-"))) for s in os.environ.get("LATE", "").split(",") if s]      # LATE=98-100,128-137: seconds after the first pose when pictures were held up on the way
F = sorted((int(os.path.basename(f)[:-4]) / 1000, f) for f in glob.glob(film + "/*.jpg")); F = [(t, f) for t, f in F if T0 + 1 < t < P[-1, 0] - 1 and not any(a - 1 < t - T0 < b + 2 for a, b in LATE)]
rate = lambda t: abs(np.interp(t + .1, P[:, 0], yaw) - np.interp(t - .7, P[:, 0], yaw)) / .8; pick, last = [], 0
for t, f in F:
    if t - last > .35 and rate(t) < math.radians(12): pick.append((t, f)); last = t
store = os.path.join(os.environ.get("KEEP", "/tmp"), "masks.npz")
if os.path.exists(store): z = np.load(store); ts, M = z["t"], z["m"]
else:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../eyes")); import torch, ground as G
    ts, M = [], []
    for t, f in pick:
        im = cv2.imread(f)
        if G.torn(im): continue
        with torch.no_grad(): c = G.name(pixel_values=G.norm(cv2.resize(im, (512, 288), interpolation=cv2.INTER_AREA))).logits[0].argmax(0).to(torch.uint8).cpu().numpy()
        ts.append(t); M.append(c)
    ts, M = np.array(ts), np.array(M); np.savez_compressed(store, t=ts, m=M)
FX, UP, CAM = 640 / math.radians(73), 1.115, math.radians(17.16); uu, vv = np.meshgrid((np.arange(0, 512, 2) + .5) * 2.5 - 640, (np.arange(110, 288, 2) + .5) * 2.5 - 360); uu, vv = uu.ravel(), vv.ravel(); r = np.hypot(uu, vv) + 1e-9; fl = np.isin(M, (3, 28))[:, 110::2, ::2].reshape(len(M), -1)
def edges(i, pitch, f=1.0):                                              # floor -> thing, one point per two degrees, in metres from my feet
    s_ = np.sin(r / (FX * f)); x, y, z = s_ * uu / r, s_ * vv / r, np.cos(r / (FX * f)); p = CAM + math.radians(pitch); down = z * math.sin(p) + y * math.cos(p); go = z * math.cos(p) - y * math.sin(p); ok = down > .28
    a, l, w = go[ok] * UP / down[ok], -x[ok] * UP / down[ok], fl[i][ok]; d = np.hypot(a, l); az = np.round(np.degrees(np.arctan2(l, a)) / 2).astype(int); m = (d < 3.2) & (np.abs(az) <= 27); a, l, w, d, az = a[m], l[m], w[m], d[m], az[m]; o = np.lexsort((d, az)); a, l, w, d, az = a[o], l[o], w[o], d[o], az[o]; cut = np.nonzero(np.diff(az))[0] + 1; out = []
    for b, e in zip(np.r_[0, cut], np.r_[cut, len(az)]):
        k = w[b:e]
        if len(k) < 16 or k[:5].mean() < .9: continue
        n = np.nonzero(~k)[0]
        if len(n) < 4: continue
        j = n[1]
        if .75 < d[b + j] < 2.6 and (~k[j:j + 8]).mean() > .7: out.append((a[b + j], l[b + j]))
    return np.array(out).reshape(-1, 2)
def score(delay, bias, scale=1.0, f=1.0, use=None, detail=False):
    E, W, R = [], [], []
    for i in use:
        t = ts[i] - delay; x, y, a = np.interp(t, P[:, 0], P[:, 1]) * scale, np.interp(t, P[:, 0], P[:, 2]) * scale, np.interp(t, P[:, 0], yaw); e = edges(i, 90 - np.interp(t, P[:, 0], P[:, 4]) + bias, f); E.append(len(e)); R.append(np.hypot(*e.T).mean() if len(e) else np.nan)
        W.append(np.c_[x + e[:, 0] * math.cos(a) - e[:, 1] * math.sin(a), y + e[:, 0] * math.sin(a) + e[:, 1] * math.cos(a)] if len(e) else np.zeros((0, 2)))
    tr = [cKDTree(w) if len(w) > 8 else None for w in W]; c = []
    for i in range(len(use)):
        for j in range(i + 1, min(i + 14, len(use))):
            if tr[i] is None or tr[j] is None or not .4 < ts[use[j]] - ts[use[i]] < 9: continue
            pi, pj = (np.array([np.interp(ts[use[k]] - delay, P[:, 0], P[:, q]) for q in (1, 2)]) for k in (i, j)); turn = abs(np.interp(ts[use[i]], P[:, 0], yaw) - np.interp(ts[use[j]], P[:, 0], yaw))
            if np.hypot(*(pi - pj)) < .3 and turn < .26: continue
            d, _ = tr[i].query(W[j]); d = np.minimum(d, .5); c.append(np.sort(d)[:max(4, int(.6 * len(d)))].mean())
    m = np.mean(c) / np.nanmean(R) if c else 9.0                          # relative to how far away the edges are: otherwise a smaller world always looks better
    return (m, len(c), np.nanmean(R)) if detail else m
move = np.array([max(np.hypot(np.interp(t + q, P[:, 0], P[:, 1]) - np.interp(t, P[:, 0], P[:, 1]), np.interp(t + q, P[:, 0], P[:, 2]) - np.interp(t, P[:, 0], P[:, 2])) for q in (-5, 5)) for t in ts]); use = np.nonzero(move > .5)[0]; use = use[::max(1, round(len(use) / 150))]; print(len(use), "of", len(ts), "pictures"); half = [use[:len(use) // 2], use[len(use) // 2:]]
def fit(use):
    b = (.2, 0.0, 1.0, 1.0); best = score(*b, use=use)
    for step in ((.1, 1.5, .06, .03), (.05, .75, .03, .015), (.025, .4, .015, .008)):
        for _ in range(3):
            old = b
            for k in range(4):
                for sgn in (-1, 1, -2, 2):
                    c = list(b); c[k] += sgn * step[k]; v = score(*c, use=use)
                    if v < best: best, b = v, tuple(c)
            if b == old: break
    return b, best
def job(a):
    n, tr, te = a; b, v = fit(tr); return n, b, v, score(*b, use=te) if te is not None else None, score(.3, 0, use=te) if te is not None else None
if __name__ == "__main__":
    import multiprocessing as mp
    print("as it is now: edges disagree by %.3f of their distance (%d pairs, %.2f m away)" % score(.3, 0, use=use, detail=True), flush=True)
    with mp.get_context("fork").Pool(3) as pool:
        for n, b, v, w, w0 in pool.imap_unordered(job, [("first half", half[0], half[1]), ("second half", half[1], half[0]), ("all", use, None)]):
            print("%s: delay %.3f s, tilt %+.2f degrees, legs x %.3f, lens x %.3f -> %.3f" % (n, *b, v) + (" | on the other half %.3f, was %.3f" % (w, w0) if w else ""), flush=True)
