"""A home from above: every look (tools/floor_check/free.py) placed where my legs say I was, then shifted a little until it fits what I have already drawn.
   slam.py FILM_FOLDER POSE_FILE OUT.png [lag seconds]     pose lines: time x y yaw lean (robot clock)"""
import glob, json, math, os, sys, time
import cv2, numpy as np, simplejpeg
C = .05                                                                             # metres per square
class Home:
    def __init__(self, size=30.0): self.n = int(size / C); self.o = self.n // 2; self.thing = np.zeros((self.n, self.n), np.float32); self.bare = np.zeros_like(self.thing); self.field = None; self.looks = 0
    def ij(self, p): return np.round(p / C).astype(int) + self.o
    def _field(self):                                                               # how near each square is to something I have drawn: 1 on it, fading over 15 cm
        d = cv2.distanceTransform((self.thing < 1.5).astype(np.uint8), cv2.DIST_L2, 5) * C; self.field = np.exp(-(d / .08) ** 2).astype(np.float32)
    def fit(self, pts, pose, turn=8.0, move=.25):                                   # pts: ahead, left. -> the pose that fits best, how well, and how well the guess did
        if self.field is None: self._field()
        if len(pts) > 400: pts = pts[np.random.default_rng(0).choice(len(pts), 400, False)]
        def score(x, y, a): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); q = self.ij(np.stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c], 1)); return float(self.field[np.clip(q[:, 0], 0, self.n - 1), np.clip(q[:, 1], 0, self.n - 1)].mean())
        x, y, a = pose; first = score(x, y, a); best = (first, x, y, a); m = np.arange(-move, move + .01, .05)
        for da in np.arange(-turn, turn + .1, 1.0):                                 # all shifts at once for one turn
            c, s = math.cos(math.radians(a + da)), math.sin(math.radians(a + da)); q = self.ij(np.stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c], 1)); k = np.round(m / C).astype(int)
            f = self.field[np.clip(q[:, 0][:, None, None] + k[None, :, None], 0, self.n - 1), np.clip(q[:, 1][:, None, None] + k[None, None, :], 0, self.n - 1)].mean(0); f = f - .0015 * abs(da) - .15 * (m[:, None] ** 2 + m[None, :] ** 2); i = np.unravel_index(np.argmax(f), f.shape)
            if f[i] > best[0]: best = (float(f[i]), x + m[i[0]], y + m[i[1]], a + da)
        return best[1:], best[0], first
    def draw(self, r, pose):
        x, y, a = pose; c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); put = lambda p: self.ij(np.stack([x + p[:, 0] * c - p[:, 1] * s, y + p[:, 0] * s + p[:, 1] * c], 1))
        b = np.array(r.get("bare", []), float).reshape(-1, 2) * .1; b = np.concatenate([b + d for d in ([-.025, -.025], [-.025, .025], [.025, -.025], [.025, .025])]) if len(b) else b
        for g, p, v, w in ((self.thing, b, -.6, self.bare), (self.thing, np.array(r.get("things", []), float).reshape(-1, 2) * .05, 1.0, None)):
            if not len(p): continue
            q = np.unique(np.clip(put(p), 0, self.n - 1), axis=0); g[q[:, 0], q[:, 1]] = np.clip(g[q[:, 0], q[:, 1]] + v, -3, 8)
            if w is not None: w[q[:, 0], q[:, 1]] += 1
        self.looks += 1; self.field = None
    def picture(self, trail=(), k=3):
        im = np.full((self.n, self.n, 3), 235, np.uint8); im[self.bare > 0] = (200, 240, 200); im[self.thing > 1.5] = (50, 50, 50)
        for x, y, *_ in trail: i, j = self.ij(np.array([x, y])); im[max(0, i - 1):i + 1, max(0, j - 1):j + 1] = (60, 60, 230)
        w = np.argwhere((self.bare > 0) | (self.thing > 1.5)); lo, hi = np.maximum(w.min(0) - 5, 0), w.max(0) + 6; im = im[lo[0]:hi[0], lo[1]:hi[1]][::-1, ::-1]; return cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../floor_check")); import free
    folder, pf, out = sys.argv[1:4]; lag = float(sys.argv[4]) if len(sys.argv) > 4 else .16; P = np.array([[float(v) for v in l.split()] for l in open(pf) if len(l.split()) == 5]); P[:, 3] = np.unwrap(P[:, 3], period=360)
    at = lambda t: np.array([np.interp(t, P[:, 0], P[:, i]) for i in (1, 2, 3, 4)]); F = [(int(os.path.basename(f)[:-4]) / 1000, f) for f in sorted(glob.glob(folder + "/*.jpg"))]; F = [f for f in F if P[0, 0] + .5 < f[0] - lag < P[-1, 0] - .5]
    h, last, corr, trail, used, torn, blur, gains, t0 = Home(), None, None, [], 0, 0, 0, [], time.time()
    for t, f in F:
        p = at(t - lag); q = at(t - lag - .15)
        if abs(p[2] - q[2]) > 1.2: blur += 1; continue                               # turning: smeared, and the time matters too much
        if last is not None and math.hypot(p[0] - last[0], p[1] - last[1]) < .12 and abs(p[2] - last[2]) < 6: continue
        try: im = simplejpeg.decode_jpeg(open(f, "rb").read(), "BGR", strict=True)
        except ValueError: torn += 1; continue
        r = free.look(im, lean=max(0, min(12, 90 - p[3] + 1)))
        if "things" not in r: continue
        if corr is None: pose = tuple(p[:3])
        else:                                                                       # last corrected pose + what my legs did since
            d = math.radians(corr[2] - last[2]); dx, dy = p[0] - last[0], p[1] - last[1]; pose = (corr[0] + dx * math.cos(d) - dy * math.sin(d), corr[1] + dx * math.sin(d) + dy * math.cos(d), corr[2] + p[2] - last[2])
        pts = np.array(r["things"], float).reshape(-1, 2) * .05; pts = pts[np.hypot(*pts.T) < 3.5]
        if h.looks > 3 and len(pts) > 40: pose, s, s0 = h.fit(pts, pose); gains.append((s0, s))
        h.draw(r, pose); corr, last = pose, p; trail.append(pose); used += 1
    g = np.array(gains) if gains else np.zeros((1, 2)); print("%d pictures: %d drawn, %d torn, %d while turning. fit %.2f -> %.2f. %.0f s of film in %.0f s" % (len(F), used, torn, blur, g[:, 0].mean(), g[:, 1].mean(), F[-1][0] - F[0][0], time.time() - t0)); cv2.imwrite(out, h.picture(trail)); np.savez_compressed(out.replace(".png", ".npz"), thing=h.thing, bare=h.bare, trail=np.array(trail))
