"""How far is the floor free in front of the robot? One picture from its head camera -> metres, for the strip its body needs.
   Runs on the laptop (Depth Anything V2 Small, two versions). The picture is turned into a flat view looking down and ahead; in such a view an even
   floor is a flat plane in the model's numbers, so whatever stands up from that plane is something it could walk into.
   free.py PICTURE...   test (writes free-NAME with the result drawn in, to $OUT)
   free.py --serve SOCKET NEWEST.jpg   answers {"free": m, "left": m, "right": m, "fan": {degrees: m}, "at": ms} to every line; a line with "map" in it also gets
                                    "things" and "bare", the room from above for tools/autonomy/map.mjs
   It does not see: steps down, low edges such as a door sill, and glass."""
import json, math, os, socket, sys, time
import cv2, numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModelForDepthEstimation
F, UP, W, H, VIEW, PITCH = 640 / math.radians(73), 1.115, 518, 392, 250.0, 34.0     # the lens; the flat view: size, focal length, degrees down
RISE = float(os.environ.get('RISE', 0.7))                                            # how far above the floor plane counts as a thing (smaller = more careful)
NOT_FLOOR = 2.2                                                                    # the second model puts a real floor 2.0 to 5 of its metres below the camera and that table top 0.8 to 2.0 (185 pictures, 31.12.2026)
TALL = 1.30                                                                        # the robot's height, with a little to spare
HALF, FAR = .33, 3.0                                                               # half the strip the body needs, and how far to look
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
net, metres = (AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-" + n).to(DEV).eval() for n in ("Small-hf", "Metric-Indoor-Small-hf"))   # the first is sharper, the second knows how far
def run(n, x):
    with torch.no_grad(): d = n(pixel_values=x).predicted_depth[0].float().cpu().numpy()
    return d if d.shape == (H, W) else cv2.resize(d, (W, H))
def plane(d, P, near, tol, tries=120):
    """The flat floor among the near pixels -> its three numbers and the share that agrees, or None."""
    A, b = P[near], d[near]; rng = np.random.default_rng(0); best, count = None, -1
    for _ in range(tries):
        i = rng.integers(0, len(b), 3)
        try: c = np.linalg.solve(A[i], b[i])
        except np.linalg.LinAlgError: continue
        if c[1] <= 0: continue                                                      # the floor gets nearer further down
        n = (np.abs(A[::7] @ c - b[::7]) < tol).sum()
        if n > count: best, count = c, n
    if best is None: return None, 0.0
    ok = np.abs(A @ best - b) < tol; return np.linalg.lstsq(A[ok], b[ok], rcond=None)[0], float(ok.mean())
u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)); X, Y = (u - W / 2) / VIEW, (v - H / 2) / VIEW
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)

def geometry(lean):
    cam, p = math.radians(17.16 + lean), math.radians(PITCH)
    A, D = np.cos(p) - Y * np.sin(p), np.sin(p) + Y * np.cos(p)                     # ahead and down, for each pixel of the flat view
    z, y = A * math.cos(cam) + D * math.sin(cam), D * math.cos(cam) - A * math.sin(cam); h = np.hypot(X, y) + 1e-9; t = np.arctan2(h, z)
    k = np.where(D > .05, UP / np.maximum(D, .05), np.inf)
    return (640 + F * t * X / h).astype(np.float32), (360 + F * t * y / h).astype(np.float32), A * k, -X * k   # where to look in the picture; the floor there: ahead, left
GEO = {}

def look(img, lean=5.0, debug=None):
    g = GEO.setdefault(round(lean), geometry(round(lean))); mu, mv, ahead, left = g
    flat = cv2.remap(img, mu, mv, cv2.INTER_LINEAR); x = torch.from_numpy(((flat[:, :, ::-1] / 255.0 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1))[None].to(DEV)
    d = run(net, x); P = np.stack([X, Y, np.ones_like(X)], -1); near = (ahead > .55) & (ahead < 1.6) & (np.abs(left) < .7) & (mv < 717); spread = lambda q: max(1e-6, np.percentile(q, 98) - np.percentile(q, 2))
    tol = .035 * spread(d); c, share = plane(d, P, near, tol)
    shut = lambda why, **k: dict(free=.3, left=.3, right=.3, floor=round(share, 2), fan={q: .3 for q in range(-30, 31, 10)}, blocked=why, **k)
    if c is None or share < .35: return shut("no floor recognised")
    # a table top right in front is as flat as a floor, but it is much nearer to the camera: the second model says how near
    e = 1 / np.maximum(run(metres, x), .05); c2, _ = plane(e, P, near, .035 * spread(e), 60); pr = math.radians(PITCH); below = math.cos(pr) / max(c2[1], 1e-3) if c2 is not None else 99.0
    if below < NOT_FLOOR: return shut("something flat right in front, not the floor", plane=round(below, 2))
    seen = (mu > 2) & (mu < 1277) & (mv > 2) & (mv < 717); up = seen & (d - P @ c > RISE * tol)
    up = cv2.morphologyEx(up.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    # the plane also gives the scale: on the floor 1/depth is known, so every pixel gets a real place in the room. A table top hangs in the air: seen against
    # the floor behind it, it looks further away than it is (the robot walked into one before this was measured).
    sc = c[1] * UP / math.cos(pr); off = c[2] - sc * math.sin(pr) / UP; z = sc / np.maximum(d - off, 1e-3)
    A_, D_ = np.cos(pr) - Y * np.sin(pr), np.sin(pr) + Y * np.cos(pr); high = UP - D_ * z; body = up & (high > .04) & (high < TALL) & (z < 12)
    ahead, left, up = np.where(body, np.minimum(A_ * z, ahead), ahead), np.where(body, -X * z, left), body
    def strip(lo, hi):                                                              # nearest thing standing on the floor between lo and hi metres to the left
        m = up & (left > lo) & (left < hi) & (ahead > .2) & (ahead < FAR)
        if m.sum() < 25: return FAR
        rows = np.sort(ahead[m]); return float(rows[min(len(rows) - 1, 25)])
    r = dict(free=round(strip(-HALF, HALF), 2), left=round(strip(HALF * .5, HALF * 2.5), 2), right=round(strip(-HALF * 2.5, -HALF * .5), 2), floor=round(share, 2), plane=round(below, 2))
    fan = {}                                                                        # the same strip in other directions, + = to the left
    for deg in range(-30, 31, 10):
        c_, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg)); al, le = ahead * c_ + left * s_, left * c_ - ahead * s_
        m = up & (np.abs(le) < HALF) & (al > .2) & (al < FAR); fan[deg] = FAR if m.sum() < 25 else round(float(np.sort(al[m])[25]), 2)
    r["fan"] = fan
    # the room from above: which 5 cm squares have something standing on them, and where bare floor is visible (10 cm squares). [ahead, left] in squares.
    a, l = ahead[up], left[up]; k = (a > .3) & (a < 4.0) & (np.abs(l) < 3.0); ij = np.stack([np.round(a[k] / .05), np.round(l[k] / .05)], 1).astype(int)
    if len(ij):
        q, n = np.unique(ij, axis=0, return_counts=True); far2 = (q[:, 0] * .05) ** 2 + (q[:, 1] * .05) ** 2; q = q[n >= np.maximum(4, 40 / np.maximum(far2, .25))]     # single pixels smeared between two things don't count
        r["things"] = q.tolist()
    else: r["things"] = []
    m = seen & ~up & (ahead > .3) & (ahead < 3.6) & (np.abs(left) < 3.0); q, n = np.unique(np.stack([np.round(ahead[m] / .1), np.round(left[m] / .1)], 1).astype(int), axis=0, return_counts=True); r["bare"] = q[n >= 3].tolist()
    m = up & (np.abs(left) < .24) & (ahead > .3); r["tight"] = FAR if m.sum() < 25 else round(float(np.sort(ahead[m])[min(m.sum() - 1, 25)]), 2)      # the same as free, for a strip just as wide as the body
    if debug:
        o = flat.copy(); o[up] = (.45 * o[up] + .55 * np.array([0, 0, 255])).astype(np.uint8); s = ~up & (np.abs(left) < HALF) & (ahead > .45) & (ahead < r["free"]); o[s] = (.6 * o[s] + .4 * np.array([0, 220, 0])).astype(np.uint8)
        cv2.putText(o, json.dumps({k: v for k, v in r.items() if k not in ("things", "bare")}), (6, 16), 0, .42, (255, 255, 255), 1); cv2.imwrite(debug, o)
    return r

if __name__ == "__main__":
    if sys.argv[1] != "--serve":
        for f in sys.argv[1:]:
            im = cv2.imread(f); im = cv2.resize(im, (1280, 720)); look(im); t = time.time(); r = look(im, debug=os.path.join(os.environ.get("OUT", "/tmp"), "free-" + os.path.basename(f))); print(os.path.basename(f), json.dumps({k: v for k, v in r.items() if k not in ("things", "bare")}), "%.0f ms" % (1000 * (time.time() - t)))
        sys.exit()
    path, eye = sys.argv[2:4]
    if os.path.exists(path): os.unlink(path)
    s = socket.socket(socket.AF_UNIX); s.bind(path); s.listen(4); print("ready", flush=True)
    while True:
        c, _ = s.accept()
        try:
            f = c.makefile("r"); want = f.readline(); at = os.path.getmtime(eye); im = cv2.imread(eye)
            r = look(im) if im is not None and time.time() - at < 1.5 else dict(free=0.0, why="no fresh picture"); r["at"] = int(at * 1000)
            if "map" not in want: r.pop("things", 0); r.pop("bare", 0)
            c.sendall((json.dumps(r) + "\n").encode())
        except Exception as e: print(repr(e), flush=True)
        finally: c.close()
