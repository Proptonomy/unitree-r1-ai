"""Are my distances right? While I walk, points on the floor must move in the picture exactly as far as my legs carried me.
   Follows floor points between pictures, and finds the eye height, tilt, lens and picture delay that explain all of them best. measure_eyes.py FILM POSES [seconds the robot clock is ahead]
   POSES: lines of "time x y direction upright". It fits ONE delay for all pictures, so it only means something on film whose pictures were stamped on the robot (look.py)"""
import glob, math, os, sys, time
import cv2, numpy as np, torch
from scipy.optimize import least_squares
from transformers import UperNetForSemanticSegmentation
film, poses, ahead = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
P = np.array([[float(v) for v in l.split()] for l in open(poses) if len(l.split()) == 5]); P[:, 0] -= ahead; P[:, 3] = np.unwrap(P[:, 3], period=360)
at = lambda t: np.array([np.interp(t, P[:, 0], P[:, i]) for i in (1, 2, 3, 4)])
F = [(int(os.path.basename(f)[:-4]) / 1000, f) for f in sorted(glob.glob(film + "/*.jpg"))]; F = [f for f in F if P[0, 0] + 1 < f[0] < P[-1, 0] - 1]
pairs, i = [], 0
while i < len(F) - 1:                                                               # pairs of pictures with 0.12 to 0.4 m of nearly straight walking in between
    a = at(F[i][0] - .27); j = i + 1
    while j < len(F) and F[j][0] - F[i][0] < 1.2:
        b = at(F[j][0] - .27); d = math.hypot(b[0] - a[0], b[1] - a[1])
        if abs(b[2] - a[2]) > 6: break
        if d > .22: pairs.append((i, j)); break
        j += 1
    i += 1
pairs = pairs[:: max(1, len(pairs) // 110)]; print(len(F), "pictures,", len(pairs), "pairs while walking", flush=True)
net = UperNetForSemanticSegmentation.from_pretrained("openmmlab/upernet-convnext-tiny").to("mps").eval(); M, Sd = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
def floor(im):
    x = torch.from_numpy(((cv2.resize(im, (640, 360))[:, :, ::-1] / 255. - M) / Sd).astype(np.float32).transpose(2, 0, 1))[None].to("mps")
    with torch.no_grad(): c = net(pixel_values=x).logits[0].argmax(0).cpu().numpy().astype(np.uint8)
    return cv2.erode(cv2.resize(np.isin(c, (3, 28)).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST), np.ones((15, 15), np.uint8))
obs = []
for n, (i, j) in enumerate(pairs):
    A, B = cv2.imread(F[i][1]), cv2.imread(F[j][1])
    if A is None or B is None: continue
    m = floor(A); m[:330] = 0; m[705:] = 0; ga, gb = (cv2.createCLAHE(3, (8, 8)).apply(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)) for q in (A, B)); p = cv2.goodFeaturesToTrack(ga, 80, .01, 14, mask=m)
    if p is None: continue
    q, ok, _ = cv2.calcOpticalFlowPyrLK(ga, gb, p, None, winSize=(25, 25), maxLevel=5); r, ok2, _ = cv2.calcOpticalFlowPyrLK(gb, ga, q, None, winSize=(25, 25), maxLevel=5)
    good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.hypot(*(p - r)[:, 0].T) < .8)
    for a, b in zip(p[good, 0], q[good, 0]): obs.append((n, F[i][0], F[j][0], *a, *b))
O = np.array(obs); print(len(O), "floor points followed", flush=True); np.save(os.environ.get("OBS", "/tmp/obs.npy"), O)
def ground(uv, h, pitch, roll, f):                                                  # pixel -> metres ahead, left
    x, y = (uv[:, 0] - 640) / f, (uv[:, 1] - 360) / f; c, s = np.cos(roll), np.sin(roll); x, y = x * c - y * s, x * s + y * c; t = np.hypot(x, y) + 1e-9; k = np.sin(t) / t; X, Y, Z = np.cos(t), -x * k, -y * k
    a, d = X * np.cos(pitch) + Z * np.sin(pitch), X * np.sin(pitch) - Z * np.cos(pitch); return np.stack([h * a / np.maximum(d, .05), h * Y / np.maximum(d, .05)], 1)
def pixel(g, h, pitch, roll, f):                                                    # metres ahead, left on the floor -> pixel
    a, l, d = g[:, 0], g[:, 1], h; X, Z = a * np.cos(pitch) + d * np.sin(pitch), a * np.sin(pitch) - d * np.cos(pitch); x, y = -l, -Z; n = np.hypot(x, y) + 1e-9; t = np.arctan2(n, X); x, y = f * t * x / n, f * t * y / n
    c, s = np.cos(-roll), np.sin(-roll); return np.stack([640 + x * c - y * s, 360 + x * s + y * c], 1)
def errors(v, o=None):                                                              # pixels between where a floor point went and where my legs say it should have gone
    o = O if o is None else o; h, p0, k, roll, lens, late = v; f = 640 / math.radians(73) * lens; A, B = (np.stack([np.interp(o[:, c] - late, P[:, 0], P[:, i]) for i in (1, 2, 3, 4)], 1) for c in (1, 2)); pa, pb = (np.radians(p0 + k * (90 - q[:, 3])) for q in (A, B)); ro = math.radians(roll)
    g = ground(o[:, 3:5], h, pa, ro, f); ca, sa = np.cos(np.radians(A[:, 2])), np.sin(np.radians(A[:, 2])); dx, dy = A[:, 0] + g[:, 0] * ca - g[:, 1] * sa - B[:, 0], A[:, 1] + g[:, 0] * sa + g[:, 1] * ca - B[:, 1]; cb, sb = np.cos(np.radians(B[:, 2])), np.sin(np.radians(B[:, 2]))
    return pixel(np.stack([dx * cb + dy * sb, -dx * sb + dy * cb], 1), h, pb, ro, f) - o[:, 5:7]
start = np.array([1.115, 17.16, 1., 0., 1., .27]); low, high = np.array([.95, 8, -1.5, -6, .93, 0]), np.array([1.30, 30, 2.0, 6, 1.07, .5])
fit = lambda o, x0=start: least_squares(lambda v: errors(v, o).ravel(), np.clip(x0, low + 1e-3, high - 1e-3), bounds=(low, high), loss="soft_l1", f_scale=4, x_scale=[.05, 1, .3, 1, .02, .05]).x
typ = lambda v, o=None: np.median(np.hypot(*errors(v, o).T)); old = np.array([1.115, 22.16, 0., 0., 1., .27]); n = O[:, 0].astype(int)
fits = [fit(O, np.array([h, p, k, 0, 1, l])) for h, p, k, l in ((1.115, 17, 1, .27), (1.0, 22, 0, .1), (1.2, 14, .5, .4), (1.1, 20, -1, .2))]; cost = [np.sum(np.minimum(np.hypot(*errors(q).T), 20)) for q in fits]; v = fits[int(np.argmin(cost))]; print("four starts end at", [round(c) for c in cost], [[round(float(x), 2) for x in q] for q in fits])
rng = np.random.default_rng(1); boot = []
for _ in range(12): pick = rng.choice(np.unique(n), len(np.unique(n))); boot.append(fit(np.concatenate([O[n == q] for q in pick]), v))
half = n % 2 == 0; v1 = fit(O[half])                                                # learned on every other pair, tested on the rest
for name, x, s in zip(("eye height / leg metres", "tilt down when upright", "how much of my lean counts", "roll", "lens (1 = what I assumed)", "pictures late, s"), v, np.std(boot, 0)): print("%-28s %.3f +- %.3f" % (name, x, s))
print("a floor point lands beside where it should by: as assumed until now %.1f px, corrected %.1f px; on pictures it has not seen %.1f -> %.1f px" % (typ(old), typ(v), typ(old, O[~half]), typ(v1, O[~half])))
moved = np.median(np.hypot(O[:, 5] - O[:, 3], O[:, 6] - O[:, 4])); print("(points move %.0f px between two pictures)" % moved)
uv = np.array([[640, y] for y in (700, 600, 520, 460, 420)], float)
for lean in (0, 4): a, b = ground(uv, old[0], np.radians(old[1]), 0, 640 / math.radians(73)), ground(uv, v[0], np.radians(v[1] + v[2] * lean), math.radians(v[3]), 640 / math.radians(73) * v[4]); print("lean %d: straight ahead I said" % lean, [round(x, 2) for x in a[:, 0]], "m, now", [round(x, 2) for x in b[:, 0]])
