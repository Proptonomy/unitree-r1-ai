"""How far is the floor free, and where is everything? Two witnesses on one picture:
   1. a model that knows what floor looks like (UperNet ConvNeXt-T, ADE20K, MIT): where the floor ends in the picture, my eye height and my tilt give metres, no guessing of depth
   2. the depth model, whose floor plane is fitted ONLY to pixels the first one calls floor (free.py took the largest plane, once a sofa back: "3 m free")
   What either of them calls a thing is a thing. ground.py --serve SOCKET EYE.jpg  answers a line "look|map [pitch] [roll]" with the same keys as free.py, and people: [[ahead, left], ...]"""
import json, math, os, socket, sys, time
import cv2, numpy as np
from picture import CAM, F, H, PITCH, UP, VIEW, W, X, Y, geometry, pr, torn
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModelForDepthEstimation, UperNetForSemanticSegmentation
RISE, TALL, HALF, FAR = .7, 1.30, .33, 3.0
NEVER = (0, 2, 5, 12, 14, 53, 59, 121)                                              # wall, sky, ceiling, person, door, stairs, stairway, step: never floor, however low they measure
LOW = .045                                                                          # this close to the height of the floor counts as floor: the rug measured -3 to +5 cm, the lowest furniture starts at 5
GLASS = (8, 27, 147)                                                                # window, mirror, glass: floor seen in the same direction further away is behind it
FLOOR, OVER = (3, 28), {15: .74, 33: .74, 70: .9, 64: .45, 45: .9, 73: .9}          # floor, rug; tops that hang over their feet and how high (table, desk, countertop, coffee table, ...): their edge is nearer than the floor behind it looks
DEV = "mps" if torch.backends.mps.is_available() else "cpu"; HALF_ = torch.float16 if DEV == "mps" else torch.float32      # half precision: three times faster, the same floor (docs/autonomy-research.md 9.1)
depth = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(DEV, HALF_).eval(); name = UperNetForSemanticSegmentation.from_pretrained("openmmlab/upernet-convnext-tiny").to(DEV, HALF_).eval()
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32); norm = lambda im: torch.from_numpy(((im[:, :, ::-1] / 255.0 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1))[None].to(DEV, HALF_)
GEO = {}
def look(im, pitch=4.0, roll=0.0, debug=None):
    shut = lambda why, **k: dict(free=.3, left=.3, right=.3, tight=.3, fan={q: .3 for q in range(-30, 31, 10)}, blocked=why, things=[], bare=[], people=[], **k)
    if torn(im): return dict(free=0.0, why="broken picture")
    key = (round(pitch * 2) / 2, round(roll)); mu, mv, gone, side = GEO.setdefault(key, geometry(*key)); seen = (mu > 2) & (mu < 1277) & (mv > 2) & (mv < 717)
    flat = cv2.remap(im, mu, mv, cv2.INTER_LINEAR)
    with torch.no_grad(): d = depth(pixel_values=norm(flat)).predicted_depth[0]; c = name(pixel_values=norm(cv2.resize(im, (512, 288), interpolation=cv2.INTER_AREA))).logits[0].argmax(0).to(torch.uint8)
    d = d.float().cpu().numpy(); d = d if d.shape == (H, W) else cv2.resize(d, (W, H)); cls = cv2.remap(cv2.resize(c.cpu().numpy(), (1280, 720), interpolation=cv2.INTER_NEAREST), mu, mv, cv2.INTER_NEAREST)
    fl = np.isin(cls, FLOOR) & seen; solid = cv2.erode(fl.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool); near = solid & (gone > .5) & (gone < 2.6) & (np.abs(side) < 1.4)
    glass = np.isin(cls, GLASS) & seen & (gone < 6); r = dict(floor=round(float(fl[(gone > .6) & (gone < 1.6) & (np.abs(side) < .5) & seen].mean()), 2))
    if near.sum() < 1200: return shut("hardly any floor in sight", **r)
    # witness 2: on the floor the model's number is s * down / UP + o (down = how much a pixel looks down). Two unknowns, fitted twice, the second time without outliers
    D = np.sin(pr) + Y * np.cos(pr); a, b = D[near] / UP, d[near]; ok = np.ones(len(a), bool)
    for _ in range(3): s, o = np.polyfit(a[ok], b[ok], 1); e = b - s * a - o; ok = np.abs(e) < 2.5 * max(1e-6, np.median(np.abs(e)) * 1.48)
    fit = float(np.median(np.abs(e)) / max(1e-6, abs(s) * (a.max() - a.min()))); r["fit"] = round(fit, 3); rises = np.zeros_like(fl); al2, le2 = gone, side
    if s > 0 and fit < .06:
        z = 1 / np.maximum((d - o) / s, 1e-3); A_ = np.cos(pr) - Y * np.sin(pr); high = UP - D * z; rises = seen & (high > .08) & (high < TALL) & (z < 8) & (z > .2) & ~solid; rises = cv2.morphologyEx(rises.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        al2, le2 = A_ * z, -X * z
        # the other way round too: what lies exactly as high as the floor IS floor, whatever the first witness calls it (1.1.2027: three metres of white rug were "a bed" 30 cm in front of me, and I turned on the spot for four minutes). Never glass, never a person; thin things (cables, feet) stay what they are
        flat_ = (seen & ~fl & ~np.isin(cls, GLASS + NEVER) & (np.abs(high) < LOW) & (gone < 4)).astype(np.uint8); flat_ = cv2.morphologyEx(flat_, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)).astype(bool); r["rug"] = round(float(flat_[(gone > .6) & (gone < 1.6) & (np.abs(side) < .5) & seen].mean()), 2); fl = fl | flat_
    else: r["one_witness"] = True
    # witness 1: not floor. In each direction only the nearest edge counts: what lies behind it I can't place by its feet
    no = seen & ~fl & (gone < 6) & (mv < 704); no = cv2.morphologyEx(no.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool); az = np.degrees(np.arctan2(side, gone)); dist = np.hypot(gone, side); b_ = np.clip(np.round(az).astype(int) + 90, 0, 180); first = np.full(181, 99.0)
    for q in np.unique(b_[no]): w = np.sort(dist[no & (b_ == q)]); first[q] = w[min(len(w) - 1, 6)]
    pane = np.full(181, 99.0)
    for q in np.unique(b_[glass]): w = np.sort(dist[glass & (b_ == q)]); pane[q] = w[len(w) // 20] if len(w) > 12 else 99
    fl = fl & (dist < pane[b_] + .1); edge = no & (dist < first[b_] + .12); k = np.ones_like(gone)
    for i, h in OVER.items(): k[cls == i] = 1 - h / UP
    if "one_witness" not in r: m = k < 1; k[m] = np.clip(np.hypot(al2[m], le2[m]) / np.maximum(dist[m], .1), k[m], 1)      # how far the top really is says the depth; its legs stand on the floor (31.12.2026: a small table 3 m away counted as 1.4 m)
    pts = [np.stack([gone[edge] * k[edge], side[edge] * k[edge]], 1)]; m = rises & (al2 > .15) & (al2 < 5) & (np.abs(le2) < 3); pts.append(np.stack([al2[m], le2[m]], 1)); n1 = len(pts[0])
    P = np.concatenate(pts); own = np.hypot(*P.T) < .28; P = P[~own]                 # my own arm at the edge of the picture
    def strip(half, deg=0.0, lo=.2, few=20, Q=P):
        c_, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg)); al, le = Q[:, 0] * c_ + Q[:, 1] * s_, Q[:, 1] * c_ - Q[:, 0] * s_; q = np.sort(al[(np.abs(le) < half) & (al > lo) & (al < FAR)]); return FAR if len(q) < few else round(float(q[few - 1]), 2)
    r.update(free=strip(HALF), tight=strip(.24), fan={q: strip(HALF, q) for q in range(-30, 31, 10)}); r["left"], r["right"] = r["fan"][30], r["fan"][-30]; r["edge"] = strip(HALF, few=6, Q=pts[0]); r["depth"] = strip(HALF, Q=pts[1]) if len(pts[1]) else FAR
    foot = (gone > .62) & (gone < .85) & (np.abs(side) < .3) & seen; r["foot"] = round(float(fl[foot].mean()), 2) if foot.sum() > 50 else 1.0
    if r["foot"] < .5: r["free"], r["tight"] = min(r["free"], .3), min(r["tight"], .3)      # no floor right in front of me: whatever the rest says, I stand before something
    q, n = np.unique(np.round(P / .05).astype(int), axis=0, return_counts=True); f2 = (q ** 2).sum(1) * .0025; r["things"] = q[n >= np.maximum(3, 24 / np.maximum(f2, .25))].tolist()
    m = fl & (gone > .3) & (gone < 3.6) & (np.abs(side) < 3); q, n = np.unique(np.round(np.stack([gone[m], side[m]], 1) / .1).astype(int), axis=0, return_counts=True); r["bare"] = q[n >= 3].tolist()
    body = cv2.morphologyEx(((cls == 12) & seen).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); num, lab, st, _ = cv2.connectedComponentsWithStats(body); r["people"] = []
    for i in range(1, num):
        if st[i, 4] < 700: continue
        yy, xx = np.nonzero(lab == i); low = yy >= yy.max() - 6; g = np.stack([gone[yy[low], xx[low]], side[yy[low], xx[low]]], 1); g = np.median(g, 0); r["people"].append([round(float(min(g[0], 9)), 2), round(float(np.clip(g[1], -9, 9)), 2)])
    if debug:
        o = flat.copy(); o[fl] = (.6 * o[fl] + .4 * np.array([0, 220, 0])).astype(np.uint8); o[edge] = (0, 0, 255); o[rises] = (.5 * o[rises] + .5 * np.array([255, 120, 0])).astype(np.uint8); cv2.putText(o, json.dumps({k: v for k, v in r.items() if k not in ("things", "bare", "fan")})[:110], (4, 14), 0, .36, (255, 255, 255), 1); cv2.imwrite(debug, o)
    return r
if __name__ == "__main__":
    if sys.argv[1] != "--serve":
        for f in sys.argv[1:]: im = cv2.imread(f); look(im); t = time.time(); r = look(im, debug=os.path.join(os.environ.get("OUT", "/tmp"), "ground-" + os.path.basename(f))); print(os.path.basename(f), json.dumps({k: v for k, v in r.items() if k not in ("things", "bare")}), "%.0f ms" % (1000 * (time.time() - t)))
        sys.exit()
    path, eye = sys.argv[2:4]
    if os.path.exists(path): os.unlink(path)
    s = socket.socket(socket.AF_UNIX); s.bind(path); s.listen(4); print("ready", flush=True); s.settimeout(5)
    while True:
        try: c, _ = s.accept()
        except TimeoutError:
            if os.getppid() == 1: sys.exit()                                        # whoever started me is gone
            continue
        try:
            c.settimeout(2); want = c.makefile("r").readline().split(); at = os.path.getmtime(eye); im = cv2.imread(eye); num = [float(x) for x in want[1:3]] + [4.0, 0.0][len(want[1:3]):]
            r = look(im, *num) if im is not None and time.time() - at < 1.0 else dict(free=0.0, why="no fresh picture"); r["at"] = int(at * 1000)
            if want[:1] != ["map"]: r.pop("things", 0); r.pop("bare", 0)
            c.sendall((json.dumps(r, default=float) + "\n").encode())
        except Exception as e: print(repr(e), flush=True)
        finally: c.close()
