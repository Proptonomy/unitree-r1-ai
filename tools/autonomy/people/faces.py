"""Who is in front of me? Runs on the Mac only. Reads eyes/eye.jpg, finds faces, and says a name when I know the face (one JSON line per picture on the output).
Commands on the input: "meet NAME" or "meet @20 NAME" (the biggest face now, or the one 20 degrees to the left, where the voice came from, gets that name), "forget NAME", "who".
It keeps numbers (128 per look), never pictures, and only of people who told me their name. known.json stays on this Mac and "forget" really erases."""
import cv2, json, numpy as np, os, select, sys, time
H = os.path.dirname(os.path.abspath(__file__)); PIC, KNOWN, SELF = os.environ.get("EYE", H + "/../eyes/eye.jpg"), os.environ.get("KNOWN", H + "/known.json"), os.environ.get("SELF", H + "/selfies")
NAMED, SURE, APART, ENOUGH = 42, .48, .08, 5   # px a face must be wide to get a name; likeness it needs; how far ahead of the next person; pictures that must agree. exam.py, 31.12.2026: one look: from 90 px 95 % of the pairs of one person are above .61, below 60 px only half above .5. small.py: eight looks together at 45-60 px, 95 % above .66
cv2.setNumThreads(2); D = cv2.FaceDetectorYN.create(H + "/models/yunet.onnx", "", (1280, 720), .7, .3, 50); R = cv2.FaceRecognizerSF.create(H + "/models/sface.onnx", "")
left = lambda x: (.5 - x / 1280) * 143                          # degrees to my left (sight.mjs direction, good to a few degrees)
def out(**k): print(json.dumps(k), flush=True)
def load():
    try: return json.load(open(KNOWN))
    except (OSError, ValueError): return {}
def save(p):
    fd = os.open(KNOWN + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f: json.dump(p, f)
    os.replace(KNOWN + ".new", KNOWN)
def look(im):
    _, F = D.detect(im); r = []
    for x in (F if F is not None else []):
        if x[2] < 24: continue
        v = R.feature(R.alignCrop(im, x)).flatten(); r.append(dict(x=float(x[0] + x[2] / 2), y=float(x[1] + x[3] / 2), w=float(x[2]), v=v / np.linalg.norm(v)))
    return r
def like(v, looks):                               # likeness to a person: the mean of the three looks that fit best
    s = np.sort(np.asarray(looks) @ v)[::-1]; return float(s[:3].mean())
def who(v, people):
    s = sorted(((like(v, p["looks"]), n) for n, p in people.items() if p["looks"]), reverse=True)
    if not s: return None, 0.
    return (s[0][1] if s[0][0] >= SURE and (len(s) < 2 or s[0][0] - s[1][0] >= APART) else None), s[0][0]
def agree(vs):
    """The looks that are one and the same face: those like the look most others are like. A blend of two people is nobody (31.12.2026: I turned while learning, and a guest got the wrong name)."""
    V = np.asarray(vs); S = V @ V.T; k = int(np.argmax(np.median(S, axis=1))); return [v for v, a in zip(vs, S[k]) if a >= .42]
def selfie(path):
    """Somebody who sent a picture of themselves to be known at the door: selfies/NAME.jpg. The size I will see them at, not the size of the photo. The one biggest face, or nothing."""
    im = cv2.imread(path); looks = []
    if im is None: return looks
    k = 900 / max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im; D.setInputSize((im.shape[1], im.shape[0])); _, F = D.detect(im)
    if F is not None and (len(F) == 1 or sorted(F[:, 2])[-2] < .5 * max(F[:, 2])):
        x = max(F, key=lambda q: q[2])
        for w in (48, 64, 90, 130):
            q = min(1., w / x[2]); small = cv2.resize(im, None, fx=q, fy=q, interpolation=cv2.INTER_AREA); D.setInputSize((small.shape[1], small.shape[0])); _, G = D.detect(small)
            if G is not None: v = R.feature(R.alignCrop(small, max(G, key=lambda g: g[2]))).flatten(); looks.append([round(float(a), 4) for a in v / np.linalg.norm(v)])
    D.setInputSize((1280, 720)); return looks
class Tracks:
    """A face followed from picture to picture; the name comes from all of them together, so one odd picture changes nothing."""
    def __init__(self): self.t = []; self.n = 0
    def add(self, faces, now):
        self.t = [t for t in self.t if now - t["at"] < 1.5]; free = list(self.t)
        for f in faces:
            near = [t for t in free if abs(t["x"] - f["x"]) < f["w"] * 1.2 and abs(t["y"] - f["y"]) < f["w"] * 1.2 and .6 < t["w"] / f["w"] < 1.6 and float(t["mean"] @ f["v"]) > .15]
            if near: t = min(near, key=lambda t: abs(t["x"] - f["x"])); free = [o for o in free if o is not t]
            else: self.n += 1; t = dict(id=self.n, vs=[], name=None, sure=0.); self.t.append(t)
            t.update(x=f["x"], y=f["y"], w=f["w"], at=now, now=f["v"])
            if f["w"] >= NAMED: t["vs"] = (t["vs"] + [f["v"]])[-8:]
            m = np.mean(t["vs"], axis=0) if t["vs"] else f["v"]; t["mean"] = m / np.linalg.norm(m)
        return [t for t in self.t if t["at"] == now]
def main():
    people, T, last, meet, saved, wrong, photos = load(), Tracks(), 0, None, time.time(), None, 0; out(ready=True, known=sorted(people))
    while True:
        if select.select([sys.stdin], [], [], .04)[0]:
            l = sys.stdin.readline()
            if not l: return
            c, _, name = l.strip().partition(" "); name = name.strip()[:40]
            aim = None
            if c == "meet" and name.startswith("@"): d, _, name = name[1:].partition(" "); aim = float(d) if d.lstrip("-").isdigit() else None; name = name.strip()
            if c == "meet" and name: meet = dict(name=name, until=time.time() + 6, vs=[], id=None, aim=aim)
            elif c == "forget" and name:
                k = [n for n in people if n.lower() == name.lower()]
                for n in k: del people[n]
                for t in T.t: t["name"] = None
                save(people); out(forgot=k[0] if k else None, asked=name)
            elif c == "who": out(known=sorted(people))
        if time.time() - photos > 3:
            photos = time.time()
            for f in sorted(os.listdir(SELF)) if os.path.isdir(SELF) else []:
                if not f.lower().endswith((".jpg", ".jpeg", ".png")) or time.time() - os.stat(SELF + "/" + f).st_mtime < 1: continue
                n, L = os.path.splitext(f)[0].strip()[:40], selfie(SELF + "/" + f); os.unlink(SELF + "/" + f)          # my copy; I keep numbers, no pictures
                if len(L) >= 3: p = people.setdefault(n, dict(since=time.time(), looks=[])); p["looks"] = (p["looks"] + L)[-30:]; save(people); out(met=n, looks=len(L), again=False, photo=True)
                else: out(met=None, asked=n, why="the photo shows no single clear face")
        try: at = os.stat(PIC).st_mtime
        except OSError: continue
        if at == last: continue
        last = at; im = cv2.imread(PIC); now = time.time()
        if im is None or im.shape[:2] != (720, 1280): continue
        seen = T.add(look(im), now)
        for t in seen:
            if len(t["vs"]) < ENOUGH: continue
            n, s = who(t["mean"], people)
            if n: t["name"], t["sure"] = n, s
            elif s < SURE - .1: t["name"], t["sure"] = None, s
            if t["name"]:
                p = people[t["name"]]; p["last"] = now
                # another look at somebody I am very sure of, when it shows something new: other light, other side
                if t["w"] >= 80 and s > .62 and like(t["now"], p["looks"]) < .75 and float(t["mean"] @ t["now"]) > .6 and len(p["looks"]) < 30: p["looks"].append([round(float(x), 4) for x in t["now"]])
        if meet:
            fit = lambda t: t["w"] * (float(np.exp(-((left(t["x"]) - meet["aim"]) / 18) ** 2)) if meet["aim"] is not None else 1.3 - abs(t["x"] - 640) / 1280)
            near = sorted((t for t in seen if t["w"] >= 44 and meet["id"] in (None, t["id"])), key=fit, reverse=True); big = near[0] if near else None
            if len(near) > 1 and fit(near[1]) > .7 * fit(near[0]): meet["two"] = True; big = None                     # two people equally likely: better no name than the wrong one
            if big: meet["id"] = big["id"]; meet["vs"].append(big["now"])
            if len(meet["vs"]) >= 8 or now > meet["until"]:
                mixed = len(meet["vs"]) >= ENOUGH; meet["vs"] = agree(meet["vs"]) if meet["vs"] else []; mixed = mixed and len(meet["vs"]) < ENOUGH
                if len(meet["vs"]) >= ENOUGH:
                    m = np.mean(meet["vs"], axis=0); old, s = who(m / np.linalg.norm(m), people); same = next((n for n in people if n.lower() == meet["name"].lower()), None)
                    if same and like(m / np.linalg.norm(m), people[same]["looks"]) < .3: same = None; meet["name"] = next("%s %d" % (meet["name"], k) for k in range(2, 99) if "%s %d" % (meet["name"], k) not in people)      # another person of the same name
                    if old and old != same and not (wrong == (old, meet["name"].lower())): wrong = (old, meet["name"].lower()); out(met=None, asked=meet["name"], why="I know this face as %s; if I am wrong, tell me the name once more and I correct it" % old)
                    else:
                        if old and old != same:                                                                      # said twice: the old name was wrong for this face
                            keep = [v for v in people[old]["looks"] if float(np.asarray(v) @ (m / np.linalg.norm(m))) < .45]
                            if len(keep) >= ENOUGH: people[old]["looks"] = keep
                            else: del people[old]
                            for t in T.t: t["name"] = None
                        wrong = None
                        p = people.setdefault(same or meet["name"], dict(since=now, looks=[])); p["last"] = now; p["looks"] = (p["looks"] + [[round(float(x), 4) for x in v] for v in meet["vs"]])[-30:]; save(people); out(met=same or meet["name"], looks=len(meet["vs"]), again=bool(same))
                else: out(met=None, asked=meet["name"], why="two people stand close together, I need one of them alone in front of me" if meet.get("two") or mixed else "no face near enough: I need to see it from close up for a moment, and somebody tall has to step back a little")
                meet = None
        if now - saved > 60: save(people); saved = now
        out(at=round(at * 1000), faces=[dict(x=round(t["x"] / 1280, 3), y=round(t["y"] / 720, 3), w=round(t["w"]), id=t["id"], name=t["name"], sure=round(t["sure"], 2)) for t in seen])
if __name__ == "__main__": main()
