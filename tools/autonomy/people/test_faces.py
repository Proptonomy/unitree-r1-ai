"""The program itself with made-up faces: who gets the name? env/bin/python test_faces.py"""
import json, numpy as np, os, sys, tempfile, threading, time, cv2
d = tempfile.mkdtemp(); os.environ["EYE"], os.environ["KNOWN"], os.environ["SELF"] = d + "/e.jpg", d + "/k.json", d + "/none"; import faces as M
rng = np.random.default_rng(1); P = {n: (lambda v: v / np.linalg.norm(v))(rng.normal(size=128)) for n in "abcd"}; scene, said = [], []
def face(p, x, w=90, noise=.05): v = P[p] + rng.normal(size=128) * noise; return dict(x=float(x), y=300., w=float(w), v=v / np.linalg.norm(v))
M.look = lambda im: [face(*s) for s in scene]; M.out = lambda **k: said.append(k); r, w = os.pipe(); sys.stdin = os.fdopen(r); cv2.imwrite(d + "/e.jpg", np.zeros((720, 1280, 3), np.uint8)); threading.Thread(target=M.main, daemon=True).start()
def tell(c): os.write(w, (c + "\n").encode())
def run(s, sec=1.6):
    scene[:] = s; n = len(said)
    for _ in range(int(sec / .06)): os.utime(d + "/e.jpg"); time.sleep(.06)
    return said[n:]
met = lambda out: next((o for o in out if "met" in o), None); names = lambda out: {round(f["x"], 1): f["name"] for f in out[-1]["faces"]}
ok = 0
def check(what, a, b):
    global ok; print("ok  " if a == b else "BAD ", what, "" if a == b else (a, b)); ok += a != b
run([("a", 300, 90), ("b", 900, 90)], .8); tell("meet @38 Emma"); check("the voice came from the left: the left face", met(run([("a", 300, 90), ("b", 900, 90)]))["met"], "Emma"); check("and only that one", names(run([("a", 300, 90), ("b", 900, 90)])), {.2: "Emma", .7: None})
tell("meet Tom"); check("two equally likely: no name", met(run([("b", 560, 90), ("c", 700, 90)], 6.8))["met"], None)
tell("meet @-29 Emma"); check("another Emma is another person", met(run([("a", 300, 90), ("b", 900, 90)]))["met"], "Emma 2"); check("both at once", names(run([("a", 300, 90), ("b", 900, 90)])), {.2: "Emma", .7: "Emma 2"})
tell("meet Ida"); check("a known face with another name: asks first", met(run([("a", 640, 90)]))["met"], None); tell("meet Ida"); check("said again: corrected", met(run([("a", 640, 90)]))["met"], "Ida"); check("the old name is gone from that face", names(run([("a", 640, 90)])), {.5: "Ida"})
tell("meet Per"); check("too far away", met(run([("d", 640, 40)], 6.8))["met"], None); check("strangers stay strangers", names(run([("d", 640, 90)])), {.5: None})
tell("forget ida"); check("forgotten", next(o for o in run([("a", 640, 90)]) if "forgot" in o)["forgot"], "Ida"); check("really", names(run([("a", 640, 90)])), {.5: None}); check("also on disk", sorted(json.load(open(d + "/k.json"))), ["Emma 2"]); sys.exit(ok)
