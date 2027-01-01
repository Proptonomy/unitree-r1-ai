"""The exam for a walk/arms pair: python one_leg_exam.py WALK.onnx ARMS.onnx    one-leg stands on all floors, real foot heights; then the other postures and walks."""
import json, sys, tempfile
import rehearse as Q
from concurrent.futures import ProcessPoolExecutor
F = sys.argv[1:3]; W = ["normal", "soft floor", "thin blanket", "blanket", "thick blanket", "slippery", "20 ms late", "weak motors"]
PRE = {"standing": [], "after a turn": ["turn=0.6 1.5"], "after a walk": ["walk=0.4 1.5"]}; WAY = {"1.5 s": (1.5, []), "3 s": (3, []), "sway first": (1.5, ["sway=1 ease=1.5 1"])}
OTHER = [["crouch=1 ease=1 4"], ["lean=1 crouch=1 ease=1 4"], ["sway=1 ease=1.5 2", "sway=-1 ease=2 2"], ["bounce=0.5 hz=0.7 5"], ["walk=0.5 3"], ["turn=0.8 3"], ["left=0.3 3"], ["crouch=0.25 walk=0.25 2"], ["crouch=0.3 right_shoulder_pitch=-1.2 3"], ["lift_right=0.6 right_shoulder_pitch=-0.5 left_shoulder_roll=0.6 3"]]
def go(steps, world): w = tempfile.mkdtemp(); words, r = Q.rehearse(F, steps, world, where=w); return words, r, json.load(open(w + "/last_posture.json"))["log"]
def lift(a):
    leg, amount, way, pre, world = a; ease, first = WAY[way]; first = [s if leg == "right" else s.replace("sway=1", "sway=-1") for s in first]
    try: words, r, L = go(PRE[pre] + first + ["lift_%s=%s ease=%s 3" % (leg, amount, ease)], world)
    except BaseException as e: return a, False, 0, 0
    up = [l for l in L if l[3] < -.05]
    if not up: return a, False, 0, 0
    s, f = (2, 3) if leg == "right" else (3, 2); z0 = min(x[s] for x in r.low); low = [x for x in r.low if up[0][0] <= x[0] <= up[-1][0]]; full = [l[0] for l in up if l[3] <= -amount + .01] or [1e9]
    held = [x[f] - z0 for x in low if full[0] + .3 <= x[0] <= full[-1]] or [0]; return a, max(x[s] for x in low) - z0 < .02 and min(held) > .01 and words.startswith("all steps"), max(l[21] for l in up), min(held)
def other(a): words, r, L = go(*a); return a, words.startswith("all steps") and r.ok, max(l[21] for l in L), max(l[22] for l in L)
if __name__ == "__main__":
    A = [(g, l, w, p, o) for g in ("right", "left") for l in (.3, 1) for w in WAY for p in PRE for o in W]
    if "--quick" in sys.argv: A = [a for a in A if a[3] != "after a walk" and a[1] == 1]
    with ProcessPoolExecutor(5) as p: R = list(p.map(lift, A, chunksize=6)); O = list(p.map(other, [(s, w) for s in OTHER for w in W], chunksize=4))
    print("one leg held, of %d:   " % len(R), sum(r[1] for r in R))
    for i, t in ((0, "leg"), (2, "way in"), (4, "floor")):
        for v in dict.fromkeys(a[i] for a in A): x = [r for r in R if r[0][i] == v]; print("  %-14s %3d of %3d | strongest motor, middle case %2.0f Nm | foot up, middle case %2.0f cm" % (v, sum(r[1] for r in x), len(x), sorted(r[2] for r in x)[len(x) // 2], 100 * sorted(r[3] for r in x)[len(x) // 2]))
    for s in OTHER: x = [o for o in O if o[0][0] == s]; print("%-62s %d of %d | most %2.0f Nm, %4.1f rad/s" % (" ; ".join(s)[:62], sum(o[1] for o in x), len(x), max(o[2] for o in x), max(o[3] for o in x)))
