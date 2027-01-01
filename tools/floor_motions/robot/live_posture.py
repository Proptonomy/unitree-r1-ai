"""Crouch, lean and sway live while he stands or walks (FSM 830). Runs ON the robot. Needs walk_posture.onnx from ../posture.py in new/.

live_posture.py                         look only: which walk file is in, how he stands
live_posture.py install [--go]          our walk file in, controller restarted (limp about 4 s: only while he lies down)
live_posture.py restore [--go]          Unitree's own walk file back, same rule
live_posture.py "crouch=0.3 2" "lean=0.5 1.5" "crouch=0.4 walk=0.3 2" "bounce=0.5 swing=0.4 hz=1 8" [--go]
    each step: posture (crouch 0..1, lean 0..1, sway -1..1 with + = hips to his left), walk / left / turn in m/s and rad/s, then the seconds it holds.
    bounce (0..0.5, down and up) and swing (0..0.5, side to side) go to a beat of hz a second (0.2..2), on top of the posture.
    A full posture takes 1.5 s, and he always comes back up at the end, also after an error. walk needs lean=0, left needs sway=0, turn needs crouch=0: they share an axis.
Stops and comes up when he leans 25 deg further than asked, somebody takes the remote, his body goes silent, or the legs go past LIMIT.
"""
import filecmp, hashlib, json, math, os, shutil, struct, sys, time
GO = "--go" in sys.argv; args = [a for a in sys.argv[1:] if a != "--go"]; sys.argv = ["run_motion.py", "legs_lying"]
import run_motion as R
SLOT = "/unitree/module/ai_sport/net/motions/locomotion_20dofs/20500amp6_26to20_rough.onnx"; HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
KEEP, OURS = HERE + "originals/20500amp6_26to20_rough.onnx", HERE + "new/walk_posture.onnx"; UNITREE = "61e709ef6ee951d4a055"
FULL, RATE, LIMIT, LEAN = 0.02, 1 / 75, dict(tau=55, speed=12), math.degrees(0.30); AXIS = ("lean", "sway", "crouch"); GO_ON = ("walk", "left", "turn"); BEAT = ("bounce", "swing", "hz")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:20] if os.path.exists(p) else None


def which(): s = sha(SLOT); return "Unitree's own" if s == UNITREE else "ours" if s and s == sha(OURS) else "UNKNOWN"


def swap(ours):
    m = R.state(); turn, tip = R.lying(m); mode = R.fsm(tries=3); t = time.time()
    if ours and sha(OURS) is None: sys.exit("NOT READY: new/walk_posture.onnx is missing")
    if mode not in (0, 1) or abs(tip) > 30: sys.exit("NOT READY: only while he lies down, limp or damped (mode %s, head end %.0f deg up)" % (mode, tip))
    if sha(KEEP) != UNITREE:
        if which() != "Unitree's own": sys.exit("NOT READY: no safe copy of Unitree's file and the slot holds something else")
        os.makedirs(os.path.dirname(KEEP), exist_ok=True); shutil.copyfile(SLOT, KEEP)
    if sha(KEEP) != UNITREE: sys.exit("NOT READY: the safe copy is not right")
    if not GO: sys.exit("READY (nothing was changed): %s goes in" % ("ours" if ours else "Unitree's own"))
    def put(src):
        st = os.stat(SLOT); tmp = SLOT + ".part"; shutil.copyfile(src, tmp); os.chmod(tmp, st.st_mode & 0o777); os.chown(tmp, st.st_uid, st.st_gid); os.replace(tmp, SLOT)      # never a half file in the slot
    try: put(OURS if ours else KEEP); R.restart()
    except BaseException as e: print("PROBLEM:", e, "-> Unitree's own file back"); put(KEEP); R.restart()
    print("walk file: %s | mode %s | %.1f s\nDONE" % (which(), R.fsm(tries=3), time.time() - t))


def parse(a):
    d = dict.fromkeys(AXIS + GO_ON + BEAT, 0.0); d['hz'] = 1.0; *kv, sec = a.split()
    for x in kv: k, v = x.split("="); d[k] = float(v) if k in d else sys.exit("unknown: " + k)
    lo = dict(crouch=(0, 1), lean=(0, 1), sway=(-1, 1), walk=(-.4, .6), left=(-.4, .4), turn=(-1, 1), bounce=(0, .5), swing=(0, .5), hz=(.2, 2))
    for k, v in d.items():
        if not lo[k][0] <= v <= lo[k][1]: sys.exit("%s=%s is outside %s" % (k, v, lo[k]))
    for p, g in zip(AXIS, GO_ON):
        if (d[p] or d[dict(sway="swing", crouch="bounce").get(p, p)]) and d[g]: sys.exit("%s and %s share an axis" % (p, g))
        if d[g] and abs(d[g]) < .1: sys.exit("%s=%s is too small to walk on" % (g, d[g]))
    return [d[k] for k in AXIS], [d[k] for k in GO_ON], min(float(sec), 20.0), [d[k] for k in BEAT]


def beat(t, sec, b):
    """Lean, sway, crouch of the beat t s after the posture is reached: starts and ends at zero."""
    if t is None or not (b[0] or b[1]): return 0.0, 0.0, 0.0
    f = max(0.0, min(1.0, t / .5, (sec - t) / .5)); w = 2 * math.pi * b[2] * t; return 0.0, f * b[1] * math.sin(w), f * b[0] * (.5 - .5 * math.cos(w))


def upright(m): w, x, y, z = m.imu_state.quaternion; g = (2 * (w * y - x * z), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))); return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], -g[2]))


def main(plan):
    m = R.state(); ahead, side = upright(m); mode = R.fsm(tries=3); bad = []
    if which() != "ours": bad.append("our walk file is not in (%s)" % which())
    if mode != 830: bad.append("mode %s, not 830" % mode)
    if max(abs(ahead), abs(side)) > 12: bad.append("does not stand upright (%.0f ahead, %.0f to the side)" % (ahead, side))
    if R.moving(m) > .5: bad.append("legs are moving")
    if bad: sys.exit("NOT READY: " + "; ".join(bad))
    if not GO: sys.exit("READY (nothing was moved)")
    k, log, why, top, t0, rid = [0.0] * 3, [], None, dict(tau=0.0, speed=0.0, ahead=0.0, side=0.0), time.time(), [0]; seen = [t0]
    from lowlib import api
    def send(v, sec):                                                                       # no answer wanted: an answer per tick would hold up the next one
        rid[0] += 1; q = api.Request_(header=api.RequestHeader_(identity=api.RequestIdentity_(id=int(t0 * 1e3) * 1000 + rid[0], api_id=7105), lease=api.RequestLease_(id=0),
                                      policy=api.RequestPolicy_(priority=0, noreply=True)), parameter=json.dumps({"velocity": v, "duration": sec}), binary=[]); R.sport.w.write(q)
    def run(want, go, sec, b=(0, 0, 1), back=False):
        nonlocal m, why
        t1 = nxt = time.time(); arrived = None
        while True:
            k[:] = [a + max(-RATE, min(RATE, b - a)) for a, b in zip(k, want)]; on = [a + x for a, x in zip(k, beat(None if arrived is None else time.time() - arrived, sec, b))]; send([g if g else max(-1, min(1, a)) * FULL for a, g in zip(on, go)], .5)
            new = R.latest(R.r); now = time.time(); m, seen[0] = (new, now) if new is not None else (m, seen[0]); ahead, side = upright(m); tau, sp = max(abs(c.tau_est) for c in m.motor_state[:12]), max(abs(c.dq) for c in m.motor_state[:12])
            for n, v in (("tau", tau), ("speed", sp), ("ahead", abs(ahead)), ("side", abs(side))): top[n] = max(top[n], v)
            log.append([round(now - t0, 3), *[round(x, 3) for x in on], *go, round(ahead, 1), round(side, 1), *[round(c.q, 3) for c in m.motor_state[:12]], round(tau, 1), round(sp, 1)])
            pad = bytes(bytearray(m.wireless_remote)); stick = max(abs(struct.unpack("<f", pad[i:i + 4])[0]) for i in (4, 8, 12, 20))
            if not back:
                if abs(ahead - k[0] * LEAN) > 25 or abs(side) > 25: why = "leans %.0f ahead, %.0f to the side" % (ahead, side)
                elif tau > LIMIT["tau"] or sp > LIMIT["speed"]: why = "leg motor %.0f Nm, %.1f rad/s" % (tau, sp)
                elif pad[2] or pad[3] or stick > .1: why = "somebody uses the remote"
                elif now - seen[0] > .2: why = "no news from his body for 0.2 s"
                if why: return
            if k == list(map(float, want)): arrived = arrived or now
            if arrived and now - arrived > sec or now - t1 > sec + 4: return
            nxt += .02; time.sleep(max(0, nxt - time.time()))
    try:
        for want, go, sec, b in plan:
            run(want, go, sec, b)
            if why: break
    finally:
        run([0, 0, 0], [0, 0, 0], .8, back=True); send([0.0, 0.0, 0.0], .1)
    mode = R.fsm(tries=3); ahead, side = upright(R.state())
    json.dump(dict(plan=plan, why=why, log=log), open(HERE + "last_posture.json", "w"))
    print("%s | strongest leg motor %.0f Nm, fastest joint %.1f rad/s, furthest lean %.0f ahead %.0f to the side | now %.0f ahead, mode %s\nDONE" % ("STOP: " + why if why else "all steps done", top["tau"], top["speed"], top["ahead"], top["side"], ahead, mode))


if __name__ == "__main__":
    if not args: m = R.state(); print("walk file: %s | mode %s | leans %.0f ahead, %.0f to the side\nREADY" % ((which(), R.fsm(tries=3)) + upright(m)))
    elif args[0] in ("install", "restore"): swap(args[0] == "install")
    else: main([parse(a) for a in args])
