"""Crouch, lean and sway live while he stands or walks (FSM 830), also with the arms moved by us (FSM 833). Runs ON the robot. Needs walk_posture.onnx and arms_posture.onnx from ../posture.py in new/.

live_posture.py                         look only: which walk file is in, how he stands
live_posture.py install [--go]          our two trained walk files in (../../posture_rl), or the calculated ones with install plain; controller restarted (limp about 4 s: only while he lies down)
live_posture.py restore [--go]          Unitree's own two files back, same rule
live_posture.py "crouch=0.3 2" "lean=0.5 1.5" "crouch=0.3 walk=0.3 2" "bounce=0.5 swing=0.4 hz=0.7 8" [--go]
    each step: posture (crouch 0..1, lean 0..1, sway -1..1 with + = hips to his left), walk / left / turn in m/s and rad/s, then the seconds it holds.
    lift_left / lift_right (0..1, 1 = foot 15 cm up; the weight goes over the other foot by itself) and more than half a crouch need the trained files (plain ones creep and fall after some seconds); turn in a crouch needs the plain ones.
    While a foot is up (lift 0.9 or more) each joint of that leg goes where we say, in degrees from the lifted pose: hip (+ = leg forward, 40), out (+ = away from the other leg, 20), twist (+ = toes outward, 28),
    knee (+ = bend more, 51), toes (+ = up, 17; down 25), edge (outer edge up, 0..14; it cannot go further the other way): "lift_right=1 ease=3 2" "lift_right=1 hip=20 knee=-30 2" "lift_right=1 2". speed=1 (0.2..3) is how fast: the whole reach of a joint per second.
    leg_reach.py works out where foot and knee end up: a pose, or a way to it, that brings the legs together, the foot near the floor or a joint to its end is refused before anything moves.
    That needs the file walk_free.onnx (install free): six joints through the forward number, one per tick, which a lifted foot does not use. Mode 830 only.
    bounce (0..0.5, down and up) and swing (0..0.5, side to side) go to a beat of hz a second (0.2..2), on top of the posture.
    A full posture takes 1.5 s (ease=0.5 to 3 in a step: that many seconds), and he always comes back up at the end, also after an error. walk needs lean=0, left needs sway=0,
    turn in a crouch needs lean=0 and walk=0: they share an axis.
    A lifted foot always comes down first. He walks, turns or sidesteps only once the posture of that step is reached, and stands still for a moment before the next one.
    Naming an arm joint ("crouch=0.5 right_shoulder_pitch=-1.2 elbow=0.3 3"; without left_/right_ both, mirrored), or --arms, does it all in mode 833: in from 830, arms taken over
    from where they are within 1 s, at most ARM rad/s, given back at the end, then back to 830. A silent sender would keep the arms up for 25 s, so the release is always sent.
Stops and comes up when he leans 25 deg further than asked, somebody takes the remote, the connection to the one who started it ends, his body goes silent, or the legs go past LIMIT (the motor load for 0.1 s: one hard footstep is not a reason).
"""
import hashlib, json, math, os, shutil, signal, struct, sys, time
GO, ARMS = "--go" in sys.argv, "--arms" in sys.argv; args = [a for a in sys.argv[1:] if a not in ("--go", "--arms")]; sys.argv = ["run_motion.py", "legs_lying"]
import run_motion as R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import leg_reach
NET, HERE = "/unitree/module/ai_sport/net/motions/", os.path.dirname(os.path.abspath(__file__)) + "/"
SLOTS = [(NET + "locomotion_20dofs/20500amp6_26to20_rough.onnx", HERE + "originals/20500amp6_26to20_rough.onnx", {"plain": HERE + "new/walk_posture.onnx", "trained": HERE + "new/walk_trained.onnx", "free": HERE + "new/walk_free.onnx"}, "61e709ef6ee951d4a055"),      # slot, safe copy, ours, Unitree's checksum
         (NET + "locomotion_armsdk_gait/policy.onnx", HERE + "originals/armsdk_gait_policy.onnx", {"plain": HERE + "new/arms_posture.onnx", "trained": HERE + "new/arms_trained.onnx", "free": HERE + "new/arms_trained.onnx"}, "ee9586e8c6ee9aabfc51")]
ARM, ARM_JOINTS = 1.5, {s + n: b + i for s, b in (("left_", 15), ("right_", 22)) for i, n in enumerate(("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"))}
ARM_LO = {"left_shoulder_roll": -.2, "right_shoulder_roll": -2.4, "shoulder_pitch": -3.0, "shoulder_yaw": -1.8, "elbow": -.9}; ARM_HI = {"left_shoulder_roll": 2.4, "right_shoulder_roll": .2, "shoulder_pitch": 2.0, "shoulder_yaw": 1.8, "elbow": 2.1}
LOST, QUICK = 11.5, .5      # a foot up and leaning further than this: he is going over the outer edge. 2027-01-01 the program went on asking for the lift for 2.7 s after that; he hopped sideways and fell
FULL, LIMIT, LEAN = 0.02, dict(tau=55, speed=12), math.degrees(0.30); AXIS = ("lean", "sway", "crouch"); GO_ON = ("walk", "left", "turn"); LEG = {"hip": (.7, -1, -1), "out": (.35, 1, -1), "twist": (.5, 1, -1), "knee": (.9, 1, 1), "toes": (.45, -1, -1), "edge": (.25, 1, -1)}; BEAT = ("bounce", "swing", "hz", "ease")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:20] if os.path.exists(p) else None


def which(n=0): slot, _, ours, unitree = SLOTS[n]; s = sha(slot); return "Unitree's own" if s == unitree else next((k for k, p in ours.items() if s and s == sha(p)), "UNKNOWN")


def swap(ours):
    m = R.state(); turn, tip = R.lying(m); mode = R.fsm(tries=3); t = time.time()
    if mode not in (0, 1) or abs(tip) > 30: sys.exit("NOT READY: only while he lies down, limp or damped (mode %s, head end %.0f deg up)" % (mode, tip))
    for n, (slot, keep, new, unitree) in enumerate(SLOTS):
        if ours and sha(new[ours]) is None: sys.exit("NOT READY: %s is missing" % new[ours])
        if sha(keep) != unitree:
            if which(n) != "Unitree's own": sys.exit("NOT READY: no safe copy of Unitree's file and %s holds something else" % slot)
            os.makedirs(os.path.dirname(keep), exist_ok=True); shutil.copyfile(slot, keep)
        if sha(keep) != unitree: sys.exit("NOT READY: the safe copy %s is not right" % keep)
    if not GO: sys.exit("READY (nothing was changed): %s go in" % ("our %s ones" % ours if ours else "Unitree's own"))
    def put(k):
        for row in SLOTS: slot = row[0]; st = os.stat(slot); tmp = slot + ".part"; shutil.copyfile(row[2][ours] if k == 2 else row[1], tmp); os.chmod(tmp, st.st_mode & 0o777); os.chown(tmp, st.st_uid, st.st_gid); os.replace(tmp, slot)      # never a half file in the slot
    try: put(2 if ours else 1); R.restart()
    except BaseException as e: print("PROBLEM:", e, "-> Unitree's own files back"); put(1); R.restart()
    print("walk file: %s, arm-mode file: %s | mode %s | %.1f s\nDONE" % (which(0), which(1), R.fsm(tries=3), time.time() - t))


def pack(j, v): return -(j + .5 + .4 * max(-1, min(1, v))) / 6      # as in ../../posture_rl/common.py: joint j (0..5) of the lifted leg at v of its reach, on the forward axis


def parse(a):
    d = dict.fromkeys(AXIS + GO_ON + BEAT + ("lift_left", "lift_right"), 0.0); d['hz'], d['ease'] = 1.0, 1.5; *kv, sec = a.split(); arms = {}; leg = {}; speed = 1.0
    for x in kv:
        k, v = x.split("="); v = float(v)
        if k in d: d[k] = v; continue
        if k == "speed": speed = v if .2 <= v <= 3 else sys.exit("speed=%s is outside (0.2, 3)" % v); continue
        if k in LEG:
            leg[k] = math.radians(v) / LEG[k][0]
            if abs(leg[k]) > 1.001: sys.exit("%s=%s is outside (at most %.0f degrees)" % (k, v, math.degrees(LEG[k][0])))
            continue
        both = ["left_" + k, "right_" + k] if "left_" + k in ARM_JOINTS else [k] if k in ARM_JOINTS else sys.exit("unknown: " + k)
        for n in both:
            q = -v if len(both) == 2 and n[0] == "r" and ("roll" in n or "yaw" in n) else v; b = n.split("_", 1)[1]
            if not ARM_LO.get(n, ARM_LO.get(b, 0)) <= q <= ARM_HI.get(n, ARM_HI.get(b, 0)): sys.exit("%s=%s is outside his reach" % (n, q))
            arms[n] = q
    lo = dict(crouch=(0, 1), lean=(0, 1), sway=(-1, 1), walk=(-.4, .6), left=(-.4, .4), turn=(-1, 1), bounce=(0, .5), swing=(0, .5), hz=(.2, 2), ease=(.5, 3), lift_left=(0, 1), lift_right=(0, 1))
    for k, v in d.items():
        if not lo[k][0] <= v <= lo[k][1]: sys.exit("%s=%s is outside %s" % (k, v, lo[k]))
    lift = d["lift_left"] or d["lift_right"]
    if lift:
        if (d["lift_left"] and d["lift_right"]) or any(d[x] for x in AXIS + GO_ON + BEAT[:2]): sys.exit("a lifted foot goes with nothing else in that step")
        if d["ease"] < 1.5: sys.exit("a foot needs ease=1.5 or slower")                                    # simulator: faster, and the foot came down again
        d["sway"], d["crouch"] = 1.0 if d["lift_right"] else -1.0, -lift                                   # the network reads a negative crouch as a lifted foot, sway says which
    if leg and lift < .9: sys.exit("the leg can only be moved while its foot is up (lift 0.9 or more)")
    if leg and arms: sys.exit("leg and arms together: the arm-mode file does not know the leg")
    need = "free" if leg else "trained" if lift or (d["sway"] or d["swing"]) and (d["crouch"] or d["bounce"]) or d["crouch"] > .5 else "plain" if d["turn"] and (d["crouch"] or d["bounce"]) else None
    if d["turn"] and (d["crouch"] or d["bounce"]) and (d["lean"] or d["walk"]): sys.exit("turn in a crouch needs lean=0 and walk=0")
    deep = d["crouch"] + d["bounce"]; most = .2 if d["turn"] else .25 if d["left"] else .35 if d["walk"] else 1                  # simulator: he fell turning in half a crouch
    if deep > most: sys.exit("a crouch of %.2f is too deep for that step (at most %.2f)" % (deep, most))
    if d["bounce"] * d["hz"] > .35: sys.exit("bounce=%.2f at hz=%.1f is too quick: on the real robot he rocked further with every bend, 24 to 57 Nm in six bends (bounce times hz at most 0.35)" % (d["bounce"], d["hz"]))
    if d["lean"] + d["crouch"] > 1.5 and d["ease"] < 1: sys.exit("deep crouch and lean together need ease=1 or slower: 51 Nm on the real robot at 0.7")
    for p, g in zip(AXIS[:2], GO_ON):
        if (d[p] or d[dict(sway="swing").get(p, p)]) and d[g]: sys.exit("%s and %s share an axis" % (p, g))
        if d[g] and abs(d[g]) < .1: sys.exit("%s=%s is too small to walk on" % (g, d[g]))
    return [d[k] for k in AXIS], [d[k] for k in GO_ON], min(float(sec), 20.0), [d[k] for k in BEAT], arms, need, ([leg.get(n, 0.0) * LEG[n][1 if d["lift_left"] else 2] for n in LEG], speed)


def beat(t, sec, b):
    """Lean, sway, crouch of the beat t s after the posture is reached: starts and ends at zero."""
    if t is None or not (b[0] or b[1]): return 0.0, 0.0, 0.0
    f = max(0.0, min(1.0, t / .5, (sec - t) / .5)); w = 2 * math.pi * b[2] * t; return 0.0, f * b[1] * math.sin(w), f * b[0] * (.5 - .5 * math.cos(w))


def upright(m): w, x, y, z = m.imu_state.quaternion; g = (2 * (w * y - x * z), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y))); return math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], -g[2]))


def main(plan):
    m = R.state(); ahead, side = upright(m); mode = R.fsm(tries=3); bad = []; streaming = any(p[4] for p in plan); arms = ARMS or streaming
    have = which(1 if arms else 0)
    if have not in ("plain", "trained", "free"): bad.append("our file is not in (%s)" % have)
    bad += ["this needs the %s files, the %s ones are in" % (p[5], have) for p in plan if p[5] and p[5] != have and (p[5], have) != ("trained", "free") and have in ("plain", "trained", "free")][:1]
    if mode != 830: bad.append("mode %s, not 830" % mode)
    if max(abs(ahead), abs(side)) > 12: bad.append("does not stand upright (%.0f ahead, %.0f to the side)" % (ahead, side))
    before = (None, [0.0] * 6)
    for p in plan:                                                                          # every leg pose and the way there, from the lifted pose and back to it
        side = None if p[0][2] > -.9 else "right" if p[0][1] > 0 else "left"; ways = [(before[0], before[1], [0.0] * 6)] if side != before[0] else []; ways.append((side, before[1] if side == before[0] else [0.0] * 6, p[6][0]))
        bad += ["leg pose: " + x for x in (leg_reach.way(*w) for w in ways if w[0] and any(w[1] + w[2])) if x]; before = (side, p[6][0])
    if before[0] and any(before[1]): bad += ["leg pose: " + x for x in [leg_reach.way(before[0], before[1], [0.0] * 6)] if x]
    if R.moving(m) > .5: bad.append("legs are moving")
    if bad: sys.exit("NOT READY: " + "; ".join(bad))
    if not GO: sys.exit("READY (nothing was moved)")
    legs = have == "free" and not arms; leg, legto, tick = [0.0] * 6, ([0.0] * 6, 1.0), [0]
    k, log, why, top, t0, rid, seen, hard = [0.0] * 3, [], None, dict(tau=0.0, speed=0.0, ahead=0.0, side=0.0), time.time(), [0], [time.time()], [0]
    from lowlib import api
    asked = []; old = {s: signal.signal(s, lambda *_: asked.append(1)) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}      # never die halfway: come up, give the arms back
    a0 = {n: float(m.motor_state[i].q) for n, i in ARM_JOINTS.items()}; aim, now_at, weight, out = dict(a0), dict(a0), 0.0, None
    if streaming: from unitree_dds_wrapper.robots.r1.r1_pub import ArmSdk; out = ArmSdk()
    def send(v, sec):                                                                       # no answer wanted: an answer per tick would hold up the next one
        rid[0] += 1; q = api.Request_(header=api.RequestHeader_(identity=api.RequestIdentity_(id=int(t0 * 1e3) * 1000 + rid[0], api_id=7105), lease=api.RequestLease_(id=0),
                                      policy=api.RequestPolicy_(priority=0, noreply=True)), parameter=json.dumps({"velocity": v, "duration": sec}), binary=[]); R.sport.w.write(q)
    def hold(up):                                                                           # one tick of the arms: weight 0 -> 1 in a second, joints at most ARM rad/s
        nonlocal weight
        if out is None: return
        weight = max(0.0, min(1.0, weight + (.02 if up else -.02)))
        for n, i in ARM_JOINTS.items(): v = ARM / (100 if k[2] < 0 else 50); now_at[n] += max(-v, min(v, aim[n] - now_at[n])); c = out.msg.motor_cmd[i]; c.q, c.dq, c.tau, c.kp, c.kd = now_at[n], 0.0, 0.0, 40.0, 3.0
        out.weight = weight; out.write()
    def switch(ask, want, sec):
        t = time.time()
        while time.time() - t < sec:
            if R.fsm(tries=1) == want: return True
            R.set_fsm(ask); time.sleep(.15)
        return R.fsm(tries=3) == want
    def run(want, go, sec, b=(0, 0, 1, 1.5), back=False):
        nonlocal m, why
        t1 = nxt = time.time(); arrived = None
        while True:
            move = go if arrived else [0.0] * 3; rate = 1 / (50 * b[3]); k[:] = [a + max(-rate, min(rate, b_ - a)) for a, b_ in zip(k, want)]; on = [a + x for a, x in zip(k, beat(None if arrived is None else time.time() - arrived, sec, b))]; hold(True)
            low = [-on[2], on[1], 0.0] if move[2] and on[2] > 0 else on; goal = legto[0] if k[2] < -.9 else [0.0] * 6
            if legs: leg[:] = [a + max(-.02 * legto[1], min(.02 * legto[1], b_ - a)) for a, b_ in zip(leg, goal)]; tick[0] += 1
            if legs and k[2] < -.02: low = [pack(tick[0] % 6, leg[tick[0] % 6]), on[1], on[2]]
            send([g if g else max(-1, min(1, a)) * FULL for a, g in zip(low, move)], .5); new = R.latest(R.r); now = time.time(); m, seen[0] = (new, now) if new is not None else (m, seen[0])
            ahead, side = upright(m); tau, sp = max(abs(c.tau_est) for c in m.motor_state[:12]), max(abs(c.dq) for c in m.motor_state[:12])
            for n, v in (("tau", tau), ("speed", sp), ("ahead", abs(ahead)), ("side", abs(side))): top[n] = max(top[n], v)
            log.append([round(now - t0, 3), *[round(x, 3) for x in on], *move, round(ahead, 1), round(side, 1), *[round(c.q, 3) for c in m.motor_state[:12]], round(tau, 1), round(sp, 1), *[round(x, 3) for x in leg], *[round(float(x), 4) for x in getattr(m.imu_state, "gyroscope", (0, 0, 0))]])
            pad = bytes(bytearray(m.wireless_remote)); stick = max(abs(struct.unpack("<f", pad[i:i + 4])[0]) for i in (4, 8, 12, 20))
            hard[0] = hard[0] + 1 if tau > LIMIT["tau"] else 0
            if not back:
                if abs(ahead - k[0] * LEAN * (1 + .4 * max(0, k[2]) ** 3)) > 25 or abs(side) > 25: why = "leans %.0f ahead, %.0f to the side" % (ahead, side)
                elif k[2] < 0 and abs(side) > LOST: why = "lost his balance on one leg (%.0f deg to the side), both feet down" % side
                elif hard[0] >= 5 or sp > LIMIT["speed"]: why = "leg motor %.0f Nm, %.1f rad/s" % (tau, sp)
                elif pad[2] or pad[3] or stick > .1: why = "somebody uses the remote"
                elif asked: why = "asked to stop"
                elif now - seen[0] > .2: why = "no news from his body for 0.2 s"
                if why: return
            if k == list(map(float, want)) and (not legs or k[2] >= -.9 or leg == list(map(float, goal))) and (out is None or (weight == 1 and all(abs(aim[n] - now_at[n]) < 1e-6 for n in aim))): arrived = arrived or now
            if arrived and now - arrived > sec or now - t1 > sec + 5: return
            nxt += .02; time.sleep(max(0, nxt - time.time()))
    try:
        if arms and not switch(833, 833, 2): why = "he did not go into mode 833"
        for want, go, sec, b, a, _, l in plan:
            if why: break
            if any(leg) and (want[2] > -.9 or want[1] * k[1] < 0): legto = ([0.0] * 6, 1.0); run(list(k), [0.0] * 3, .2)      # the leg back to the lifted pose before the foot comes down
            if why: break
            legto = l
            if k[2] < 0 and (want[2] >= 0 or want[1] * k[1] < 0): run([0, 0, 0], [0.0] * 3, .6)           # foot down and settled before anything else: straight to the other foot he slipped
            if why: break
            aim.update(a); run(want, go, sec, b)
            if any(go) and not why: run(want, [0.0] * 3, .8)
    finally:
        aim.update(a0)
        if any(leg) and not why: legto = ([0.0] * 6, 1.0); run(list(k), [0.0] * 3, .2)
        legto = ([0.0] * 6, 2.0)
        try: run([0, 0, 0], [0, 0, 0], .8, (0, 0, 1, QUICK if why and k[2] < 0 else 1.5), back=True)
        finally:
            while out is not None and weight > 0: hold(False); time.sleep(.02)
            if out is not None:
                for _ in range(5): hold(False); time.sleep(.02)
            send([0.0, 0.0, 0.0], .1)
            if arms and not switch(811, 830, 6): print("PROBLEM: still in mode %s" % R.fsm(tries=3))      # 811 is the name the list allows; on his model it leads to 830
    for s, h in old.items(): signal.signal(s, h)
    mode = R.fsm(tries=3); ahead, side = upright(R.state())
    json.dump(dict(plan=plan, why=why, t0=t0, log=log), open(HERE + "last_posture.json", "w"))
    print("%s | strongest leg motor %.0f Nm, fastest joint %.1f rad/s, furthest lean %.0f ahead %.0f to the side | now %.0f ahead, mode %s\nDONE" % ("STOP: " + why if why else "all steps done", top["tau"], top["speed"], top["ahead"], top["side"], ahead, mode))


if __name__ == "__main__":
    if not args: m = R.state(); print("walk file: %s, arm-mode file: %s | mode %s | leans %.0f ahead, %.0f to the side\nREADY" % ((which(0), which(1), R.fsm(tries=3)) + upright(m)))
    elif args[0] in ("install", "restore"): swap((args[1:] or ["trained"])[0] if args[0] == "install" else None)
    else: main([parse(a) for a in args])
