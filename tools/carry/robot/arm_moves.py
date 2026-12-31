"""A few fixed right-arm moves on the real robot while it stands, over rt/arm_sdk. Never run on the robot yet.

    arm_moves.py wiggle|offer|pick_up            look only: is everything ready? sends nothing
    arm_moves.py wiggle|offer|pick_up --go       do it once

wiggle    bends the elbow a little and back: the first test ever
offer     holds the peg out in front for 20 s: someone hangs the bottle on it and takes it off again
pick_up   holds the peg out for 12 s, lifts what hangs on it 12 cm, holds it 8 s, lowers it, waits 10 s for someone to take it, arm down

Runs ON the robot, standing by itself, with a person beside it holding the remote (hold L2 + B > 5 s = emergency stop) and that person's go for
this run. The moves are fixed in this file and checked against the body in tests/test_carry.py; there is no way to send other angles.
The left arm stays where it is. The arm is handed back (weight to 0 over 1 s) at the end, on Ctrl-C, on any error,
and when something looks wrong: no fresh state for 0.1 s, the body leaning 12 degrees more than at the start, or an arm joint 0.6 rad behind.
Start it with setsid nohup and a log file, as run_motion.py: a Wi-Fi drop then changes nothing, it finishes and lets go by itself.
"""
from __future__ import annotations
import math, signal, sys, time

JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
DOWN, LEVEL, OFFER, LIFT = (.25, -.2, 0., .8), (0., -.2, 0., 0.), (-.484, -.713, .008, -.111), (-.853, -.974, .124, -.032)
START = "where it is"                                                            # the measured pose at the start
MOVES = {"wiggle": [((.25, -.2, 0., .5), 1.0), (DOWN, 1.0)],                     # (pose, seconds to stay there)
         "offer": [(LEVEL, .5), (OFFER, 20.0), (LEVEL, .5), (DOWN, .5)],
         "pick_up": [(LEVEL, .5), (OFFER, 12.0), (LIFT, 8.0), (OFFER, 10.0), (LEVEL, .5), (DOWN, .5)]}
SPEED, RATE, RAMP = .5, 100.0, 1.0                                               # rad/s, Hz, s for the weight
STALE, LEAN, BEHIND = .1, math.radians(12), .6
STANDING = (4, 830, 831)                                                         # stance, walking, arms driven


class Arm:
    """The logic, without robot or clock: call step() at RATE; it returns False when the arm has been handed back."""

    def __init__(self, move, q, gravity, publish, say=print):
        self.todo = [(dict(zip(("right_" + n for n in JOINTS), p)), hold) for p, hold in MOVES[move]]
        self.cmd = {n: v for n, v in q.items() if n.startswith(("left_", "right_")) and any(k in n for k in ("shoulder", "elbow", "wrist"))}
        self.g0, self.publish, self.say = gravity, publish, say; self.weight, self.held, self.ending, self.why = 0.0, 0.0, False, "done"

    def stop(self, why):
        if not self.ending: self.ending, self.why = True, why; self.say("handing the arm back: " + why)

    def step(self, dt, q, gravity, age):
        if not self.ending:
            if q is None or age > STALE: self.stop("no fresh state from the robot")
            elif not all(math.isfinite(v) for v in list(q.values()) + list(gravity)): self.stop("a reading is not a number")
            elif math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(self.g0, gravity))))) > LEAN: self.stop("the body leans too much")
            elif self.weight >= 1 and any(abs(q[n] - self.cmd[n]) > BEHIND for n in self.todo[0][0]): self.stop("the arm doesn't follow: something is in the way")
        if self.ending: self.weight = max(0.0, self.weight - dt / RAMP)
        elif self.weight < 1: self.weight = min(1.0, self.weight + dt / RAMP)    # takes over where the arm is, then moves
        else:
            goal, hold = self.todo[0]; far = max(abs(goal[n] - self.cmd[n]) for n in goal)
            if far > 1e-6:                                                       # all joints arrive together
                k = min(1.0, SPEED * dt / far)
                for n in goal: self.cmd[n] += k * (goal[n] - self.cmd[n])
            else:
                self.held += dt
                if self.held >= hold:
                    self.held = 0.0; self.todo.pop(0)
                    if not self.todo: self.todo = [(goal, 0.0)]; self.stop("done")
        self.publish(dict(self.cmd), self.weight)
        return not (self.ending and self.weight <= 0)


def gravity_of(quat): w, x, y, z = quat; return (-2 * (x * z - w * y), -2 * (y * z + w * x), -(1 - 2 * (x * x + y * y)))


def tell(s):
    try: print(s, flush=True)
    except (OSError, ValueError): pass                                           # nobody is listening any more: not a reason to stop halfway


def run(arm, look, now=time.monotonic, sleep=time.sleep):
    """Steps until the arm has been handed back. An error on the way ends the move; it never leaves the arm held."""
    dt, nxt, going, last = 1 / RATE, now(), True, {"q": None, "g": arm.g0, "t": -1e9}
    while going:
        try: last = dict(look())
        except Exception as e: arm.stop("error: %r" % (e,))
        going = arm.step(dt, last["q"], last["g"], now() - last["t"]); nxt += dt; sleep(max(0.0, nxt - now()))


def main(argv):                                                                  # pragma: no cover - needs the robot
    move = next((a for a in argv if a in MOVES), None)
    if move is None: raise SystemExit(__doc__)
    import json
    sys.path[:0] = ["/root/r1exp", "/root/r1legs/py"]
    from lowlib import Api, LowCmd, LowState, latest, reader
    from r1ai.joints import ARM_SDK_JOINTS, IDL_INDEX
    from r1ai.onrobot.arm_relay import DdsWrapperArm
    names = [n for n in ARM_SDK_JOINTS if n.startswith(("left_", "right_"))]
    states, others = reader("rt/lowstate", LowState), reader("rt/arm_sdk", LowCmd); now = {"t": -1e9, "q": None, "g": None}

    def look():
        m = latest(states)
        if m is not None: now.update(t=time.monotonic(), q={n: float(m.motor_state[IDL_INDEX[n]].q) for n in names}, g=gravity_of(m.imu_state.quaternion))
        return now
    t0 = time.monotonic(); busy = 0
    while time.monotonic() - t0 < 1.0: look(); busy += latest(others) is not None; time.sleep(.005)
    try: mode = json.loads(Api("sport").call(7001, timeout=.8, tries=2)[1])["data"]
    except Exception: mode = None
    t0 = time.monotonic()
    while time.monotonic() - t0 < .05: look(); time.sleep(.002)
    fresh = time.monotonic() - now["t"] < STALE; upright = fresh and -now["g"][2] > math.cos(math.radians(10))
    checks = [("fresh state", fresh), ("upright", upright), ("standing or walking mode (%s)" % mode, mode in STANDING), ("nobody else drives the arms", busy == 0)]
    for what, ok in checks: print("%-45s %s" % (what, "ok" if ok else "NO"))
    if fresh: print("right arm now: " + " ".join("%s %+.2f" % (n, now["q"]["right_" + n]) for n in JOINTS))
    if not all(ok for _, ok in checks): raise SystemExit("NOT READY")
    if "--go" not in argv: print("READY (looked only, nothing sent)"); return
    out = DdsWrapperArm(lowstate_sub=object()); arm = Arm(move, now["q"], now["g"], out.publish, tell)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP): signal.signal(s, lambda *_: arm.stop("asked to stop"))
    for n in (3, 2, 1): tell(n); time.sleep(1)
    look(); arm.cmd.update({n: now["q"][n] for n in arm.cmd}); arm.g0 = now["g"]        # where it is now, not three seconds ago
    if arm.why == "asked to stop": tell("stopped before it began"); return
    run(arm, look); tell("arm handed back: " + arm.why)


if __name__ == "__main__": main(sys.argv[1:])
