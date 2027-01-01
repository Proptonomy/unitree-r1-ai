"""The standing robot's quick moves: refuse a bad start, always centre the stick, 'stop' overtakes everything (no robot, no simulator)."""
import importlib.util, json, math, struct, queue, threading, types
from pathlib import Path
import pytest

_s = importlib.util.spec_from_file_location("body", Path(__file__).resolve().parents[1] / "tools/onrobot_moves/robot/body.py")
B = importlib.util.module_from_spec(_s); _s.loader.exec_module(B)


class Robot:
    """Turns at 40 deg/s and walks at 0.4 m/s while the stick is out, 0.2 s late; the arm swings while a gesture plays. Time only passes when the code waits."""
    def __init__(self): self.t, self.yaw, self.lean, self.mode, self.left, self.sent, self.arm, self.rate, self.gone, self.busy, self.after, self.ahead, self.x, self.pace = 0.0, 170.0, 0.0, 830, [], [], [], 40.0, False, 0.0, None, [], 0.0, .4

    def sleep(self, s):
        end = self.t + s
        while self.t < end - 1e-9:
            self.t += .005; late = [x for t, x in self.sent if t < self.t - .2]
            if late and late[-1]: self.yaw += -math.copysign(self.rate * .005, late[-1])
            if [a for t, a in self.ahead if t < self.t - .2][-1:] > [0]: self.x += self.pace * .005
            if self.after and self.t > self.after[0]: f = self.after[1]; self.after = None; f()

    def state(self, _wait):
        self.sleep(.005)
        if self.gone: raise RuntimeError("no state from the body")
        a, b = math.radians(self.yaw) / 2, math.radians(self.lean) / 2; late = [x for t, x in self.sent if t < self.t - .2]
        quat = [math.cos(a) * math.cos(b), -math.sin(a) * math.sin(b), math.cos(a) * math.sin(b), math.sin(a) * math.cos(b)]
        swing = self.t < self.busy; arm = types.SimpleNamespace(q=math.sin(self.t) if swing else 0.0, dq=1.0 if swing else 0.0, temperature=[40, 41]); leg = types.SimpleNamespace(q=0.0, dq=0.0, temperature=[50, 45])
        spin = -math.copysign(math.radians(self.rate), late[-1]) if late and late[-1] else 0.0
        return types.SimpleNamespace(imu_state=types.SimpleNamespace(quaternion=quat, gyroscope=[0, 0, spin]), motor_state=[leg] * 12 + [arm] * 23)

    def stick(self, rx, ly, lx=0.0): self.sent.append((self.t, rx)); self.ahead.append((self.t, ly)); self.left.append((self.t, lx))
    def feet(self): x0 = self.x; return types.SimpleNamespace(feel=lambda q, quat: ((self.x - x0) * .6, (self.x - x0) * .8))
    def gesture(self, i, _timeout): self.arm.append(i); self.busy = self.t + (2.0 if i != 99 else .5); return 0, ""


@pytest.fixture
def rig():
    r = Robot(); return types.SimpleNamespace(r=r, b=B.Body(r.state, r.stick, lambda: r.mode, r.gesture, r.feet, now=lambda: r.t, sleep=r.sleep))


def centred(r): return [x for _, x in r.sent[-12:]] == [0.0] * 12 == [x for _, x in r.ahead[-12:]]


@pytest.mark.parametrize("want", [45, -45, 90, -180])
def test_turns_as_far_as_asked_also_past_180(rig, want):
    got = rig.b.do("turn", want); assert got["done"] and abs(got["turned"] - want) < 12 and centred(rig.r)
    push = [-x * math.copysign(1, want) for _, x in rig.r.sent if x]; assert set(push) == {.5, .3} and push == sorted(push, reverse=True)      # quick first, slow for the last bit, never the other way


@pytest.mark.parametrize("facing, off, ahead, left", [(0, (.1, 0), -1, 0), (0, (0, .1), 0, -1), (90, (.1, 0), 0, 1), (90, (0, .1), -1, 0), (180, (.1, 0), 1, 0)])
def test_a_turn_steps_back_to_the_spot_it_drifts_off(rig, facing, off, ahead, left):
    rig.r.yaw = float(facing); rig.r.feet = lambda: types.SimpleNamespace(feel=lambda q, quat: off); b = B.Body(rig.r.state, rig.r.stick, lambda: 830, rig.r.gesture, rig.r.feet, now=lambda: rig.r.t, sleep=rig.r.sleep); b.do("turn", 45)
    sign = lambda v: 0 if abs(v) < .02 else math.copysign(1, v); assert (sign(rig.r.ahead[0][1]), sign(rig.r.left[0][1])) == (ahead, left) and centred(rig.r)
    assert max(abs(v) for _, v in rig.r.ahead + rig.r.left) <= B.PULL


def remote(buttons=(0, 0), stick=0.0): return types.SimpleNamespace(wireless_remote=list(b"\x55\x51" + bytes(buttons) + struct.pack("<f", stick) + bytes(32)))
def test_feels_a_hand_on_the_remote(): assert not B.hand(remote()) and not B.hand(remote(stick=.03)) and B.hand(remote((0, 1))) and B.hand(remote(stick=-.5))
def test_no_remote_means_no_hand(): assert not B.hand(types.SimpleNamespace(wireless_remote=[0] * 40)) and not B.hand(types.SimpleNamespace(wireless_remote=[0, 0, 9, 9] + [70] * 36))


@pytest.mark.parametrize("move", [("turn", 90), ("walk", .8), ("nudge", (.5, 0.0, 1.0, 0.0))])
def test_somebody_with_the_remote_always_wins(rig, move):
    def grab():
        def taken(_wait): raise B.Taken("somebody steers me with the remote")
        rig.b.state = taken
    rig.r.after = (.6, grab); got = rig.b.do(*move); assert not got["done"] and got["why"] == "somebody steers me with the remote" and centred(rig.r)


@pytest.mark.parametrize("change, why", [(dict(lean=30.0), "upright"), (dict(mode=4), "mode"), (dict(mode=None), "mode")])
@pytest.mark.parametrize("move", [("turn", 45), ("gesture", "wave"), ("walk", .5)])
def test_refuses_a_bad_start(rig, change, why, move):
    rig.r.__dict__.update(change); got = rig.b.do(*move); assert not got["done"] and why in got["why"] and not rig.r.sent and not rig.r.arm


@pytest.mark.parametrize("happens, why", [(lambda r: setattr(r, "lean", 20.0), "leaning"), (lambda r: setattr(r, "gone", True), "no state")])
def test_ends_with_the_stick_centred_when_something_goes_wrong(rig, happens, why):
    rig.r.after = (1.0, lambda: happens(rig.r)); got = rig.b.do("turn", 120); assert not got["done"] and why in got["why"] and centred(rig.r)


def test_gives_up_when_it_does_not_turn(rig): rig.r.rate = 0.0; got = rig.b.do("turn", 45); assert got["why"] == "not turning" and centred(rig.r)


@pytest.mark.parametrize("want", [.2, .5, 1.0])
def test_walks_as_far_as_asked(rig, want):
    got = rig.b.do("walk", want); assert got["done"] and abs(got["walked"] - want) < .1 and centred(rig.r) and max(a for _, a in rig.r.ahead) == .5


@pytest.mark.parametrize("happens, why", [(dict(lean=20.0), "leaning"), (dict(gone=True), "no state"), (dict(pace=0.0), "too long")])
def test_a_walk_ends_with_the_stick_centred_when_something_goes_wrong(rig, happens, why):
    rig.r.after = (1.0, lambda: rig.r.__dict__.update(happens)); got = rig.b.do("walk", 1.0); assert not got["done"] and why in got["why"] and centred(rig.r)


def test_stands_still_when_the_legs_do_not_carry_it(rig): rig.r.pace = 0.0; got = rig.b.do("walk", .5); assert got["why"] == "not walking" and centred(rig.r)


def test_wave_ends_by_itself_and_a_handshake_is_let_go(rig):
    got = rig.b.do("gesture", "wave"); assert got["done"] and rig.r.arm == [26] and got["arm_moved"] > 10
    rig.r.arm.clear(); got = rig.b.do("gesture", "handshake"); assert got["done"] and rig.r.arm == [27, 99]


@pytest.mark.parametrize("line", ["turn nan", "turn inf", "turn 4", "turn 181", "turn", "turn 45 45", "gesture backflip", "walk 2", "walk -0.5", "walk nan", "walk 0.1", "gesture", "stop now"])
def test_says_no_to_what_it_does_not_know(line):
    with pytest.raises(ValueError): B.parse(line)


def talk(rig):
    """live() on a thread; returns (send, wait for an answer, end)."""
    q, said = queue.Queue(), queue.Queue(); th = threading.Thread(target=B.live, args=(rig.b, iter(q.get, None), said.put), daemon=True); th.start()
    def until(ok):
        while True:
            d = said.get(timeout=5)
            if ok(d): return d
    return q.put, until, lambda: (q.put(None), th.join(5), th.is_alive())[2]


def test_live_plays_in_order_and_ends_with_its_input(rig):
    send, until, end = talk(rig); send("turn 45\n"); send("hello\n"); send("gesture wave\n")
    assert until(lambda d: d["move"] == "turn 45" and "done" in d)["done"] and until(lambda d: d["move"] == "gesture wave" and "done" in d)["done"]
    assert not end() and centred(rig.r)


def test_stop_ends_the_turn_and_drops_what_waits(rig):
    slow = rig.b.sleep; import time; rig.b.sleep = lambda s: (time.sleep(.002), slow(s))      # slow enough for the stop to arrive on the way
    send, until, end = talk(rig); send("turn 120\n"); send("gesture wave\n"); until(lambda d: d.get("started")); time.sleep(.05); send("stop\n")
    got = until(lambda d: d["move"] == "turn 120" and "done" in d); assert got["why"] == "stopped" and got["turned"] < 100
    assert not end() and centred(rig.r) and rig.r.arm == []


def test_feels_the_way_its_legs_carry_it():
    """Both feet stand on the floor and the hips swing forward over them: the body moves forward by the length of the leg times the angle."""
    F = B.Feet(); stand = lambda a: [-.2 + a, 0, 0, .4, -.2 - a, 0] * 2; F.feel(stand(0.0), (1, 0, 0, 0))
    for i in range(1, 21): x, y = F.feel(stand(i * .01), (1, 0, 0, 0))
    assert .08 < x < .14 and abs(y) < .005
    for i in range(20, -1, -1): x, y = F.feel(stand(i * .01), (1, 0, 0, 0))
    assert abs(x) < .002


def test_a_foot_in_the_air_does_not_count():
    F = B.Feet(); legs = lambda k: [-.2, 0, 0, .4, -.2, 0] + [-.2 - k, 0, 0, .4 + 2 * k, -.2 - k, 0]; F.feel(legs(.1), (1, 0, 0, 0))
    for i in range(20): x, y = F.feel(legs(.1 + i * .03), (1, 0, 0, 0))
    assert abs(x) < 1e-9 and abs(y) < 1e-9


def test_stride_and_back_use_their_own_stick(rig):
    got = rig.b.do("stride", .8); assert max(a for _, a in rig.r.ahead) == .8 and centred(rig.r)


@pytest.mark.parametrize("want, most", [(.2, .66), (.3, .79), (.5, 1.05)])
def test_back_is_a_short_timed_push(rig, want, most):
    rig.r.feet = lambda: types.SimpleNamespace(feel=lambda q, quat: (-.1, 0.0)); rig.b.feet = rig.r.feet; got = rig.b.do("back", want); out = [t for t, a in rig.r.ahead if a]; assert got["done"] and centred(rig.r)
    assert min(a for _, a in rig.r.ahead) == -B.BACK and max(a for _, a in rig.r.ahead) == 0 and most - .15 < out[-1] - out[0] < most


def test_back_says_when_the_legs_did_not_carry_it(rig): rig.r.pace = 0.0; got = rig.b.do("back", .3); assert got["why"] == "not walking" and not got["done"] and centred(rig.r)


@pytest.mark.parametrize("line", ["back 0.6", "back -0.3", "back nan", "stride 1.1", "stride 0.1", "stride"])
def test_refuses_odd_strides(line):
    with pytest.raises(ValueError): B.parse(line)


# flow: a spot that moves while it walks
class Walker(Robot):
    """Turns and walks at the same time, so it goes in curves. spin: degrees a second at full steering."""
    def __init__(self): super().__init__(); self.px = self.py = 0.0; self.track = []
    def sleep(self, s):
        end = self.t + s
        while self.t < end - 1e-9:
            self.t += .005; rx = [x for t, x in self.sent if t < self.t - .2][-1:] or [0]; ly = [a for t, a in self.ahead if t < self.t - .2][-1:] or [0]
            self.yaw -= self.rate * rx[0] / .3 * .005; v = self.pace if ly[0] > 0 else 0; self.px += v * .005 * math.cos(math.radians(self.yaw)); self.py += v * .005 * math.sin(math.radians(self.yaw)); self.track.append((self.t, self.px, self.py, v))
            if self.after and self.t > self.after[0]: f = self.after[1]; self.after = None; f()


@pytest.fixture
def flow():
    r = Walker(); r.yaw = 0.0; b = B.Body(r.state, r.stick, lambda: r.mode, r.gesture, r.feet, now=lambda: r.t, sleep=r.sleep)
    b.pose = lambda: (r.t if not r.gone else 0.0, r.px, r.py, (r.yaw + 180) % 360 - 180, 90.0); return types.SimpleNamespace(r=r, b=b)


def feed(f, spots, every=.2):
    """Gives a new spot every 0.2 s, the way my eyes will."""
    def next_one():
        if spots and f.b.spot: f.b.aim((*spots.pop(0), False)); f.r.after = (f.r.t + every, next_one)
    f.r.after = (every, next_one)


def test_flows_in_a_curve_without_stopping(flow):
    feed(flow, [(min(2.4, .8 + .08 * i), .5 * min(1.0, i / 15)) for i in range(60)]); got = flow.b.do("flow", (.8, 0.0, False)); assert got["done"] and centred(flow.r), got
    assert math.hypot(flow.r.px - 2.4, flow.r.py - .5) < .25; t = [v for t, _, _, v in flow.r.track if .5 < t < 5]; assert min(t) > 0                      # it never stood still on the way


def test_a_spot_far_to_the_side_is_turned_to_first(flow):
    feed(flow, [(0.0, 1.0)] * 60); got = flow.b.do("flow", (0.0, 1.0, False)); assert got["done"] and abs(flow.r.px) < .2 and abs(flow.r.py - 1.0) < .25, (got, flow.r.px, flow.r.py)


def test_stops_by_itself_when_no_new_spot_comes(flow):
    got = flow.b.do("flow", (1.5, 0.0, False)); assert not got["done"] and got["why"] == "no new spot" and flow.r.px < .5 and centred(flow.r)


@pytest.mark.parametrize("happens, why", [(dict(lean=20.0), "leaning"), (dict(gone=True), "no state"), (dict(pace=0.0), "not moving"), (dict(rate=0.0), "")])
def test_a_flow_ends_with_the_stick_centred_when_something_goes_wrong(flow, happens, why):
    spots = [(1.5, 0.0)] * 60; real = flow.r.state
    def state(w):
        if flow.r.t > 1.0: flow.r.__dict__.update(happens)
        return real(w)
    flow.b.state = state; feed(flow, spots); got = flow.b.do("flow", (1.5, 0.0, False)); assert why in got["why"] and centred(flow.r), got


@pytest.mark.parametrize("rate, side", [(70, "left"), (-70, "right")])
def test_a_flow_feels_which_side_has_caught(flow, rate, side):
    real, last = flow.r.state, [0.0]
    def state(w):
        if 1.5 < flow.r.t < 2.2: flow.r.yaw += rate * (flow.r.t - last[0])
        last[0] = flow.r.t; return real(w)
    flow.b.state = state; feed(flow, [(1.5, 0.0)] * 60); got = flow.b.do("flow", (1.5, 0.0, False)); assert got["why"] == "something turned me" and got["side"] == side and flow.r.t < 2.2 and centred(flow.r), got


def test_steering_hard_towards_the_spot_is_no_touch(flow):                              # 31.12.2026 14:16, first real try: the spot was 38 degrees to the side, I swung towards it and called it a touch
    real, last = flow.r.state, [0.0]
    def state(w):
        if .6 < flow.r.t < 1.2: flow.r.yaw += 45 * (flow.r.t - last[0])
        last[0] = flow.r.t; return real(w)
    flow.b.state = state; feed(flow, [(1.2, .85)] * 60); got = flow.b.do("flow", (1.2, .85, False)); assert got["done"], got


def test_a_spot_too_far_away_is_refused(flow): got = flow.b.do("flow", (2.5, 0.0, False)); assert not got["done"] and "away" in got["why"] and not flow.r.sent


@pytest.mark.parametrize("line", ["flow", "flow 1", "flow nan 1", "flow 1 inf", "flow 1 2 fast", "flow a b"])
def test_flow_says_what_is_wrong(line):
    with pytest.raises(ValueError): B.parse(line)


def test_stop_ends_a_flow_and_new_spots_do_not_queue(flow):
    said = []; q = queue.Queue(); r = flow.r
    def lines():
        while True:
            l = q.get()
            if l is None: return
            yield l
    # the listener thread moves the spot; here it is called directly
    flow.b.spot = None; q.put("flow 1 0"); r.after = (1.0, lambda: flow.b.halt.set()); q.put(None); feed_on = flow.b.aim
    got = flow.b.do("flow", (1.0, 0.0, False)); assert not got["done"] and centred(r)


def test_a_nudge_is_a_push_and_a_counter_push_and_then_nothing(rig):
    got = rig.b.do(*B.parse("nudge -0.5 0.2 0.3 0.2")); a = rig.r.ahead; assert got["done"] and got["why"] == "arrived" and centred(rig.r)
    push = [t for t, v in a if v == -.5]; brake = [t for t, v in a if v == .5]; assert .2 < push[-1] - push[0] < .35 and .1 < brake[-1] - brake[0] < .25 and brake[0] > push[-1]
    assert {v for _, v in rig.r.left} == {.2, -.2, 0.0}


@pytest.mark.parametrize("line", ["nudge", "nudge 0.9 0 0.3", "nudge 0.5 0 2", "nudge 0 0 0.3", "nudge 0.5 nan 0.3", "nudge 0.5 0 0.3 1"])
def test_refuses_a_nudge_that_is_too_much_or_nothing(line):
    with pytest.raises(ValueError): B.parse(line)


def test_a_nudge_stops_when_i_lean_too_much(rig): rig.r.after = (.2, lambda: setattr(rig.r, "lean", 20.0)); got = rig.b.do("nudge", (-.5, 0.0, 1.0, 0.0)); assert not got["done"] and "leaning" in got["why"] and centred(rig.r)
