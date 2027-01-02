"""The armchair: the door into the slots, the watchdog of the get-up, and plans that keep their reflex (no robot; the last two need mujoco)."""
import importlib.util, math, pickle, sys, types
from pathlib import Path
import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools/floor_motions"


def body(back):
    """State of a robot that leans back so many degrees (0 = upright)."""
    a = math.radians(-back) / 2; motor = types.SimpleNamespace(q=0., dq=0., tau_est=5.)
    return types.SimpleNamespace(imu_state=types.SimpleNamespace(quaternion=[math.cos(a), 0, math.sin(a), 0], accelerometer=[0, 0, 9.81]), motor_state=[motor] * 35)


@pytest.fixture
def chair(tmp_path, monkeypatch):
    """chair_motion with a controller that behaves like the real one (measured 2027-01-01): stance is real at once only with its flag on, otherwise a hidden slow mode drops every motion."""
    r = types.SimpleNamespace(mode=1, sent=[], asked=0, flag=False, deaf=False, back=45.); clock = [0.]
    def set_fsm(k, timeout=0):
        r.sent.append(k)
        if k == 4: k = 4 if r.flag else -1879064568; r.flag = not r.flag
        if k in (701, 702): r.asked += 1; k = k if r.mode == 4 and not r.deaf else r.mode
        r.mode = k; return 0, ""
    def tick(s=.003): clock[0] += s
    R = types.SimpleNamespace(UP=[("u.csv", "uo.csv"), ("u.onnx", "uo.onnx")], ORIG=[("s.csv", "so.csv"), ("s.onnx", "so.onnx")], H=str(tmp_path) + "/", ARMS=[15, 16, 17, 18, 22, 23, 24, 25], r=None, same=lambda rows: True, deg=math.degrees,
                              set_fsm=set_fsm, fsm=lambda tries=1: r.mode, state=lambda: body(r.back), latest=lambda _: body(r.back), moving=lambda m: 0.)
    monkeypatch.setitem(sys.modules, "run_motion", R); monkeypatch.setattr(sys, "argv", ["chair_motion.py", "status"])
    spec = importlib.util.spec_from_file_location("chair_motion", TOOLS / "robot/chair_motion.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    monkeypatch.setattr(m, "time", types.SimpleNamespace(time=lambda: (tick(1e-3), clock[0])[1], sleep=tick)); r.sent.clear(); return types.SimpleNamespace(m=m, r=r)


@pytest.mark.parametrize("flag, sent", [(False, [4, 1, 4, 701]), (True, [4, 701])])
def test_door_gets_the_motion_in_at_the_first_try(chair, flag, sent):
    chair.r.flag = flag; assert chair.m.door(701) and chair.r.sent == sent


def test_door_gives_up_in_damping(chair):
    chair.r.deaf = True
    assert not chair.m.door(702) and chair.r.sent[-1] == 1 and chair.r.asked == 5


def test_get_up_goes_soft_when_not_upright_at_the_end(chair, capsys):
    chair.r.mode = 701; why, _ = chair.m.follow("rise", 701, lambda t, b, f: t > 6, 9, True)
    assert "when I should stand" in why and chair.r.sent == [1]


def test_get_up_is_left_alone_when_upright(chair):
    chair.r.mode, chair.r.back = 830, 3.
    assert chair.m.follow("rise", 701, lambda t, b, f: t > 6, 9, True)[0] is None and chair.r.sent == []


@pytest.fixture
def sim(monkeypatch):
    pytest.importorskip("mujoco"); monkeypatch.syspath_prepend(str(TOOLS)); return pytest.importorskip("chair")


def test_a_plan_keeps_its_reflex_on_the_way_to_a_worker(sim):
    q = np.zeros((4, 20)).view(sim.Plan); q.K, q.P = np.arange(4.), np.ones(4); p = pickle.loads(pickle.dumps(q))
    assert (p.K == q.K).all() and (p.P == q.P).all() and p.shape == q.shape


def test_gestures_start_in_the_seat_and_keep_the_legs_still(sim):
    import chair_gestures as g
    seat = np.clip(sim.WISH, sim.LO, sim.HI); legs = [i for i, j in enumerate(g.J) if not any(k in j for k in ("shoulder", "elbow"))]
    for name in g.G:
        q = np.asarray(g.plan(seat, name)); assert np.allclose(q[0], seat, atol=.06) and np.allclose(q[:, legs], seat[legs]) and (q >= sim.LO - 1e-9).all() and (q <= sim.HI + 1e-9).all()
        assert np.abs(np.diff(q, axis=0)).max() * 50 < 6, name      # rad/s


@pytest.mark.parametrize("joint, speed, stops", [(3, 19., True), (15, 19., False), (15, 41., True)])
def test_the_arms_may_snap_home_but_a_leg_may_not(chair, monkeypatch, joint, speed, stops):
    m = body(10.); m.motor_state = [types.SimpleNamespace(q=0., dq=speed if i == joint else 0., tau_est=5.) for i in range(35)]; monkeypatch.setattr(chair.m.R, "latest", lambda _: m)
    why, _ = chair.m.follow("rise", 701, lambda t, b, f: t > 1, 2, True); assert bool(why) == stops, why
