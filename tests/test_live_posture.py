"""Crouch, lean and sway on top of his own walk: the wrapped network, the sender's rules and its way back up (no robot, no Unitree files)."""
import importlib.util, sys, types
from pathlib import Path
import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools/floor_motions"


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    onnx = pytest.importorskip("onnx"); pytest.importorskip("onnxruntime"); sys.path.insert(0, str(TOOLS)); import posture
    from onnx import helper as h, numpy_helper as nh, TensorProto as T
    d = tmp_path_factory.mktemp("p"); w = np.random.default_rng(0).normal(0, .05, (690, 20)).astype(np.float32)      # stands in for Unitree's network
    g = h.make_graph([h.make_node("MatMul", ["obs", "w"], ["actions"])], "n", [h.make_tensor_value_info("obs", T.FLOAT, [1, 690])], [h.make_tensor_value_info("actions", T.FLOAT, [1, 20])], [nh.from_array(w, "w")])
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 11)], ir_version=6), d / "a.onnx"); posture.build(str(d / "a.onnx"), str(d / "b.onnx")); sys.path.remove(str(TOOLS))
    return posture, posture.net(d / "a.onnx"), posture.net(d / "b.onnx")


def history(cmds, seed=1):
    x = np.random.default_rng(seed).normal(0, .3, (10, 69)).astype(np.float32); x[:, 6:9] = cmds; return x


@pytest.mark.parametrize("cmd", [(0, 0, 0), (.5, 0, 0), (.3, -.2, 1.0), (.03, 0, 0), (0, 0, .05)])
def test_a_normal_walk_gets_unitrees_answer(nets, cmd):
    _, a, b = nets; x = history(cmd).reshape(1, 690); assert np.allclose(a(x), b(x), atol=1e-5)


def test_the_last_step_of_braking_is_not_a_posture(nets):
    _, a, b = nets; c = np.zeros((10, 3)); c[:, 0] = [.5, .44, .38, .32, .26, .2, .14, .08, .02, 0]; x = history(c); y = x.copy(); y[8, 6] = 0
    assert np.allclose(a(y.reshape(1, 690)), b(x.reshape(1, 690)), atol=1e-5)


def test_the_network_does_not_notice_a_held_crouch(nets):
    p, a, b = nets; x = history((0, 0, 0)); y = x.copy(); y[:, 6:9] = (0, 0, p.FULL); off = (p.parts([(0, 0, 1)])[0] @ p.B)[0]; y[:, 9:29] += off; y[:, 49:69] += off / .25
    assert np.allclose(b(y.reshape(1, 690)), a(x.reshape(1, 690)) + off / .25, atol=1e-4)


def test_a_crouch_on_the_forward_axis_is_the_same_crouch(nets):
    p, _, b = nets; one, two = history((0, 0, .7 * p.FULL)), history((-.7 * p.FULL, 0, 0)); assert np.allclose(b(one.reshape(1, 690)), b(two.reshape(1, 690)), atol=1e-4)


def test_sway_fades_out_in_a_crouch(nets):
    p, _, b = nets; one = history((0, 0, p.FULL)); two = one.copy(); two[:, 7] = p.FULL; assert np.allclose(b(one.reshape(1, 690)), b(two.reshape(1, 690)), atol=1e-4)


def test_arm_mode_file_is_the_same_network_in_the_other_joint_order(nets, tmp_path_factory):
    p, a, b = nets; d = tmp_path_factory.getbasetemp(); src = next(d.glob("p*/a.onnx")); p.arms(str(src), str(src.parent / "c.onnx")); c = p.net(src.parent / "c.onnx"); x = history((.01, 0, .015)); back = np.argsort(p.A)
    y = np.concatenate([x[:, :9], x[:, 9:29][:, back], x[:, 29:49][:, back], x[:, 49:69][:, back], np.ones((10, 6), np.float32)], 1); assert np.allclose(c(y.reshape(1, 750)), b(x.reshape(1, 690))[back], atol=1e-5)


def test_crouch_keeps_soles_flat_and_weight_over_the_feet(monkeypatch):
    pytest.importorskip("mujoco"); pytest.importorskip("scipy"); monkeypatch.syspath_prepend(str(TOOLS)); import posture, poses
    for c in (.25, .5, 1.):
        q = posture.REST + (posture.parts([(0, 0, c)])[0] @ posture.B)[0]; f, R, com = poses.pose(poses.P0, [0, 0, .73], q)
        assert np.abs(R[:, 2, :2]).max() < .06 and abs(com[0] - f[:, 0].mean() - (poses.c0[0] - poses.mid[0])) < .02


@pytest.fixture
def live(tmp_path, monkeypatch):
    clock = [0.]; sent = []; have = ["trained"]; mode = [830]; arm = []; motor = types.SimpleNamespace(q=0., dq=0., tau_est=5.); pad = [0] * 40
    def body(): clock[0] += 1e-4; return types.SimpleNamespace(imu_state=types.SimpleNamespace(quaternion=[1, 0, 0, 0]), motor_state=[motor] * 35, wireless_remote=pad)
    made = lambda **k: types.SimpleNamespace(**k); api = types.SimpleNamespace(Request_=made, RequestHeader_=made, RequestIdentity_=made, RequestLease_=made, RequestPolicy_=made)
    R = types.SimpleNamespace(r=None, state=body, latest=lambda _: body(), fsm=lambda tries=1: mode[0], set_fsm=lambda i: mode.__setitem__(0, {811: 830}.get(i, i)), moving=lambda m: 0., sport=types.SimpleNamespace(w=types.SimpleNamespace(write=sent.append)))
    class ArmSdk:
        def __init__(s): s.msg = types.SimpleNamespace(motor_cmd=[types.SimpleNamespace() for _ in range(35)])
        def write(s): arm.append((s.weight, mode[0], [s.msg.motor_cmd[i].q for i in (15, 16, 17, 18, 22, 23, 24, 25)]))
    for n in ("unitree_dds_wrapper", "unitree_dds_wrapper.robots", "unitree_dds_wrapper.robots.r1"): monkeypatch.setitem(sys.modules, n, types.ModuleType(n))
    monkeypatch.setitem(sys.modules, "unitree_dds_wrapper.robots.r1.r1_pub", types.SimpleNamespace(ArmSdk=ArmSdk)); monkeypatch.setitem(sys.modules, "run_motion", R); monkeypatch.setitem(sys.modules, "lowlib", types.SimpleNamespace(api=api)); monkeypatch.setattr(sys, "argv", ["live_posture.py", "--go"])
    spec = importlib.util.spec_from_file_location("live_posture", TOOLS / "robot/live_posture.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    def sleep(s): clock[0] += s
    monkeypatch.setattr(m, "time", types.SimpleNamespace(time=lambda: clock[0], sleep=sleep)); monkeypatch.setattr(m, "HERE", str(tmp_path) + "/"); monkeypatch.setattr(m, "which", lambda n=0: have[0])
    import json; return types.SimpleNamespace(m=m, have=have, mode=mode, arm=arm, motor=motor, pad=pad, v=lambda: np.array([json.loads(q.parameter)["velocity"] for q in sent]), clock=clock)


@pytest.mark.parametrize("step", ["crouch=1.5 2", "walk=0.05 2", "walk=0.3 lean=0.2 2", "turn=0.5 crouch=0.3 lean=0.2 2", "ease=0.2 crouch=1 2", "turn=0.5 crouch=0.4 2", "walk=0.3 crouch=0.6 2", "lift_left=1 crouch=0.3 2", "lift_left=1 lift_right=1 2", "lift_right=1 ease=0.8 2", "jump=1 2", "bounce=0.5 hz=1 5", "crouch=1 lean=1 ease=0.7 2"])
def test_impossible_steps_are_refused(live, step):
    with pytest.raises(SystemExit): live.m.parse(step)


def test_a_crouch_is_eased_in_and_he_comes_back_up(live):
    live.m.main([live.m.parse("crouch=0.5 1")]); v = live.v()
    assert abs(v[:, 2].max() - .01) < 1e-9 and np.abs(np.diff(v[:, 2])).max() < .02 / 75 + 1e-9 and (v[-1] == 0).all() and np.abs(v).max() <= .02


def test_turning_in_a_crouch_sends_the_crouch_on_the_forward_axis(live):
    live.have[0] = "plain"; live.m.main([live.m.parse("crouch=0.2 turn=0.6 1")]); v = live.v(); t = v[v[:, 2] == .6]; assert abs(t[:, 0].min() + .004) < 1e-9 and t[:, 0].max() <= 0 and (v[-1] == 0).all()


@pytest.mark.parametrize("foot, side", [("lift_right", 1), ("lift_left", -1)])
def test_a_lifted_foot_puts_the_weight_on_the_other(live, foot, side):
    live.m.main([live.m.parse(foot + "=1 1")]); v = live.v(); i = v[:, 2].argmin()
    assert abs(v[i, 2] + .02) < 1e-9 and abs(v[i, 1] - side * .02) < 1e-9 and np.abs(np.diff(v, axis=0)).max() < .02 / 75 + 1e-9 and (v[-1] == 0).all()


@pytest.mark.parametrize("step, have", [("lift_left=1 1", "plain"), ("crouch=0.5 sway=1 1", "plain"), ("crouch=0.8 1", "plain"), ("turn=0.5 crouch=0.2 1", "trained")])
def test_a_step_his_files_do_not_know_is_refused(live, step, have):
    live.have[0] = have
    with pytest.raises(SystemExit) as e: live.m.main([live.m.parse(step)])
    assert "needs the" in str(e.value) and len(live.arm) == 0


def test_he_turns_only_when_he_is_out_of_the_deep_crouch(live):
    live.have[0] = "plain"; live.m.main([live.m.parse("crouch=0.5 lean=1 1"), live.m.parse("crouch=0.2 turn=0.6 1"), live.m.parse("lean=1 1")]); v = live.v(); i = np.flatnonzero(v[:, 2] == .6)
    assert np.allclose(v[i[0] - 1], (0, 0, .004)) and np.allclose(v[i[0]], (-.004, 0, .6)) and 45 < len(i) < 56 and np.allclose(v[i[-1] + 1:i[-1] + 35, 0], 0) and v[i[-1] + 60:, 0].max() > .0199


def test_he_comes_up_when_somebody_takes_the_remote(live, capsys):
    live.pad[2] = 1; live.m.main([live.m.parse("crouch=1 5")]); assert "STOP: somebody uses the remote" in capsys.readouterr().out and live.v()[:, 2].max() < .001 and (live.v()[-1] == 0).all()


def test_the_beat_starts_and_ends_at_zero(live):
    b = live.m.parse("bounce=0.5 swing=0.4 hz=0.7 4")[3]; r = np.array([live.m.beat(t, 4., b) for t in np.arange(0, 4.001, .02)])
    assert np.abs(r[0]).max() == 0 and np.abs(r[-1]).max() < 1e-9 and .45 < r[:, 2].max() <= .5 and .35 < r[:, 1].max() <= .4


def test_arms_move_in_mode_833_and_are_always_given_back(live):
    live.m.main([live.m.parse("crouch=0.5 right_shoulder_pitch=-1.2 1")]); w = np.array([a[0] for a in live.arm]); q = np.array([a[2] for a in live.arm])
    assert {a[1] for a in live.arm} == {833} and w.max() == 1 and np.abs(np.diff(w)).max() < .021 and w[-1] == 0 and live.mode == [830]
    assert abs(q[:, 4].min() + 1.2) < 1e-6 and np.abs(np.diff(q, axis=0)).max() <= 1.5 / 50 + 1e-9 and abs(q[-1, 4]) < 1e-6 and np.abs(q[:, :4]).max() == 0


def test_arms_are_given_back_after_an_error(live, monkeypatch):
    monkeypatch.setattr(live.m, "beat", lambda t, sec, b: 1 / 0 if t is not None and live.clock[0] < 6 else (0., 0., 0.))
    with pytest.raises(ZeroDivisionError): live.m.main([live.m.parse("elbow=0.3 9")])
    assert live.arm[-1][0] == 0 and live.mode == [830]


def test_a_foot_comes_down_before_the_other_goes_up(live):
    live.m.main([live.m.parse("lift_right=1 1"), live.m.parse("lift_left=1 1")]); v = live.v(); a, b = np.flatnonzero((v[:, 1] > .0199))[-1], np.flatnonzero(v[:, 1] < -.0199)[0]; assert (np.abs(v[a:b]).max(1) < 1e-9).sum() >= 30


@pytest.mark.parametrize("ticks, stops", [(3, False), (40, True)])
def test_one_hard_footstep_does_not_stop_him_a_lasting_load_does(live, capsys, ticks, stops):
    state, n = live.m.R.latest, [0]
    def heavy(_): n[0] += 1; live.motor.tau_est = 58. if 100 <= n[0] < 100 + ticks else 5.; return state(_)
    live.m.R.latest = heavy; live.m.main([live.m.parse("crouch=0.5 4")]); assert ("STOP: leg motor" in capsys.readouterr().out) == stops


@pytest.mark.parametrize("step, stops", [("lift_right=1 ease=1.5 3", True), ("sway=1 3", False)])
def test_he_puts_both_feet_down_fast_when_he_tips_on_one_leg_only(live, capsys, step, stops):
    state, n, h = live.m.R.latest, [0], np.radians(13) / 2
    def tips(_): n[0] += 1; b = state(_); b.imu_state.quaternion = [np.cos(h), np.sin(h), 0, 0] if n[0] >= 150 else [1, 0, 0, 0]; return b
    live.m.R.latest = tips; live.m.main([live.m.parse(step)]); v = live.v(); assert ("STOP: lost his balance on one leg" in capsys.readouterr().out) == stops
    if stops: assert len(v) < 220 and np.abs(v[150 + 27:]).max() < 1e-9      # back on both feet half a second later, not 1.5


def test_a_lost_connection_brings_him_up_and_gives_the_arms_back(live, capsys):
    import os, signal
    state = live.m.R.latest
    def dropped(_): live.clock[0] > 3 and not done and (done.append(1), os.kill(os.getpid(), signal.SIGHUP)); return state(_)
    done = []; live.m.R.latest = dropped; live.m.main([live.m.parse("crouch=1 elbow=0.3 15")])
    assert "STOP: asked to stop" in capsys.readouterr().out and live.arm[-1][0] == 0 and live.mode == [830] and (live.v()[-1] == 0).all() and live.clock[0] < 8


@pytest.mark.parametrize("step", ["right_shoulder_roll=1.0 2", "elbow=2.6 2"])
def test_arms_never_past_their_reach(live, step):
    with pytest.raises(SystemExit): live.m.parse(step)


def test_limbs_plans_only_what_the_motors_can_follow(monkeypatch):
    pytest.importorskip("mujoco"); monkeypatch.syspath_prepend(str(TOOLS)); import limbs
    Q, G = limbs.plan(["1.0 shoulder_pitch=0.9", "2.5 elbow=0.3"]); assert Q.shape == (311, 20) and G.shape == (311, 3) and np.abs(np.diff(Q, axis=0)).max() * 50 < 3.6
    with pytest.raises(SystemExit): limbs.plan(["0.1 shoulder_pitch=-2.5"])


def decoded(v):
    """What his file reads from the forward number while a foot is up (posture_rl/common.py): joint -> its last value."""
    out = {}
    for x in v[v[:, 2] < -.0004, 0]: u = -6 * x / .02; out[int(u)] = (u - int(u) - .5) / .4
    return [out[j] for j in range(6)]


def test_each_joint_of_a_lifted_leg_goes_where_it_was_told(live):
    live.have[0] = "free"; live.m.main([live.m.parse("lift_right=1 1"), live.m.parse("lift_right=1 hip=20 out=10 knee=-30 toes=5 1")]); v = live.v(); up = v[:, 2] <= -.02 + 1e-9; best = decoded(v[up][:-50])
    assert np.allclose(np.degrees(np.array(best) * [.7, .35, .5, .9, .45, .25]), [-20, -10, 0, -30, -5, 0], atol=.1)      # right leg: forward is a negative hip, out a negative roll, toes up a negative ankle
    assert (v[:, 0] <= 0).all() and v[:, 0].min() >= -.02 and (v[-1] == 0).all() and np.allclose(decoded(v[v[:, 2] > -.019]), 0, atol=1e-6)      # back in the lifted pose before the foot comes down


def test_the_leg_moves_at_the_speed_asked(live):
    def ticks(speed): n = len(live.v()); live.m.main([live.m.parse("lift_left=1 .1"), live.m.parse("lift_left=1 knee=25.8 speed=%s .1" % speed)]); return len(live.v()) - n
    live.have[0] = "free"; slow, fast = ticks(.5), ticks(2); assert slow - fast == pytest.approx(25 * 1.5, abs=3)      # half the reach: 50 ticks against 12.5; the way back always at 1


@pytest.mark.parametrize("have", ["trained", "plain"])
def test_the_leg_needs_the_file_that_knows_it(live, have):
    live.have[0] = have
    with pytest.raises(SystemExit) as e: live.m.main([live.m.parse("lift_right=1 knee=10 1")])
    assert "needs the free files" in str(e.value) and len(live.v() if live.clock[0] > 1 else []) == 0


def test_without_that_file_a_lifted_foot_is_asked_for_as_before(live):
    live.m.main([live.m.parse("lift_right=1 1")]); assert (live.v()[:, 0] == 0).all()


@pytest.mark.parametrize("step", ["knee=10 1", "lift_right=.5 knee=10 1", "lift_right=1 knee=60 1", "lift_right=1 knee=10 speed=9 1", "lift_right=1 knee=10 elbow=.3 1"])
def test_leg_steps_that_make_no_sense_are_refused(live, step):
    with pytest.raises(SystemExit): live.m.parse(step)


@pytest.mark.parametrize("steps, why", [(["lift_right=1 hip=-25 out=-20 twist=28 1"], "legs come within"), (["lift_left=1 hip=-25 out=-20 twist=28 1"], "legs come within"), (["lift_left=1 edge=-10 1"], "edge goes past"), (["lift_right=1 toes=25 1"], "toes goes past"), (["lift_right=1 knee=-51 hip=-25 1"], "foot is only"),
                                        (["lift_right=1 out=20 1", "lift_right=1 hip=-25 out=-20 twist=28 1", "lift_right=1 1"], "legs come within")])
def test_a_leg_pose_that_hits_something_is_refused_before_he_moves(live, steps, why):
    live.have[0] = "free"
    with pytest.raises(SystemExit) as e: live.m.main([live.m.parse(s) for s in steps])
    assert why in str(e.value)


def test_the_log_holds_leg_and_gyro_at_the_end_of_each_row(live, tmp_path):
    import json; live.have[0] = "free"; live.m.main([live.m.parse("lift_right=1 knee=10 1")]); rows = json.load(open(tmp_path / "last_posture.json"))["log"]
    assert {len(r) for r in rows} == {23 + 6 + 3} and max(r[23 + 3] for r in rows) > .19 and rows[-1][-3:] == [0, 0, 0]
