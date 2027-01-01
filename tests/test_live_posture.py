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
    p, a, b = nets; x = history((0, 0, 0)); y = x.copy(); y[:, 6:9] = (0, 0, p.FULL); off = p.B[2]; y[:, 9:29] += off; y[:, 49:69] += off / .25
    assert np.allclose(b(y.reshape(1, 690)), a(x.reshape(1, 690)) + off / .25, atol=1e-4)


def test_together_never_more_than_one_full_posture(nets):
    p, _, b = nets; one = history((p.FULL / 2, 0, p.FULL / 2)); two = one.copy(); two[:, 6:9] = (p.FULL, 0, p.FULL); assert np.allclose(b(one.reshape(1, 690)), b(two.reshape(1, 690)), atol=1e-4)


@pytest.fixture
def live(tmp_path, monkeypatch):
    clock = [0.]; sent = []; motor = types.SimpleNamespace(q=0., dq=0., tau_est=5.); pad = [0] * 40
    def body(): clock[0] += 1e-4; return types.SimpleNamespace(imu_state=types.SimpleNamespace(quaternion=[1, 0, 0, 0]), motor_state=[motor] * 35, wireless_remote=pad)
    made = lambda **k: types.SimpleNamespace(**k); api = types.SimpleNamespace(Request_=made, RequestHeader_=made, RequestIdentity_=made, RequestLease_=made, RequestPolicy_=made)
    R = types.SimpleNamespace(r=None, state=body, latest=lambda _: body(), fsm=lambda tries=1: 830, moving=lambda m: 0., sport=types.SimpleNamespace(w=types.SimpleNamespace(write=sent.append)))
    monkeypatch.setitem(sys.modules, "run_motion", R); monkeypatch.setitem(sys.modules, "lowlib", types.SimpleNamespace(api=api)); monkeypatch.setattr(sys, "argv", ["live_posture.py", "--go"])
    spec = importlib.util.spec_from_file_location("live_posture", TOOLS / "robot/live_posture.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    def sleep(s): clock[0] += s
    monkeypatch.setattr(m, "time", types.SimpleNamespace(time=lambda: clock[0], sleep=sleep)); monkeypatch.setattr(m, "HERE", str(tmp_path) + "/"); monkeypatch.setattr(m, "which", lambda: "ours")
    import json; return types.SimpleNamespace(m=m, motor=motor, pad=pad, v=lambda: np.array([json.loads(q.parameter)["velocity"] for q in sent]), clock=clock)


@pytest.mark.parametrize("step", ["crouch=1.5 2", "walk=0.05 2", "walk=0.3 lean=0.2 2", "turn=0.5 bounce=0.3 2", "jump=1 2"])
def test_impossible_steps_are_refused(live, step):
    with pytest.raises(SystemExit): live.m.parse(step)


def test_a_crouch_is_eased_in_and_he_comes_back_up(live):
    live.m.main([live.m.parse("crouch=0.5 1")]); v = live.v()
    assert abs(v[:, 2].max() - .01) < 1e-9 and np.abs(np.diff(v[:, 2])).max() < .02 / 75 + 1e-9 and (v[-1] == 0).all() and np.abs(v).max() <= .02


def test_he_comes_up_when_somebody_takes_the_remote(live, capsys):
    live.pad[2] = 1; live.m.main([live.m.parse("crouch=1 5")]); assert "STOP: somebody uses the remote" in capsys.readouterr().out and live.v()[:, 2].max() < .001 and (live.v()[-1] == 0).all()


def test_the_beat_starts_and_ends_at_zero(live):
    b = live.m.parse("bounce=0.5 swing=0.4 hz=1 4")[3]; r = np.array([live.m.beat(t, 4., b) for t in np.arange(0, 4.001, .02)])
    assert np.abs(r[0]).max() == 0 and np.abs(r[-1]).max() < 1e-9 and .45 < r[:, 2].max() <= .5 and .35 < r[:, 1].max() <= .4


def test_limbs_plans_only_what_the_motors_can_follow(monkeypatch):
    pytest.importorskip("mujoco"); monkeypatch.syspath_prepend(str(TOOLS)); import limbs
    Q, G = limbs.plan(["1.0 shoulder_pitch=0.9", "2.5 elbow=0.3"]); assert Q.shape == (311, 20) and G.shape == (311, 3) and np.abs(np.diff(Q, axis=0)).max() * 50 < 3.6
    with pytest.raises(SystemExit): limbs.plan(["0.1 shoulder_pitch=-2.5"])
