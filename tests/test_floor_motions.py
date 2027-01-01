"""Floor motions: the run script must refuse a bad start and always put Unitree's files back (no robot, no simulator)."""
import importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools/floor_motions"


def quat(turn, tip=0.0):
    """Lying with the head axis level, turned about it: 0 = on its back, 180 = on its stomach."""
    a, b = math.radians(-90 + tip) / 2, math.radians(turn) / 2
    w1, y1, w2, z2 = math.cos(a), math.sin(a), math.cos(b), math.sin(b)       # pitch, then turn about the body's z
    return [w1 * w2, y1 * z2, y1 * w2, w1 * z2]


class Robot:
    def __init__(self): self.mode, self.turn, self.tau, self.sent = 1, 0.0, 5.0, []

    def state(self, _=None):
        motor = types.SimpleNamespace(q=0.0, dq=0.0, tau_est=self.tau if self.mode == 702 else 0.0)
        return types.SimpleNamespace(imu_state=types.SimpleNamespace(quaternion=quat(self.turn)), motor_state=[motor] * 35)

    def call(self, api, data="", timeout=0, tries=1):
        if api == 7001: return 0, json.dumps({"data": self.mode})
        self.mode = json.loads(data)["data"]; self.sent.append(self.mode); return 0, ""


@pytest.fixture
def rig(tmp_path, monkeypatch): return build(tmp_path, monkeypatch, "roll_left", "--go")


def build(tmp_path, monkeypatch, *argv):
    robot = Robot()
    monkeypatch.setitem(sys.modules, "lowlib", types.SimpleNamespace(reader=lambda *a: None, latest=robot.state, LowState=None, Api=lambda _: robot))
    monkeypatch.setattr(sys, "argv", ["run_motion.py", *argv])
    spec = importlib.util.spec_from_file_location("run_motion", TOOLS / "robot/run_motion.py")
    rm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm)
    pairs = lambda kind: [(str(tmp_path / f"slot.{e}"), str(tmp_path / f"{kind}.{e}")) for e in ("csv", "onnx")]
    for e in ("csv", "onnx"):
        for f, text in (("slot", "unitree"), ("orig", "unitree"), ("new", "ours")): (tmp_path / f"{f}.{e}").write_text(text + e)
    for e in ("csv", "onnx"): (tmp_path / f"up.{e}").write_text("unitree's get-up"); (tmp_path / f"up_orig.{e}").write_text("unitree's get-up")
    rm.ORIG, rm.H, rm.files = pairs("orig"), str(tmp_path) + "/", lambda name: pairs("new"); rm.UP = [(str(tmp_path / f"up.{e}"), str(tmp_path / f"up_orig.{e}")) for e in ("csv", "onnx")]; rm.use(rm.names[0])
    seen = []
    def restart(): seen.append((tmp_path / "slot.csv").read_text()); robot.mode = 0
    rm.restart = restart
    clock = [0.0]                                                          # no real waiting
    def tick(s=0.003): clock[0] += s
    monkeypatch.setattr(rm, "time", types.SimpleNamespace(time=lambda: (tick(1e-3), clock[0])[1], sleep=tick, strftime=lambda *_: ""))
    return types.SimpleNamespace(rm=rm, robot=robot, seen=seen, slot=lambda: [(tmp_path / f"slot.{e}").read_text() for e in ("csv", "onnx")], last=tmp_path / f"last_{argv[0]}.json")


def test_plays_ours_then_restores(rig):
    rig.rm.main()
    assert rig.seen == ["ourscsv", "unitreecsv"] and rig.slot() == ["unitreecsv", "unitreeonnx"]
    assert rig.robot.sent == [4, 702, 1] and json.loads(rig.last.read_text())["stopped"] is None


def test_too_much_force_goes_to_damping(rig):
    rig.robot.tau = 80; rig.rm.main()
    assert "motor force" in json.loads(rig.last.read_text())["stopped"]
    assert rig.robot.sent[:3] == [4, 702, 1] and rig.slot() == ["unitreecsv", "unitreeonnx"]


@pytest.mark.parametrize("broken", ["motion", "restart"])
def test_restores_when_a_step_fails(rig, broken):
    def fail(): raise RuntimeError("lost contact")
    setattr(rig.rm, broken, fail); rig.rm.main()
    assert rig.slot() == ["unitreecsv", "unitreeonnx"] and rig.robot.sent[-1] == 1


@pytest.mark.parametrize("turn", [90, 180, -90])
def test_refuses_when_not_on_its_back(rig, turn):
    rig.robot.turn = turn
    with pytest.raises(SystemExit, match="NOT READY"): rig.rm.main()
    assert rig.robot.sent == [] and rig.seen == []


@pytest.mark.parametrize("turn, plays", [(180, True), (-172, True), (0, False), (90, False), (120, False)])
def test_to_back_starts_only_on_its_stomach(tmp_path, monkeypatch, turn, plays):
    rig = build(tmp_path, monkeypatch, "to_back", "--go"); rig.robot.turn = turn
    if plays:
        rig.rm.main(); assert rig.robot.sent == [4, 702, 1] and rig.seen == ["ourscsv", "unitreecsv"]
    else:
        with pytest.raises(SystemExit, match="NOT READY"): rig.rm.main()
        assert rig.robot.sent == [] and rig.seen == []
    assert rig.slot() == ["unitreecsv", "unitreeonnx"]


def test_leaning_on_an_arm_is_fine_only_if_stance_lays_it_flat(tmp_path, monkeypatch):
    rig = build(tmp_path, monkeypatch, "to_back", "--go"); rig.robot.turn = 140; rig.rm.main()
    assert 702 not in rig.robot.sent and rig.robot.sent[-1] == 1 and rig.slot() == ["unitreecsv", "unitreeonnx"]
    rig = build(tmp_path, monkeypatch, "to_back", "--go"); rig.robot.turn, send = 140, rig.robot.call
    def call(api, data="", timeout=0, tries=1):
        if "4" in str(data): rig.robot.turn = 178                           # stance presses the arms down
        return send(api, data, timeout, tries)
    rig.robot.call = call; rig.rm.main(); assert rig.robot.sent == [4, 702, 1]


def test_two_motions_in_a_row_and_one_way_back(tmp_path, monkeypatch):
    rig = build(tmp_path, monkeypatch, "spin_left", "spin_left", "--go"); rig.rm.main()
    assert rig.robot.sent == [4, 702, 1, 4, 702, 1] and rig.seen == ["ourscsv", "ourscsv", "unitreecsv"] and rig.slot() == ["unitreecsv", "unitreeonnx"]


def test_the_rest_is_off_when_one_was_stopped(tmp_path, monkeypatch):
    rig = build(tmp_path, monkeypatch, "spin_left", "spin_left", "--go"); rig.robot.tau = 80; rig.rm.main()
    assert rig.robot.sent.count(702) == 1 and rig.slot() == ["unitreecsv", "unitreeonnx"]


def test_refuses_while_another_motion_is_in_the_get_up_slot(tmp_path, monkeypatch):
    rig = build(tmp_path, monkeypatch, "roll_left", "--go"); (tmp_path / "up.csv").write_text("getting off the chair")
    with pytest.raises(SystemExit, match="NOT READY"): rig.rm.main()
    assert rig.robot.sent == [] and rig.seen == []


# The chair: two of our files in two slots, one after the other. A mix-up would lie it down where there is no floor, so every step looks first.

def chair(tmp_path, monkeypatch, robot, *argv):
    rig = build(tmp_path, monkeypatch, "legs_lying"); rm, d = rig.rm, tmp_path
    if not (d / "new").exists():
        (d / "new").mkdir(); [(d / f"new/chair_{n}.{e}").write_text(n) for n in ("sit", "rise") for e in ("csv", "onnx")]
        (d / "kept").mkdir(); [(d / "kept" / f"{f}.{e}").write_text((d / f"{f}.{e}").read_text()) for f in ("slot", "up") for e in ("csv", "onnx")]
    for f in ("slot", "up"):                                                # build() made fresh ones: put back what the last step left
        for e in ("csv", "onnx"): (d / f"{f}.{e}").write_text((d / "kept" / f"{f}.{e}").read_text())
    monkeypatch.setitem(sys.modules, "lowlib", types.SimpleNamespace(reader=lambda *a: None, latest=robot.state, LowState=None, Api=lambda _: robot))
    rm.reader, rm.state = None, robot.state; rm.set_fsm = lambda n, timeout=0: (robot.sent.append(n), setattr(robot, "mode", n), (0, ""))[2]; rm.fsm = lambda tries=1: robot.mode
    def restart(): robot.mode = 0; robot.restarts = getattr(robot, "restarts", 0) + 1
    rm.restart = restart; monkeypatch.setitem(sys.modules, "run_motion", rm); monkeypatch.setattr(sys, "argv", ["chair_motion.py", *argv])
    monkeypatch.setitem(sys.modules, "time", rm.time); spec = importlib.util.spec_from_file_location("chair_motion", TOOLS / "robot/chair_motion.py"); m = importlib.util.module_from_spec(spec); refused = False
    try: spec.loader.exec_module(m)
    except SystemExit as e: refused = "NOT READY" in str(e)
    [(d / "kept" / f"{f}.{e}").write_text((d / f"{f}.{e}").read_text()) for f in ("slot", "up") for e in ("csv", "onnx")]
    return refused, (d / "slot.csv").read_text(), (d / "up.csv").read_text()


def test_the_chair_goes_in_order(tmp_path, monkeypatch):
    r = Robot(); go = lambda *a: chair(tmp_path, monkeypatch, r, *a); own = ("unitreecsv", "unitree's get-up")
    assert go("sit", "--go") == (True, *own) and go("rise", "--go") == (True, *own) and r.sent == []      # nothing loaded, lying down
    assert go("load", "--yes") == (False, "sit", own[1]) and r.restarts == 1
    assert go("ready", "--yes")[0] and r.restarts == 1                      # lying, not sitting: getting off stays out
    assert go("rise", "--go")[0] and r.sent == []
    assert go("restore", "--yes") == (False, *own) and r.restarts == 2


@pytest.mark.parametrize("step", ["load", "ready", "restore"])
def test_the_chair_never_swaps_files_while_it_stands(tmp_path, monkeypatch, step):
    r = Robot(); r.mode = 830; refused, *slots = chair(tmp_path, monkeypatch, r, step, "--yes")      # a restart lets go of every motor
    assert refused and slots == ["unitreecsv", "unitree's get-up"] and not hasattr(r, "restarts") and r.sent == []


def test_soft_liedown_goes_in_and_out_without_moving(tmp_path, monkeypatch):
    rig = build(tmp_path, monkeypatch, "soft_liedown", "--install"); rig.rm.main()
    assert rig.slot()[0] == "ourscsv" and rig.robot.sent == []             # the person starts it with the remote, never the script
    monkeypatch.setattr(sys, "argv", ["run_motion.py", "soft_liedown", "--restore"]); rig.rm.main()
    assert rig.slot() == ["unitreecsv", "unitreeonnx"] and rig.robot.sent == []


@pytest.mark.parametrize("mode, turn", [(4, 0), (830, 0), (0, 180)])
def test_soft_liedown_refuses_unless_lying_limp(tmp_path, monkeypatch, mode, turn):
    rig = build(tmp_path, monkeypatch, "soft_liedown", "--install"); rig.robot.mode, rig.robot.turn = mode, turn
    with pytest.raises(SystemExit, match="NOT READY"): rig.rm.main()        # restarting lets go of the motors: never while it stands
    assert rig.slot() == ["unitreecsv", "unitreeonnx"] and rig.seen == []


def test_soft_liedown_goes_back_when_the_restart_fails(tmp_path, monkeypatch):
    rig = build(tmp_path, monkeypatch, "soft_liedown", "--install"); calls = []
    def flaky():
        calls.append(1)
        if len(calls) == 1: raise RuntimeError("lost contact")
    rig.rm.restart = flaky; rig.rm.main()
    assert rig.slot() == ["unitreecsv", "unitreeonnx"] and len(calls) == 2


def test_look_only_changes_nothing(rig):
    rig.rm.go = False
    with pytest.raises(SystemExit, match="nothing was moved"): rig.rm.main()
    assert rig.robot.sent == [] and rig.seen == []


@pytest.mark.parametrize("turn", [0, 45, 90, 170, -90])
def test_lying_reads_the_turn(rig, turn):
    rig.robot.turn = turn; got, tip = rig.rm.lying(rig.robot.state())
    assert got == pytest.approx(turn, abs=0.01) and tip == pytest.approx(0, abs=0.01)


def test_tilt_is_the_robots_own_number(monkeypatch):
    """The robot's log of 2026-12-31: this IMU reading against "flat on its back" was a tilt error of 1.02046 rad."""
    monkeypatch.syspath_prepend(str(TOOLS)); import slot
    flat = slot.gravity(slot.lean(slot.BACK))
    assert np.allclose(flat, slot.BACK)
    assert slot.tilt(flat, slot.gravity([0.374096, 0.570545, -0.310505, -0.661905])) == pytest.approx(1.02046, abs=1e-5)
    g = np.stack([[-math.cos(a), math.sin(a), 0.05] for a in np.linspace(0, 3.2, 311)]); g /= np.linalg.norm(g, axis=1, keepdims=True)
    assert slot.tilt(slot.gravity(slot.lean(g)), g).max() < 1e-6            # a whole roll survives the trip through the file


def test_slot_mirror_and_legs(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import slot, legs
    Q = legs.poses(); knee = Q[:, [slot.J.index("left_knee"), slot.J.index("right_knee")]]
    assert Q.shape == (311, 20) and np.isfinite(Q).all()
    assert np.allclose(slot.mirror(slot.mirror(Q)), Q)
    assert not ((knee > 1.0).all(axis=1)).any()                            # never both legs up at once
    keys = json.loads((TOOLS / "roll_keys.json").read_text())
    assert keys["joints"] == slot.J and np.shape(keys["keys"]) == (7, 20)


def test_trained_keys_fit_the_slot(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS)); import slot
    back = json.loads((TOOLS / "to_back_keys.json").read_text()); K = np.array(back["keys"])
    assert back["joints"] == slot.J and K.shape == (7, 20) and np.isfinite(K).all() and np.abs(K).max() < 3.1
    lie = np.array(json.loads((TOOLS / "soft_liedown_keys.json").read_text())["keys"])
    assert lie.shape == (77,) and np.isfinite(lie).all() and np.abs(lie[:70]).max() < 1.6      # changes to Unitree's own file, never the file itself
