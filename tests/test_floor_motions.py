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
def rig(tmp_path, monkeypatch):
    robot = Robot()
    monkeypatch.setitem(sys.modules, "lowlib", types.SimpleNamespace(reader=lambda *a: None, latest=robot.state, LowState=None, Api=lambda _: robot))
    monkeypatch.setattr(sys, "argv", ["run_motion.py", "roll_left", "--go"])
    spec = importlib.util.spec_from_file_location("run_motion", TOOLS / "robot/run_motion.py")
    rm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm)
    pairs = lambda kind: [(str(tmp_path / f"slot.{e}"), str(tmp_path / f"{kind}.{e}")) for e in ("csv", "onnx")]
    for e in ("csv", "onnx"):
        for f, text in (("slot", "unitree"), ("orig", "unitree"), ("new", "ours")): (tmp_path / f"{f}.{e}").write_text(text + e)
    rm.ORIG, rm.NEW, rm.H = pairs("orig"), pairs("new"), str(tmp_path) + "/"
    seen = []
    def restart(): seen.append((tmp_path / "slot.csv").read_text()); robot.mode = 0
    rm.restart = restart
    clock = [0.0]                                                          # no real waiting
    def tick(s=0.003): clock[0] += s
    monkeypatch.setattr(rm, "time", types.SimpleNamespace(time=lambda: (tick(1e-3), clock[0])[1], sleep=tick, strftime=lambda *_: ""))
    return types.SimpleNamespace(rm=rm, robot=robot, seen=seen, slot=lambda: [(tmp_path / f"slot.{e}").read_text() for e in ("csv", "onnx")], last=tmp_path / "last_roll_left.json")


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
