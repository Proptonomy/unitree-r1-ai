"""The parts of tools/carry that don't need Unitree's network."""
import sys
from pathlib import Path
import numpy as np, pytest

mujoco = pytest.importorskip("mujoco")
T = Path(__file__).resolve().parents[1] / "tools"
sys.path[:0] = [str(T / "carry"), str(T / "floor_motions")]
import carry, fetch  # noqa: E402

LEGS = [f"{s}_{n}_joint" for s in ("left", "right") for n in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
ARMS = [f"{s}_{n}_joint" for s in ("left", "right") for n in carry.JOINTS]
CFG = {"r1": dict(joint_names=LEGS + ARMS, action_joint_idx=list(range(12)), obs_joint_idx=list(range(20)), kp=[50] * 12 + [40] * 8, kd=[4] * 12 + [3] * 8,
                  default_dof_pos=[-.23, .03, -.11, .22, -.02, -.04, -.23, -.03, .11, .22, -.02, .04, .25, .2, 0, .8, .25, -.2, 0, .8])}


def still_net(x): return np.zeros(12, np.float32)


@pytest.fixture
def robot(): return fetch.Fetcher(still_net, CFG, seed=0, blind=0.0)


def test_input_is_what_the_network_expects(robot):
    assert robot.frame().shape == (61,) and len(robot.hist) == 10


def test_reach_puts_the_peg_on_the_target(robot):
    for x, y, z in ((.27, -.15, .33), (.40, -.15, .33), (.40, -.28, .30), (.35, 0, .33)): assert robot.reach(np.array([x, y, z]), .15)[1] < .01


def test_reach_says_so_when_it_is_too_far(robot):
    assert robot.reach(np.array([.75, -.15, .33]), .15)[1] > .1


def test_camera_runs_by_itself_and_is_late(robot):
    for _ in range(40): robot.step()
    assert [t for t, _ in robot.seen] == [10, 20, 30, 40]
    robot.seen[-1] = (40, np.full(3, 9.0))                  # a brand new picture is not used yet
    assert abs(robot.look()).max() < 3


def test_a_network_that_ignores_the_stick_gets_no_command():
    r = fetch.Fetcher(still_net, {"r1": {**CFG["r1"], "zero_cmd": True}}, blind=0.0)
    for _ in range(20): r.step(.5, 0, .5)
    assert not r.cmd.any()


def test_the_can_stands_still_on_the_shelf_and_is_not_held(robot):
    z = robot.d.xpos[robot.can][2]
    for _ in range(25): robot.step()
    assert abs(robot.d.xpos[robot.can][2] - z) < .005 and not robot.held() and not robot.through()


def test_carrying_changes_nothing_in_the_floor_motion_model():
    from model import build
    a, b = build(), build(extra=lambda s: None)
    assert a.nbody == b.nbody and np.array_equal(a.body_mass, b.body_mass)
