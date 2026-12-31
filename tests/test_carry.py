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


# --- the arm moves for the real robot -------------------------------------------------------------------------------------------------
import importlib.util, math  # noqa: E402
_s = importlib.util.spec_from_file_location("arm_moves", T / "carry/robot/arm_moves.py"); arm_moves = importlib.util.module_from_spec(_s); _s.loader.exec_module(arm_moves)
UP = (0.0, 0.0, -1.0)


def pose(right=arm_moves.DOWN):
    q = {f"{s}_{n}": v for s, m in (("left", -1), ("right", 1)) for n, v in zip(arm_moves.JOINTS, (right[0], m * right[1], right[2], right[3]))}
    return {**q, "left_wrist_roll": 0.0, "right_wrist_roll": 0.0}


def play(move, sensed=lambda t, cmd: (cmd, UP, 0.0), dt=.01):
    log = []; arm = arm_moves.Arm(move, pose(), UP, lambda q, w: log.append((q, w)), lambda s: None); t = 0
    while arm.step(dt, *sensed(t, dict(arm.cmd))): t += dt; assert t < 90
    return arm, log


@pytest.mark.parametrize("move", arm_moves.MOVES)
def test_arm_moves_stay_slow_inside_the_limits_and_off_the_body(move):
    from r1ai.joints import NEUTRAL_POSE, SOFT_LIMITS
    from r1ai.kinematics import clearance
    arm, log = play(move); assert arm.why == "done" and log[0][1] <= .011 and log[-1][1] == 0
    for (a, _), (b, _) in zip(log, log[1:]): assert max(abs(a[n] - b[n]) for n in a) <= arm_moves.SPEED * .01 + 1e-9
    for q, _ in log[::10]:
        assert all(SOFT_LIMITS[n][0] <= v <= SOFT_LIMITS[n][1] for n, v in q.items()) and clearance({**NEUTRAL_POSE, **q})[0] > .03
        assert all(q[n] == pose()[n] for n in q if n.startswith("left_"))        # the left arm is left alone
    assert all(q == pose() for q, w in log if w < 1 and q != log[-1][0])          # nothing moves until it has taken over fully


@pytest.mark.parametrize("bad, why", [(lambda q: (q, UP, .2), "fresh"), (lambda q: (None, UP, 9.0), "fresh"), (lambda q: (q, (math.sin(.3), 0, -math.cos(.3)), 0.0), "leans"),
                                      (lambda q: ({**q, "right_elbow": q["right_elbow"] + .7}, UP, 0.0), "follow"), (lambda q: ({**q, "right_elbow": math.nan}, UP, 0.0), "number")])
def test_arm_is_handed_back_when_something_is_wrong(bad, why):
    arm, log = play("pick_up", lambda t, q: bad(q) if t > 5 else (q, UP, 0.0))
    assert why in arm.why and log[-1][1] == 0 and len(log) < 5 * 100 + 110        # gone within about a second
    at = log[505][0]; assert all(q == at for q, _ in log[505:])                   # and the arm doesn't move on while letting go


def test_an_error_on_the_way_still_hands_the_arm_back():
    clock = [0.0]; log = []; arm = arm_moves.Arm("offer", pose(), UP, lambda q, w: log.append(w), lambda s: None)
    def look():
        if clock[0] > 3: raise RuntimeError("reader gone")
        return {"q": dict(arm.cmd), "g": UP, "t": clock[0]}
    arm_moves.run(arm, look, now=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + .01))
    assert "reader gone" in arm.why and max(log) == 1 and log[-1] == 0 and clock[0] < 4.2


def test_a_closed_log_does_not_stop_the_move(monkeypatch):
    class Gone:
        def write(self, *_): raise BrokenPipeError
        def flush(self): raise BrokenPipeError
    monkeypatch.setattr(sys, "stdout", Gone()); arm_moves.tell("hello")
