"""Each link of the loop, measured, with the simulator's Python (no pytest in that venv):

    sim/household/.venv/bin/python avp/training/check_loop.py [--takes]

The made-up person really is an inverse of Mapper; a recording reads back, validates and re-scores from the file alone; a damaged one is refused; what a policy sends arrives where a person's does; state from a
recording equals state from the live simulation; a do-nothing attempt passes nothing. --takes also runs the owner's real takes through the recorder.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import scene as Sc  # noqa: E402  (first: it finds the rest of the repo)
import evaluate as E  # noqa: E402
import observe as O  # noqa: E402
import person as P  # noqa: E402
import play as PL  # noqa: E402
import recording as R  # noqa: E402
import retarget as RT  # noqa: E402
import scripted as B  # noqa: E402
import tasks as T  # noqa: E402

BY_ID = T.synthetic_by_id()


def test_person_inverts_mapper():
    """Wrist, orientation, grip and elbow come back from Mapper as they were asked for, at the head's pose."""
    mir = Sc.TaskMirror(BY_ID["rubbish_to_bin"], 0)
    person = P.FakePerson(mir)
    rng = np.random.default_rng(1)
    worst = {"wrist": 0.0, "rot": 0.0, "closed": 0.0, "elbow": 0.0}
    for i in range(200):
        person.neck[:2] += rng.normal(0, 0.003, 2)
        person.heading += rng.normal(0, 0.003)
        head = person.head()
        center, Rbody = person.body_frame(head)
        w = {"left": np.array([0.3, 0.2, 1.0]) + rng.normal(0, 0.05, 3), "right": np.array([0.3, -0.2, 1.0]) + rng.normal(0, 0.05, 3)}
        Rs = {s: P.tilt_down(P.PALM_DOWN[s], rng.uniform(0, 1)) for s in Sc.SIDES}
        closed = {s: rng.uniform(0, 1) for s in Sc.SIDES}
        elbow = {s: w[s] + np.array([-0.1, 0.0, -0.15]) for s in Sc.SIDES}
        hands = {s: (person.hand(s, w[s], Rs[s], closed[s], center, Rbody, elbow[s]), True) for s in Sc.SIDES}
        tg = mir.map.update(head, hands, 0.02)
        for s in Sc.SIDES:
            worst["wrist"] = max(worst["wrist"], float(np.linalg.norm(tg.wrist[s] - w[s])))
            worst["rot"] = max(worst["rot"], float(np.abs(tg.wrist_R[s] - Rs[s]).max()))
            # a relaxed hand's gap is its own: closed under what that reads as isn't asked for
            base_closed = RT.pinch_closed(np.array([*P.LOCAL[s] @ Rs[s].T, *np.zeros((2, 3))]))
            worst["closed"] = max(worst["closed"], abs(tg.closed[s] - max(closed[s], base_closed)))
            want = (elbow[s] - w[s]) / np.linalg.norm(elbow[s] - w[s])
            got = (tg.elbow[s] - tg.wrist[s]) / np.linalg.norm(tg.elbow[s] - tg.wrist[s])
            worst["elbow"] = max(worst["elbow"], float(np.linalg.norm(want - got)))
    print("person -> Mapper, worst of 200 poses:", {k: round(v, 5) for k, v in worst.items()})
    assert worst["wrist"] < 1e-3 and worst["rot"] < 2e-2 and worst["closed"] < 1e-3 and worst["elbow"] < 1e-3, worst


def test_recording_round_trip():
    tmp = Path(tempfile.mkdtemp(prefix="r1ai-rec-"))
    try:
        for seed in range(6):
            res = PL.Attempt(BY_ID["rubbish_to_bin"], seed, PL.scripted_driver(), "scripted", tmp).run()
            if res["success"]:
                break
        assert res["success"], "no scripted pass in 6 seeds: nothing to round-trip"
        f = Path(res["folder"])
        assert R.validate(f) == [], R.validate(f)
        rec = R.Recording(f)
        got = R.rescore_last(rec)
        assert got["pass"] and got["counted"] == res["counted"], (got, res)
        assert rec.meta["person"] == "scripted" and rec.tracks().source == "synthetic"
        print(f"recording: {len(rec.frames)} rows, re-scored from the file: {got}")
        # the state read back equals the state live, to the file's float32 precision
        task = BY_ID["rubbish_to_bin"]
        mir = Sc.TaskMirror(task, 123)
        obs = O.Observer(mir.m, task, mir.home)
        pl = B.Player(mir, 123)
        live = []
        rc = R.Recorder(mir, tmp / "again", "scripted")
        for i in range(250):
            h, hs = pl.next_input()
            mir.step(h, hs)
            rc.tick(h, hs)
            if i % O.EVERY == 0:
                live.append(obs.state(mir.d, mir.hands.holding, mir.t, mir.last_targets.closed))
        folder = rc.close({"success": False, "check_at_end": False})
        S, A = O.from_recording(R.Recording(folder))
        diff = float(np.abs(np.stack(live) - S).max())
        print(f"state, live against read back: worst {diff:.6f}")
        # not zero: live, MuJoCo's positions are from before its last 4 ms step; read back, they're computed from the qpos after it
        assert S.shape == (len(live), obs.dim) and A.shape[1] == O.ACTION_DIM and diff < 1e-2, diff
        # damage is refused
        bad = tmp / "bad"
        shutil.copytree(f, bad)
        with open(bad / "frames.bin", "ab") as x:
            x.write(b"\0" * 7)
        assert R.validate(bad), "a torn frames.bin passed"
        shutil.rmtree(bad)
        shutil.copytree(f, bad)
        meta = json.loads((bad / "meta.json").read_text())
        meta["seconds"] += 5
        (bad / "meta.json").write_text(json.dumps(meta))
        assert R.validate(bad), "a wrong duration passed"
        shutil.rmtree(bad)
        shutil.copytree(f, bad)
        meta = json.loads((bad / "meta.json").read_text())
        meta["result"]["check_at_end"] = not meta["result"]["check_at_end"]
        (bad / "meta.json").write_text(json.dumps(meta))
        assert R.validate(bad), "a false score passed"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_policy_enters_where_a_person_does():
    """Action to PolicyInput to Mapper's output: what it asked for, and the arm follows it through the same IK."""
    task = BY_ID["rubbish_to_bin"]
    mir = Sc.TaskMirror(task, 0)
    pi = Sc.PolicyInput(mir)
    g = mir.map.g
    w = {s: Sc.rest_wrist(s, g) for s in Sc.SIDES}
    w["left"] = (np.array([0.15, 0.2, 1.15]), P.tilt_down(P.PALM_DOWN["left"], 0.1))     # clear of the counter
    a = O.action_from_targets(w, {"left": 1.0, "right": 0.0}, 0.05, [0.0, 0.0, 0.0])
    wrists, closed, crouch, cmd = O.targets_from_action(a)
    for _ in range(150):
        pi.set(wrists, closed, crouch, cmd)
        mir.step(pi.HEAD, pi.NO_HANDS)
    tg = mir.last_targets
    actual = mir.to_robot_frame(mir.d.xpos[mir.m.body("left_wrist_yaw_link").id])
    print("policy path: target", np.round(tg.wrist["left"], 3), "wrist", np.round(actual, 3), "height cmd", round(mir.r.g_height, 3), "holding", mir.hands.holding["left"])
    assert float(np.linalg.norm(tg.wrist["left"] - w["left"][0])) < 1e-6
    assert float(np.linalg.norm(actual - tg.wrist["left"])) < 0.05
    assert abs(mir.r.g_height - (0.74 - 0.05)) < 0.01
    assert mir.hands.holding["left"] is not None and not mir.fell()


def test_do_nothing_passes_nothing():
    for tid, task in BY_ID.items():
        res = PL.Attempt(task, 0, lambda m, s: B.NoOne(m, s), "noone", grace=8.0).run()
        print(f"nobody at {tid}: {res['counted']}/{res['total']}, fell {res['fell']}")
        assert not res["success"], (tid, res)


def test_world_package_reader():
    """A recording as the app will write it, against a world package's own compiled physics: read, validated, re-scored. No headset: a made-up one, at rest."""
    import mujoco
    pkg = R.WORLDS / "apartment"
    if not (pkg / "physics/g1.mjb").exists():
        print("no apartment package here: skipped")
        return
    world = json.loads((pkg / "world.json").read_text())
    h = json.loads((pkg / "physics/g1.json").read_text())["hash"]
    m = mujoco.MjModel.from_binary_path(str(pkg / "physics/g1.mjb"))
    task = world["tasks"][0]
    tmp = Path(tempfile.mkdtemp(prefix="r1ai-app-"))
    try:
        f = R.fake_app_recording(tmp / "x", "apartment", task, m, h)
        assert R.validate(f) == [], R.validate(f)
        print("a world package's recording validates against its physics: ok,", task["id"], R.rescore_last(R.Recording(f)))
        meta = json.loads((f / "meta.json").read_text())
        meta["model_hash"] = "0" * 16
        (f / "meta.json").write_text(json.dumps(meta))
        try:
            R.validate(f)
            raise AssertionError("another model's recording passed")
        except ValueError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_real_takes():
    import wire
    tmp = Path(tempfile.mkdtemp(prefix="r1ai-takes-"))
    try:
        takes = sorted((Path.home() / ".cache/r1ai/avp_real/device").glob("*/tracks.avp"))
        for t in takes:
            tr = wire.load(t)
            res = PL.Attempt(BY_ID["wipe_counter"], 0, lambda m, s: PL.TakeDriver(m, tr), "owner-take", tmp, grace=0.0).run()
            f = Path(res["folder"])
            problems = R.validate(f)
            back = R.Recording(f).tracks()
            print(f"{t.parent.name}: {res['seconds']} s, source {back.source}, fell {res['fell']}, tilt {res['max_tilt_deg']}, problems {problems}")
            assert problems == [] and back.source == tr.source
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_person_inverts_mapper()
    test_recording_round_trip()
    test_policy_enters_where_a_person_does()
    test_do_nothing_passes_nothing()
    test_world_package_reader()
    if "--takes" in sys.argv:
        test_real_takes()
    print("loop checks ok")


if __name__ == "__main__":
    main()
    E  # noqa: B018 - evaluate must import
