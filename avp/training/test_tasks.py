"""The task checks on hand-built states, no simulator:

    sim/household/.venv/bin/python -m pytest avp/training/test_tasks.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tasks as T  # noqa: E402


@pytest.mark.parametrize("case", T.fixture_cases(), ids=lambda c: c["name"])
def test_fixture(case):
    got = T.check(case["success"], T.DictState(case["bodies"]))
    assert got["pass"] == case["pass"]
    assert got["counted"] == case["counted"]
    assert got["needed"] == case["needed"]
    assert got["total"] == case["total"]


def test_committed_fixtures_match_code():
    """The file native-sim ports from is what this code answers."""
    doc = json.loads((T.HERE / "fixtures/checks.json").read_text())
    assert doc["cases"] == json.loads(json.dumps(T.fixture_cases()))
    assert doc["rest_speed"] == T.REST_SPEED and doc["success_hold_s"] == T.SUCCESS_HOLD_S


def test_library_is_valid_and_reachable_in_form():
    tasks = T.synthetic_tasks()
    assert {t["id"] for t in tasks} == {"wipe_counter", "sweep_crumbs", "strip_sheet", "laundry_to_basket", "pillow_on_bed", "rubbish_to_bin", "tidy_to_shelf"}
    for t in tasks:
        T.validate_task(t)
        names = {p["name"] for p in t["props"]}
        for b in T.success_bodies(t["success"]):       # every checked body exists, in the props or in the cloth
            assert b in names or b.split("_")[0] in t.get("cloth", ()), (t["id"], b)


def test_validate_refuses_bad_tasks():
    good = T.synthetic_tasks()[0]
    with pytest.raises(ValueError):
        T.validate_task({k: v for k, v in good.items() if k != "seconds"})
    with pytest.raises(ValueError):
        T.validate_task({**good, "success": {"type": "wished", "bodies": ["a"], "region": T.REGION}})
    with pytest.raises(ValueError):
        T.validate_task({**good, "success": {"type": "cleared", "bodies": [], "region": T.REGION}})
    with pytest.raises(ValueError):
        T.validate_task({**good, "success": {"type": "cleared", "bodies": ["a"], "region": {"center": [0, 0, 0], "half": [0, 1, 1]}}})
    with pytest.raises(ValueError):
        T.validate_task({**good, "success": {"type": "cleared", "bodies": ["a"], "region": T.REGION, "fraction": 1.5}})


def test_moved_to_is_for_one_body():
    with pytest.raises(ValueError):
        T.check({"type": "moved_to", "bodies": ["a", "b"], "region": T.REGION}, T.DictState({"a": {"pos": [0, 0, 0]}, "b": {"pos": [0, 0, 0]}}))


def test_for_room():
    bedroom = {"stand": {"x": 1.0, "y": 1.0, "yaw": 0.0}, "bed": {"center": [2, 2, 0.7], "half": [0.8, 1.0], "sheet_vertices": 132},
               "side": {"center": [1, 2, 0.74], "half": [0.2, 0.2]}, "basket": {"center": [0, 0], "half": [0.25, 0.18], "rim": 0.34}, "walk_to": {"x": 1, "y": 1.3, "yaw": 0.0}}
    tasks, xml = T.for_room("bedroom", bedroom)
    assert {t["id"] for t in tasks} == {"strip_sheet", "pillow_on_bed", "laundry_to_basket"}
    assert '<body name="pillow"' in xml and '<body name="laundry"' in xml
    # a kitchen with no bin has nothing to take the rubbish to
    kitchen = {"stand": {"x": 0.0, "y": 0.0, "yaw": 0.0}, "surface": {"center": [0.5, 0, 0.9], "half": [0.8, 0.3]}, "sink_x": 1.3}
    assert [t["id"] for t in T.for_room("kitchen", kitchen)[0]] == ["wipe_counter"]
    assert T.for_room("hall", {"stand": {"x": 0.0, "y": 0.0}})[0] == []


def test_props_xml_compiles():
    mujoco = pytest.importorskip("mujoco")
    t = T.synthetic_by_id()
    for task in t.values():
        xml = f"<mujoco><worldbody>{T.props_xml(task['props'])}</worldbody></mujoco>"
        mujoco.MjModel.from_xml_string(xml)
