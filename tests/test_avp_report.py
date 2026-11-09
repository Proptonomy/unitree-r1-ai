"""avp/mac/take_report.py and merge_takes.py on made-up takes: what passes, what fails, and that nothing is overwritten with less."""

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avp/mac"))
import merge_takes  # noqa: E402
import take_report as TR  # noqa: E402
import wire  # noqa: E402


def joints(a=0.0):
    j = np.zeros((27, 7), "<f4")
    j[:, 6] = 1
    j[:, :3] = [0.1 * np.sin(a), 1.1, -0.4]
    j[wire.J["middleFingerKnuckle"], :3] = j[0, :3] + [0, 0, -0.09]
    j[wire.J["forearmArm"], :3] = j[0, :3] + [0, -0.05, 0.1]
    return j


def take(path, seconds=4.0, hz=60.0, source=wire.ARKIT, hand_offset=0.0, seen=lambda t: True, head_gap=None, head_jump=False, statuses=()):
    n, seq = int(seconds * hz), 0
    with open(path, "wb") as f:
        def put(p):
            f.write(len(p).to_bytes(2, "little") + p)
        for i in range(n):
            t = 100.0 + i / hz
            if not (head_gap and head_gap[0] <= t - 100 < head_gap[1]):
                seq += 1
                y = 1.6 + (1.0 if head_jump and i == n // 2 else 0.0)
                put(wire.encode(wire.HEAD, t, np.array([0, y, 0, 0, 0, 0, 1], "<f4").tobytes(), source=source, tracked=1, seq=seq))
            for side in (wire.LEFT, wire.RIGHT):
                seq += 1
                ok = seen(t - 100)
                put(wire.encode(wire.HAND, t + hand_offset, struct.pack("<I", 0x7FFFFFF if ok else 0) + joints(i * 0.02).tobytes(),
                                source=source, side=side, tracked=int(ok), seq=seq))
        for s in statuses:
            put(wire.encode(wire.STATUS, 100.0, json.dumps(s).encode()))
    return path


def test_a_good_take_passes(tmp_path):
    r = TR.report(take(tmp_path / "t.avp"))
    assert r["verdict"] == "pass", r
    assert r["streams"]["head"]["rate_hz"] == 60.0 and r["hands"]["left"]["seen"] == 1.0
    assert r["hands"]["left"]["joints_tracked_median"] == 27
    assert "PASS" in TR.render(r)


def test_synthetic_fails(tmp_path):
    assert any("synthetic" in x for x in TR.report(take(tmp_path / "t.avp", source=wire.SYNTHETIC))["fails"])


def test_two_clocks_fail(tmp_path):
    assert any("one clock" in x for x in TR.report(take(tmp_path / "t.avp", hand_offset=50.0))["fails"])
    r = TR.report(take(tmp_path / "t2.avp", statuses=[{"hand_age_ms": 5000.0}] * 3))
    assert any("not one clock" in x for x in r["fails"])


def test_slow_stream_and_head_gap_fail(tmp_path):
    assert TR.report(take(tmp_path / "a.avp", seconds=20, hz=8))["verdict"] == "fail"
    r = TR.report(take(tmp_path / "b.avp", seconds=8, head_gap=(3, 6)))
    assert any("head silent" in x for x in r["fails"])


def test_a_hand_inside_the_pillowcase_only_warns_and_is_measured(tmp_path):
    r = TR.report(take(tmp_path / "t.avp", seconds=10, seen=lambda t: t < 3))
    assert r["verdict"] == "warn" and r["hands"]["left"]["seen"] == 0.3
    assert 6.9 < r["hands"]["left"]["longest_hidden_s"] < 7.1


def test_head_jump_warns(tmp_path):
    r = TR.report(take(tmp_path / "t.avp", head_jump=True))
    assert r["head_jumps"] == 2 and r["verdict"] == "warn"


def test_a_clock_jump_warns(tmp_path):
    f = take(tmp_path / "t.avp")
    rows = [{"rtt_ms": 1.0, "offset_ms": 5000.0 + (900.0 if i > 10 else 0), "server_ms": 0, "device_s": 100.0 + i} for i in range(20)]
    (tmp_path / "avp.sync.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    r = TR.report(f)
    assert r["sync"]["offset_jump_ms"] == 900.0
    assert any("clock jumped" in x for x in r["warnings"])


def test_empty_take_fails(tmp_path):
    p = tmp_path / "t.avp"
    p.write_bytes(b"")
    assert TR.report(p)["verdict"] == "fail"


def test_merge_puts_the_lossless_copy_with_the_cameras(tmp_path):
    fetched, data = tmp_path / "fetched", tmp_path / "data"
    src = fetched / "20261109-120000-case_on"
    src.mkdir(parents=True)
    take(src / "tracks.avp")
    (src / "meta.json").write_text('{"from": "headset"}')
    dst = data / "20261109" / "120000-case_on"
    dst.mkdir(parents=True)
    (dst / "meta.json").write_text('{"from": "mac"}')
    take(dst / "avp.tracks.avp", seconds=1.0)
    alone = fetched / "20261109-130000"
    alone.mkdir()
    take(alone / "tracks.avp")
    rows = {r["take"]: r for r in merge_takes.merge(fetched, data)}
    assert rows["20261109-120000-case_on"]["merged"] is True
    assert rows["20261109-130000"]["merged"] is False
    assert (dst / "tracks.avp").exists()
    assert json.loads((dst / "meta.json").read_text())["from"] == "mac"
    assert json.loads((dst / "headset_meta.json").read_text())["from"] == "headset"
    assert rows["20261109-120000-case_on"]["packets_lossless"] > rows["20261109-120000-case_on"]["packets_live"]
    # fetched again, from a copy cut short: the good one stays
    size = (dst / "tracks.avp").stat().st_size
    take(src / "tracks.avp", seconds=1.0)
    merge_takes.merge(fetched, data)
    assert (dst / "tracks.avp").stat().st_size == size


def test_merge_finds_the_take_of_a_folder_the_app_renumbered(tmp_path):
    fetched, data = tmp_path / "fetched", tmp_path / "data"
    src = fetched / "20261109-120000-case_on-2"
    src.mkdir(parents=True)
    take(src / "tracks.avp")
    dst = data / "20261109" / "120000-case_on"
    dst.mkdir(parents=True)
    (dst / "meta.json").write_text("{}")
    assert merge_takes.merge(fetched, data)[0]["merged"] is True
    assert (dst / "tracks.avp").exists()
