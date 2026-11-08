"""The Vision Pro packets (avp/mac/wire.py): what the network and a torn file can do to them. No headset needed."""

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avp/mac"))
import wire  # noqa: E402


def hand_packet(seq=1, t=10.0, side=wire.LEFT, source=wire.ARKIT, tracked=1, mask=0x7FFFFFF, value=0.5):
    joints = np.full((27, 7), value, "<f4")
    return wire.encode(wire.HAND, t, struct.pack("<I", mask) + joints.tobytes(), source=source, side=side, tracked=tracked, seq=seq)


def head_packet(seq=2, t=10.0, source=wire.ARKIT):
    return wire.encode(wire.HEAD, t, np.array([0, 1.6, 0, 0, 0, 0, 1], "<f4").tobytes(), source=source, tracked=1, seq=seq)


def test_hand_round_trip_fits_one_datagram():
    data = hand_packet(seq=7, mask=5)
    assert len(data) == 780 and len(data) < 1472          # never fragmented on a normal network
    p = wire.decode(data)
    assert (p.kind, p.side, p.seq, p.tracked) == (wire.HAND, wire.LEFT, 7, 1)
    mask, joints = wire.hand_joints(p)
    assert mask == 5 and joints.shape == (27, 7) and joints[3, 2] == 0.5


def test_rejects_what_is_not_a_whole_packet():
    good = hand_packet()
    assert wire.decode(b"") is None
    assert wire.decode(b"AVP1") is None
    assert wire.decode(b"XXXX" + good[4:]) is None
    assert wire.decode(good[:-1]) is None                  # short hand
    assert wire.decode(good + b"\0") is None               # long hand
    assert wire.decode(wire.encode(wire.HAND, float("nan"), good[20:])) is None
    assert wire.decode(wire.encode(wire.HEAD, 1.0, b"short")) is None


def test_json_body_survives_garbage():
    assert wire.json_body(wire.decode(wire.encode(wire.STATUS, 1.0, b"{not json"))) == {}
    assert wire.json_body(wire.decode(wire.encode(wire.STATUS, 1.0, b"[1]"))) == {}
    assert wire.json_body(wire.decode(wire.encode(wire.STATUS, 1.0, b'{"a":1}'))) == {"a": 1}


def write(path, packets):
    with open(path, "wb") as f:
        for p in packets:
            f.write(len(p).to_bytes(2, "little") + p)


def test_load_counts_losses_and_keeps_a_torn_file(tmp_path):
    f = tmp_path / "t.avp"
    write(f, [hand_packet(seq=1, t=1.0), head_packet(seq=2, t=1.0), hand_packet(seq=5, t=1.1, side=wire.RIGHT)])
    with open(f, "ab") as h:
        h.write((780).to_bytes(2, "little") + b"cut off")
    tr = wire.load(f)
    assert tr.lost == 2
    assert len(tr.t["left"]) == 1 and len(tr.t["right"]) == 1 and len(tr.t["head"]) == 1


def test_markers_load_as_their_own_streams(tmp_path):
    f = tmp_path / "t.avp"
    pose = np.array([0.1, 0.5, -0.4, 0, 0, 0, 1], "<f4").tobytes()
    write(f, [head_packet(seq=1), wire.encode(wire.MARKER, 10.0, pose, side=2, tracked=1, seq=2)])
    tr = wire.load(f)
    assert tr.pose["marker2"].shape == (1, 7) and tr.tracked["marker2"][0]
    assert wire.decode(wire.encode(wire.MARKER, 1.0, b"short")) is None


def test_any_synthetic_packet_marks_the_take(tmp_path):
    f = tmp_path / "t.avp"
    write(f, [hand_packet(seq=1), hand_packet(seq=2, source=wire.SYNTHETIC)])
    assert wire.load(f).source == "synthetic"
    write(f, [hand_packet(seq=1), hand_packet(seq=2, source=wire.VIDEO)])
    assert wire.load(f).source == "video"
    write(f, [hand_packet(seq=1)])
    assert wire.load(f).source == "arkit"


def test_clock_uses_the_fastest_round_trip(tmp_path):
    f, s = tmp_path / "t.avp", tmp_path / "s.jsonl"
    write(f, [head_packet(seq=1, t=2.0)])
    s.write_text("\n".join(json.dumps(r) for r in [{"rtt_ms": 9.0, "offset_ms": 111.0}, {"rtt_ms": 0.5, "offset_ms": 222.0}]))
    tr = wire.load(f, s)
    assert tr.offset_ms == 222.0
    assert tr.to_server_ms(2.0) == 2222.0
