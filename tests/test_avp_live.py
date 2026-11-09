"""What the Mac does while the headset is live: a pose that stopped coming is not acted on, a lost command goes again, and a
real arm waits for the person's switch. Real UDP on localhost, no headset, no robot, no bridge process."""

import asyncio
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avp/mac"))
import r1_teleop as T  # noqa: E402
import receiver as R  # noqa: E402
import wire  # noqa: E402

HEAD = np.array([0, 1.55, 0, 0, 0, 0, 1], float)


def hand_pose():
    """A left arm reaching forward, with a forearm the follower can use."""
    joints = np.zeros((27, 7), "<f4")
    joints[:, 6] = 1
    joints[:, :3] = [-0.1, 1.1, -0.45]
    joints[wire.J["forearmArm"], :3] = [-0.1, 1.1, -0.36]
    return joints


def hand(seq=1, side=wire.LEFT, tracked=1):
    return wire.encode(wire.HAND, 1.0, struct.pack("<I", 0x7FFFFFF) + hand_pose().tobytes(), side=side, tracked=tracked, seq=seq)


def head(seq=2):
    return wire.encode(wire.HEAD, 1.0, HEAD.astype("<f4").tobytes(), tracked=1, seq=seq)


def hello():
    return wire.encode(wire.HELLO, 1.0, b'{"app":"test"}')


def status(**kw):
    return wire.encode(wire.STATUS, 1.0, json.dumps(kw).encode())


class Peer(asyncio.DatagramProtocol):
    """A headset: remembers commands, loses the first `drop` of them."""

    def __init__(self, drop=0):
        self.commands, self.drop = [], drop

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        p = wire.decode(data)
        if p and p.kind == wire.COMMAND:
            if self.drop > 0:
                self.drop -= 1
            else:
                self.commands.append(wire.json_body(p))


async def pair(drop=0):
    rx = await R.AvpReceiver(0, advertise=False).start()
    loop = asyncio.get_running_loop()
    tr, peer = await loop.create_datagram_endpoint(lambda: Peer(drop), remote_addr=("127.0.0.1", rx.port))
    tr.sendto(hello())
    await asyncio.sleep(0.02)
    return rx, tr, peer


def test_a_stream_that_stopped_is_not_acted_on_though_the_link_is_alive():
    async def go():
        rx, tr, _ = await pair()
        tr.sendto(head())
        tr.sendto(hand())
        await asyncio.sleep(0.02)
        assert rx.head_now() is not None and rx.hands_now()["left"][1]
        await asyncio.sleep(R.STALE_S + 0.05)
        # tracking stopped (headset off, space closed), the app's hello goes on
        tr.sendto(hello())
        tr.sendto(status(recording=False))
        await asyncio.sleep(0.02)
        assert rx.connected()
        assert rx.head_now() is None
        assert rx.hands_now()["left"] == (None, False)
        rx.close()
        tr.close()
    asyncio.run(go())


def test_no_targets_after_tracking_stops():
    async def go():
        rx, tr, _ = await pair()
        f, sw = T.Follower(), T.ArmSwitch(required=False)
        tr.sendto(head())
        tr.sendto(hand())
        await asyncio.sleep(0.02)
        tgt, _ = T.live_step(rx, f, sw, 0.066)
        assert tgt and all(k.startswith("left_") for k in tgt)
        await asyncio.sleep(R.STALE_S + 0.05)
        tr.sendto(hello())
        await asyncio.sleep(0.02)
        assert T.live_step(rx, f, sw, 0.066)[0] == {}
        rx.close()
        tr.close()
    asyncio.run(go())


def test_a_hand_reported_lost_sends_nothing_at_once():
    async def go():
        rx, tr, _ = await pair()
        f, sw = T.Follower(), T.ArmSwitch(required=False)
        tr.sendto(head())
        tr.sendto(hand(tracked=0))
        await asyncio.sleep(0.02)
        assert T.live_step(rx, f, sw, 0.066)[0] == {}
        rx.close()
        tr.close()
    asyncio.run(go())


def test_the_arm_switch():
    sw = T.ArmSwitch()
    assert sw.update(False, True, 0.1) == (False, False)      # off: nothing, with hands in full view
    assert sw.update(True, True, 0.1) == (True, False)        # on
    assert sw.update(True, False, 0.5) == (False, False)      # a blink: no targets, still armed
    assert sw.update(True, True, 0.1) == (True, False)        # back
    for _ in range(7):
        assert sw.update(True, False, 0.125) == (False, False)
    assert sw.update(True, False, 0.125) == (False, True)     # a second lost: off, and the app is told
    assert sw.update(True, True, 0.1) == (False, True)        # the hand is back: it stays off, however good it looks
    assert sw.update(False, True, 0.1) == (False, False)      # the person turns it off...
    assert sw.update(True, True, 0.1) == (True, False)        # ...and on


def test_an_old_status_is_nobody_knows():
    async def go():
        rx, tr, _ = await pair()
        assert rx.teleop_switch() is None                       # never heard
        tr.sendto(status(teleop=True))
        await asyncio.sleep(0.02)
        assert rx.teleop_switch() is True
        assert rx.teleop_switch(max_age=0.0) is None
        tr.sendto(status(teleop=False))
        await asyncio.sleep(0.02)
        assert rx.teleop_switch() is False
        rx.close()
        tr.close()
    asyncio.run(go())


def test_the_link_coming_back_does_not_start_the_arms():
    sw = T.ArmSwitch()
    assert sw.update(True, True, 0.1) == (True, False)
    assert sw.update(None, False, 0.1) == (False, True)         # Wi-Fi gone, while on
    assert sw.update(None, False, 0.1) == (False, True)
    assert sw.update(True, True, 0.1) == (False, True)          # back, the app's switch still says on: stays off
    assert sw.update(False, True, 0.1) == (False, False)        # only the person's own off clears it
    assert sw.update(True, True, 0.1) == (True, False)
    idle = T.ArmSwitch()
    assert idle.update(None, True, 0.1) == (False, False)       # quiet while off: nothing to latch
    assert idle.update(True, True, 0.1) == (True, False)


def test_live_step_waits_for_the_switch():
    async def go():
        rx, tr, _ = await pair()
        f, sw = T.Follower(), T.ArmSwitch()
        tr.sendto(head())
        tr.sendto(hand())
        await asyncio.sleep(0.02)
        assert T.live_step(rx, f, sw, 0.066)[0] == {}
        tr.sendto(status(teleop=True))
        await asyncio.sleep(0.02)
        assert T.live_step(rx, f, sw, 0.066)[0]
        rx.close()
        tr.close()
    asyncio.run(go())


def test_an_untracked_forearm_is_no_forearm():
    j = hand_pose().astype(float)
    assert np.array_equal(wire.without_guessed_forearm(j, 0x7FFFFFF), j)
    no_forearm = wire.without_guessed_forearm(j, 0x7FFFFFF & ~(1 << wire.J["forearmArm"]))
    assert np.array_equal(no_forearm[wire.J["forearmArm"]], no_forearm[wire.J["forearmWrist"]])
    f = T.Follower()
    assert f.targets(HEAD, {"left": (no_forearm, True)}, 0.066) == {}      # no elbow to go on: the arm is not guessed
    assert j[wire.J["forearmArm"], 2] != j[wire.J["forearmWrist"], 2]       # and the input wasn't changed under anyone


def test_the_arm_stays_on_its_branch_through_a_lost_hand():
    f = T.Follower()
    seen = {"left": (hand_pose().astype(float), True)}
    f.targets(HEAD, seen, 0.066)
    q = f.q["left"].copy()
    assert f.targets(HEAD, {"left": (None, False)}, 0.066) == {}
    assert np.array_equal(f.q["left"], q)


def test_someone_elses_hello_turns_it_off():
    async def go():
        rx, tr, _ = await pair()
        f, sw = T.Follower(), T.ArmSwitch()
        tr.sendto(status(teleop=True))
        tr.sendto(head())
        tr.sendto(hand())
        await asyncio.sleep(0.02)
        assert T.live_step(rx, f, sw, 0.066)[0]
        tr2, _ = await asyncio.get_running_loop().create_datagram_endpoint(lambda: Peer(), remote_addr=("127.0.0.1", rx.port))
        tr2.sendto(hello())
        tr2.sendto(status(teleop=True))
        tr2.sendto(head())
        tr2.sendto(hand())
        await asyncio.sleep(0.02)
        tgt, disarm = T.live_step(rx, f, sw, 0.066)
        assert tgt == {} and disarm
        assert T.live_step(rx, f, sw, 0.066)[0] == {}           # and it stays off
        rx.close()
        tr.close()
        tr2.close()
    asyncio.run(go())


def test_a_test_stream_never_drives_a_real_arm():
    async def go():
        rx, tr, _ = await pair()
        f, sw = T.Follower(), T.ArmSwitch()
        tr.sendto(status(teleop=True))
        tr.sendto(wire.encode(wire.HEAD, 1.0, HEAD.astype("<f4").tobytes(), source=wire.SYNTHETIC, tracked=1, seq=1))
        tr.sendto(wire.encode(wire.HAND, 1.0, struct.pack("<I", 0x7FFFFFF) + hand_pose().tobytes(), source=wire.SYNTHETIC, side=wire.LEFT, tracked=1, seq=2))
        await asyncio.sleep(0.02)
        assert T.live_step(rx, f, sw, 0.066, require_arkit=True)[0] == {}
        assert T.live_step(rx, T.Follower(), T.ArmSwitch(), 0.066, require_arkit=False)[0]
        rx.close()
        tr.close()
    asyncio.run(go())


def test_only_the_named_address_is_heard():
    async def go():
        rx = await R.AvpReceiver(0, advertise=False, only_ip="192.0.2.1").start()
        tr, _ = await asyncio.get_running_loop().create_datagram_endpoint(lambda: Peer(), remote_addr=("127.0.0.1", rx.port))
        tr.sendto(hello())
        await asyncio.sleep(0.02)
        assert rx.peer is None and rx.counts["other_peer"] == 1
        rx.close()
        tr.close()
    asyncio.run(go())


def test_no_arm_switch_is_refused_with_the_robot(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["r1_teleop.py", "--live", "--no-arm-switch", "--robot"])
    with pytest.raises(SystemExit):
        T.main()
    assert "simulator" in capsys.readouterr().err


def test_a_lost_start_and_a_lost_stop_go_again(tmp_path):
    async def go():
        rx, tr, peer = await pair(drop=2)
        rx.start_take(tmp_path / "t", name="day-take")
        assert rx.headset_confirmed is False
        rx.tick_want(); rx.tick_want()                         # the first two were lost, this is the third
        await asyncio.sleep(0.02)
        assert {"cmd": "start", "take": "day-take"} in peer.commands
        tr.sendto(status(recording=True, take="day-take"))
        await asyncio.sleep(0.02)
        assert rx.headset_confirmed
        n = len(peer.commands)
        rx.tick_want()
        await asyncio.sleep(0.02)
        assert len(peer.commands) == n                         # confirmed: no more
        peer.drop = 1
        summary = rx.stop_take()
        assert summary["headset_recording_confirmed"] is True
        rx.tick_want()
        await asyncio.sleep(0.02)
        assert peer.commands[-1] == {"cmd": "stop"}
        tr.sendto(status(recording=False))
        await asyncio.sleep(0.02)
        assert rx.want is None
        rx.close()
        tr.close()
    asyncio.run(go())


def test_a_take_the_headset_never_confirmed_says_so(tmp_path):
    async def go():
        rx, tr, _ = await pair()
        rx.start_take(tmp_path / "t")
        tr.sendto(status(recording=False))
        await asyncio.sleep(0.02)
        assert rx.stop_take()["headset_recording_confirmed"] is False
        rx.close()
        tr.close()
    asyncio.run(go())


def test_giving_up_on_a_stop_the_headset_never_confirms(tmp_path, capsys):
    async def go():
        rx, tr, _ = await pair()
        rx.want = {"recording": False, "take": "", "since": time.monotonic() - R.STOP_GIVE_UP_S - 1}
        rx.status = {"recording": True}
        rx.tick_want()
        assert rx.want is None
        rx.close()
        tr.close()
    asyncio.run(go())
    assert "never confirmed" in capsys.readouterr().err


def test_robot_packets_reach_the_headset_and_are_checked():
    parents, pts = [-1, 0, 1], np.array([[0, 1.0, -1.1], [0.1, 1.2, -1.1], [0.2, 1.3, -1.1]])
    data = wire.encode_robot(1.0, parents, pts, active=True)
    assert len(data) < wire.MAX_DATAGRAM
    p = wire.decode(data)
    assert p.kind == wire.ROBOT and p.tracked == 1
    got_parents, got = wire.robot_points(p)
    assert got_parents == parents and np.allclose(got, pts, atol=1e-6)
    assert wire.decode(data[:-1]) is None
    assert wire.decode(wire.encode(wire.ROBOT, 1.0, b"\x05")) is None
    assert wire.decode(wire.encode(wire.ROBOT, 1.0, struct.pack("<H", 500))) is None
    with pytest.raises(ValueError):
        wire.encode_robot(1.0, [0] * 99, np.zeros((99, 3)))
