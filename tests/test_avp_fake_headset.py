"""The app's own Swift network and file code (avp/app/fake_headset) against the Mac's receiver, over a real socket. What a headset
that loses commands, or stops tracking, does to a take. Needs swiftc; no headset, no robot."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "avp/mac"))
import receiver as R  # noqa: E402
import take_report  # noqa: E402
import wire  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("swiftc"), reason="needs swiftc")
A = ROOT / "avp/app/AVPCapture"


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    out = tmp_path_factory.mktemp("fake") / "fake_headset"
    subprocess.run(["swiftc", "-swift-version", "5", "-o", str(out), str(ROOT / "avp/app/fake_headset/main.swift"),
                    *[str(A / f) for f in ("Wire.swift", "MacLink.swift", "TakeRecorder.swift", "Stats.swift", "SceneRecorder.swift")]],
                   check=True, capture_output=True)
    return out


async def launch(fake, port, seconds, **env):
    return await asyncio.create_subprocess_exec(str(fake), str(seconds), f"127.0.0.1:{port}", stdout=asyncio.subprocess.PIPE,
                                                env={**os.environ, **{k: str(v) for k, v in env.items()}})


async def until(condition, seconds=4.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        await asyncio.sleep(0.01)
    return False


def result(data: bytes) -> dict:
    return json.loads(data.decode().strip().splitlines()[-1])


def test_a_take_survives_lost_commands_and_both_copies_agree(fake, tmp_path):
    async def go():
        rx = await R.AvpReceiver(0, advertise=False).start()
        proc = await launch(fake, rx.port, 5, AVP_FAKE_DROP_COMMANDS=2)
        assert await until(rx.connected)
        rx.start_take(tmp_path / "take", name="20261109-take")
        assert await until(lambda: rx.headset_confirmed), "the start never got through"
        await asyncio.sleep(1.5)
        s = rx.stop_take()
        assert await until(lambda: rx.want is None), "the stop was never confirmed"
        n = rx.counts["hand"]
        stdout, _ = await proc.communicate()
        rx.close()
        return s, result(stdout), n
    s, out, _ = asyncio.run(go())
    assert s["headset_recording_confirmed"] is True and s["source"] == "synthetic"
    assert out["commands"].count("stop") >= 1 and out["commands"].count("start") >= 1
    assert out["directories"] == ["20261109-take"]             # started once, however many times it was asked
    lossless = Path(out["file"]) / "tracks.avp"
    a = wire.load(lossless)
    live = wire.load(tmp_path / "take/avp.tracks.avp", tmp_path / "take/avp.sync.jsonl")
    assert len(a.t["left"]) > 50 and a.rates()["left"] > 50
    assert abs(len(a.t["left"]) - len(live.t["left"])) < 20    # the loopback loses nothing, they start apart only by the round trip
    assert a.statuses and live.statuses                        # both carry the headset's own numbers
    assert live.offset_ms is not None
    assert (Path(out["file"]) / "meta.json").exists()
    assert (Path(out["file"]) / "scene.ply").exists()
    assert (Path(out["file"]) / "scene.json").exists()
    sys.path.insert(0, str(ROOT / "avp/splats"))
    import avp_scene_to_world
    world_out = tmp_path / "world_pkg"
    built = avp_scene_to_world.convert_avp_scene(Path(out["file"]), world_out, world_id="test_room")
    assert (world_out / "world.json").exists() and (world_out / "scene.xml").exists()
    assert (world_out / "init.ply").exists() and (world_out / "T_world_from_capture.json").exists()
    assert built["world"]["rooms"][0]["kind"] == "bedroom"
    assert any(c["kind"] == "bed" for c in built["registration"]["colliders"])
    assert built["registration"]["tracks_alignment"]["hands"]["left"]["samples"] > 50
    r = take_report.report(tmp_path / "take")
    assert any("synthetic" in x for x in r["fails"])           # labelled, and never mistaken for a person
    shutil.rmtree(Path(out["file"]).parent, ignore_errors=True)


def test_tracking_stops_the_link_stays_nothing_is_acted_on(fake):
    async def go():
        rx = await R.AvpReceiver(0, advertise=False).start()
        proc = await launch(fake, rx.port, 3, AVP_FAKE_STOP_TRACKING_AT=1)
        assert await until(lambda: rx.head_now() is not None)
        assert rx.hands_now()["left"][1]
        assert await until(lambda: rx.head_now() is None, 2.0), "still acting on a pose that stopped coming"
        await asyncio.sleep(0.5)
        assert rx.connected()                                  # hello and status go on
        assert rx.hands_now()["left"] == (None, False) and rx.hands_now()["right"] == (None, False)
        await proc.communicate()
        rx.close()
    asyncio.run(go())


def test_robot_packets_arrive_whole_and_bad_ones_are_refused(fake):
    parents, pts = [-1, 0, 1], np.array([[0.5, 1.0, -1.1], [0.1, 1.2, -1.1], [0.2, 1.3, -1.1]])

    async def go():
        rx = await R.AvpReceiver(0, advertise=False).start()
        proc = await launch(fake, rx.port, 2)
        assert await until(rx.connected)
        for _ in range(20):
            rx.send_robot(parents, pts, active=True)
            await asyncio.sleep(0.02)
        stdout, _ = await proc.communicate()
        rx.close()
        return result(stdout)
    out = asyncio.run(go())
    assert out["robots"] >= 15
    assert out["robot_points"] == 3 and out["robot_parents"] == parents and out["robot_active"] is True
    assert np.allclose(out["robot_first"], pts[0], atol=1e-6)
    assert out["bad_robots_rejected"] == out["bad_robots"]


def test_the_pure_parts_with_known_answers(fake):
    out = subprocess.run([str(fake), "0"], capture_output=True, text=True, timeout=20, env={**os.environ, "TMPDIR": os.environ.get("TMPDIR", "/tmp")})
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert abs(r["seen_fraction"] - 0.4) < 0.03                # the last 5 s: hidden from 5.0 to 8.0
    assert abs(r["longest_hidden"] - 3.0) < 0.11
    assert abs(r["stick_length"] - 2) < 1e-5 and abs(r["stick_tip_z"] - 2) < 1e-5 and abs(r["stick_tip_y"] - 1) < 1e-5
    assert "/" not in r["folder_traversal"] and ".." not in r["folder_traversal"]
    assert r["folder_empty"] == "take"
    assert r["scene_faces"] == 48                              # 4 synthetic room boxes * 12 triangles
    assert abs(r["scene_floor_y"] - (-0.02)) < 0.03


def test_a_link_with_nobody_there_queues_nothing(fake):
    """Local network refused, or the Mac off: hands keep coming, and nothing may pile up."""
    t0 = time.monotonic()
    out = subprocess.run([str(fake), "1", "127.0.0.1:1"], capture_output=True, text=True, timeout=30)
    assert time.monotonic() - t0 < 25
    assert json.loads(out.stdout.strip().splitlines()[-1])["sent"] > 50
