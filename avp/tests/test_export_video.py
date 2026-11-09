"""export_lerobot --videos: is frame k the moment of row k? A video whose brightness is its own clock, a take that starts before it.
And the G1 drawn for the headset: is it where the person expects? With the simulator's Python, no headset:

    sim/household/.venv/bin/python avp/tests/test_export_video.py
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("R1AI_G1_POLICY", "groot")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "avp/mac"), str(ROOT / "sim/teleop"), str(ROOT / "sim/household")]

import numpy as np  # noqa: E402

import export_lerobot as X  # noqa: E402
import g1_live as L  # noqa: E402
import retarget as RT  # noqa: E402
import wire  # noqa: E402

OFFSET_MS = 1_794_000_000_000.0     # server ms = headset s * 1000 + this
T0 = 100.0
SECONDS = 6.0
CAM_START_S = 1.5                   # the camera starts this far into the take
BAR_PX_PER_S, WIDTH = 100.0, 160    # a bright bar sweeping the frame is the video's own clock: a third of a frame per 1 px


def joints(a):
    j = np.zeros((27, 7), "<f4")
    j[:, 6] = 1
    w = np.array([0.1 * np.sin(a), 1.1, -0.4], "<f4")
    j[:, :3] = w
    j[wire.J["middleFingerKnuckle"], :3] = w + [0, 0, -0.09]
    j[wire.J["indexFingerKnuckle"], :3] = w + [-0.02, 0, -0.09]
    j[wire.J["littleFingerKnuckle"], :3] = w + [0.03, 0, -0.08]
    j[wire.J["forearmArm"], :3] = w + [0, -0.05, 0.1]
    return j


def make_take(d: Path, name="take", with_camera=True, source=wire.DATASET):
    d.mkdir(parents=True)
    with open(d / "avp.tracks.avp", "wb") as f:
        seq = 0
        for i in range(int(SECONDS * 60)):
            t = T0 + i / 60
            seq += 1
            p = wire.encode(wire.HEAD, t, np.array([0, 1.6, 0, 0, 0, 0, 1], "<f4").tobytes(), source=source, tracked=1, seq=seq)
            f.write(len(p).to_bytes(2, "little") + p)
            for side in (0, 1):
                seq += 1
                p = wire.encode(wire.HAND, t, struct.pack("<I", 0x7FFFFFF) + joints(i * 0.02).tobytes(), source=source, side=side, tracked=1, seq=seq)
                f.write(len(p).to_bytes(2, "little") + p)
    (d / "avp.sync.jsonl").write_text(json.dumps({"rtt_ms": 1.0, "offset_ms": OFFSET_MS, "server_ms": 0, "device_s": T0}) + "\n")
    (d / "meta.json").write_text(json.dumps({"take": name, "task_text": "swap a pillowcase", "outcome": "success"}))
    if with_camera:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=160x120:r=30:d=10", "-vf",
                        f"format=gray,geq=lum='if(lt(abs(X-mod(T*{BAR_PX_PER_S},{WIDTH})),3),235,16)'", "-c:v", "libx264", "-crf", "4", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(d / "side.mp4")], check=True)
        (d / "side.json").write_text(json.dumps({"name": "cam-1", "role": "side", "file": "side.mp4",
                                                 "rec_start_ms": (T0 + CAM_START_S) * 1000 + OFFSET_MS}))


def frames_gray(path: Path) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, 120, 160)


def test_frames_are_their_rows(tmp: Path):
    tmp.mkdir(parents=True)
    take = tmp / "t1"
    make_take(take)
    out = tmp / "ds"
    r = X.export([take], out, {"dataset"}, RT.Geometry.human_arm_m, videos=True, video_height=120)
    assert r["episodes"] == 1 and r["cameras"] == ["side"], r
    info = json.loads((out / "meta/info.json").read_text())
    assert info["total_videos"] == 1 and "observation.images.side" in info["features"]
    assert info["features"]["observation.images.side"]["shape"] == [120, 160, 3]
    import pyarrow.parquet as pq
    table = pq.read_table(out / "data/chunk-000/episode_000000.parquet")
    n = table.num_rows
    assert abs(n - (SECONDS - CAM_START_S) * 30) <= 2, n      # only what the camera saw
    assert table["timestamp"][0].as_py() == 0.0
    g = frames_gray(out / "videos/chunk-000/observation.images.side/episode_000000.mp4")
    assert len(g) == n, (len(g), n)                            # one frame per row, exactly
    ep = json.loads((out / "meta/episodes.jsonl").read_text().splitlines()[0])
    # the moment of row k, read from the frame's own brightness, against the moment the clocks say
    first = ep["first_row_in_take_s"]
    want = np.arange(n) / 30 + first - CAM_START_S
    row = g[:, 60, :].astype(float)
    bright = row > 128
    x = (bright * np.arange(WIDTH)).sum(1) / np.maximum(bright.sum(1), 1)
    period = WIDTH / BAR_PX_PER_S
    inside = (x > 8) & (x < WIDTH - 8)                          # a bar half out of the frame has no good centre
    err = np.abs(((x / BAR_PX_PER_S - want + period / 2) % period) - period / 2)[inside]
    print(f"frame-to-row time error: median {np.median(err) * 1000:.1f} ms, worst {err.max() * 1000:.1f} ms")
    assert np.median(err) < 0.034 and err.max() < 0.08
    stats = json.loads((out / "meta/episodes_stats.jsonl").read_text().splitlines()[0])["stats"]["observation.images.side"]
    assert np.array(stats["mean"]).shape == (3, 1, 1)


def test_who_goes_in(tmp: Path):
    tmp.mkdir(parents=True)
    good = tmp / "good"
    make_take(good)
    no_cam = tmp / "no_cam"
    make_take(no_cam, with_camera=False)
    bad = tmp / "bad"
    make_take(bad)
    m = json.loads((bad / "meta.json").read_text())
    m["outcome"] = "bad"
    (bad / "meta.json").write_text(json.dumps(m))
    synthetic = tmp / "synth"
    make_take(synthetic, source=wire.SYNTHETIC, with_camera=False)
    other = tmp / "other_source"
    make_take(other, source=wire.WEBXR)
    r = X.export([good, no_cam, bad, synthetic, other], tmp / "ds2", {"dataset"}, RT.Geometry.human_arm_m, videos=True, video_height=120)
    assert r["episodes"] == 1, r
    why = {Path(x["take"]).name: x for x in r["skipped"]}
    assert why["no_cam"]["videos"] == "no cameras"
    assert why["bad"]["outcome"] == "bad"
    assert why["synth"]["source"] == "synthetic"
    assert why["other_source"]["source"] == "webxr"
    # and without videos the camera-less take is welcome
    r = X.export([good, no_cam], tmp / "ds3", {"dataset"}, RT.Geometry.human_arm_m)
    assert r["episodes"] == 2 and r["videos"] == 0


def test_robot_picture_stands_where_the_person_expects():
    mirror = L.G1Mirror(RT.Geometry())
    mirror.settle(0.2)
    pic = L.RobotPicture(mirror, ahead=1.1)
    assert len(pic.parents) <= wire.MAX_ROBOT_POINTS
    assert all(-1 <= p < len(pic.parents) for p in pic.parents)
    # standing at (0.3, -0.2) in ARKit's x and z, looking along ARKit's -z
    head = np.array([0.3, 1.6, -0.2, 0, 0, 0, 1], float)
    pic.place(head)
    pts = pic.points()
    # a packet of it fits a datagram and decodes
    data = wire.encode_robot(1.0, pic.parents, pts)
    assert len(data) <= wire.MAX_DATAGRAM
    _, back = wire.robot_points(wire.decode(data))
    assert np.allclose(back, pts, atol=1e-5)
    pelvis = pts[pic.bodies.tolist().index(mirror.r.pelvis)]
    print(f"{len(pts)} points, {len(data)} bytes, pelvis at {pelvis.round(3)}, top {pts[:, 1].max():.2f} m, lowest {pts[:, 1].min():.2f} m")
    assert abs(pelvis[0] - 0.3) < 0.1, pelvis                  # straight ahead, not to the side
    assert abs(pelvis[2] - (-0.2 - 1.1)) < 0.1, pelvis         # 1.1 m along -z
    assert 0.6 < pelvis[1] < 0.9, pelvis                       # y up, pelvis height
    assert pts[:, 1].min() > -0.05 and pts[:, 1].max() < 1.5   # on the floor, the height of a G1
    # its left is the person's left (ARKit -x)
    left = pts[pic.bodies.tolist().index(mirror.m.body("left_shoulder_pitch_link").id)]
    right = pts[pic.bodies.tolist().index(mirror.m.body("right_shoulder_pitch_link").id)]
    assert left[0] < right[0], (left, right)
    # turning 90 degrees left (about y): ahead is now ARKit's -x
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    pic.place(np.array([0, 1.6, 0, 0, s, 0, c], float))
    pelvis = pic.points()[pic.bodies.tolist().index(mirror.r.pelvis)]
    assert abs(pelvis[0] - (-1.1)) < 0.1 and abs(pelvis[2]) < 0.1, pelvis
    mirror.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        test_robot_picture_stands_where_the_person_expects()
        test_frames_are_their_rows(tmp / "a")
        test_who_goes_in(tmp / "b")
    print("ok")
