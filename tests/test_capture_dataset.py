"""Native capture integrity and official LeRobot reader round-trip, no headset/robot/model."""

import copy
from fractions import Fraction
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "avp/mac"))
import capture_data as C
import capture_check
import export_v3 as X
import wire


def make_take(folder, *, frames=40, source=wire.ARKIT, stereo=False, right_offset=0.0):
    folder.mkdir()
    (folder / "meta.json").write_text(json.dumps({"task_text": "change a pillowcase", "outcome": "good", "collector_id": "fixture"}))
    packets = []
    for i in range(frames):
        t = 100 + i / 30
        head = np.asarray([i * 0.001, 1.6, 0, 0, 0, 0, 1], "<f4")
        packets.append(wire.encode(wire.HEAD, t, head.tobytes(), source=source, seq=len(packets), tracked=1))
        for side in (wire.LEFT, wire.RIGHT):
            pose = np.zeros((27, 7), "<f4")
            pose[:, 6] = 1
            pose[:, :3] = [0.2 + side * 0.1, 1.0, -0.4]
            pose[wire.J["middleFingerKnuckle"], :3] += [0, 0, -0.08]
            mask = C.ALL_JOINTS & ~(1 << wire.J["thumbTip"]) if i == 10 else C.ALL_JOINTS
            packets.append(wire.encode(wire.HAND, t, struct.pack("<I", mask) + pose.tobytes(),
                source=source, side=side, seq=len(packets), tracked=int(i != 20)))
    with (folder / "tracks.avp").open("wb") as stream:
        for packet in packets:
            stream.write(len(packet).to_bytes(2, "little") + packet)
    if stereo:
        av = pytest.importorskip("av")
        for side in ("left", "right"):
            offset = right_offset if side == "right" else 0.0
            metadata = []
            with av.open(str(folder / f"cam_{side}.mov"), "w") as container:
                stream = container.add_stream("libx264", rate=30)
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                for i in range(frames):
                    image = np.zeros((48, 64, 3), np.uint8)
                    image[:, :, 0 if side == "left" else 2] = 80 + i
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts, frame.time_base = i, Fraction(1, 30)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    metadata.append({"i": i, "t": 100 + i / 30 + offset, "mid_exposure": 100 + i / 30 + offset,
                        "fx": 60.0, "fy": 60.0, "cx": 32.0, "cy": 24.0,
                        "extrinsics": np.eye(4).reshape(-1, order="F").tolist()})
                for packet in stream.encode():
                    container.mux(packet)
            (folder / f"cam_{side}.frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in metadata))
    return folder


def test_causal_observations_preserve_masks_and_named_mapping(tmp_path):
    take = make_take(tmp_path / "take")
    tr = wire.load(take / "tracks.avp")
    now = 100 + 10 / 30
    before = C.observation_at(tr, now)
    changed = copy.deepcopy(tr)
    for name, times in changed.t.items():
        changed.pose[name][times > now] = 99
        changed.tracked[name][times > now] = False
    after = C.observation_at(changed, now)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])
    assert not before["observation.human.left.mask27"][wire.J["thumbTip"]]
    assert not before["observation.human.left.mask21"][C.HAND21.index("thumbTip")]
    assert before["observation.human.left.joints27"].shape == (189,)
    np.testing.assert_array_equal(before["observation.human.left.joints21"].reshape(21, 7),
        before["observation.human.left.joints27"].reshape(27, 7)[C.HAND21_INDEX])


def test_never_borrows_future_head_or_holds_stale_tracking_as_valid(tmp_path):
    tr = wire.load(make_take(tmp_path / "take") / "tracks.avp")
    early = C.observation_at(tr, 99.0)
    assert not early["observation.head.valid"][0]
    assert not early["observation.human.left.mask27"].any()
    stale = C.observation_at(tr, 110.0)
    assert not stale["observation.head.valid"][0]
    assert not stale["observation.human.left.mask27"].any()
    hidden = C.observation_at(tr, 100 + 20 / 30)
    assert not hidden["observation.human.left.mask27"].any()
    assert not hidden["observation.human.left.tracked"][0]


def test_truncated_packet_is_rejected(tmp_path):
    p = make_take(tmp_path / "take") / "tracks.avp"
    p.write_bytes(p.read_bytes()[:-5])
    with pytest.raises(ValueError, match="truncated"):
        C.check_packets(p)


def test_tracked_nonfinite_pose_is_rejected_and_untracked_values_are_masked(tmp_path):
    tr = wire.load(make_take(tmp_path / "take") / "tracks.avp")
    tr.pose["left"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite tracked joint"):
        C.observation_at(tr, 100.0)
    tr.tracked["left"][0] = False
    obs = C.observation_at(tr, 100.0)
    assert np.isfinite(obs["observation.human.left.joints27"]).all()
    assert not obs["observation.human.left.mask27"].any()
    tr.pose["head"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite tracked head"):
        C.observation_at(tr, 100.0)


@pytest.mark.parametrize("change", ["backwards", "focal", "nan", "transform", "index"])
def test_camera_calibration_rejects_corruption(tmp_path, change):
    take = make_take(tmp_path / "take", stereo=True)
    path = take / "cam_left.frames.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "backwards": rows[1]["t"] = rows[0]["t"]
    if change == "focal": rows[0]["fx"] = 0
    if change == "nan": rows[0]["fy"] = float("nan")
    if change == "transform": rows[0]["extrinsics"] = [0] * 16
    if change == "index": rows[2]["i"] = 3
    path.write_text("\n".join(json.dumps(x) for x in rows))
    with pytest.raises(ValueError):
        C.Camera.load(take, "left")


def test_pts_mismatch_is_detected_even_with_valid_monotonic_metadata(tmp_path):
    take = make_take(tmp_path / "take", stereo=True)
    path = take / "cam_left.frames.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]["t"] += 0.1
    path.write_text("\n".join(json.dumps(x) for x in rows))
    reader = C.VideoFrames(C.Camera.load(take, "left"))
    try:
        with pytest.raises(ValueError, match="PTS disagree"):
            reader.finish()
    finally:
        reader.close()


def test_preflight_never_allows_synthetic_or_duplicate_inputs(tmp_path):
    fake = make_take(tmp_path / "fake", source=wire.SYNTHETIC)
    with pytest.raises(ValueError, match="synthetic"):
        X.prepare_take(fake, {"synthetic"}, True, False)
    good = make_take(tmp_path / "good")
    with pytest.raises(ValueError, match="duplicate"):
        X.export([good, good], tmp_path / "out", stereo=False)
    assert not (tmp_path / "out").exists()


def test_official_v3_reader_roundtrip_stereo_masks_and_provenance(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    take = make_take(tmp_path / "take", stereo=True)
    original_hash = C.file_hash(take / "tracks.avp")
    out = tmp_path / "out"
    result = X.export([take], out, archive_raw=True)
    assert result["frames"] == 40
    ds = LeRobotDataset("local/avp-human", root=out, video_backend="pyav")
    assert ds.meta.info.codebase_version == "v3.0"
    assert len(ds) == 40
    assert "action" not in ds.features
    sample = ds[10]
    assert not bool(sample["observation.human.left.mask27"][wire.J["thumbTip"]])
    assert sample["observation.images.left"].shape == (3, 48, 64)
    assert float(sample["observation.images.left"][0].mean()) > float(sample["observation.images.left"][2].mean())
    assert float(sample["observation.images.right"][2].mean()) > float(sample["observation.images.right"][0].mean())
    assert sample["observation.camera.left.source_index"].item() == 10
    assert sample["observation.device_time"].item() == pytest.approx(100 + 10 / 30)
    np.testing.assert_allclose(sample["observation.camera.left.extrinsics"].numpy(), np.eye(4).reshape(-1))
    manifest = json.loads((out / "meta/capture_manifest.json").read_text())
    assert manifest["episodes"][0]["episode_id"] == original_hash
    assert C.file_hash(out / "raw" / original_hash / "tracks.avp") == original_hash
    assert C.file_hash(take / "tracks.avp") == original_hash
    assert not bool(ds[20]["observation.human.left.tracked"].item())
    with pytest.raises(FileExistsError):
        X.export([take], out)


def test_failed_stereo_export_publishes_no_partial_dataset(tmp_path):
    pytest.importorskip("lerobot")
    take = make_take(tmp_path / "take", stereo=True, right_offset=0.015)
    with pytest.raises(ValueError, match="stereo skew"):
        X.export([take], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_preflight_reports_missing_cameras_skew_and_unmeasured_geometry(tmp_path):
    missing = capture_check.report(make_take(tmp_path / "missing"))
    assert missing["verdict"] == "fail" and "cam_left" in missing["fails"][0]
    wrong = capture_check.report(make_take(tmp_path / "wrong", stereo=True, right_offset=0.015), decode_video=True)
    assert wrong["verdict"] == "fail" and any("skew" in error for error in wrong["fails"])
    good = capture_check.report(make_take(tmp_path / "good", stereo=True), decode_video=True)
    assert good["verdict"] == "warn" and not good["fails"]
    assert any("rectification" in message for message in good["warnings"])
    assert "task outcome" in good["checks_not_measured"]
    close = capture_check.report(make_take(tmp_path / "close", stereo=True, right_offset=0.002), decode_video=True)
    assert not close["fails"], close


@pytest.mark.parametrize("completed,frames,dropped,expected", [
    (True, 40, 0, "ok"), (False, 40, 0, "fail"),
    (True, 39, 0, "fail"), (True, 40, -1, "fail"), (True, 40, 3, "loss"),
])
def test_native_writer_summary_is_checked(tmp_path, completed, frames, dropped, expected):
    folder = make_take(tmp_path / "take", stereo=True)
    summary = {"schema": "avpcapture.video.v1", "completed": completed, "frames": frames, "dropped": dropped}
    for side in ("left", "right"):
        (folder / f"cam_{side}.video.json").write_text(json.dumps(summary))
    result = capture_check.report(folder, decode_video=True)
    assert bool(result["fails"]) == (expected == "fail"), result
    assert any("recorder dropped" in text for text in result["warnings"]) == (expected == "loss")


def test_source_mutation_during_export_prevents_publication(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    take = make_take(tmp_path / "take")
    observe = X.observation_at
    def mutate(*args, **kwargs):
        (take / "meta.json").write_text('{"task":"mutated"}')
        return observe(*args, **kwargs)
    monkeypatch.setattr(X, "observation_at", mutate)
    with pytest.raises(ValueError, match="source capture changed"):
        X.export([take], tmp_path / "out", stereo=False)
    assert not (tmp_path / "out").exists()
