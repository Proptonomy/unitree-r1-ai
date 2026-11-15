import os
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim/teleop"))
import policy_data as P
import policy_bc as B


def names():
    out = []
    for side in P.SIDES:
        out += [f"{side}.pos.{x}" for x in "xyz"] + [f"{side}.quat.{x}" for x in "wxyz"] + [f"{side}.grip"]
        out += [f"{side}.holds.{kind}" for kind in ("nothing", "pillow", "case", "hem", "stack", "other")]
        out += [f"{side}.{kind}" for kind in ("grip_load", "press", "reach")]
    return out + ["stance.dy", "stance.dx", "torso.lean"]


def episode(i, **metadata):
    meta = {"task": "case_on", "world": {"layout": i}, "state_names": names(), "action_names": P.ACTION_NAMES,
            "stance0": [0, 0, 0], **metadata}
    return P.Episode(np.zeros((12, 8, 8, 3), np.uint8), np.zeros((12, len(names())), np.float32),
        np.zeros((12, 24), np.float32), meta, f"source-{i}")


def test_transitive_collector_scene_groups_and_source_slices_stay_together():
    eps = [episode(0, collector_id="c1", scene_id="a"), episode(1, collector_id="c1", scene_id="b"),
           episode(2, collector_id="c2", scene_id="b"), episode(3)]
    train, val, manifest = P.split(eps)
    assert set([0, 1, 2]) <= set(train) or set([0, 1, 2]) <= set(val)
    assert not set(train) & set(val) and manifest["groups"] == 2
    assert P.split(eps)[2] == manifest
    sliced = episode(4)
    sliced.source = eps[0].source
    train, val, manifest = P.split([*eps, sliced])
    assert (0 in train) == (4 in train)


def test_identical_actual_world_groups_different_seeds_and_parent_ids():
    eps = [episode(0, seed=1), episode(0, seed=99), episode(2)]
    eps[1].source = "different-recording"
    train, val, manifest = P.split(eps)
    assert (0 in train) == (1 in train)
    assert manifest["groups"] == 2
    with pytest.raises(ValueError, match="two independent"):
        P.split(eps[:2])
    assert P.split([episode(0, collector_id="one"), episode(1, collector_id="one")], group_by="reset")[2]["group_by"] == "reset"


def test_normalization_does_not_use_validation_outliers():
    eps = [episode(i) for i in range(5)]
    for i, ep in enumerate(eps):
        ep.state[:] = i
        ep.action[:] = i
    train, val, _ = P.split(eps, fraction=0.4, seed=9)
    columns = P.projection(names())
    before = P.statistics(eps, train, columns)
    for i in val:
        eps[i].state[:] = 1e9
        eps[i].action[:] = -1e9
    after = P.statistics(eps, train, columns)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])
    assert {i for i, _ in P.frame_index(eps, train)} == set(train)


def test_positive_sensor_profile_and_schema_rejection():
    ep = episode(0)
    P.validate_episode(ep)
    columns = P.projection(names())
    assert len(columns) == 19
    assert not any(names()[i] in P.PRIVILEGED for i in columns)
    assert len(P.projection(names(), "oracle")) == len(names())
    ep.meta["state_names"][0] = "outcome.success"
    with pytest.raises(ValueError, match="unknown"):
        P.validate_episode(ep)
    with pytest.raises(ValueError):
        P.projection(["left.grip"] * len(names()))


@pytest.mark.parametrize("change", ["nan_state", "nan_action", "images", "length", "actions"])
def test_malformed_episodes_are_not_training_data(change):
    ep = episode(0)
    if change == "nan_state": ep.state[0, 0] = np.nan
    if change == "nan_action": ep.action[0, 0] = np.inf
    if change == "images": ep.images = ep.images.astype(float)
    if change == "length": ep.action = ep.action[:-1]
    if change == "actions": ep.action = ep.action[:, :17]
    with pytest.raises(ValueError):
        P.validate_episode(ep)


def test_relative_positions_use_names_not_the_old_wrong_right_wrist_offset():
    ep = episode(0)
    ep.meta["stance0"] = [1, 2, 3]
    ep.state[:, P.position_indices(ep.meta)["left"]] = [1, 2, 3]
    ep.state[:, P.position_indices(ep.meta)["right"]] = [1, 2, 3]
    quat = names().index("right.quat.w")
    ep.state[:, quat] = 1.0
    state, _ = B.relative(ep.state, ep.action, ep.meta)
    np.testing.assert_array_equal(state[:, P.position_indices(ep.meta)["right"]], 0)
    np.testing.assert_array_equal(state[:, quat], 1)
    legacy, _ = B.relative(ep.state, ep.action, ep.meta, legacy=True)
    assert not np.array_equal(state, legacy)


def test_skill_slices_do_not_join_distant_phases_or_cross_validation(tmp_path):
    import json
    ep = episode(0)
    length = 27
    file = tmp_path / "s1.npz"
    np.savez_compressed(file, images=np.zeros((length, 8, 8, 3), np.uint8),
        state=np.zeros((length, len(names())), np.float32), action=np.zeros((length, 24), np.float32),
        skill=np.asarray(["target"] * 12 + ["other"] * 3 + ["target"] * 12),
        meta=json.dumps({**ep.meta, "success": True}))
    os.utime(file, (time.time() - 60, time.time() - 60))
    loaded = B.load(tmp_path, "target", with_metadata=True)
    assert len(loaded) == 2 and all(len(e.state) == 12 for e in loaded)
    assert loaded[0].source == loaded[1].source
    with pytest.raises(ValueError, match="two independent"):
        P.split(loaded)
    assert all(isinstance(e, tuple) and len(e) == 3 for e in B.load(tmp_path, "target"))


def test_runner_reuses_declared_projection_and_does_not_download_pretrained_weights(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []
    class Model:
        def to(self, device): return self
        def eval(self): return self
        def load_state_dict(self, state): pass
    monkeypatch.setattr(B, "build", lambda *args, **kw: calls.append(kw) or Model())
    schema = names()
    contract = {"version": 1, "profile": "proprioceptive", "state_names": schema, "state_indices": P.projection(schema)}
    ck = {"state_dim": 19, "action_dim": 24, "model": {}, "norm": {}, "data_contract": contract}
    monkeypatch.setattr(torch, "load", lambda *args, **kw: ck)
    assert B.Runner("unused.pt", None, {"state_names": schema}).contract == contract
    assert calls == [{"pretrained": False}]
    ck.pop("data_contract")
    with pytest.warns(RuntimeWarning, match="legacy"):
        B.Runner("unused.pt", None, {"state_names": schema})
    ck["data_contract"] = {}
    with pytest.raises(ValueError, match="unsupported checkpoint"):
        B.Runner("unused.pt", None, {"state_names": schema})


def test_training_checkpoint_roundtrip_keeps_group_split_and_sensor_projection(tmp_path, monkeypatch):
    import argparse
    import json
    torch = pytest.importorskip("torch")
    class Tiny(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.value = torch.nn.Parameter(torch.zeros(B.CHUNK, dim))
            self.action_dim = dim
        def forward(self, images, state):
            assert state.shape[1] == 19
            return self.value[None].expand(len(images), -1, -1)
    monkeypatch.setattr(B, "build", lambda state_dim, action_dim, **kw: Tiny(action_dim))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for i in range(3):
        ep = episode(i)
        file = tmp_path / f"s{i}.npz"
        np.savez_compressed(file, images=ep.images, state=ep.state, action=ep.action,
            meta=json.dumps({**ep.meta, "success": True}))
        os.utime(file, (time.time() - 60, time.time() - 60))
    out = tmp_path / "policy.pt"
    B.train(argparse.Namespace(demos=str(tmp_path), out=str(out), skill=None, max_frames=1000,
        observation_profile="proprioceptive", validation_fraction=0.3, split_seed=1, group_by="all", lr=0.001,
        batch=8, epochs=1))
    ck = torch.load(out, weights_only=False)
    assert ck["state_dim"] == 19
    assert not set(ck["split"]["training_sources"]) & set(ck["split"]["validation_sources"])
    assert ck["data_contract"]["normalization"] == "training episodes only"
    class Renderer:
        def update_scene(self, *args): pass
        def render(self): return np.zeros((8, 8, 3), np.uint8)
    class Recorder:
        r = Renderer()
        cam = None
        sc = argparse.Namespace(d=None)
        def _camera(self): pass
        def state(self): return episode(0).state[0]
    runner = B.Runner(str(out), Recorder(), episode(0).meta)
    assert runner.chunk().shape == (B.CHUNK, 24)


def test_spatial_v2_visuomotor_preserves_2d_coordinates_and_calibrates_discrete_heads():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    net = B.build(19, 24, pretrained=False, arch="spatial_v2").eval()
    # Two distinct pixel impulses in the 224x224 head-camera frame must produce distinct SpatialSoftmax features
    img_a = torch.zeros((1, 224, 224, 3), dtype=torch.uint8)
    img_b = torch.zeros((1, 224, 224, 3), dtype=torch.uint8)
    img_a[0, 20:40, 20:40] = 255
    img_b[0, 180:200, 180:200] = 255
    st = torch.zeros((1, 19), dtype=torch.float32)
    with torch.no_grad():
        ya = net(img_a, st)
        yb = net(img_b, st)
    assert ya.shape == (1, B.CHUNK, 24)
    assert not torch.allclose(ya, yb)


def test_spawn_masking_and_layout_invariant_state_names():
    training_dir = str(Path(__file__).resolve().parents[1] / "avp/training")
    if training_dir not in sys.path:
        sys.path.insert(0, training_dir)
    import train_bc as TB

    state_dim = 48
    x = np.ones((4, state_dim * TB.HISTORY), dtype=np.float32)
    masked = TB.mask_spawn_features(x, state_dim, mask_stand=True)
    for h in range(TB.HISTORY):
        lo, hi = h * state_dim + TB.STAND_SLICE[0], h * state_dim + TB.STAND_SLICE[1]
        assert np.all(masked[:, lo:hi] == 0.0)
        assert np.all(masked[:, h * state_dim:lo] == 1.0)
        assert np.all(masked[:, hi:(h + 1) * state_dim] == 1.0)
    unmasked = TB.mask_spawn_features(x, state_dim, mask_stand=False)
    assert np.all(unmasked == 1.0)
