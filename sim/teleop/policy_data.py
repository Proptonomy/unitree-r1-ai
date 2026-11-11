"""Pure NumPy data contracts for the household BC baseline, no model/simulator imports."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

SIDES = ("left", "right")
PROPRIOCEPTIVE = [f"{s}.{kind}.{axis}" for s in SIDES for kind, axes in (("pos", "xyz"), ("quat", "wxyz")) for axis in axes]
PROPRIOCEPTIVE += [f"{s}.grip" for s in SIDES] + ["stance.dy", "stance.dx", "torso.lean"]
PRIVILEGED = [f"{s}.holds.{k}" for s in SIDES for k in ("nothing", "pillow", "case", "hem", "stack", "other")]
PRIVILEGED += [f"{s}.{k}" for s in SIDES for k in ("grip_load", "press", "reach")]
KNOWN = set(PROPRIOCEPTIVE + PRIVILEGED)
GROUP_KEYS = ("source_take_id", "take_id", "group_id", "scene_id", "collector_id", "parent_episode_id")
ACTION_NAMES = [name for side in SIDES for name in
    ([f"{side}.pos.{x}" for x in "xyz"] + [f"{side}.quat.{x}" for x in "wxyz"] + [f"{side}.grip"])]
ACTION_NAMES += ["step.dy", "step.dx"] + [f"{side}.mode.{mode}" for side in SIDES for mode in ("auto", "top", "duvet")]


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@dataclass
class Episode:
    images: np.ndarray
    state: np.ndarray
    action: np.ndarray
    meta: dict
    source: str

    def arrays(self):
        return self.images, self.state, self.action


def validate_episode(episode: Episode) -> None:
    im, state, action = episode.arrays()
    names = episode.meta.get("state_names")
    if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("state_names must be a unique ordered list")
    if state.ndim != 2 or state.shape[1] != len(names) or not set(names) <= KNOWN:
        raise ValueError("state schema contains unknown features or dimensions; supply an explicit adapter")
    if not set(PROPRIOCEPTIVE) <= set(names):
        raise ValueError("state schema is missing required proprioceptive features")
    if action.ndim != 2 or action.shape[1] not in (18, 24):
        raise ValueError("expected the teleop 18/24-dimensional action schema")
    if episode.meta.get("action_names") != ACTION_NAMES[:action.shape[1]]:
        raise ValueError("action_names must declare the exact teleop command order; adapt unnamed or reordered data first")
    if im.ndim != 4 or im.shape[-1] != 3 or im.dtype != np.uint8:
        raise ValueError("images must be uint8 N x H x W x 3")
    if not len(state) or len(im) != len(state) or len(action) != len(state):
        raise ValueError("episode streams must be nonempty and aligned")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("nonfinite state/action in demonstration")


def projection(names: list[str], profile: str = "proprioceptive") -> list[int]:
    if profile not in ("proprioceptive", "oracle"):
        raise ValueError("choose proprioceptive or explicit research-only oracle profile")
    if len(set(names)) != len(names) or not set(names) <= KNOWN or not set(PROPRIOCEPTIVE) <= set(names):
        raise ValueError("unknown, duplicate or missing state feature")
    return [i for i, name in enumerate(names) if profile == "oracle" or name in PROPRIOCEPTIVE]


def position_indices(meta: dict) -> dict[str, list[int]]:
    names = meta["state_names"]
    return {side: [names.index(f"{side}.pos.{axis}") for axis in "xyz"] for side in SIDES}


def _identities(ep: Episode, group_by: str) -> set[tuple[str, str]]:
    meta = ep.meta
    ids = {("source", ep.source)}  # all skill slices of one source stay together
    if group_by == "all":
        for key in GROUP_KEYS:
            value = meta.get(key)
            if value is not None and value != "":
                if not isinstance(value, (str, int)) or isinstance(value, bool):
                    raise ValueError(f"{key} must be a scalar stable ID")
                ids.add((key, str(value)))
    world = meta.get("world")
    if isinstance(world, dict) and world:
        ids.add(("reset", digest({"task": meta.get("task"), "world": world,
            "grip_rule": meta.get("grip_rule"), "physics_version": meta.get("physics_version")})))
    elif meta.get("reset_hash"):
        ids.add(("reset", str(meta["reset_hash"])))
    elif meta.get("seed") is not None:
        ids.add(("reset", digest({"task": meta.get("task"), "seed": meta["seed"]})))
    return ids


def split(episodes: list[Episode], fraction: float = 0.2, seed: int = 0, group_by: str = "all"):
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    if group_by not in ("all", "reset"):
        raise ValueError("group_by must be all or reset")
    if not episodes:
        raise ValueError("no demonstrations")
    parent = list(range(len(episodes)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    identities = [_identities(ep, group_by) for ep in episodes]
    for i, ids in enumerate(identities):
        for identity in ids:
            if identity in owner:
                parent[root(i)] = root(owner[identity])
            owner[identity] = i
    components = {}
    for i in range(len(episodes)):
        components.setdefault(root(i), []).append(i)
    if len(components) < 2:
        raise ValueError("need at least two independent episode/reset groups; collect another configuration instead of splitting frames")
    groups = sorted(components.values(), key=lambda indices: digest(sorted(set.union(*(identities[i] for i in indices)))))
    order = np.random.default_rng(seed).permutation(len(groups))
    n_val = min(len(groups) - 1, max(1, round(len(groups) * fraction)))
    validation = sorted(i for g in order[:n_val] for i in groups[g])
    training = sorted(i for g in order[n_val:] for i in groups[g])
    manifest = {"schema": "r1ai.policy_split.v1", "seed": seed, "fraction": fraction, "group_by": group_by,
        "groups": len(groups), "training_sources": sorted({episodes[i].source for i in training}),
        "validation_sources": sorted({episodes[i].source for i in validation}),
        "training_indices": training, "validation_indices": validation,
        "groups_fingerprint": digest([sorted(set.union(*(identities[i] for i in group))) for group in groups])}
    return training, validation, manifest


def statistics(episodes: list[Episode], indices: list[int], state_columns: list[int]) -> dict:
    """Only the training partition belongs in these normalization statistics."""
    state = np.concatenate([episodes[i].state[:, state_columns] for i in indices])
    action = np.concatenate([episodes[i].action for i in indices])
    return {"s_mean": state.mean(0), "s_std": state.std(0) + 1e-3,
            "a_mean": action.mean(0), "a_std": action.std(0) + 1e-3}


def frame_index(episodes: list[Episode], indices: list[int]) -> list[tuple[int, int]]:
    return [(i, t) for i in indices for t in range(len(episodes[i].state))]
